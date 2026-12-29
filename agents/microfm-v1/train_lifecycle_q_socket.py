#!/usr/bin/env python3
"""Train & Strictly Out-of-Sample Validate Layer 2 SNIPED Lifecycle Q-Value Socket.

Pipeline Overview:
  1. Frozen Backbone Extraction:
     - Loads `microfm_sniped_v4_r2.pt` (`MicroFMSnipedV4R2`) with 100% frozen weights.
     - Extracts 1s BBO+Trade microstructure features and frozen `h_2(t)` representations
       across all 10 SNIPED Arena symbols (`BTC, ETH, SOL, SUI, HYPE, ZEC, NVDA, TSLA, MSTR, MU`).
     - Consumes read-only archived real Arena/Shadow trajectories from `live_data/trades.sqlite`
       and `shadow_data/**/trades.sqlite` with strict timestamp-gated split routing (zero leakage).
  2. Strict Chronological Split (Zero Future Leakage):
     - Train    : 2026-12-14 .. 2026-12-21 (8 days x 10 symbols)
     - Val      : 2026-12-23 .. 2026-12-24 (2 days x 10 symbols)
     - OOS Test : 2026-12-25 .. 2026-12-27 (3 days x 10 symbols + 2026-12-27 archived SQLite anchors)
  3. Exact SNIPED Arena Counterfactual Simulation & 2-Stage Fitted Q-Iteration (FQI):
     - Exact Rust `PerpetualArenaEngine` physics: real BBO ask/bid spread crossing, exact Bitget
       Group A (1.5bp) / B (2.0bp) / C (0.65bp) per-side Taker fees, 60s countdown, up to 5-shot
       same-direction COMBO resetting 60s timer, 25% giveback `LOCK` ratchet, 1.0x `FLIP` reversal.
     - Computes counterfactual round-settlement Net PnL targets for `[HOLD, CLOSE, RENEW_SHOT, LOCK, FLIP]`
       at every sampled trajectory second `s_t`.
     - Trains lightweight Side-Aligned Anchored Dueling `LifecycleQSocket` (3,866 / 6,042 params)
       with Masked Huber + Advantage Huber Loss, AdamW weight decay, dropout, and Val-selected
       conservative action prior (zero OOS touch).
  4. Strict OOS A/B/C Backtest:
     - Compares on identical OOS test entries (and continuous sequential stream + archived SQLite anchors):
       (A) Static Rule: TP +20% / SL -18% / LOCK +10%
       (B) Layer 1 Probability-Stream Dynamic Exit (exact `run_microfm_agent.py` adaptive engine)
       (C) Layer 2 Lifecycle Q-Value Socket (`argmax Q(s, a)`)
     - Saves `microfm_lifecycle_q_v1.pt` and `lifecycle_q_eval_results.json`.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.special import erf
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from build_and_train_v3 import SEQ_LEN, load_sym_day_bbo_trade  # noqa: E402
from train_v4_r2_sniped import MicroFMSnipedV4R2  # noqa: E402
from lifecycle_q_policy import (  # noqa: E402
    ACTION_CLOSE,
    ACTION_FLIP,
    ACTION_HOLD,
    ACTION_LOCK,
    ACTION_NAMES,
    ACTION_RENEW_SHOT,
    DEFAULT_BACKBONE_PATH,
    DEFAULT_BASE_LEVERAGE,
    DEFAULT_CLIP_MARGIN_USDT,
    DEFAULT_Q_SOCKET_PATH,
    LIFECYCLE_SCALAR_DIM,
    MAX_COMBO_STACKS,
    MIN_RENEW_ELAPSED_SEC,
    NUM_ACTIONS,
    LifecycleQSocket,
    build_lifecycle_state,
    compute_valid_action_mask,
    freeze_backbone,
    resolve_fee_group_and_bp,
)

SEED = 42
SYMBOLS_10: list[str] = ["BTC", "ETH", "SOL", "SUI", "HYPE", "ZEC", "NVDA", "TSLA", "MSTR", "MU"]

TRAIN_DAYS: list[str] = [f"2026-12-{d:02d}" for d in range(14, 22)]
VAL_DAYS: list[str] = ["2026-12-23", "2026-12-24"]
OOS_DAYS: list[str] = ["2026-12-25", "2026-12-26", "2026-12-27"]

VAL_START_EPOCH = datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc).timestamp()
OOS_START_EPOCH = datetime(2026, 12, 25, 0, 0, 0, tzinfo=timezone.utc).timestamp()

RESULTS_JSON_PATH = BASE_DIR / "lifecycle_q_eval_results.json"

MAX_HOLD_SEC = 60
SLICE_HORIZON_SEC = 250  # Covers initial 60s + multiple 60s COMBO/FLIP renewals
TRAILING_GIVEBACK_FRAC = 0.25
STARTING_BANKROLL_USDT = 1000.0


# ---------------------------------------------------------------------------
# Fast causal rolling max/min + 0-ULP feature extraction & frozen backbone pass
# ---------------------------------------------------------------------------

def _causal_roll_max(arr: np.ndarray, w: int) -> np.ndarray:
    """Causal trailing maximum `out[i] = max(arr[max(0, i-w+1) : i+1])`."""
    if len(arr) == 0:
        return arr.copy()
    # For odd/even w, shift origin so filter window covers [i-w+1, i] with 'nearest' left boundary (0 clamped).
    origin = (w // 2) if (w % 2 == 1) else (w // 2 - 1)
    # Pad left with arr[0] so indices < w-1 clamp to arr[0..i]
    padded = np.empty(len(arr) + w - 1, dtype=arr.dtype)
    padded[: w - 1] = arr[0]
    padded[w - 1 :] = arr
    filt = maximum_filter1d(padded, size=w, origin=origin, mode="nearest")
    return filt[w - 1 :]


def _causal_roll_min(arr: np.ndarray, w: int) -> np.ndarray:
    """Causal trailing minimum `out[i] = min(arr[max(0, i-w+1) : i+1])`."""
    if len(arr) == 0:
        return arr.copy()
    origin = (w // 2) if (w % 2 == 1) else (w // 2 - 1)
    padded = np.empty(len(arr) + w - 1, dtype=arr.dtype)
    padded[: w - 1] = arr[0]
    padded[w - 1 :] = arr
    filt = minimum_filter1d(padded, size=w, origin=origin, mode="nearest")
    return filt[w - 1 :]


def extract_features_and_arena_telemetry(bars: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute causal MicroFM v3/v4 fast[24] + slow[6] + SNIPED Arena vol_15s_bps & SMC range."""
    c, o, h, l, v, fl, seg = (
        bars["close"], bars["open"], bars["high"], bars["low"],
        bars["volume"], bars["flow"], bars["seg"],
    )
    bid, ask, bsz, asz = bars["bid"], bars["ask"], bars["bid_sz"], bars["ask_sz"]
    n = len(c)
    fast = np.zeros((n, 24), dtype=np.float32)
    slow = np.zeros((n, 6), dtype=np.float32)
    arena_vol15 = np.zeros(n, dtype=np.float32)
    arena_range60 = np.zeros(n, dtype=np.float32)
    arena_pos60 = np.full(n, 0.5, dtype=np.float32)
    valid = np.zeros(n, dtype=np.bool_)

    eps = 1e-9
    log_c = np.log(np.maximum(c, eps))
    vol_log = np.log1p(np.maximum(v, 0.0))

    tot_sz = np.maximum(bsz + asz, eps)
    bbo_imb = (bsz - asz) / tot_sz
    micro_px = (bid * asz + ask * bsz) / tot_sz
    micro_bps = (micro_px - c) / np.maximum(c, eps) * 1e4
    spread_bps = (ask - bid) / np.maximum(c, eps) * 1e4

    for s_id in np.unique(seg):
        idx = np.where(seg == s_id)[0]
        m = len(idx)
        if m < 360:
            continue
        cs, os_, hs, ls, vs, fls = c[idx], o[idx], h[idx], l[idx], v[idx], fl[idx]
        lcs, vls = log_c[idx], vol_log[idx]
        bi, mb, spb = bbo_imb[idx], micro_bps[idx], spread_bps[idx]

        r1 = np.zeros(m); r1[1:] = (lcs[1:] - lcs[:-1]) * 1e4
        r3 = np.zeros(m); r3[3:] = (lcs[3:] - lcs[:-3]) * 1e4
        r10 = np.zeros(m); r10[10:] = (lcs[10:] - lcs[:-10]) * 1e4
        r30 = np.zeros(m); r30[30:] = (lcs[30:] - lcs[:-30]) * 1e4
        r60 = np.zeros(m); r60[60:] = (lcs[60:] - lcs[:-60]) * 1e4

        body = (cs - os_) / np.maximum(cs, eps) * 1e4
        rng = (hs - ls) / np.maximum(cs, eps) * 1e4
        uwick = (hs - np.maximum(os_, cs)) / np.maximum(cs, eps) * 1e4
        lwick = (np.minimum(os_, cs) - ls) / np.maximum(cs, eps) * 1e4
        wick_imb = (lwick - uwick) / np.maximum(rng, 0.1)

        cs_r = np.cumsum(r1); cs_r2 = np.cumsum(r1 * r1)
        cs_vl = np.cumsum(vls); cs_vl2 = np.cumsum(vls * vls)
        cs_fl = np.cumsum(fls); cs_bi = np.cumsum(bi)
        denom_idx = np.arange(1, m + 1, dtype=np.float64)

        def rmean(csum: np.ndarray, w: int) -> np.ndarray:
            s = csum.copy()
            s[w:] -= csum[:-w]
            return s / np.minimum(denom_idx, w)

        def rstd(csum: np.ndarray, csum2: np.ndarray, w: int) -> np.ndarray:
            mu = rmean(csum, w); mu2 = rmean(csum2, w)
            return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

        vol15 = rstd(cs_r, cs_r2, 15)
        vol60 = rstd(cs_r, cs_r2, 60)
        vol300 = rstd(cs_r, cs_r2, 300)
        v_z = (vls - rmean(cs_vl, 60)) / np.maximum(rstd(cs_vl, cs_vl2, 60), 0.1)
        fl5 = rmean(cs_fl, 5); fl15 = rmean(cs_fl, 15)
        bi5 = rmean(cs_bi, 5); bi_diff = bi - bi5
        bbo_div = bi - fls

        pv = np.cumsum(cs * np.maximum(vs, 1e-6))
        vv = np.cumsum(np.maximum(vs, 1e-6))
        pv60 = pv.copy(); vv60 = vv.copy()
        pv60[60:] -= pv[:-60]; vv60[60:] -= vv[:-60]
        vwap60 = pv60 / np.maximum(vv60, eps)
        vwap_diff = (cs - vwap60) / np.maximum(vwap60, eps) * 1e4

        h15 = _causal_roll_max(hs, 15)
        l15 = _causal_roll_min(ls, 15)
        h60 = _causal_roll_max(hs, 60)
        l60 = _causal_roll_min(ls, 60)
        h300 = _causal_roll_max(hs, 300)
        l300 = _causal_roll_min(ls, 300)
        pos60 = np.clip((cs - l60) / np.maximum(h60 - l60, 1e-6), 0.0, 1.0)
        pos300 = np.clip((cs - l300) / np.maximum(h300 - l300, 1e-6), 0.0, 1.0)

        up = np.maximum(r1, 0.0); dn = np.maximum(-r1, 0.0)
        au = rmean(np.cumsum(up), 14); ad = rmean(np.cumsum(dn), 14)
        rsi14 = (100.0 * au / np.maximum(au + ad, 1e-6) - 50.0) / 50.0

        fast[idx, 0] = r1; fast[idx, 1] = r3; fast[idx, 2] = r10; fast[idx, 3] = r30; fast[idx, 4] = r60
        fast[idx, 5] = body; fast[idx, 6] = rng; fast[idx, 7] = wick_imb
        fast[idx, 8] = v_z; fast[idx, 9] = fls; fast[idx, 10] = fl5; fast[idx, 11] = fl15
        fast[idx, 12] = fl5 - fl15; fast[idx, 13] = fls * vls; fast[idx, 14] = vwap_diff
        fast[idx, 15] = vol15; fast[idx, 16] = rsi14; fast[idx, 17] = pos60
        fast[idx, 18] = bi; fast[idx, 19] = bi5; fast[idx, 20] = bi_diff
        fast[idx, 21] = mb; fast[idx, 22] = spb; fast[idx, 23] = bbo_div

        r300 = np.zeros(m); r300[300:] = (lcs[300:] - lcs[:-300]) * 1e4
        slow[idx, 0] = vol60; slow[idx, 1] = vol300
        slow[idx, 2] = vol15 / np.maximum(vol300, 0.5)
        slow[idx, 3] = r300; slow[idx, 4] = pos60; slow[idx, 5] = pos300

        # Exact SNIPED Arena features.rs vol_15s_bps & SMC 60s range_bps
        arena_vol15[idx] = ((h15 - l15) / np.maximum(cs, eps) * 1e4).astype(np.float32)
        arena_range60[idx] = ((h60 - l60) / np.maximum(cs, eps) * 1e4).astype(np.float32)
        arena_pos60[idx] = pos60.astype(np.float32)

        valid[idx[300:]] = True

    return {
        "fast": fast,
        "slow": slow,
        "valid": valid,
        "spread_bps": spread_bps.astype(np.float32),
        "arena_vol15": arena_vol15,
        "arena_range60": arena_range60,
        "arena_pos60": arena_pos60,
    }


@torch.no_grad()
def fast_frozen_backbone_day_pass(
    backbone: MicroFMSnipedV4R2,
    f_sc: np.ndarray,
    s_sc: np.ndarray,
    valid_idx: np.ndarray,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """0-ULP equivalent batch pass of frozen `MicroFMSnipedV4R2` reusing pointwise `layer1` projections."""
    f_t = torch.from_numpy(f_sc)
    z_all = backbone.sv_adapter(f_t)
    g1 = torch.sigmoid(backbone.layer1.w_g(z_all))
    s1 = torch.tanh(backbone.layer1.w_s(z_all))
    log_tau1 = backbone.layer1.log_tau_base.view(1, -1) + backbone.layer1.w_tau(z_all)
    tau1 = F.softplus(log_tau1) + 1e-3
    alpha1_all = torch.exp(-1.0 / tau1).numpy()
    inp1_all = ((1.0 - torch.exp(-1.0 / tau1)) * (g1 * s1)).numpy()
    del f_t, z_all, g1, s1, log_tau1, tau1

    n_v = len(valid_idx)
    h2_film_out = np.empty((n_v, 128), dtype=np.float32)
    h_penult_out = np.empty((n_v, 64), dtype=np.float32)
    probs_out = np.empty((n_v, 3), dtype=np.float32)
    offsets = np.arange(-SEQ_LEN + 1, 1)

    for st in range(0, n_v, batch_size):
        b = valid_idx[st : st + batch_size]
        win = b[:, None] + offsets[None, :]
        a1 = torch.from_numpy(alpha1_all[win])
        i1 = torch.from_numpy(inp1_all[win])
        B = a1.size(0)
        h = torch.zeros(B, 128, dtype=torch.float32)
        outs = []
        for t in range(SEQ_LEN):
            h = a1[:, t, :] * h + i1[:, t, :]
            outs.append(h)
        h1 = torch.stack(outs, dim=1)
        m1 = F.gelu(backbone.inter_proj(h1))
        h2_raw = backbone.layer2(m1, dt=1.0)[:, -1, :]
        xs = torch.from_numpy(s_sc[b])
        gb = backbone.slow_film(xs)
        gamma, beta = gb[:, :128], gb[:, 128:]
        h2_film = h2_raw * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        cat_in = torch.cat([h2_film, xs], dim=-1)
        h_penult = backbone.taker_head[2](backbone.taker_head[1](backbone.taker_head[0](cat_in)))
        logits = backbone.taker_head[4](h_penult)
        probs = torch.softmax(logits, dim=-1)

        h2_film_out[st : st + batch_size] = h2_film.numpy()
        h_penult_out[st : st + batch_size] = h_penult.numpy()
        probs_out[st : st + batch_size] = probs.numpy()

    return h2_film_out, h_penult_out, probs_out


def _worker_load_and_extract_day(args: tuple[str, str, str, dict[str, list[tuple[int, int, str]]]]) -> dict[str, Any] | None:
    """Worker: load 1s BBO+Trade day, run frozen MicroFMSnipedV4R2, extract candidate trajectories & stream."""
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sym, day, split_name, sqlite_anchors_map = args
    bars = load_sym_day_bbo_trade((sym, day))
    if bars is None:
        return None

    ckpt = torch.load(DEFAULT_BACKBONE_PATH, map_location="cpu", weights_only=False)
    backbone = freeze_backbone(MicroFMSnipedV4R2(load_v04_weights=False))
    backbone.load_state_dict(ckpt["state_dict"])
    p_th_base = float(ckpt["p_th_q90"])
    margin_base = 0.05

    feat = extract_features_and_arena_telemetry(bars)
    valid = feat["valid"]
    seg = bars["seg"]
    valid_idx = np.where(valid)[0]
    valid_idx = np.array(
        [i for i in valid_idx if i >= SEQ_LEN - 1 and seg[i] == seg[i - SEQ_LEN + 1]],
        dtype=np.int64,
    )
    if len(valid_idx) == 0:
        return None

    f_sc = np.clip((feat["fast"] - ckpt["f_med"]) / ckpt["f_iqr"], -8.0, 8.0).astype(np.float32)
    s_sc = np.clip((feat["slow"] - ckpt["s_med"]) / ckpt["s_iqr"], -8.0, 8.0).astype(np.float32)

    h2_film_v, h_penult_v, probs_v = fast_frozen_backbone_day_pass(backbone, f_sc, s_sc, valid_idx)

    # Map full day length N -> position in valid_idx (-1 if invalid)
    n_tot = len(bars["close"])
    v_pos = np.full(n_tot, -1, dtype=np.int32)
    v_pos[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)

    fee_group, fee_bp = resolve_fee_group_and_bp(sym)
    min_span_bps = max(4.0, (fee_bp * 1e-4) * 20000.0 * 2.5)

    # Exact live entry gate (`run_microfm_agent.py` lines 950-985) across ALL splits (zero distribution shift!)
    entry_p_th = p_th_base
    entry_margin = margin_base

    cand_indices: list[int] = []
    cand_sides: list[int] = []
    cand_strict: list[bool] = []

    sp_arr = feat["spread_bps"]
    vol15_arr = feat["arena_vol15"]
    rng60_arr = feat["arena_range60"]
    pos60_arr = feat["arena_pos60"]
    bid_arr = bars["bid"]
    ask_arr = bars["ask"]

    # Precompute contiguous end index for each segment
    seg_end = np.zeros(n_tot, dtype=np.int32)
    for s_id in np.unique(seg):
        s_idx = np.where(seg == s_id)[0]
        seg_end[s_idx] = int(s_idx[-1]) + 1

    for k, i in enumerate(valid_idx):
        # Need at least 185s contiguous bars ahead and all valid in v_pos
        end_i = int(seg_end[i])
        if end_i - i < 185:
            continue
        if bid_arr[i] <= 0 or ask_arr[i] < bid_arr[i]:
            continue
        sp = float(sp_arr[i])
        v15 = float(vol15_arr[i])
        r60 = float(rng60_arr[i])
        pos60 = float(pos60_arr[i])
        if sp > 4.5 or sp < 0.0 or v15 > 60.0 or r60 < min_span_bps:
            continue

        p_l = float(probs_v[k, 1])
        p_s = float(probs_v[k, 2])
        diff = p_l - p_s

        # SMC DISCOUNT/EQUILIBRIUM (<0.65) for LONG; PREMIUM/EQUILIBRIUM (>0.35) for SHORT
        side = 0
        is_strict = False
        if pos60 < 0.65 and p_l >= entry_p_th and diff >= entry_margin:
            side = 1
            is_strict = (p_l >= p_th_base) and (diff >= margin_base)
        elif pos60 > 0.35 and p_s >= entry_p_th and (-diff) >= entry_margin:
            side = -1
            is_strict = (p_s >= p_th_base) and ((-diff) >= margin_base)

        if side != 0:
            cand_indices.append(int(i))
            cand_sides.append(side)
            cand_strict.append(is_strict)

    def pack_slice(i0: int, side0: int, tag: str) -> dict[str, Any] | None:
        end_seg = int(seg_end[i0])
        i1 = min(end_seg, i0 + SLICE_HORIZON_SEC + 1)
        if i1 - i0 < 70:
            return None
        vp = v_pos[i0:i1]
        if (vp < 0).any():
            # Trim at first invalid bar if any
            bad = int(np.where(vp < 0)[0][0])
            if bad < 70:
                return None
            i1 = i0 + bad
            vp = vp[:bad]
        return {
            "sym": sym,
            "day": day,
            "fee_group": fee_group,
            "fee_bp": float(fee_bp),
            "entry_sec": int(bars["sec"][i0]),
            "entry_bar_idx": int(i0),
            "side0": int(side0),
            "tag": tag,
            "bid": bars["bid"][i0:i1].astype(np.float64),
            "ask": bars["ask"][i0:i1].astype(np.float64),
            "close": bars["close"][i0:i1].astype(np.float64),
            "flow": bars["flow"][i0:i1].astype(np.float32),
            "vol15": vol15_arr[i0:i1].astype(np.float32),
            "spread_bp": sp_arr[i0:i1].astype(np.float32),
            "probs": probs_v[vp].astype(np.float32),
            "h2_film": h2_film_v[vp].astype(np.float32),
            "h2_penult": h_penult_v[vp].astype(np.float32),
        }

    # 1. Non-overlapping paired rounds (spacing >= 65s so standard 60s + 5s cooldown rounds never overlap)
    paired_episodes: list[dict[str, Any]] = []
    train_episodes: list[dict[str, Any]] = []

    nxt_strict = -1
    nxt_train = -1
    for i0, s0, strict in zip(cand_indices, cand_sides, cand_strict):
        if split_name == "train":
            if strict and i0 >= nxt_train:
                ep = pack_slice(i0, s0, "canonical_train")
                if ep is not None:
                    train_episodes.append(ep)
                    nxt_train = i0 + 50
        if strict and i0 >= nxt_strict:
            ep = pack_slice(i0, s0, f"canonical_{split_name}")
            if ep is not None:
                paired_episodes.append(ep)
                nxt_strict = i0 + 65

    # 2. Match any SQLite archived real-Arena anchors falling on (sym, day)
    sqlite_episodes: list[dict[str, Any]] = []
    anchors = sqlite_anchors_map.get(f"{sym}:{day}", [])
    sec_arr = bars["sec"]
    for target_sec, s0, src_tag in anchors:
        pos = int(np.searchsorted(sec_arr, target_sec))
        best_i = -1
        best_dt = 999
        for cand_i in (pos - 1, pos, pos + 1):
            if 0 <= cand_i < n_tot and v_pos[cand_i] >= 0:
                dt_s = abs(int(sec_arr[cand_i]) - int(target_sec))
                if dt_s < best_dt and dt_s <= 5:
                    best_dt = dt_s
                    best_i = cand_i
        if best_i >= 0:
            ep = pack_slice(best_i, s0, src_tag)
            if ep is not None:
                sqlite_episodes.append(ep)

    # 3. For Val & OOS continuous sequential stream simulation, also store compact day stream
    day_stream = None
    if split_name in ("val", "oos"):
        strict_mask = [st for st in cand_strict]
        strict_cands = [
            (ci, cs) for ci, cs, st in zip(cand_indices, cand_sides, strict_mask) if st
        ]
        # Collect union of active indices around all strict candidates so stream takes tiny memory
        keep_mask = np.zeros(n_tot, dtype=np.bool_)
        for ci, _cs in strict_cands:
            i1 = min(int(seg_end[ci]), ci + SLICE_HORIZON_SEC + 1)
            keep_mask[ci:i1] = True
        # Map sparse indices cleanly
        active_bars = np.where(keep_mask & (v_pos >= 0))[0]
        g2l = np.full(n_tot, -1, dtype=np.int32)
        g2l[active_bars] = np.arange(len(active_bars), dtype=np.int32)
        vp_act = v_pos[active_bars]
        day_stream = {
            "sym": sym,
            "day": day,
            "fee_group": fee_group,
            "fee_bp": float(fee_bp),
            "n_tot": n_tot,
            "sec": bars["sec"],
            "seg": seg,
            "g2l": g2l,
            "strict_cands": strict_cands,
            "bid": bars["bid"][active_bars].astype(np.float64),
            "ask": bars["ask"][active_bars].astype(np.float64),
            "flow": bars["flow"][active_bars].astype(np.float32),
            "vol15": vol15_arr[active_bars].astype(np.float32),
            "spread_bp": sp_arr[active_bars].astype(np.float32),
            "probs": probs_v[vp_act].astype(np.float32),
            "h2_film": h2_film_v[vp_act].astype(np.float32),
            "h2_penult": h_penult_v[vp_act].astype(np.float32),
        }

    return {
        "sym": sym,
        "day": day,
        "split": split_name,
        "p_th_base": p_th_base,
        "train_episodes": train_episodes if split_name == "train" else paired_episodes,
        "paired_episodes": paired_episodes,
        "sqlite_episodes": sqlite_episodes,
        "day_stream": day_stream,
    }


# ---------------------------------------------------------------------------
# Read-only SQLite archived real-Arena / Shadow trajectory loader
# ---------------------------------------------------------------------------

def load_readonly_sqlite_archives() -> tuple[dict[str, list[tuple[int, int, str]]], dict[str, Any]]:
    """Read `live_data/trades.sqlite` and `shadow_data/**/trades.sqlite` strictly in `mode=ro`."""
    db_specs = [
        ("live_data", BASE_DIR / "live_data" / "trades.sqlite"),
        ("shadow_data", BASE_DIR / "shadow_data" / "trades.sqlite"),
        (
            "shadow_archive",
            BASE_DIR / "shadow_data" / "archive_reset_20261227_223201" / "trades.sqlite",
        ),
    ]
    anchors_by_split: dict[str, dict[str, list[tuple[int, int, str]]]] = {
        "train": {},
        "val": {},
        "oos": {},
    }
    summary: dict[str, Any] = {
        "total_rows": 0,
        "by_source": {},
        "routed_counts": {"train": 0, "val": 0, "oos": 0},
        "realized_time_up_count": 0,
        "realized_net_pnl_usdt": 0.0,
    }

    for src_name, db_path in db_specs:
        if not db_path.exists():
            continue
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT symbol, side, entry_ts, entry_ts_iso, net_pnl_usdt, close_reason FROM trades ORDER BY entry_ts ASC"
        ).fetchall()
        conn.close()

        src_net = 0.0
        src_tu = 0
        for r in rows:
            sym_base = str(r["symbol"]).strip().upper().split("-")[0]
            side_str = str(r["side"]).strip().upper()
            if sym_base not in SYMBOLS_10 or side_str not in ("LONG", "SHORT"):
                continue
            entry_ts = float(r["entry_ts"])
            iso = str(r["entry_ts_iso"])
            day_str = iso[:10]
            side_int = 1 if side_str == "LONG" else -1
            net_u = float(r["net_pnl_usdt"] or 0.0)
            c_reason = str(r["close_reason"] or "").upper()

            summary["total_rows"] += 1
            summary["realized_net_pnl_usdt"] += net_u
            src_net += net_u
            if c_reason in ("TIME_UP", "TIMEOUT"):
                summary["realized_time_up_count"] += 1
                src_tu += 1

            # Strict temporal routing (zero future leakage!)
            if entry_ts < VAL_START_EPOCH:
                sp = "train"
            elif entry_ts < OOS_START_EPOCH:
                sp = "val"
            else:
                sp = "oos"
            summary["routed_counts"][sp] += 1
            key = f"{sym_base}:{day_str}"
            anchors_by_split[sp].setdefault(key, []).append(
                (int(round(entry_ts)), side_int, f"sqlite_{src_name}")
            )

        summary["by_source"][src_name] = {
            "count": len(rows),
            "time_up_count": src_tu,
            "sum_net_pnl_usdt": round(src_net, 3),
        }

    summary["realized_net_pnl_usdt"] = round(summary["realized_net_pnl_usdt"], 3)
    # Flatten anchors map safely: since days are disjoint across splits, merge dict keys
    merged_map: dict[str, list[tuple[int, int, str]]] = {}
    for sp_dict in anchors_by_split.values():
        for k, v in sp_dict.items():
            merged_map.setdefault(k, []).extend(v)
    return merged_map, summary


# ---------------------------------------------------------------------------
# Exact SNIPED Arena Round Physics (`engine.rs` 1:1 Mirror)
# ---------------------------------------------------------------------------

@dataclass
class ArenaSimState:
    side: int  # +1 LONG, -1 SHORT
    stacks: int
    clip_margin: float
    initial_margin: float
    target_profit: float
    base_leverage: float
    balance: float
    entry_price: float
    entry_notional: float
    fee_rate: float  # decimal (e.g. 0.00015)
    fees_paid: float
    remaining_sec: int
    hold_total_sec: int
    mfe_roe_pct: float
    mae_roe_pct: float
    peak_net_roe_after_close_fee: float
    entry_edge: float
    lock_used: bool = False
    trailing_lock_armed: bool = False
    trailing_peak_pnl: float = 0.0
    trailing_floor_pnl: float = 0.0
    flip_used: bool = False

    def clone(self) -> ArenaSimState:
        return ArenaSimState(
            side=self.side,
            stacks=self.stacks,
            clip_margin=self.clip_margin,
            initial_margin=self.initial_margin,
            target_profit=self.target_profit,
            base_leverage=self.base_leverage,
            balance=self.balance,
            entry_price=self.entry_price,
            entry_notional=self.entry_notional,
            fee_rate=self.fee_rate,
            fees_paid=self.fees_paid,
            remaining_sec=self.remaining_sec,
            hold_total_sec=self.hold_total_sec,
            mfe_roe_pct=self.mfe_roe_pct,
            mae_roe_pct=self.mae_roe_pct,
            peak_net_roe_after_close_fee=self.peak_net_roe_after_close_fee,
            entry_edge=self.entry_edge,
            lock_used=self.lock_used,
            trailing_lock_armed=self.trailing_lock_armed,
            trailing_peak_pnl=self.trailing_peak_pnl,
            trailing_floor_pnl=self.trailing_floor_pnl,
            flip_used=self.flip_used,
        )


def open_arena_sim_state(
    side0: int,
    bid0: float,
    ask0: float,
    fee_bp: float,
    p_l0: float,
    p_s0: float,
    clip_margin: float = DEFAULT_CLIP_MARGIN_USDT,
    base_leverage: float = DEFAULT_BASE_LEVERAGE,
) -> ArenaSimState:
    fee_rate = fee_bp * 1e-4
    fill_px = ask0 if side0 == 1 else bid0
    notional = clip_margin * base_leverage
    open_fee = notional * fee_rate
    balance = max(0.0, clip_margin - open_fee)
    exit_px = bid0 if side0 == 1 else ask0
    upnl0 = notional * ((exit_px - fill_px) / max(fill_px, 1e-9)) * float(side0)
    net0 = max(0.0, balance + upnl0) - clip_margin
    roe0 = (net0 / clip_margin) * 100.0
    close_fee_roe = base_leverage * fee_rate * 100.0
    edge0 = (p_l0 - p_s0) if side0 == 1 else (p_s0 - p_l0)
    return ArenaSimState(
        side=side0,
        stacks=1,
        clip_margin=clip_margin,
        initial_margin=clip_margin,
        target_profit=clip_margin,
        base_leverage=base_leverage,
        balance=balance,
        entry_price=fill_px,
        entry_notional=notional,
        fee_rate=fee_rate,
        fees_paid=open_fee,
        remaining_sec=MAX_HOLD_SEC,
        hold_total_sec=0,
        mfe_roe_pct=max(0.0, roe0),
        mae_roe_pct=min(0.0, roe0),
        peak_net_roe_after_close_fee=max(0.0, roe0 - close_fee_roe),
        entry_edge=edge0,
    )


def mark_sim_state(st: ArenaSimState, bid: float, ask: float) -> tuple[float, float, float]:
    """Return `(upnl_usdt, equity_usdt, unrealized_roe_pct)` at current real BBO."""
    exit_px = bid if st.side == 1 else ask
    upnl = st.entry_notional * ((exit_px - st.entry_price) / max(st.entry_price, 1e-9)) * float(st.side)
    equity = max(0.0, st.balance + upnl)
    roe_pct = ((equity - st.initial_margin) / max(st.initial_margin, 1e-9)) * 100.0
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0
    if roe_pct > st.mfe_roe_pct:
        st.mfe_roe_pct = roe_pct
    if roe_pct < st.mae_roe_pct:
        st.mae_roe_pct = roe_pct
    net_roe = roe_pct - close_fee_roe
    if net_roe > st.peak_net_roe_after_close_fee:
        st.peak_net_roe_after_close_fee = net_roe
    return upnl, equity, roe_pct


def settle_close_now(st: ArenaSimState, bid: float, ask: float, end_reason: str) -> dict[str, Any]:
    """Execute `close_position` at real BBO and return round settlement record."""
    exit_px = bid if st.side == 1 else ask
    upnl = st.entry_notional * ((exit_px - st.entry_price) / max(st.entry_price, 1e-9)) * float(st.side)
    exit_notional = st.entry_notional * (exit_px / max(st.entry_price, 1e-9))
    close_fee = max(0.0, exit_notional) * st.fee_rate
    final_balance = max(0.0, st.balance + upnl - close_fee)
    total_fees = st.fees_paid + close_fee
    net_pnl = final_balance - st.initial_margin
    net_roe = (net_pnl / max(st.initial_margin, 1e-9)) * 100.0
    mfe_net = max(0.0, st.peak_net_roe_after_close_fee, net_roe)
    return {
        "net_pnl_usdt": float(net_pnl),
        "net_roe_pct": float(net_roe),
        "mfe_roe_pct": float(max(st.mfe_roe_pct, net_roe)),
        "mae_roe_pct": float(min(st.mae_roe_pct, net_roe)),
        "mfe_net_roe_pct": float(mfe_net),
        "mfe_giveback_roe_pct": float(max(0.0, mfe_net - net_roe)),
        "notional_usdt": float(st.initial_margin * st.base_leverage),
        "stacks": int(st.stacks),
        "fees_usdt": float(total_fees),
        "hold_sec": int(st.hold_total_sec),
        "end_reason": end_reason,
    }


def apply_arena_action_and_advance_1s(
    st: ArenaSimState,
    action_idx: int,
    bid_t: float,
    ask_t: float,
    bid_next: float,
    ask_next: float,
    is_last_bar: bool,
) -> dict[str, Any] | None:
    """Execute `action_idx` at second `t`, then advance clock 1s to `t+1` and check Arena settlement."""
    if action_idx == ACTION_CLOSE:
        return settle_close_now(st, bid_t, ask_t, "AGENT_CLOSE")

    if action_idx == ACTION_RENEW_SHOT and st.stacks < MAX_COMBO_STACKS:
        fill_px = ask_t if st.side == 1 else bid_t
        add_margin = st.clip_margin
        add_notional = add_margin * st.base_leverage
        old_qty = st.entry_notional / max(st.entry_price, 1e-9)
        add_qty = add_notional / max(fill_px, 1e-9)
        new_notional = st.entry_notional + add_notional
        new_entry = new_notional / max(old_qty + add_qty, 1e-12)
        add_fee = add_notional * st.fee_rate
        st.initial_margin += add_margin
        st.target_profit += add_margin
        st.balance = max(0.0, st.balance + add_margin - add_fee)
        st.fees_paid += add_fee
        st.entry_notional = new_notional
        st.entry_price = new_entry
        st.stacks += 1
        st.remaining_sec = MAX_HOLD_SEC

    elif action_idx == ACTION_LOCK and (not st.lock_used):
        upnl_t, _, _ = mark_sim_state(st, bid_t, ask_t)
        if upnl_t > 0.0:
            st.lock_used = True
            st.trailing_lock_armed = True
            st.trailing_peak_pnl = upnl_t
            st.trailing_floor_pnl = upnl_t * (1.0 - TRAILING_GIVEBACK_FRAC)

    elif action_idx == ACTION_FLIP and (not st.flip_used):
        # Close existing leg into balance, then open 1.0x opposite leg & reset 60s countdown
        exit_px = bid_t if st.side == 1 else ask_t
        upnl_t = st.entry_notional * ((exit_px - st.entry_price) / max(st.entry_price, 1e-9)) * float(st.side)
        exit_notional = st.entry_notional * (exit_px / max(st.entry_price, 1e-9))
        close_fee = max(0.0, exit_notional) * st.fee_rate
        st.balance = max(0.0, st.balance + upnl_t - close_fee)
        st.fees_paid += close_fee
        st.flip_used = True
        st.trailing_lock_armed = False
        st.trailing_peak_pnl = 0.0
        st.trailing_floor_pnl = 0.0
        if st.balance <= 0.01:
            return {
                "net_pnl_usdt": float(-st.initial_margin),
                "net_roe_pct": -100.0,
                "mfe_roe_pct": float(st.mfe_roe_pct),
                "mae_roe_pct": -100.0,
                "mfe_net_roe_pct": float(st.peak_net_roe_after_close_fee),
                "mfe_giveback_roe_pct": float(st.peak_net_roe_after_close_fee + 100.0),
                "notional_usdt": float(st.initial_margin * st.base_leverage),
                "stacks": int(st.stacks),
                "fees_usdt": float(st.fees_paid),
                "hold_sec": int(st.hold_total_sec),
                "end_reason": "LIQUIDATED",
            }
        new_side = -st.side
        fill_px = ask_t if new_side == 1 else bid_t
        open_notional = max(0.01, st.balance) * st.base_leverage
        open_fee = open_notional * st.fee_rate
        st.balance = max(0.0, st.balance - open_fee)
        st.fees_paid += open_fee
        st.side = new_side
        st.stacks = 1
        st.entry_price = fill_px
        st.entry_notional = open_notional
        st.remaining_sec = MAX_HOLD_SEC

    # Advance 1 second to t+1 (`tick_locked` + `evaluate_settlement` in engine.rs)
    st.remaining_sec -= 1
    st.hold_total_sec += 1
    upnl_n, equity_n, _roe_n = mark_sim_state(st, bid_next, ask_next)

    if st.trailing_lock_armed:
        peak = max(st.trailing_peak_pnl, upnl_n)
        st.trailing_peak_pnl = peak
        floor = max(st.trailing_floor_pnl, peak * (1.0 - TRAILING_GIVEBACK_FRAC))
        st.trailing_floor_pnl = floor
        if upnl_n <= floor:
            return settle_close_now(st, bid_next, ask_next, "TRAIL_LOCK")

    if equity_n >= st.initial_margin + st.target_profit:
        return settle_close_now(st, bid_next, ask_next, "TARGET_HIT")

    if equity_n <= 0.0:
        return {
            "net_pnl_usdt": float(-st.initial_margin),
            "net_roe_pct": -100.0,
            "mfe_roe_pct": float(st.mfe_roe_pct),
            "mae_roe_pct": -100.0,
            "mfe_net_roe_pct": float(st.peak_net_roe_after_close_fee),
            "mfe_giveback_roe_pct": float(st.peak_net_roe_after_close_fee + 100.0),
            "notional_usdt": float(st.initial_margin * st.base_leverage),
            "stacks": int(st.stacks),
            "fees_usdt": float(st.fees_paid),
            "hold_sec": int(st.hold_total_sec),
            "end_reason": "LIQUIDATED",
        }

    if st.remaining_sec <= 0:
        return settle_close_now(st, bid_next, ask_next, "TIME_UP")

    if is_last_bar:
        return settle_close_now(st, bid_next, ask_next, "SEGMENT_END")

    return None


# ---------------------------------------------------------------------------
# Baseline Policies: (A) Static Rule & (B) Layer 1 Probability-Stream Engine
# ---------------------------------------------------------------------------

def policy_a_static_action(st: ArenaSimState, roe_pct: float, upnl: float) -> int:
    """(A) Static Rule: TP +20% / SL -18% / LOCK +10%."""
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0
    if roe_pct >= (20.0 + close_fee_roe):
        return ACTION_CLOSE
    if roe_pct <= -18.0:
        return ACTION_CLOSE
    if (not st.lock_used) and upnl > 0.0 and roe_pct >= 10.0:
        return ACTION_LOCK
    return ACTION_HOLD


def policy_b_layer1_action(
    st: ArenaSimState,
    roe_pct: float,
    upnl: float,
    p_l: float,
    p_s: float,
    vol_15s_bps: float,
    delta_1s: float,
    p_th: float = 0.19845366,
    margin: float = 0.05,
) -> int:
    """(B) Exact Layer 1 Probability-Stream Dynamic Exit Engine (`run_microfm_agent.py`)."""
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0
    net_roe = roe_pct - close_fee_roe
    is_long = st.side == 1
    p_dir = p_l if is_long else p_s
    p_opp = p_s if is_long else p_l
    diff_dir = (p_l - p_s) if is_long else (p_s - p_l)
    diff_opp = -diff_dir
    vol_bps = max(0.0, float(vol_15s_bps))

    same_confirm = (p_dir >= p_th * 0.85) and (diff_dir >= margin * 0.5)
    opp_confirm = (p_opp >= p_th * 0.85) and (diff_opp >= margin * 0.5)
    adverse_flow = (is_long and delta_1s <= -0.15) or ((not is_long) and delta_1s >= 0.15)

    # 0. Hard flash-crash circuit breaker
    if roe_pct <= -18.0:
        return ACTION_CLOSE

    # 1. MODEL_REVERSAL -> FLIP or CLOSE
    rev_adv = p_opp - p_dir
    rev_adv_floor = max(0.04, margin * 0.65)
    rev_prob_floor = p_th * 0.80
    if p_opp > p_dir and rev_adv >= rev_adv_floor and p_opp >= rev_prob_floor:
        high_conf_rev = (p_opp >= p_th) and (rev_adv >= margin)
        if high_conf_rev and (not st.flip_used):
            return ACTION_FLIP
        return ACTION_CLOSE

    # 2. ALPHA_DECAY_HARVEST -> DYNAMIC_LOCK or CLOSE
    dynamic_lock = max(3.0, min(10.0, vol_bps * 0.6))
    noise_floor = max(0.08, p_th * 0.45)
    if net_roe > 0.0 and (p_dir < noise_floor or p_dir <= p_opp):
        if net_roe >= dynamic_lock and (not st.lock_used) and upnl > 0.0:
            return ACTION_LOCK
        return ACTION_CLOSE

    # 3. VOL_ENV_TP
    vol_tp = max(7.0, min(22.0, vol_bps * 1.4))
    trend_extend_floor = p_th * 1.15
    strong_trend = p_dir >= trend_extend_floor
    if net_roe >= vol_tp and (not strong_trend):
        return ACTION_CLOSE

    # 4. MODEL_STALE_CUT
    if (
        st.hold_total_sec >= 20
        and net_roe < 0.0
        and st.peak_net_roe_after_close_fee < 1.5
        and p_dir < p_th * 0.65
    ):
        return ACTION_CLOSE

    # 5. 60s countdown renewal (COMBO up to 5 stacks)
    combo_profit_ok = net_roe > 0.0 and (strong_trend or roe_pct >= 5.0)
    combo_momentum_ok = strong_trend or same_confirm
    if 0 < st.remaining_sec <= 15 and combo_profit_ok and combo_momentum_ok and st.stacks < MAX_COMBO_STACKS:
        return ACTION_RENEW_SHOT

    # 6. Pre-expiry fallbacks
    if st.remaining_sec <= 8 and net_roe >= 2.0:
        if (not same_confirm) or (p_dir < p_th) or adverse_flow:
            return ACTION_CLOSE
    if st.remaining_sec <= 8 and net_roe < 0.0 and opp_confirm:
        if not st.flip_used:
            return ACTION_FLIP
        return ACTION_CLOSE
    if 0 <= st.remaining_sec <= 3:
        return ACTION_CLOSE

    return ACTION_HOLD


def policy_calm_base_action(
    st: ArenaSimState,
    roe_pct: float,
    upnl: float,
    p_l: float,
    p_s: float,
    p_th: float = 0.19845366,
) -> int:
    """Unbiased calm causal continuation policy pi_0 for FQI Stage 1 (zero lookahead)."""
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0
    net_roe = roe_pct - close_fee_roe
    p_dir = p_l if st.side == 1 else p_s
    p_opp = p_s if st.side == 1 else p_l
    if roe_pct >= (20.0 + close_fee_roe):
        return ACTION_CLOSE
    if roe_pct <= -18.0:
        return ACTION_CLOSE
    if (not st.lock_used) and upnl > 0.0 and (roe_pct >= 9.0 or (net_roe >= 4.5 and p_dir < p_th * 0.75)):
        return ACTION_LOCK
    if st.remaining_sec <= 3 and (net_roe > 0.5 or p_opp > p_dir):
        return ACTION_CLOSE
    return ACTION_HOLD


# ---------------------------------------------------------------------------
# Fast NumPy Q-Socket Evaluator for Counterfactual Rollouts (FQI Stage 2)
# ---------------------------------------------------------------------------

def _np_gelu(x: np.ndarray) -> np.ndarray:
    """Exact PyTorch-equivalent GELU in pure C/SciPy (zero PyTorch/OpenMP calls in forked workers)."""
    return (0.5 * x * (1.0 + erf(x * 0.7071067811865475))).astype(np.float32)


class FastNumpyQSocket:
    """0-ULP NumPy mirror of `LifecycleQSocket` for ultra-fast parallel counterfactual rollouts."""

    def __init__(self, socket: LifecycleQSocket) -> None:
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in socket.state_dict().items()}
        self.h2_dim = socket.h2_dim
        self.clip_margin = socket.clip_margin
        self.base_leverage = socket.base_leverage

        self.proj_dir_w = sd["proj_dir.weight"].T  # (h2_dim, d_dir)
        self.proj_reg_w = sd["proj_reg.weight"].T  # (h2_dim, d_reg)
        self.proj_reg_b = sd["proj_reg.bias"]

        self.fc1_w = sd["fc1.weight"].T  # (fusion_dim, d_hid)
        self.fc1_b = sd["fc1.bias"]

        self.ah_w = sd["adv_head.weight"].T  # (d_hid, 5)
        self.ah_b = sd["adv_head.bias"]
        self.skip_w = sd["lc_skip.weight"].T  # (9, 5)
        self.skip_b = sd["lc_skip.bias"]
        self.non_close_mask = sd["non_close_mask"]

    def precompute_episode_h2(self, h2_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_dir_raw = np.tanh(h2_seq @ self.proj_dir_w).astype(np.float32)
        z_reg = _np_gelu(h2_seq @ self.proj_reg_w + self.proj_reg_b)
        return z_dir_raw, z_reg

    def predict_q_step(
        self,
        z_dir_raw_t: np.ndarray,
        z_reg_t: np.ndarray,
        lc_9: np.ndarray,
    ) -> np.ndarray:
        side = lc_9[0]
        u = np.concatenate([side * z_dir_raw_t, z_reg_t, lc_9])
        hid = _np_gelu(u @ self.fc1_w + self.fc1_b)
        raw_adv = hid @ self.ah_w + self.ah_b + (lc_9 @ self.skip_w + self.skip_b)
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc_9[6] * 5.0
        fee_bp = lc_9[7] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc_9[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return q_anchor + init_m * adv_roe


# ---------------------------------------------------------------------------
# Counterfactual 5-Action Trajectory Dataset Construction
# ---------------------------------------------------------------------------

def _make_lc9(
    st: ArenaSimState,
    roe_pct: float,
    fee_bp: float,
    spread_bp: float,
) -> np.ndarray:
    u_roe = max(-1.2, min(2.0, roe_pct / 100.0))
    mfe_roe = max(0.0, min(2.0, max(0.0, st.mfe_roe_pct, roe_pct) / 100.0))
    mae_roe = max(-1.2, min(0.0, min(0.0, st.mae_roe_pct, roe_pct) / 100.0))
    giveback = max(0.0, min(2.0, mfe_roe - u_roe))
    return np.array(
        [
            1.0 if st.side == 1 else -1.0,
            u_roe,
            mfe_roe,
            mae_roe,
            giveback,
            max(0.0, min(1.0, st.remaining_sec / 60.0)),
            max(0.2, min(1.0, st.stacks / 5.0)),
            max(0.0, min(2.5, fee_bp / 2.0)),
            max(0.0, min(2.5, spread_bp / 5.0)),
        ],
        dtype=np.float32,
    )


def _simulate_continuation(
    ep: dict[str, Any],
    st_init: ArenaSimState,
    t_start: int,
    cont_mode: str,
    p_th: float,
    np_q_socket: FastNumpyQSocket | None = None,
    z_dir_seq: np.ndarray | None = None,
    z_reg_seq: np.ndarray | None = None,
    hard_sl_roe: float = -18.0,
) -> dict[str, Any]:
    """Roll forward causally from `t_start` until exact SNIPED Arena round settlement."""
    st = st_init
    bids = ep["bid"]
    asks = ep["ask"]
    probs = ep["probs"]
    vol15 = ep["vol15"]
    flow = ep["flow"]
    sp_arr = ep["spread_bp"]
    fee_bp = ep["fee_bp"]
    L = len(bids)

    t = t_start
    while t < L - 1:
        upnl, _eq, roe_pct = mark_sim_state(st, float(bids[t]), float(asks[t]))
        if cont_mode == "static_a":
            act = policy_a_static_action(st, roe_pct, upnl)
        elif cont_mode == "calm_base":
            act = policy_calm_base_action(
                st, roe_pct, upnl, float(probs[t, 1]), float(probs[t, 2]), p_th=p_th
            )
        elif cont_mode == "layer1_b":
            act = policy_b_layer1_action(
                st,
                roe_pct,
                upnl,
                float(probs[t, 1]),
                float(probs[t, 2]),
                float(vol15[t]),
                float(flow[t]),
                p_th=p_th,
            )
        elif cont_mode == "q_socket":
            assert np_q_socket is not None and z_dir_seq is not None and z_reg_seq is not None
            if roe_pct <= hard_sl_roe:
                act = ACTION_CLOSE
            else:
                lc9 = _make_lc9(st, roe_pct, fee_bp, float(sp_arr[t]))
                vmask = compute_valid_action_mask(
                    stacks=st.stacks,
                    remaining_sec=float(st.remaining_sec),
                    lock_ready=(not st.lock_used),
                    flip_ready=(not st.flip_used),
                    upnl_positive=(upnl > 0.0),
                    unrealized_roe_pct=roe_pct,
                    fee_bp=fee_bp,
                )
                q_vals = np_q_socket.predict_q_step(z_dir_seq[t], z_reg_seq[t], lc9)
                q_masked = np.where(vmask, q_vals, -1e9)
                act = int(np.argmax(q_masked))
        else:
            raise ValueError(f"Unknown cont_mode={cont_mode!r}")

        res = apply_arena_action_and_advance_1s(
            st,
            act,
            float(bids[t]),
            float(asks[t]),
            float(bids[t + 1]),
            float(asks[t + 1]),
            is_last_bar=(t + 1 >= L - 1),
        )
        if res is not None:
            return res
        t += 1

    return settle_close_now(st, float(bids[-1]), float(asks[-1]), "SEGMENT_END")


def _step_commitment_window(
    ep: dict[str, Any],
    st: ArenaSimState,
    t_from: int,
    n_hold_steps: int,
) -> tuple[dict[str, Any] | None, int]:
    """Hold position through `n_hold_steps` real 1s BBO ticks (honoring Arena TRAIL_LOCK/TP/SL/TIME_UP).

    Eliminates dt=1s advantage collapse (Baird Advantage Updating) so HOLD, LOCK, RENEW_SHOT,
    and FLIP each express their true multi-second economic payoff vs immediate CLOSE.
    """
    bids = ep["bid"]
    asks = ep["ask"]
    L = len(bids)
    cur = t_from
    steps_done = 0
    while steps_done < n_hold_steps and cur < L - 1:
        _upnl, _eq, roe_pct = mark_sim_state(st, float(bids[cur]), float(asks[cur]))
        act = ACTION_CLOSE if roe_pct <= -18.0 else ACTION_HOLD
        res = apply_arena_action_and_advance_1s(
            st,
            act,
            float(bids[cur]),
            float(asks[cur]),
            float(bids[cur + 1]),
            float(asks[cur + 1]),
            is_last_bar=(cur + 1 >= L - 1),
        )
        cur += 1
        steps_done += 1
        if res is not None:
            return res, cur
    return None, cur


def _worker_build_counterfactual_chunk(args: tuple[list[dict[str, Any]], float, str, FastNumpyQSocket | None, str, int]) -> dict[str, np.ndarray]:
    """Build `(s_film, s_penult, y_q[5], valid_mask[5], weights)` across a chunk of episodes."""
    episodes, p_th, cont_mode, np_q, repr_for_np_q, seed_offset = args
    rng = np.random.default_rng(SEED + seed_offset)

    s_film_list: list[np.ndarray] = []
    s_pen_list: list[np.ndarray] = []
    yq_list: list[np.ndarray] = []
    vm_list: list[np.ndarray] = []
    wt_list: list[float] = []

    commit_steps_by_action = {
        ACTION_HOLD: 6,
        ACTION_CLOSE: 0,
        ACTION_RENEW_SHOT: 6,
        ACTION_LOCK: 6,
        ACTION_FLIP: 8,
    }

    for ep_idx, ep in enumerate(episodes):
        bids = ep["bid"]
        asks = ep["ask"]
        probs = ep["probs"]
        vol15 = ep["vol15"]
        flow = ep["flow"]
        sp_arr = ep["spread_bp"]
        h2_film_seq = ep["h2_film"]
        h2_pen_seq = ep["h2_penult"]
        fee_bp = ep["fee_bp"]
        L = len(bids)
        if L < 65:
            continue

        z_dir_seq = z_reg_seq = None
        if np_q is not None:
            h_src = h2_film_seq if repr_for_np_q == "h2_film" else h2_pen_seq
            z_dir_seq, z_reg_seq = np_q.precompute_episode_h2(h_src)

        # Roll out diverse behavior regimes so s_t covers full [remaining_sec, stacks=1..5, MFE/MAE]
        regimes = ["static_a", "layer1_b"]
        if ep_idx % 2 == 0:
            regimes.append("hold_explore")
        else:
            regimes.append("combo_explore")
        if np_q is not None:
            regimes.append("on_policy_q")

        for reg in regimes:
            st = open_arena_sim_state(
                ep["side0"],
                float(bids[0]),
                float(asks[0]),
                fee_bp,
                float(probs[0, 1]),
                float(probs[0, 2]),
            )
            t = 1
            stride = 3 if reg not in ("combo_explore", "hold_explore") else 4
            offset_mod = int(rng.integers(0, stride))

            ep_start_idx = len(yq_list)

            while t < L - 2:
                upnl, _eq, roe_pct = mark_sim_state(st, float(bids[t]), float(asks[t]))
                vmask = compute_valid_action_mask(
                    stacks=st.stacks,
                    remaining_sec=float(st.remaining_sec),
                    lock_ready=(not st.lock_used),
                    flip_ready=(not st.flip_used),
                    upnl_positive=(upnl > 0.0),
                    unrealized_roe_pct=roe_pct,
                    fee_bp=fee_bp,
                )

                should_sample = (
                    (t % stride == offset_mod)
                    or (st.remaining_sec <= 10 and t % 2 == 0)
                    or (st.stacks > 1 and t % 3 == 0)
                )
                if should_sample:
                    yq = np.zeros(NUM_ACTIONS, dtype=np.float32)
                    for a in range(NUM_ACTIONS):
                        if not vmask[a]:
                            continue
                        st_branch = st.clone()
                        res_step = apply_arena_action_and_advance_1s(
                            st_branch,
                            a,
                            float(bids[t]),
                            float(asks[t]),
                            float(bids[t + 1]),
                            float(asks[t + 1]),
                            is_last_bar=(t + 1 >= L - 1),
                        )
                        if res_step is not None:
                            net_val = float(res_step["net_pnl_usdt"])
                        else:
                            c_steps = max(0, commit_steps_by_action[a] - 1)
                            res_comm, next_t = _step_commitment_window(ep, st_branch, t + 1, c_steps)
                            if res_comm is not None:
                                net_val = float(res_comm["net_pnl_usdt"])
                            else:
                                res_cont = _simulate_continuation(
                                    ep,
                                    st_branch,
                                    next_t,
                                    cont_mode=cont_mode,
                                    p_th=p_th,
                                    np_q_socket=np_q,
                                    z_dir_seq=z_dir_seq,
                                    z_reg_seq=z_reg_seq,
                                )
                                net_val = float(res_cont["net_pnl_usdt"])
                        yq[a] = net_val

                    lc9 = _make_lc9(st, roe_pct, fee_bp, float(sp_arr[t]))
                    s_film_list.append(np.concatenate([h2_film_seq[t], lc9]))
                    s_pen_list.append(np.concatenate([h2_pen_seq[t], lc9]))
                    yq_list.append(yq)
                    vm_list.append(vmask)

                # Step behavior trajectory forward 1s
                if reg == "static_a":
                    b_act = policy_a_static_action(st, roe_pct, upnl)
                elif reg == "hold_explore":
                    b_act = ACTION_CLOSE if roe_pct <= -20.0 else ACTION_HOLD
                elif reg == "layer1_b":
                    b_act = policy_b_layer1_action(
                        st,
                        roe_pct,
                        upnl,
                        float(probs[t, 1]),
                        float(probs[t, 2]),
                        float(vol15[t]),
                        float(flow[t]),
                        p_th=p_th,
                    )
                elif reg == "combo_explore":
                    if (
                        st.stacks < MAX_COMBO_STACKS
                        and st.remaining_sec <= 20
                        and upnl > 0.0
                        and rng.random() < 0.30
                    ):
                        b_act = ACTION_RENEW_SHOT
                    elif roe_pct <= -18.0:
                        b_act = ACTION_CLOSE
                    else:
                        b_act = ACTION_HOLD
                else:  # on_policy_q
                    assert np_q is not None and z_dir_seq is not None and z_reg_seq is not None
                    lc9_now = _make_lc9(st, roe_pct, fee_bp, float(sp_arr[t]))
                    qv = np_q.predict_q_step(z_dir_seq[t], z_reg_seq[t], lc9_now)
                    b_act = int(np.argmax(np.where(vmask, qv, -1e9)))

                done = apply_arena_action_and_advance_1s(
                    st,
                    b_act,
                    float(bids[t]),
                    float(asks[t]),
                    float(bids[t + 1]),
                    float(asks[t + 1]),
                    is_last_bar=(t + 1 >= L - 1),
                )
                if done is not None:
                    break
                t += 1

            n_added = len(yq_list) - ep_start_idx
            if n_added > 0:
                w_each = 1.0 / float(n_added)
                wt_list.extend([w_each] * n_added)

    if not yq_list:
        return {
            "s_film": np.zeros((0, 128 + LIFECYCLE_SCALAR_DIM), dtype=np.float32),
            "s_pen": np.zeros((0, 64 + LIFECYCLE_SCALAR_DIM), dtype=np.float32),
            "y_q": np.zeros((0, NUM_ACTIONS), dtype=np.float32),
            "vmask": np.zeros((0, NUM_ACTIONS), dtype=np.bool_),
            "weights": np.zeros(0, dtype=np.float32),
        }
    return {
        "s_film": np.stack(s_film_list, axis=0),
        "s_pen": np.stack(s_pen_list, axis=0),
        "y_q": np.stack(yq_list, axis=0),
        "vmask": np.stack(vm_list, axis=0),
        "weights": np.asarray(wt_list, dtype=np.float32),
    }


def build_counterfactual_dataset_parallel(
    episodes: list[dict[str, Any]],
    p_th: float,
    cont_mode: str,
    np_q: FastNumpyQSocket | None = None,
    repr_for_np_q: str = "h2_film",
    n_workers: int = 16,
) -> dict[str, np.ndarray]:
    if not episodes:
        raise RuntimeError("Empty episodes list passed to counterfactual builder")
    chunks = [episodes[i::n_workers] for i in range(n_workers) if episodes[i::n_workers]]
    tasks = [(ch, p_th, cont_mode, np_q, repr_for_np_q, idx) for idx, ch in enumerate(chunks)]
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        parts = list(ex.map(_worker_build_counterfactual_chunk, tasks))
    w_cat = np.concatenate([p["weights"] for p in parts], axis=0)
    if len(w_cat) > 0:
        w_cat = w_cat / max(float(w_cat.mean()), 1e-9)
    return {
        "s_film": np.concatenate([p["s_film"] for p in parts], axis=0),
        "s_pen": np.concatenate([p["s_pen"] for p in parts], axis=0),
        "y_q": np.concatenate([p["y_q"] for p in parts], axis=0),
        "vmask": np.concatenate([p["vmask"] for p in parts], axis=0),
        "weights": w_cat,
    }


# ---------------------------------------------------------------------------
# Q-Socket Training + Conservative Val Calibration
# ---------------------------------------------------------------------------

def compute_masked_q_loss(
    q_pred: torch.Tensor,
    y_true: torch.Tensor,
    vmask: torch.Tensor,
    lc_tensor: torch.Tensor,
) -> torch.Tensor:
    """Unbiased per-margin CLOSE-Anchored SmoothL1 / Huber Loss (`beta=0.8` = 80% ROE).

    Because SNIPED round returns span `[-100%, +100%]` ROE (`LIQUIDATED` to `TARGET_HIT`),
    `beta=0.8` (`80%` ROE) gives exact quadratic conditional-expectation L2 regression across
    normal trade outcomes `[-80%, +80%]` ROE (zero right-tail median truncation bias) while
    linearly bounding extreme flash spikes.
    """
    stacks = lc_tensor[:, 6:7] * 5.0
    init_margin = DEFAULT_CLIP_MARGIN_USDT * stacks  # (B, 1)

    adv_pred = (q_pred - q_pred[:, ACTION_CLOSE : ACTION_CLOSE + 1]) / init_margin
    adv_true = (y_true - y_true[:, ACTION_CLOSE : ACTION_CLOSE + 1]) / init_margin

    adv_mask = vmask.float().clone()
    adv_mask[:, ACTION_CLOSE] = 0.0
    elem_loss = F.smooth_l1_loss(adv_pred, adv_true, reduction="none", beta=0.8)
    return (elem_loss * adv_mask).sum() / torch.clamp(adv_mask.sum(), min=1.0)


def train_q_socket_once(
    tr_ds: dict[str, np.ndarray],
    va_ds: dict[str, np.ndarray],
    repr_mode: str,
    *,
    epochs: int = 14,
    batch_size: int = 1024,
    lr: float = 1.2e-3,
    weight_decay: float = 5.0e-2,
    seed: int = SEED,
) -> tuple[LifecycleQSocket, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    s_key = "s_film" if repr_mode == "h2_film" else "s_pen"
    h2_dim = 128 if repr_mode == "h2_film" else 64

    x_tr = tr_ds[s_key]
    y_tr = tr_ds["y_q"]
    m_tr = tr_ds["vmask"]

    x_va = torch.from_numpy(va_ds[s_key])
    y_va = torch.from_numpy(va_ds["y_q"])
    m_va = torch.from_numpy(va_ds["vmask"])

    socket = LifecycleQSocket(h2_dim=h2_dim, d_dir=12, d_reg=12, d_hid=24, dropout=0.25)
    # Decouple ridge weight decay strictly onto linear weights; keep biases unpenalized for unbiased E[Q|s,a]!
    decay_params = [p for n, p in socket.named_parameters() if "bias" not in n]
    nodecay_params = [p for n, p in socket.named_parameters() if "bias" in n]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    best_val_loss = 1e9
    best_sd = None

    for ep in range(1, epochs + 1):
        socket.train()
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, batch_size):
            b = perm[st : st + batch_size]
            xb = torch.from_numpy(x_tr[b])
            yb = torch.from_numpy(y_tr[b])
            mb = torch.from_numpy(m_tr[b])

            q_pred = socket(xb)
            loss = compute_masked_q_loss(q_pred, yb, mb, xb[:, h2_dim:])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(socket.parameters(), 1.0)
            opt.step()

        socket.eval()
        with torch.no_grad():
            val_loss = 0.0
            n_va = len(x_va)
            for st in range(0, n_va, 4096):
                xsl = x_va[st : st + 4096]
                qp = socket(xsl)
                vl = compute_masked_q_loss(
                    qp,
                    y_va[st : st + 4096],
                    m_va[st : st + 4096],
                    xsl[:, h2_dim:],
                )
                val_loss += float(vl.item()) * (min(n_va, st + 4096) - st)
            val_loss /= max(1, n_va)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_sd = {k: v.cpu().clone() for k, v in socket.state_dict().items()}

    assert best_sd is not None
    socket.load_state_dict(best_sd)
    socket.eval()
    return socket, best_val_loss


# ---------------------------------------------------------------------------
# Exact SNIPED Scoreboard Metrics (`types.rs` SplitMix64 Bootstrap P05 + DD)
# ---------------------------------------------------------------------------

def compute_sniped_bootstrap_p05_usdt(pnls: list[float] | np.ndarray) -> float:
    """Exact port of `sniped-arena/src/types.rs::compute_bootstrap_p05_usdt` (SplitMix64, B=1000)."""
    finite = [float(v) for v in pnls if math.isfinite(float(v))]
    n = len(finite)
    if n < 2:
        return 0.0
    first = finite[0]
    if all(abs(v - first) < 1e-12 for v in finite):
        return round(first, 4)

    mask64 = 0xFFFFFFFFFFFFFFFF
    seed = (0x534E495045445035 ^ ((n * 0x9E3779B97F4A7C15) & mask64)) & mask64
    for val in finite:
        cents = int(round(val * 10000.0)) & mask64
        seed ^= (cents * 0xBF58476D1CE4E5B9) & mask64
        rot = ((seed << 13) | (seed >> (64 - 13))) & mask64
        seed = (rot + 0x94D049BB133111EB) & mask64

    def next_u64() -> int:
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask64
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        return (z ^ (z >> 31)) & mask64

    B = 1000
    arr = np.asarray(finite, dtype=np.float64)
    means = np.empty(B, dtype=np.float64)
    # Vectorized index generation preserving exact SplitMix64 stream
    idxs = np.empty(n, dtype=np.int64)
    for b in range(B):
        for i in range(n):
            r = next_u64() >> 32
            idxs[i] = (r * n) >> 32
        means[b] = float(arr[idxs].mean())
    means.sort()
    pos = 0.05 * (B - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, B - 1)
    frac = pos - lo
    p05 = means[lo] * (1.0 - frac) + means[hi] * frac
    return float(p05)


def evaluate_episodes_policy(
    episodes: list[dict[str, Any]],
    mode: str,
    *,
    p_th: float = 0.19845366,
    socket: LifecycleQSocket | None = None,
    repr_mode: str = "h2_film",
) -> dict[str, Any]:
    """Simulate a policy (`static_a`, `layer1_b`, or `q_socket`) on an identical list of episodes."""
    np_q = FastNumpyQSocket(socket) if (mode == "q_socket" and socket is not None) else None
    # Sort chronologically by entry_sec for true single-ledger equity & max drawdown curve
    ordered_eps = sorted(episodes, key=lambda e: (e["entry_sec"], e["sym"]))

    records: list[dict[str, Any]] = []
    action_counts = {name: 0 for name in ACTION_NAMES}

    for ep in ordered_eps:
        bids = ep["bid"]
        asks = ep["ask"]
        probs = ep["probs"]
        vol15 = ep["vol15"]
        flow = ep["flow"]
        sp_arr = ep["spread_bp"]
        fee_bp = ep["fee_bp"]
        L = len(bids)

        z_dir_seq = z_reg_seq = None
        if np_q is not None:
            h_src = ep["h2_film"] if repr_mode == "h2_film" else ep["h2_penult"]
            z_dir_seq, z_reg_seq = np_q.precompute_episode_h2(h_src)

        st = open_arena_sim_state(
            ep["side0"],
            float(bids[0]),
            float(asks[0]),
            fee_bp,
            float(probs[0, 1]),
            float(probs[0, 2]),
        )

        settled = None
        t = 1
        while t < L - 1:
            upnl, _eq, roe_pct = mark_sim_state(st, float(bids[t]), float(asks[t]))
            if mode == "static_a":
                act = policy_a_static_action(st, roe_pct, upnl)
            elif mode == "layer1_b":
                act = policy_b_layer1_action(
                    st,
                    roe_pct,
                    upnl,
                    float(probs[t, 1]),
                    float(probs[t, 2]),
                    float(vol15[t]),
                    float(flow[t]),
                    p_th=p_th,
                )
            elif mode == "q_socket":
                assert np_q is not None and z_dir_seq is not None and z_reg_seq is not None
                if roe_pct <= -18.0:
                    act = ACTION_CLOSE
                else:
                    lc9 = _make_lc9(st, roe_pct, fee_bp, float(sp_arr[t]))
                    vmask = compute_valid_action_mask(
                        stacks=st.stacks,
                        remaining_sec=float(st.remaining_sec),
                        lock_ready=(not st.lock_used),
                        flip_ready=(not st.flip_used),
                        upnl_positive=(upnl > 0.0),
                        unrealized_roe_pct=roe_pct,
                        fee_bp=fee_bp,
                    )
                    qv = np_q.predict_q_step(z_dir_seq[t], z_reg_seq[t], lc9)
                    act = int(np.argmax(np.where(vmask, qv, -1e9)))
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            action_counts[ACTION_NAMES[act]] += 1
            settled = apply_arena_action_and_advance_1s(
                st,
                act,
                float(bids[t]),
                float(asks[t]),
                float(bids[t + 1]),
                float(asks[t + 1]),
                is_last_bar=(t + 1 >= L - 1),
            )
            if settled is not None:
                break
            t += 1

        if settled is None:
            settled = settle_close_now(st, float(bids[-1]), float(asks[-1]), "SEGMENT_END")
        settled["sym"] = ep["sym"]
        settled["fee_group"] = ep["fee_group"]
        settled["day"] = ep["day"]
        settled["entry_sec"] = ep["entry_sec"]
        records.append(settled)

    return summarize_round_records(records, action_counts)


def evaluate_continuous_stream_policy(
    day_streams: list[dict[str, Any]],
    mode: str,
    *,
    p_th: float = 0.19845366,
    socket: LifecycleQSocket | None = None,
    repr_mode: str = "h2_film",
    cooldown_sec: int = 5,
) -> dict[str, Any]:
    """Simulate natural sequential per-symbol stream with 5s post-close cooldown."""
    np_q = FastNumpyQSocket(socket) if (mode == "q_socket" and socket is not None) else None
    all_records: list[dict[str, Any]] = []
    action_counts = {name: 0 for name in ACTION_NAMES}

    for ds in day_streams:
        g2l = ds["g2l"]
        seg = ds["seg"]
        sec = ds["sec"]
        bids = ds["bid"]
        asks = ds["ask"]
        flow = ds["flow"]
        vol15 = ds["vol15"]
        sp_arr = ds["spread_bp"]
        probs = ds["probs"]
        fee_bp = ds["fee_bp"]
        n_tot = ds["n_tot"]

        z_dir_all = z_reg_all = None
        if np_q is not None:
            h_src = ds["h2_film"] if repr_mode == "h2_film" else ds["h2_penult"]
            z_dir_all, z_reg_all = np_q.precompute_episode_h2(h_src)

        next_ok_bar = -1
        for i0, side0 in ds["strict_cands"]:
            if i0 < next_ok_bar:
                continue
            l0 = int(g2l[i0])
            if l0 < 0:
                continue
            st = open_arena_sim_state(
                side0,
                float(bids[l0]),
                float(asks[l0]),
                fee_bp,
                float(probs[l0, 1]),
                float(probs[l0, 2]),
            )
            cur = i0 + 1
            settled = None
            exit_bar = cur
            while cur < n_tot - 1 and seg[cur] == seg[i0] and seg[cur + 1] == seg[i0]:
                lc_idx = int(g2l[cur])
                ln_idx = int(g2l[cur + 1])
                if lc_idx < 0 or ln_idx < 0:
                    settled = settle_close_now(
                        st,
                        float(bids[int(g2l[cur - 1])]),
                        float(asks[int(g2l[cur - 1])]),
                        "SEGMENT_END",
                    )
                    exit_bar = cur
                    break

                upnl, _eq, roe_pct = mark_sim_state(st, float(bids[lc_idx]), float(asks[lc_idx]))
                if mode == "static_a":
                    act = policy_a_static_action(st, roe_pct, upnl)
                elif mode == "layer1_b":
                    act = policy_b_layer1_action(
                        st,
                        roe_pct,
                        upnl,
                        float(probs[lc_idx, 1]),
                        float(probs[lc_idx, 2]),
                        float(vol15[lc_idx]),
                        float(flow[lc_idx]),
                        p_th=p_th,
                    )
                else:
                    assert np_q is not None and z_dir_all is not None and z_reg_all is not None
                    if roe_pct <= -18.0:
                        act = ACTION_CLOSE
                    else:
                        lc9 = _make_lc9(st, roe_pct, fee_bp, float(sp_arr[lc_idx]))
                        vmask = compute_valid_action_mask(
                            stacks=st.stacks,
                            remaining_sec=float(st.remaining_sec),
                            lock_ready=(not st.lock_used),
                            flip_ready=(not st.flip_used),
                            upnl_positive=(upnl > 0.0),
                            unrealized_roe_pct=roe_pct,
                            fee_bp=fee_bp,
                        )
                        qv = np_q.predict_q_step(z_dir_all[lc_idx], z_reg_all[lc_idx], lc9)
                        act = int(np.argmax(np.where(vmask, qv, -1e9)))

                action_counts[ACTION_NAMES[act]] += 1
                is_last = (cur + 2 >= n_tot) or (seg[cur + 2] != seg[i0]) or (g2l[cur + 2] < 0)
                settled = apply_arena_action_and_advance_1s(
                    st,
                    act,
                    float(bids[lc_idx]),
                    float(asks[lc_idx]),
                    float(bids[ln_idx]),
                    float(asks[ln_idx]),
                    is_last_bar=is_last,
                )
                if settled is not None:
                    exit_bar = cur + 1 if act != ACTION_CLOSE else cur
                    break
                cur += 1

            if settled is None:
                last_l = int(g2l[max(i0, cur - 1)])
                settled = settle_close_now(st, float(bids[last_l]), float(asks[last_l]), "SEGMENT_END")
                exit_bar = cur
            settled["sym"] = ds["sym"]
            settled["fee_group"] = ds["fee_group"]
            settled["day"] = ds["day"]
            settled["entry_sec"] = int(sec[i0])
            all_records.append(settled)
            next_ok_bar = exit_bar + cooldown_sec

    all_records.sort(key=lambda r: (r["entry_sec"], r["sym"]))
    return summarize_round_records(all_records, action_counts)


def summarize_round_records(
    records: list[dict[str, Any]],
    action_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"rounds": 0}
    pnls = np.array([r["net_pnl_usdt"] for r in records], dtype=np.float64)
    notionals = np.array([r["notional_usdt"] for r in records], dtype=np.float64)
    givebacks = np.array([r["mfe_giveback_roe_pct"] for r in records], dtype=np.float64)
    mfes = np.array([r["mfe_net_roe_pct"] for r in records], dtype=np.float64)
    roes = np.array([r["net_roe_pct"] for r in records], dtype=np.float64)
    holds = np.array([r["hold_sec"] for r in records], dtype=np.float64)
    stacks_arr = np.array([r["stacks"] for r in records], dtype=np.float64)
    fees_arr = np.array([r["fees_usdt"] for r in records], dtype=np.float64)

    wins = int((pnls > 0.0).sum())
    wr_pct = wins / n * 100.0
    ev_usdt = float(pnls.mean())
    avg_notional = float(notionals.mean())
    ev_bp = (ev_usdt / max(avg_notional, 1e-9)) * 1e4
    ev_base_shot_bp = (ev_usdt / 1000.0) * 1e4

    time_up_n = sum(1 for r in records if r["end_reason"] == "TIME_UP")
    time_up_pct = time_up_n / n * 100.0

    # Conditional MFE giveback ratio on trades that achieved >= +3.0% net MFE
    prof_mask = mfes >= 3.0
    if prof_mask.any():
        cond_gb_ratio_pct = float(
            np.clip(givebacks[prof_mask] / np.maximum(mfes[prof_mask], 1e-6), 0.0, 2.0).mean() * 100.0
        )
    else:
        cond_gb_ratio_pct = 0.0

    p05_usdt = compute_sniped_bootstrap_p05_usdt(pnls)

    # Single-ledger equity curve starting at STARTING_BANKROLL_USDT ($1,000)
    eq = STARTING_BANKROLL_USDT + np.cumsum(pnls)
    peaks = np.maximum.accumulate(np.concatenate([[STARTING_BANKROLL_USDT], eq]))[1:]
    dd_usdt_arr = np.maximum(0.0, peaks - eq)
    dd_pct_arr = np.where(peaks > 0.0, dd_usdt_arr / peaks * 100.0, 0.0)
    max_dd_usdt = float(dd_usdt_arr.max())
    max_dd_pct = float(dd_pct_arr.max())

    end_reasons: dict[str, int] = {}
    for r in records:
        er = str(r["end_reason"])
        end_reasons[er] = end_reasons.get(er, 0) + 1

    by_group: dict[str, dict[str, Any]] = {}
    for grp in ("A", "B", "C"):
        g_recs = [r for r in records if r["fee_group"] == grp]
        if not g_recs:
            continue
        gp = np.array([r["net_pnl_usdt"] for r in g_recs], dtype=np.float64)
        gn = np.array([r["notional_usdt"] for r in g_recs], dtype=np.float64)
        g_ev = float(gp.mean())
        by_group[grp] = {
            "rounds": len(g_recs),
            "win_rate_pct": round(float((gp > 0.0).mean() * 100.0), 2),
            "net_pnl_usdt": round(float(gp.sum()), 2),
            "ev_usdt": round(g_ev, 4),
            "ev_bp": round((g_ev / max(float(gn.mean()), 1e-9)) * 1e4, 2),
            "time_up_pct": round(
                sum(1 for r in g_recs if r["end_reason"] == "TIME_UP") / len(g_recs) * 100.0, 2
            ),
            "bootstrap_p05_usdt": round(compute_sniped_bootstrap_p05_usdt(gp), 4),
        }

    by_symbol: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS_10:
        s_recs = [r for r in records if r["sym"] == sym]
        if not s_recs:
            continue
        sp = np.array([r["net_pnl_usdt"] for r in s_recs], dtype=np.float64)
        sn = np.array([r["notional_usdt"] for r in s_recs], dtype=np.float64)
        s_ev = float(sp.mean())
        by_symbol[sym] = {
            "fee_group": s_recs[0]["fee_group"],
            "rounds": len(s_recs),
            "win_rate_pct": round(float((sp > 0.0).mean() * 100.0), 2),
            "net_pnl_usdt": round(float(sp.sum()), 2),
            "ev_usdt": round(s_ev, 4),
            "ev_bp": round((s_ev / max(float(sn.mean()), 1e-9)) * 1e4, 2),
            "time_up_pct": round(
                sum(1 for r in s_recs if r["end_reason"] == "TIME_UP") / len(s_recs) * 100.0, 2
            ),
        }

    return {
        "rounds": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate_pct": round(wr_pct, 2),
        "total_net_pnl_usdt": round(float(pnls.sum()), 2),
        "total_fees_usdt": round(float(fees_arr.sum()), 2),
        "ev_usdt": round(ev_usdt, 4),
        "ev_bp": round(ev_bp, 2),
        "ev_base_shot_bp": round(ev_base_shot_bp, 2),
        "avg_net_roe_pct": round(float(roes.mean()), 3),
        "time_up_pct": round(time_up_pct, 2),
        "mfe_giveback_roe_pct": round(float(givebacks.mean()), 2),
        "cond_mfe_giveback_ratio_pct": round(cond_gb_ratio_pct, 2),
        "bootstrap_p05_usdt": round(p05_usdt, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usdt": round(max_dd_usdt, 2),
        "avg_hold_sec": round(float(holds.mean()), 1),
        "avg_stacks": round(float(stacks_arr.mean()), 2),
        "end_reasons": end_reasons,
        "action_counts": action_counts or {},
        "by_group": by_group,
        "by_symbol": by_symbol,
    }


def calibrate_conservative_prior_on_val(
    socket: LifecycleQSocket,
    val_episodes: list[dict[str, Any]],
    repr_mode: str,
    p_th: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate 5-dim conservative offline RL action prior strictly on Validation (`2026-12-23..24`).

    Priors are dimensionless ROE offsets `[HOLD, CLOSE, RENEW_SHOT, LOCK, FLIP]` (e.g. `0.01` = `1%` ROE
    = `$0.10` per `$10` stack), embedded directly inside `socket.action_prior` so inference remains
    100% pure `argmax Q(s, a)`.
    """
    grid: list[np.ndarray] = [np.zeros(5, dtype=np.float32)]
    for h_bias in (0.00, 0.015, 0.030, 0.045, 0.065, 0.085):
        for lock_bias in (-0.010, 0.00, 0.015, 0.030):
            for risk_pen in (-0.010, -0.025, -0.045, -0.070):
                grid.append(
                    np.array([h_bias, 0.0, risk_pen, lock_bias, risk_pen * 1.1], dtype=np.float32)
                )

    best_score = -1e9
    best_prior = grid[0]
    best_metrics: dict[str, Any] = {}

    for cand in grid:
        with torch.no_grad():
            socket.action_prior.copy_(torch.from_numpy(cand))
        m = evaluate_episodes_policy(val_episodes, "q_socket", p_th=p_th, socket=socket, repr_mode=repr_mode)
        p05_bp = m["bootstrap_p05_usdt"] * 10.0
        # Balance Val EV_bp, Bootstrap P05, healthy win-rate survival (avoiding tick-1 panic closes), low TIME_UP & MaxDD
        wr_bonus = 0.03 * min(float(m["win_rate_pct"]), 55.0)
        score = (
            float(m["ev_bp"])
            + 0.55 * p05_bp
            + wr_bonus
            - 0.20 * float(m["max_drawdown_pct"])
            - 0.05 * float(m["time_up_pct"])
        )
        if score > best_score:
            best_score = score
            best_prior = cand
            best_metrics = m

    with torch.no_grad():
        socket.action_prior.copy_(torch.from_numpy(best_prior))
    return best_prior, best_metrics


def print_abc_table(title: str, res_a: dict[str, Any], res_b: dict[str, Any], res_c: dict[str, Any]) -> None:
    print(f"\n{'=' * 96}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * 96}", flush=True)
    header = (
        f"{'Policy':<34} | {'Rounds':>6} | {'WR %':>6} | {'EV (U)':>8} | {'EV (bp)':>8} | "
        f"{'TIME_UP':>7} | {'MFE_GB':>7} | {'P05 (U)':>8} | {'MaxDD%':>6}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for label, r in [
        ("(A) Static TP+20/SL-18/LOCK+10", res_a),
        ("(B) Layer 1 Prob-Stream Exit", res_b),
        ("(C) Layer 2 Lifecycle Q-Socket", res_c),
    ]:
        if r.get("rounds", 0) == 0:
            continue
        print(
            f"{label:<34} | {r['rounds']:6d} | {r['win_rate_pct']:5.1f}% | "
            f"{r['ev_usdt']:+8.4f} | {r['ev_bp']:+7.2f} | "
            f"{r['time_up_pct']:6.1f}% | {r['mfe_giveback_roe_pct']:6.2f}% | "
            f"{r['bootstrap_p05_usdt']:+8.4f} | {r['max_drawdown_pct']:5.2f}%",
            flush=True,
        )


def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=== STEP 1: Read-Only SQLite Archive Inspection & Strict Split Routing ===", flush=True)
    sqlite_anchors_map, sqlite_summary = load_readonly_sqlite_archives()
    print(f"SQLite Archives Summary: {json.dumps(sqlite_summary, ensure_ascii=False)}", flush=True)

    print("\n=== STEP 2: Parallel 10-Symbol 1s BBO+Trade + Frozen MicroFMSnipedV4R2 Extraction ===", flush=True)
    cache_env = os.environ.get("LIFECYCLE_CACHE_PATH", "").strip()
    cache_path = Path(cache_env) if cache_env else None
    if cache_path is not None and cache_path.exists():
        day_results = pickle.loads(cache_path.read_bytes())
        print(f"Loaded cached frozen-backbone extractions from {cache_path}", flush=True)
    else:
        tasks: list[tuple[str, str, str, dict[str, list[tuple[int, int, str]]]]] = []
        for d in TRAIN_DAYS:
            for s in SYMBOLS_10:
                tasks.append((s, d, "train", sqlite_anchors_map))
        for d in VAL_DAYS:
            for s in SYMBOLS_10:
                tasks.append((s, d, "val", sqlite_anchors_map))
        for d in OOS_DAYS:
            for s in SYMBOLS_10:
                tasks.append((s, d, "oos", sqlite_anchors_map))

        with ProcessPoolExecutor(max_workers=16) as ex:
            day_results = [r for r in ex.map(_worker_load_and_extract_day, tasks) if r is not None]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(pickle.dumps(day_results, protocol=pickle.HIGHEST_PROTOCOL))

    p_th_base = float(day_results[0]["p_th_base"])
    train_eps = [ep for r in day_results if r["split"] == "train" for ep in r["train_episodes"]]
    val_eps = [ep for r in day_results if r["split"] == "val" for ep in r["paired_episodes"]]
    oos_eps = [ep for r in day_results if r["split"] == "oos" for ep in r["paired_episodes"]]
    oos_sqlite_eps = [ep for r in day_results if r["split"] == "oos" for ep in r["sqlite_episodes"]]
    val_streams = [r["day_stream"] for r in day_results if r["split"] == "val" and r["day_stream"] is not None]
    oos_streams = [r["day_stream"] for r in day_results if r["split"] == "oos" and r["day_stream"] is not None]

    print(
        f"Extracted in {time.time() - t0:.1f}s | "
        f"Train episodes={len(train_eps):,} | Val paired={len(val_eps):,} | "
        f"OOS paired={len(oos_eps):,} | OOS SQLite real-Arena anchors={len(oos_sqlite_eps):,}",
        flush=True,
    )

    print("\n=== STEP 3: FQI Stage 1 Counterfactual Simulation (5-Action Real BBO + Group A/B/C Fees) ===", flush=True)
    t_cf1 = time.time()
    tr_ds_s1 = build_counterfactual_dataset_parallel(train_eps, p_th_base, cont_mode="calm_base", n_workers=16)
    va_ds_s1 = build_counterfactual_dataset_parallel(val_eps, p_th_base, cont_mode="calm_base", n_workers=16)
    print(
        f"FQI Stage 1 dataset ready in {time.time() - t_cf1:.1f}s | "
        f"Train states={len(tr_ds_s1['y_q']):,} | Val states={len(va_ds_s1['y_q']):,}",
        flush=True,
    )

    # Keep torch single-threaded in parent process so subsequent ProcessPoolExecutor forks NEVER deadlock OpenMP!
    torch.set_num_threads(1)
    val_a = evaluate_episodes_policy(val_eps, "static_a", p_th=p_th_base)
    val_b = evaluate_episodes_policy(val_eps, "layer1_b", p_th=p_th_base)

    # Compare frozen h_2 representations & ridge regularization strictly on Validation (PURE argmax Q, zero post-hoc prior!)
    candidates: list[tuple[str, str, LifecycleQSocket, float, float, dict[str, Any]]] = []
    for repr_mode in ("h2_film", "h2_penult"):
        for wd in (5.0e-2, 1.5e-1):
            sock1, vloss1 = train_q_socket_once(
                tr_ds_s1, va_ds_s1, repr_mode=repr_mode, epochs=14, weight_decay=wd
            )
            vm1 = evaluate_episodes_policy(val_eps, "q_socket", p_th=p_th_base, socket=sock1, repr_mode=repr_mode)
            n_p = sum(p.numel() for p in sock1.parameters())
            print(
                f"  [Stage 1 | {repr_mode:9s} wd={wd:.2f} | {n_p:,} params] val_loss={vloss1:.5f} | "
                f"Val WR={vm1['win_rate_pct']:.1f}% EV={vm1['ev_usdt']:+.4f}U ({vm1['ev_bp']:+.2f}bp) "
                f"TIME_UP={vm1['time_up_pct']:.1f}% GB={vm1['mfe_giveback_roe_pct']:.2f}% "
                f"P05={vm1['bootstrap_p05_usdt']:+.4f}U DD={vm1['max_drawdown_pct']:.2f}%",
                flush=True,
            )
            candidates.append(("stage1", repr_mode, sock1, vloss1, wd, vm1))

    def _val_rank_key(item: tuple[str, str, LifecycleQSocket, float, float, dict[str, Any]]) -> float:
        m = item[5]
        return (
            float(m["ev_bp"])
            + 6.0 * float(m["bootstrap_p05_usdt"])
            - 0.20 * float(m["max_drawdown_pct"])
            - 0.04 * float(m["time_up_pct"])
        )

    s1_best = max(candidates, key=_val_rank_key)
    s1_repr = s1_best[1]
    s1_sock = s1_best[2]

    print(f"\n=== STEP 4: FQI Stage 2 Self-Consistent Rollout (Bootstrapped from {s1_repr}) ===", flush=True)
    t_cf2 = time.time()
    np_q_s1 = FastNumpyQSocket(s1_sock)
    tr_ds_s2 = build_counterfactual_dataset_parallel(
        train_eps, p_th_base, cont_mode="q_socket", np_q=np_q_s1, repr_for_np_q=s1_repr, n_workers=16
    )
    va_ds_s2 = build_counterfactual_dataset_parallel(
        val_eps, p_th_base, cont_mode="q_socket", np_q=np_q_s1, repr_for_np_q=s1_repr, n_workers=16
    )
    print(
        f"FQI Stage 2 dataset ready in {time.time() - t_cf2:.1f}s | "
        f"Train states={len(tr_ds_s2['y_q']):,} | Val states={len(va_ds_s2['y_q']):,}",
        flush=True,
    )

    for repr_mode in ("h2_film", "h2_penult"):
        for wd in (5.0e-2, 1.5e-1):
            sock2, vloss2 = train_q_socket_once(
                tr_ds_s2, va_ds_s2, repr_mode=repr_mode, epochs=14, weight_decay=wd, seed=SEED + 7
            )
            vm2 = evaluate_episodes_policy(val_eps, "q_socket", p_th=p_th_base, socket=sock2, repr_mode=repr_mode)
            n_p = sum(p.numel() for p in sock2.parameters())
            print(
                f"  [Stage 2 | {repr_mode:9s} wd={wd:.2f} | {n_p:,} params] val_loss={vloss2:.5f} | "
                f"Val WR={vm2['win_rate_pct']:.1f}% EV={vm2['ev_usdt']:+.4f}U ({vm2['ev_bp']:+.2f}bp) "
                f"TIME_UP={vm2['time_up_pct']:.1f}% GB={vm2['mfe_giveback_roe_pct']:.2f}% "
                f"P05={vm2['bootstrap_p05_usdt']:+.4f}U DD={vm2['max_drawdown_pct']:.2f}%",
                flush=True,
            )
            candidates.append(("stage2", repr_mode, sock2, vloss2, wd, vm2))

    # Strict zero-leakage selection purely on Validation!
    winner_stage, winner_repr, winner_sock, winner_vloss, winner_wd, val_c = max(
        candidates, key=_val_rank_key
    )
    n_socket_params = sum(p.numel() for p in winner_sock.parameters())
    print(
        f"\n>> SELECTED ON VAL (ZERO OOS LEAKAGE, PURE ARGMAX Q): stage={winner_stage} "
        f"repr_mode={winner_repr} wd={winner_wd:.2f} params={n_socket_params:,}",
        flush=True,
    )
    print_abc_table("VALIDATION (2026-12-23..24, 10 Symbols Paired)", val_a, val_b, val_c)

    # -----------------------------------------------------------------------
    # STEP 5: Strict Out-of-Sample (OOS) A/B/C Evaluation (Touched ONCE!)
    # -----------------------------------------------------------------------
    print("\n=== STEP 5: STRICT OUT-OF-SAMPLE (OOS) A/B/C BACKTEST (2026-12-25..2026-12-27) ===", flush=True)
    oos_a = evaluate_episodes_policy(oos_eps, "static_a", p_th=p_th_base)
    oos_b = evaluate_episodes_policy(oos_eps, "layer1_b", p_th=p_th_base)
    oos_c = evaluate_episodes_policy(
        oos_eps, "q_socket", p_th=p_th_base, socket=winner_sock, repr_mode=winner_repr
    )
    print_abc_table(
        "STRICT OOS TEST — PAIRED IDENTICAL ENTRIES (2026-12-25..27, 10 Symbols, Real BBO + Exact Fees)",
        oos_a,
        oos_b,
        oos_c,
    )

    print("\n[OOS Per-Fee-Group Breakdown — (A) vs (B) vs (C)]", flush=True)
    for grp, fee_desc in [("A", "1.50bp/side BTC/ETH/SOL"), ("B", "2.00bp/side SUI/HYPE/ZEC"), ("C", "0.65bp/side RWA NVDA/TSLA/MSTR/MU")]:
        ga = oos_a["by_group"].get(grp, {})
        gb = oos_b["by_group"].get(grp, {})
        gc = oos_c["by_group"].get(grp, {})
        if not gc:
            continue
        print(
            f"  Group {grp} ({fee_desc}, n={gc['rounds']}): "
            f"(A) EV={ga['ev_usdt']:+.3f}U/{ga['ev_bp']:+.2f}bp TU={ga['time_up_pct']:.1f}% | "
            f"(B) EV={gb['ev_usdt']:+.3f}U/{gb['ev_bp']:+.2f}bp TU={gb['time_up_pct']:.1f}% | "
            f"(C) EV={gc['ev_usdt']:+.3f}U/{gc['ev_bp']:+.2f}bp TU={gc['time_up_pct']:.1f}% P05={gc['bootstrap_p05_usdt']:+.3f}U",
            flush=True,
        )

    # Continuous sequential stream OOS check (5s cooldown timeline)
    stream_oos_a = evaluate_continuous_stream_policy(oos_streams, "static_a", p_th=p_th_base)
    stream_oos_b = evaluate_continuous_stream_policy(oos_streams, "layer1_b", p_th=p_th_base)
    stream_oos_c = evaluate_continuous_stream_policy(
        oos_streams, "q_socket", p_th=p_th_base, socket=winner_sock, repr_mode=winner_repr
    )
    print_abc_table(
        "STRICT OOS TEST — CONTINUOUS SEQUENTIAL STREAM (2026-12-25..27, 5s Cooldown)",
        stream_oos_a,
        stream_oos_b,
        stream_oos_c,
    )

    # Archived Real-Arena / Shadow SQLite OOS Trajectory Replay (2026-12-27 matched entries)
    sqlite_oos_a = sqlite_oos_b = sqlite_oos_c = {}
    if oos_sqlite_eps:
        sqlite_oos_a = evaluate_episodes_policy(oos_sqlite_eps, "static_a", p_th=p_th_base)
        sqlite_oos_b = evaluate_episodes_policy(oos_sqlite_eps, "layer1_b", p_th=p_th_base)
        sqlite_oos_c = evaluate_episodes_policy(
            oos_sqlite_eps, "q_socket", p_th=p_th_base, socket=winner_sock, repr_mode=winner_repr
        )
        print_abc_table(
            "ARCHIVED REAL-ARENA / SHADOW ENTRY ANCHORS OOS REPLAY (2026-12-27)",
            sqlite_oos_a,
            sqlite_oos_b,
            sqlite_oos_c,
        )

    # Save finalized checkpoint
    ckpt_payload = {
        "version": "microfm_lifecycle_q_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone_ckpt": str(DEFAULT_BACKBONE_PATH),
        "backbone_frozen": True,
        "action_names": list(ACTION_NAMES),
        "arch_config": {
            "repr_mode": winner_repr,
            "h2_dim": winner_sock.h2_dim,
            "d_dir": winner_sock.d_dir,
            "d_reg": winner_sock.d_reg,
            "d_hid": winner_sock.d_hid,
            "dropout": 0.25,
            "weight_decay": winner_wd,
            "clip_margin": DEFAULT_CLIP_MARGIN_USDT,
            "base_leverage": DEFAULT_BASE_LEVERAGE,
            "min_renew_elapsed_sec": MIN_RENEW_ELAPSED_SEC,
            "n_trainable_params": n_socket_params,
        },
        "state_dict": {k: v.detach().cpu() for k, v in winner_sock.state_dict().items()},
        "split_charter": {
            "symbols": SYMBOLS_10,
            "train_days": TRAIN_DAYS,
            "val_days": VAL_DAYS,
            "oos_days": OOS_DAYS,
        },
        "selected_fqi_stage": winner_stage,
        "val_huber_loss": round(float(winner_vloss), 6),
        "val_abc": {"A": val_a, "B": val_b, "C": val_c},
        "oos_paired_abc": {"A": oos_a, "B": oos_b, "C": oos_c},
    }
    torch.save(ckpt_payload, DEFAULT_Q_SOCKET_PATH)
    print(f"\nSaved Layer 2 Q-Socket checkpoint -> {DEFAULT_Q_SOCKET_PATH} ({n_socket_params:,} params)", flush=True)

    full_results = {
        "created_at_utc": ckpt_payload["created_at_utc"],
        "elapsed_sec": round(time.time() - t0, 2),
        "selected_stage": winner_stage,
        "selected_repr_mode": winner_repr,
        "selected_weight_decay": winner_wd,
        "n_socket_params": n_socket_params,
        "val_huber_loss": round(float(winner_vloss), 6),
        "dataset_counts": {
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "oos_episodes": len(oos_eps),
            "oos_sqlite_episodes": len(oos_sqlite_eps),
            "train_states_s1": int(len(tr_ds_s1["y_q"])),
            "train_states_s2": int(len(tr_ds_s2["y_q"])),
            "val_states": int(len(va_ds_s1["y_q"])),
        },
        "sqlite_archive_summary": sqlite_summary,
        "ablation_candidates_val": [
            {
                "stage": stg,
                "repr_mode": rmode,
                "weight_decay": wd_val,
                "params": sum(p.numel() for p in sk.parameters()),
                "val_huber_loss": round(float(vl), 5),
                "val_ev_usdt": vm["ev_usdt"],
                "val_ev_bp": vm["ev_bp"],
                "val_wr_pct": vm["win_rate_pct"],
                "val_time_up_pct": vm["time_up_pct"],
                "val_mfe_giveback_roe_pct": vm["mfe_giveback_roe_pct"],
                "val_p05_usdt": vm["bootstrap_p05_usdt"],
                "val_max_dd_pct": vm["max_drawdown_pct"],
            }
            for stg, rmode, sk, vl, wd_val, vm in candidates
        ],
        "val_paired_abc": {"A": val_a, "B": val_b, "C": val_c},
        "oos_paired_abc": {"A": oos_a, "B": oos_b, "C": oos_c},
        "oos_stream_abc": {"A": stream_oos_a, "B": stream_oos_b, "C": stream_oos_c},
        "oos_sqlite_abc": {"A": sqlite_oos_a, "B": sqlite_oos_b, "C": sqlite_oos_c},
    }
    RESULTS_JSON_PATH.write_text(json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also write key metrics to LOOP_EXP_METRICS_FILE when invoked via `loop-exp run`
    loop_metrics_file = os.environ.get("LOOP_EXP_METRICS_FILE")
    if loop_metrics_file:
        loop_summary = {
            "n_socket_params": n_socket_params,
            "repr_mode": winner_repr,
            "selected_stage": winner_stage,
            "oos_rounds": oos_c["rounds"],
            "oos_A_wr_pct": oos_a["win_rate_pct"],
            "oos_B_wr_pct": oos_b["win_rate_pct"],
            "oos_C_wr_pct": oos_c["win_rate_pct"],
            "oos_A_ev_usdt": oos_a["ev_usdt"],
            "oos_B_ev_usdt": oos_b["ev_usdt"],
            "oos_C_ev_usdt": oos_c["ev_usdt"],
            "oos_A_ev_bp": oos_a["ev_bp"],
            "oos_B_ev_bp": oos_b["ev_bp"],
            "oos_C_ev_bp": oos_c["ev_bp"],
            "oos_A_time_up_pct": oos_a["time_up_pct"],
            "oos_B_time_up_pct": oos_b["time_up_pct"],
            "oos_C_time_up_pct": oos_c["time_up_pct"],
            "oos_C_p05_usdt": oos_c["bootstrap_p05_usdt"],
            "oos_C_max_dd_pct": oos_c["max_drawdown_pct"],
        }
        Path(loop_metrics_file).write_text(json.dumps(loop_summary, indent=2), encoding="utf-8")

    print(f"Saved full evaluation report JSON -> {RESULTS_JSON_PATH} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
