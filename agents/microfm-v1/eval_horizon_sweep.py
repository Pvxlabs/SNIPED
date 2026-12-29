#!/usr/bin/env python3
"""Strict Out-of-Sample (OOS) Holding Horizon Sweep for SNIPED MicroFM Player.

Reuses the exact 2026-12-25..2026-12-27 OOS 10-symbol 1s BBO+Trade loader, frozen
`microfm_sniped_v4_r2.pt` entry trigger gate, frozen `microfm_lifecycle_q_v1.pt`
Layer 2 Q-Value Socket, and exact SNIPED Arena Real-BBO + Bitget Top-Tier Taker fee
physics (Group A: 1.50bp/side, Group B: 2.00bp/side, Group C RWA: 0.65bp/side;
$10 base clip margin @ 100x leverage) from `train_lifecycle_q_socket.py`.

Strict Read-Only Boundaries:
  - Reads canonical 1s BBO+Trade parquet from `/hot/orion-data/canonical` (read-only).
  - Writes ONLY `horizon_sweep_results.json` inside `/work/dev/sniped-microfm-player`
    (plus `LOOP_EXP_METRICS_FILE` if invoked under `loop-exp run`).
  - Does NOT touch live processes or external repositories.

Outputs Two Core Empirical Studies:
  1. Raw Markout Decay Curve (`T in {15, 30, 60, 120, 180, 300, 600}` seconds):
     - Gross Markout (bp): mid-to-mid AND real entry-BBO to exit-BBO
     - Net Markout (bp): after real BBO spread crossing + round-trip Taker fees
     - Directional Win Rates (%): Gross(mid) > 0, Gross(BBO) > 0, Net > 0
     - Path Excursions: Mean MFE / MAE (bp, mid & real-BBO & 100x Arena ROE) and
       100x liquidation touch rate (-100bp)
     - Full 10-symbol aggregate + Group A / Group B / Group C RWA breakdown.
  2. Closed-Loop Holding Horizon Sweep (`T_max in {60, 120, 180, 300, 600}` seconds):
     - (A) Static Current: TP +20% / SL -18% / LOCK +10%, expiry TIME_UP
     - (C) Layer 2 Q-Socket (`microfm_lifecycle_q_v1.pt`): `remaining_sec / T_max` normalized
     - (C_norenew) Layer 2 Q-Socket Single-Shot No-Renew: `remaining_sec / T_max` normalized,
       no COMBO add-stack or timer renewal (`{HOLD, CLOSE, LOCK}` to `T_max`)
     - (D) Static Relaxed: TP +40% / SL -25% / LOCK +15%, expiry TIME_UP
     - (E_hold) Pure Hold-to-Expiry reference: passive hold until `T_max` TIME_UP
       (subject only to Arena +100% TARGET_HIT / -100% LIQUIDATED bounds)
     - Evaluated on BOTH Continuous Sequential Stream (1 active pos/symbol + 5s cooldown)
       and Paired Identical OOS Entries (188 canonical OOS anchors), verifying 0-ULP
       parity with `lifecycle_q_eval_results.json` at `T_max = 60s`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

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
    MAX_COMBO_STACKS,
    MIN_RENEW_ELAPSED_SEC,
    LifecycleQSocket,
    freeze_backbone,
    is_net_ratchet_profitable,
    resolve_fee_group_and_bp,
)
from train_lifecycle_q_socket import (  # noqa: E402
    OOS_DAYS,
    STARTING_BANKROLL_USDT,
    SYMBOLS_10,
    TRAILING_GIVEBACK_FRAC,
    ArenaSimState,
    FastNumpyQSocket,
    compute_sniped_bootstrap_p05_usdt,
    extract_features_and_arena_telemetry,
    fast_frozen_backbone_day_pass,
    mark_sim_state,
    settle_close_now,
)

torch.set_num_threads(1)

RAW_HORIZONS_SEC: tuple[int, ...] = (15, 30, 60, 120, 180, 300, 600)
T_MAX_GRID_SEC: tuple[int, ...] = (60, 120, 180, 300, 600)

OUT_JSON_PATH = BASE_DIR / "horizon_sweep_results.json"
REF_EVAL_JSON_PATH = BASE_DIR / "lifecycle_q_eval_results.json"


# ---------------------------------------------------------------------------
# OOS 10-Symbol Day Loader (Untruncated Segment Horizon for up to 600s+ Sweeps)
# ---------------------------------------------------------------------------

def _worker_load_oos_day_full(args: tuple[str, str, str]) -> dict[str, Any] | None:
    """Load 1s BBO+Trade day, run frozen `MicroFMSnipedV4R2`, keep full day arrays."""
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sym, day, repr_mode = args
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
    h2_selected_v = h2_film_v if repr_mode == "h2_film" else h_penult_v

    n_tot = len(bars["close"])
    v_pos = np.full(n_tot, -1, dtype=np.int32)
    v_pos[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)

    fee_group, fee_bp = resolve_fee_group_and_bp(sym)
    min_span_bps = max(4.0, (fee_bp * 1e-4) * 20000.0 * 2.5)

    sp_arr = feat["spread_bps"]
    vol15_arr = feat["arena_vol15"]
    rng60_arr = feat["arena_range60"]
    pos60_arr = feat["arena_pos60"]
    bid_arr = bars["bid"]
    ask_arr = bars["ask"]

    seg_end = np.zeros(n_tot, dtype=np.int32)
    for s_id in np.unique(seg):
        s_idx = np.where(seg == s_id)[0]
        seg_end[s_idx] = int(s_idx[-1]) + 1

    # Exact entry gate matching `train_lifecycle_q_socket.py` (`end_i - i >= 185` for canonical parity)
    strict_cands_185: list[tuple[int, int]] = []
    # Also record raw triggers with >= 601s forward contiguous valid bars
    all_raw_cands_600: list[tuple[int, int]] = []

    for k, i in enumerate(valid_idx):
        end_i = int(seg_end[i])
        rem_seg = end_i - int(i)
        if rem_seg < 185:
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

        side = 0
        if pos60 < 0.65 and p_l >= p_th_base and diff >= margin_base:
            side = 1
        elif pos60 > 0.35 and p_s >= p_th_base and (-diff) >= margin_base:
            side = -1

        if side != 0:
            strict_cands_185.append((int(i), int(side)))
            if rem_seg > 600 and (v_pos[i : i + 601] >= 0).all():
                all_raw_cands_600.append((int(i), int(side)))

    # Canonical paired anchors (`spacing >= 65s`, exact 188 OOS episodes from `train_lifecycle_q_socket.py`)
    paired_cands_185: list[tuple[int, int]] = []
    nxt_strict = -1
    for i0, s0 in strict_cands_185:
        if i0 >= nxt_strict:
            end_seg = int(seg_end[i0])
            # Match `pack_slice` check (`bad >= 70`) from `train_lifecycle_q_socket.py`
            i1_check = min(end_seg, i0 + 251)
            vp_check = v_pos[i0:i1_check]
            ok = True
            if (vp_check < 0).any():
                bad = int(np.where(vp_check < 0)[0][0])
                if bad < 70:
                    ok = False
            elif (i1_check - i0) < 70:
                ok = False
            if ok:
                paired_cands_185.append((i0, s0))
                nxt_strict = i0 + 65

    return {
        "sym": sym,
        "day": day,
        "fee_group": fee_group,
        "fee_bp": float(fee_bp),
        "p_th_base": p_th_base,
        "n_tot": n_tot,
        "sec": bars["sec"].astype(np.int64),
        "seg": seg.astype(np.int32),
        "seg_end": seg_end,
        "v_pos": v_pos,
        "bid": bid_arr.astype(np.float64),
        "ask": ask_arr.astype(np.float64),
        "close": bars["close"].astype(np.float64),
        "high": bars["high"].astype(np.float64),
        "low": bars["low"].astype(np.float64),
        "flow": bars["flow"].astype(np.float32),
        "vol15": vol15_arr.astype(np.float32),
        "spread_bp": sp_arr.astype(np.float32),
        "probs_v": probs_v.astype(np.float32),
        "h2_v": h2_selected_v.astype(np.float32),
        "strict_cands_185": strict_cands_185,
        "paired_cands_185": paired_cands_185,
        "all_raw_cands_600": all_raw_cands_600,
    }


# ---------------------------------------------------------------------------
# Part 1: Raw Markout Decay Curve (`T in {15, 30, 60, 120, 180, 300, 600}`)
# ---------------------------------------------------------------------------

def compute_raw_markout_decay(
    day_bundles: list[dict[str, Any]],
    entry_mode: str = "paired_balanced_600",
    horizons: tuple[int, ...] = RAW_HORIZONS_SEC,
) -> dict[str, Any]:
    """Compute Raw Markout Decay Curve across fixed entry points and horizons `T`.

    Args:
        entry_mode:
            - `'paired_balanced_600'`: Canonical de-clustered (`>=65s` spacing) OOS entries with
              full `600s` contiguous valid forward bars so every `T in {15..600}` is evaluated
              on the 100% identical entry set (zero horizon composition shift).
            - `'paired_all_available'`: All 188 canonical paired OOS entries evaluated at each `T`
              where `i0 + T` remains inside the same contiguous segment.
            - `'all_raw_triggers_600'`: Every raw 1s entry trigger tick with `600s` forward bars.
    """
    max_h = max(horizons)
    # Per-horizon list of observation dicts
    obs_by_h: dict[int, list[dict[str, Any]]] = {h: [] for h in horizons}
    total_entries_considered = 0
    dropped_boundary_entries = 0

    for db in day_bundles:
        sym = db["sym"]
        fee_group = db["fee_group"]
        fee_bp = db["fee_bp"]
        bid = db["bid"]
        ask = db["ask"]
        high = db["high"]
        low = db["low"]
        seg_end = db["seg_end"]
        v_pos = db["v_pos"]

        if entry_mode in ("paired_balanced_600", "paired_all_available"):
            cands = db["paired_cands_185"]
        elif entry_mode == "all_raw_triggers_600":
            cands = db["all_raw_cands_600"]
        else:
            raise ValueError(f"Unknown entry_mode={entry_mode!r}")

        for i0, side in cands:
            end_i = int(seg_end[i0])
            # Determine max contiguous valid bar from i0
            max_avail = end_i - 1 - i0
            vp_slice = v_pos[i0 : min(end_i, i0 + max_h + 1)]
            if (vp_slice < 0).any():
                first_bad = int(np.where(vp_slice < 0)[0][0])
                max_avail = min(max_avail, first_bad - 1)

            if entry_mode in ("paired_balanced_600", "all_raw_triggers_600"):
                if max_avail < max_h:
                    dropped_boundary_entries += 1
                    continue

            total_entries_considered += 1
            bid0 = float(bid[i0])
            ask0 = float(ask[i0])
            mid0 = 0.5 * (bid0 + ask0)
            entry_bbo = ask0 if side == 1 else bid0
            spread0_bp = (ask0 - bid0) / max(mid0, 1e-9) * 1e4

            avail_h_max = min(max_avail, max_h)
            if avail_h_max < min(horizons):
                continue

            sl = slice(i0 + 1, i0 + avail_h_max + 1)
            mid_path = 0.5 * (bid[sl] + ask[sl])
            exit_bbo_path = bid[sl] if side == 1 else ask[sl]
            hi_path = high[sl]
            lo_path = low[sl]

            exc_mid_all = float(side) * (mid_path - mid0) / max(mid0, 1e-9) * 1e4
            exc_bbo_all = float(side) * (exit_bbo_path - entry_bbo) / max(entry_bbo, 1e-9) * 1e4
            close_fee_path_bp = fee_bp * (exit_bbo_path / max(entry_bbo, 1e-9))
            exc_net_all = exc_bbo_all - fee_bp - close_fee_path_bp
            # Exact SNIPED Arena 100x equity ROE% (where 1% ROE == 1 bp on $10 @ 100x)
            exc_arena_eq_all = exc_bbo_all - fee_bp
            if side == 1:
                exc_intrabar_adv_mid = (lo_path - mid0) / max(mid0, 1e-9) * 1e4
                exc_intrabar_fav_mid = (hi_path - mid0) / max(mid0, 1e-9) * 1e4
            else:
                exc_intrabar_adv_mid = (mid0 - hi_path) / max(mid0, 1e-9) * 1e4
                exc_intrabar_fav_mid = (mid0 - lo_path) / max(mid0, 1e-9) * 1e4

            for h in horizons:
                if avail_h_max < h:
                    continue
                idx_h = h - 1
                g_mid = float(exc_mid_all[idx_h])
                g_bbo = float(exc_bbo_all[idx_h])
                n_bbo = float(exc_net_all[idx_h])

                mfe_mid = max(0.0, float(exc_mid_all[:h].max()))
                mae_mid = min(0.0, float(exc_mid_all[:h].min()))
                mfe_intrabar_mid = max(0.0, float(exc_intrabar_fav_mid[:h].max()))
                mae_intrabar_mid = min(0.0, float(exc_intrabar_adv_mid[:h].min()))

                mfe_bbo = max(0.0, float(exc_bbo_all[:h].max()))
                mae_bbo = min(0.0, float(exc_bbo_all[:h].min()))
                mfe_net = max(0.0, float(exc_net_all[:h].max()))
                mae_arena = min(0.0, float(exc_arena_eq_all[:h].min()))

                liq_arena = bool(mae_arena <= -100.0)
                liq_bbo_raw = bool(mae_bbo <= -100.0)
                liq_intrabar_mid = bool(mae_intrabar_mid <= -100.0)
                net_100x_clamped = -100.0 if liq_arena else max(-100.0, n_bbo)

                obs_by_h[h].append(
                    {
                        "sym": sym,
                        "fee_group": fee_group,
                        "fee_bp": fee_bp,
                        "side": side,
                        "spread0_bp": spread0_bp,
                        "gross_mid_bp": g_mid,
                        "gross_bbo_bp": g_bbo,
                        "net_bp": n_bbo,
                        "net_100x_clamped_bp": net_100x_clamped,
                        "mfe_mid_bp": mfe_mid,
                        "mae_mid_bp": mae_mid,
                        "mfe_intrabar_mid_bp": mfe_intrabar_mid,
                        "mae_intrabar_mid_bp": mae_intrabar_mid,
                        "mfe_bbo_bp": mfe_bbo,
                        "mae_bbo_bp": mae_bbo,
                        "mfe_net_bp": mfe_net,
                        "mae_arena_bp": mae_arena,
                        "liq_100x_arena": liq_arena,
                        "liq_100x_bbo_raw": liq_bbo_raw,
                        "liq_100x_intrabar_mid": liq_intrabar_mid,
                    }
                )

    def _agg_obs(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        g_mid = np.array([r["gross_mid_bp"] for r in rows], dtype=np.float64)
        g_bbo = np.array([r["gross_bbo_bp"] for r in rows], dtype=np.float64)
        net = np.array([r["net_bp"] for r in rows], dtype=np.float64)
        net_cl = np.array([r["net_100x_clamped_bp"] for r in rows], dtype=np.float64)
        sp0 = np.array([r["spread0_bp"] for r in rows], dtype=np.float64)

        mfe_mid = np.array([r["mfe_mid_bp"] for r in rows], dtype=np.float64)
        mae_mid = np.array([r["mae_mid_bp"] for r in rows], dtype=np.float64)
        mfe_bbo = np.array([r["mfe_bbo_bp"] for r in rows], dtype=np.float64)
        mae_bbo = np.array([r["mae_bbo_bp"] for r in rows], dtype=np.float64)
        mfe_net = np.array([r["mfe_net_bp"] for r in rows], dtype=np.float64)
        mae_arena = np.array([r["mae_arena_bp"] for r in rows], dtype=np.float64)

        liq_arena = np.array([r["liq_100x_arena"] for r in rows], dtype=np.bool_)
        liq_bbo = np.array([r["liq_100x_bbo_raw"] for r in rows], dtype=np.bool_)
        liq_intra = np.array([r["liq_100x_intrabar_mid"] for r in rows], dtype=np.bool_)

        se_mid = float(g_mid.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        se_net = float(net.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

        return {
            "n": n,
            "entry_spread_mean_bp": round(float(sp0.mean()), 3),
            "gross_mid_mean_bp": round(float(g_mid.mean()), 3),
            "gross_mid_median_bp": round(float(np.median(g_mid)), 3),
            "gross_mid_se_bp": round(se_mid, 3),
            "gross_bbo_mean_bp": round(float(g_bbo.mean()), 3),
            "gross_bbo_median_bp": round(float(np.median(g_bbo)), 3),
            "net_mean_bp": round(float(net.mean()), 3),
            "net_median_bp": round(float(np.median(net)), 3),
            "net_se_bp": round(se_net, 3),
            "net_100x_clamped_mean_bp": round(float(net_cl.mean()), 3),
            "spread_slip_cost_bp": round(float((g_mid - g_bbo).mean()), 3),
            "rt_fee_cost_bp": round(float((g_bbo - net).mean()), 3),
            "wr_gross_mid_pct": round(float((g_mid > 0.0).mean() * 100.0), 2),
            "wr_gross_bbo_pct": round(float((g_bbo > 0.0).mean() * 100.0), 2),
            "wr_net_pct": round(float((net > 0.0).mean() * 100.0), 2),
            "mfe_mid_mean_bp": round(float(mfe_mid.mean()), 2),
            "mae_mid_mean_bp": round(float(mae_mid.mean()), 2),
            "mfe_bbo_mean_bp": round(float(mfe_bbo.mean()), 2),
            "mae_bbo_mean_bp": round(float(mae_bbo.mean()), 2),
            "mfe_net_mean_bp": round(float(mfe_net.mean()), 2),
            "mae_arena_100x_mean_bp": round(float(mae_arena.mean()), 2),
            "liq_100x_arena_pct": round(float(liq_arena.mean() * 100.0), 2),
            "liq_100x_bbo_raw_pct": round(float(liq_bbo.mean() * 100.0), 2),
            "liq_100x_intrabar_mid_pct": round(float(liq_intra.mean() * 100.0), 2),
        }

    curve_all: dict[str, Any] = {}
    curve_by_group: dict[str, dict[str, Any]] = {"A": {}, "B": {}, "C": {}}
    curve_by_symbol: dict[str, dict[str, Any]] = {s: {} for s in SYMBOLS_10}

    for h in horizons:
        rows_h = obs_by_h[h]
        h_key = str(h)
        curve_all[h_key] = _agg_obs(rows_h)
        for grp in ("A", "B", "C"):
            g_rows = [r for r in rows_h if r["fee_group"] == grp]
            curve_by_group[grp][h_key] = _agg_obs(g_rows)
        for sym in SYMBOLS_10:
            s_rows = [r for r in rows_h if r["sym"] == sym]
            if s_rows:
                curve_by_symbol[sym][h_key] = _agg_obs(s_rows)

    curve_by_symbol = {k: v for k, v in curve_by_symbol.items() if v}

    return {
        "entry_mode": entry_mode,
        "horizons_sec": list(horizons),
        "entries_included": total_entries_considered,
        "dropped_boundary_entries": dropped_boundary_entries,
        "all_10_symbols": curve_all,
        "by_group": curve_by_group,
        "by_symbol": curve_by_symbol,
    }


# ---------------------------------------------------------------------------
# Part 2: Generalized `T_max` Arena Physics & Exit Policies
# ---------------------------------------------------------------------------

def open_arena_sim_state_tmax(
    side0: int,
    bid0: float,
    ask0: float,
    fee_bp: float,
    p_l0: float,
    p_s0: float,
    t_max: int,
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
        remaining_sec=int(t_max),
        hold_total_sec=0,
        mfe_roe_pct=max(0.0, roe0),
        mae_roe_pct=min(0.0, roe0),
        peak_net_roe_after_close_fee=max(0.0, roe0 - close_fee_roe),
        entry_edge=edge0,
    )


def apply_arena_action_and_advance_1s_tmax(
    st: ArenaSimState,
    action_idx: int,
    bid_t: float,
    ask_t: float,
    bid_next: float,
    ask_next: float,
    is_last_bar: bool,
    t_max: int,
) -> dict[str, Any] | None:
    """Exact SNIPED Arena 1s transition parameterized by `t_max` countdown duration."""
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
        st.remaining_sec = int(t_max)

    elif action_idx == ACTION_LOCK and (not st.lock_used):
        upnl_t, _, _ = mark_sim_state(st, bid_t, ask_t)
        if upnl_t > 0.0:
            st.lock_used = True
            st.trailing_lock_armed = True
            st.trailing_peak_pnl = upnl_t
            st.trailing_floor_pnl = upnl_t * (1.0 - TRAILING_GIVEBACK_FRAC)

    elif action_idx == ACTION_FLIP and (not st.flip_used):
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
        st.remaining_sec = int(t_max)

    # Advance 1 second to t+1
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


def _make_lc9_tmax(
    st: ArenaSimState,
    roe_pct: float,
    fee_bp: float,
    spread_bp: float,
    t_max: int,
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
            max(0.0, min(1.0, st.remaining_sec / float(t_max))),
            max(0.2, min(1.0, st.stacks / 5.0)),
            max(0.0, min(2.5, fee_bp / 2.0)),
            max(0.0, min(2.5, spread_bp / 5.0)),
        ],
        dtype=np.float32,
    )


def compute_valid_action_mask_tmax(
    *,
    stacks: int,
    remaining_sec: float,
    t_max: int,
    lock_ready: bool,
    flip_ready: bool,
    upnl_positive: bool,
    unrealized_roe_pct: float,
    fee_bp: float,
    allow_renew: bool = True,
    allow_flip: bool = True,
    max_stacks: int = MAX_COMBO_STACKS,
    min_renew_elapsed_sec_at_60: float = MIN_RENEW_ELAPSED_SEC,
) -> np.ndarray:
    """Horizon-normalized legality mask matching `compute_valid_action_mask` bit-for-bit at `t_max=60`."""
    net_floor_ok = bool(upnl_positive) and is_net_ratchet_profitable(
        unrealized_roe_pct, fee_bp, buffer_roe_pct=2.0
    )
    renew_profit_ok = bool(upnl_positive) and (float(unrealized_roe_pct) > float(fee_bp) + 1.0)

    renew_rem_window = float(t_max) * ((60.0 - min_renew_elapsed_sec_at_60) / 60.0)
    can_hold = remaining_sec > 0.0
    can_close = True
    can_renew = (
        bool(allow_renew)
        and int(stacks) < int(max_stacks)
        and renew_profit_ok
        and remaining_sec <= (renew_rem_window + 1e-6)
        and remaining_sec > 0.0
    )
    can_lock = bool(lock_ready) and net_floor_ok and remaining_sec > 1.0
    can_flip = bool(allow_flip) and bool(flip_ready) and remaining_sec > 0.0
    return np.array([can_hold, can_close, can_renew, can_lock, can_flip], dtype=np.bool_)


def select_policy_action(
    policy_id: str,
    st: ArenaSimState,
    roe_pct: float,
    upnl: float,
    fee_bp: float,
    spread_bp: float,
    t_max: int,
    np_q: FastNumpyQSocket | None = None,
    z_dir_t: np.ndarray | None = None,
    z_reg_t: np.ndarray | None = None,
) -> int:
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0

    if policy_id == "A_static_20_18_10":
        if roe_pct >= (20.0 + close_fee_roe):
            return ACTION_CLOSE
        if roe_pct <= -18.0:
            return ACTION_CLOSE
        if (not st.lock_used) and upnl > 0.0 and roe_pct >= 10.0:
            return ACTION_LOCK
        return ACTION_HOLD

    if policy_id == "D_static_40_25_15":
        if roe_pct >= (40.0 + close_fee_roe):
            return ACTION_CLOSE
        if roe_pct <= -25.0:
            return ACTION_CLOSE
        if (not st.lock_used) and upnl > 0.0 and roe_pct >= 15.0:
            return ACTION_LOCK
        return ACTION_HOLD

    if policy_id == "E_pure_hold_to_tmax":
        return ACTION_HOLD

    if policy_id in ("C_q_socket_norm", "C_q_socket_norenew", "C_q_socket_norenew_sl25"):
        assert np_q is not None and z_dir_t is not None and z_reg_t is not None
        hard_sl = -25.0 if policy_id == "C_q_socket_norenew_sl25" else -18.0
        if roe_pct <= hard_sl:
            return ACTION_CLOSE
        allow_renew = policy_id == "C_q_socket_norm"
        allow_flip = policy_id == "C_q_socket_norm"
        lc9 = _make_lc9_tmax(st, roe_pct, fee_bp, spread_bp, t_max=t_max)
        vmask = compute_valid_action_mask_tmax(
            stacks=st.stacks,
            remaining_sec=float(st.remaining_sec),
            t_max=t_max,
            lock_ready=(not st.lock_used),
            flip_ready=(not st.flip_used),
            upnl_positive=(upnl > 0.0),
            unrealized_roe_pct=roe_pct,
            fee_bp=fee_bp,
            allow_renew=allow_renew,
            allow_flip=allow_flip,
        )
        qv = np_q.predict_q_step(z_dir_t, z_reg_t, lc9)
        return int(np.argmax(np.where(vmask, qv, -1e9)))

    raise ValueError(f"Unknown policy_id={policy_id!r}")


def summarize_sweep_records(
    records: list[dict[str, Any]],
    action_counts: dict[str, int],
) -> dict[str, Any]:
    """Summarize closed-loop round settlements including MFE/MAE ROE%, Mean Hold, P05, MaxDD & Group A/B/C."""
    n = len(records)
    if n == 0:
        return {"rounds": 0}

    pnls = np.array([r["net_pnl_usdt"] for r in records], dtype=np.float64)
    notionals = np.array([r["notional_usdt"] for r in records], dtype=np.float64)
    roes = np.array([r["net_roe_pct"] for r in records], dtype=np.float64)
    mfe_roes = np.array([r["mfe_roe_pct"] for r in records], dtype=np.float64)
    mfe_net_roes = np.array([r["mfe_net_roe_pct"] for r in records], dtype=np.float64)
    mae_roes = np.array([r["mae_roe_pct"] for r in records], dtype=np.float64)
    givebacks = np.array([r["mfe_giveback_roe_pct"] for r in records], dtype=np.float64)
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

    p05_usdt = compute_sniped_bootstrap_p05_usdt(pnls)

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
        gh = np.array([r["hold_sec"] for r in g_recs], dtype=np.float64)
        gmfe = np.array([r["mfe_roe_pct"] for r in g_recs], dtype=np.float64)
        gmae = np.array([r["mae_roe_pct"] for r in g_recs], dtype=np.float64)
        g_ev = float(gp.mean())
        by_group[grp] = {
            "rounds": len(g_recs),
            "win_rate_pct": round(float((gp > 0.0).mean() * 100.0), 2),
            "net_pnl_usdt": round(float(gp.sum()), 2),
            "ev_usdt": round(g_ev, 4),
            "ev_bp": round((g_ev / max(float(gn.mean()), 1e-9)) * 1e4, 2),
            "ev_base_shot_bp": round((g_ev / 1000.0) * 1e4, 2),
            "time_up_pct": round(
                sum(1 for r in g_recs if r["end_reason"] == "TIME_UP") / len(g_recs) * 100.0, 2
            ),
            "mean_hold_sec": round(float(gh.mean()), 1),
            "mfe_roe_pct": round(float(gmfe.mean()), 2),
            "mae_roe_pct": round(float(gmae.mean()), 2),
            "bootstrap_p05_usdt": round(compute_sniped_bootstrap_p05_usdt(gp), 4),
        }

    by_symbol: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS_10:
        s_recs = [r for r in records if r["sym"] == sym]
        if not s_recs:
            continue
        sp = np.array([r["net_pnl_usdt"] for r in s_recs], dtype=np.float64)
        sn = np.array([r["notional_usdt"] for r in s_recs], dtype=np.float64)
        sh = np.array([r["hold_sec"] for r in s_recs], dtype=np.float64)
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
            "mean_hold_sec": round(float(sh.mean()), 1),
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
        "mean_hold_sec": round(float(holds.mean()), 1),
        "mfe_roe_pct": round(float(mfe_roes.mean()), 2),
        "mfe_net_roe_pct": round(float(mfe_net_roes.mean()), 2),
        "mae_roe_pct": round(float(mae_roes.mean()), 2),
        "mfe_giveback_roe_pct": round(float(givebacks.mean()), 2),
        "bootstrap_p05_usdt": round(p05_usdt, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usdt": round(max_dd_usdt, 2),
        "avg_stacks": round(float(stacks_arr.mean()), 2),
        "end_reasons": end_reasons,
        "action_counts": action_counts,
        "by_group": by_group,
        "by_symbol": by_symbol,
    }


def simulate_single_round_from_day(
    db: dict[str, Any],
    i0: int,
    side0: int,
    policy_id: str,
    t_max: int,
    np_q: FastNumpyQSocket | None,
    z_dir_v: np.ndarray | None,
    z_reg_v: np.ndarray | None,
    action_counts: dict[str, int],
) -> tuple[dict[str, Any], int]:
    """Run one SNIPED round starting at bar `i0` on full day arrays; return `(settled, exit_bar)`."""
    bid = db["bid"]
    ask = db["ask"]
    sp_arr = db["spread_bp"]
    v_pos = db["v_pos"]
    probs_v = db["probs_v"]
    seg = db["seg"]
    n_tot = db["n_tot"]
    fee_bp = db["fee_bp"]

    vp0 = int(v_pos[i0])
    st = open_arena_sim_state_tmax(
        side0=side0,
        bid0=float(bid[i0]),
        ask0=float(ask[i0]),
        fee_bp=fee_bp,
        p_l0=float(probs_v[vp0, 1]),
        p_s0=float(probs_v[vp0, 2]),
        t_max=t_max,
    )

    cur = i0 + 1
    settled = None
    exit_bar = cur

    while cur < n_tot - 1 and seg[cur] == seg[i0] and seg[cur + 1] == seg[i0]:
        vpc = int(v_pos[cur])
        vpn = int(v_pos[cur + 1])
        if vpc < 0 or vpn < 0:
            settled = settle_close_now(st, float(bid[cur - 1]), float(ask[cur - 1]), "SEGMENT_END")
            exit_bar = cur
            break

        upnl, _eq, roe_pct = mark_sim_state(st, float(bid[cur]), float(ask[cur]))
        zd_t = z_dir_v[vpc] if z_dir_v is not None else None
        zr_t = z_reg_v[vpc] if z_reg_v is not None else None

        act = select_policy_action(
            policy_id=policy_id,
            st=st,
            roe_pct=roe_pct,
            upnl=upnl,
            fee_bp=fee_bp,
            spread_bp=float(sp_arr[cur]),
            t_max=t_max,
            np_q=np_q,
            z_dir_t=zd_t,
            z_reg_t=zr_t,
        )
        action_counts[ACTION_NAMES[act]] += 1

        is_last = (cur + 2 >= n_tot) or (seg[cur + 2] != seg[i0]) or (v_pos[cur + 2] < 0)
        settled = apply_arena_action_and_advance_1s_tmax(
            st=st,
            action_idx=act,
            bid_t=float(bid[cur]),
            ask_t=float(ask[cur]),
            bid_next=float(bid[cur + 1]),
            ask_next=float(ask[cur + 1]),
            is_last_bar=is_last,
            t_max=t_max,
        )
        if settled is not None:
            exit_bar = cur + 1 if act != ACTION_CLOSE else cur
            break
        cur += 1

    if settled is None:
        last_idx = max(i0, cur - 1)
        settled = settle_close_now(st, float(bid[last_idx]), float(ask[last_idx]), "SEGMENT_END")
        exit_bar = cur

    settled["sym"] = db["sym"]
    settled["fee_group"] = db["fee_group"]
    settled["day"] = db["day"]
    settled["entry_sec"] = int(db["sec"][i0])
    return settled, exit_bar


def evaluate_closed_loop_paired(
    day_bundles: list[dict[str, Any]],
    precomp_q: dict[str, tuple[np.ndarray, np.ndarray]],
    np_q: FastNumpyQSocket,
    policy_id: str,
    t_max: int,
) -> dict[str, Any]:
    """Evaluate `(policy_id, t_max)` on identical canonical paired OOS anchors (188 entries)."""
    action_counts = {name: 0 for name in ACTION_NAMES}
    # Collect all paired anchors and sort chronologically by `(entry_sec, sym)` matching `evaluate_episodes_policy`
    tasks: list[tuple[int, str, dict[str, Any], int, int]] = []
    for db in day_bundles:
        sec_arr = db["sec"]
        for i0, side0 in db["paired_cands_185"]:
            tasks.append((int(sec_arr[i0]), db["sym"], db, i0, side0))
    tasks.sort(key=lambda x: (x[0], x[1]))

    records: list[dict[str, Any]] = []
    for _esec, _sym, db, i0, side0 in tasks:
        key = f"{db['sym']}:{db['day']}"
        zd_v, zr_v = precomp_q[key]
        settled, _exit_bar = simulate_single_round_from_day(
            db=db,
            i0=i0,
            side0=side0,
            policy_id=policy_id,
            t_max=t_max,
            np_q=np_q,
            z_dir_v=zd_v,
            z_reg_v=zr_v,
            action_counts=action_counts,
        )
        records.append(settled)

    return summarize_sweep_records(records, action_counts)


def evaluate_closed_loop_stream(
    day_bundles: list[dict[str, Any]],
    precomp_q: dict[str, tuple[np.ndarray, np.ndarray]],
    np_q: FastNumpyQSocket,
    policy_id: str,
    t_max: int,
    cooldown_sec: int = 5,
) -> dict[str, Any]:
    """Evaluate `(policy_id, t_max)` on natural continuous sequential per-symbol stream (5s cooldown)."""
    action_counts = {name: 0 for name in ACTION_NAMES}
    all_records: list[dict[str, Any]] = []

    for db in day_bundles:
        key = f"{db['sym']}:{db['day']}"
        zd_v, zr_v = precomp_q[key]
        next_ok_bar = -1
        for i0, side0 in db["strict_cands_185"]:
            if i0 < next_ok_bar:
                continue
            if int(db["v_pos"][i0]) < 0:
                continue
            settled, exit_bar = simulate_single_round_from_day(
                db=db,
                i0=i0,
                side0=side0,
                policy_id=policy_id,
                t_max=t_max,
                np_q=np_q,
                z_dir_v=zd_v,
                z_reg_v=zr_v,
                action_counts=action_counts,
            )
            all_records.append(settled)
            next_ok_bar = exit_bar + cooldown_sec

    all_records.sort(key=lambda r: (r["entry_sec"], r["sym"]))
    return summarize_sweep_records(all_records, action_counts)


# ---------------------------------------------------------------------------
# Pretty Console Tables & Main Entrypoint
# ---------------------------------------------------------------------------

def print_raw_markout_table(decay: dict[str, Any], title: str) -> None:
    print(f"\n{'=' * 116}", flush=True)
    print(
        f"  {title} (entries={decay['entries_included']}, dropped_boundary={decay['dropped_boundary_entries']})",
        flush=True,
    )
    print(f"{'=' * 116}", flush=True)
    hdr = (
        f"{'Group':<8} | {'T(s)':>5} | {'N':>4} | {'Mid(bp)':>8} | {'BBO(bp)':>8} | "
        f"{'Net(bp)':>8} | {'WR_Mid%':>7} | {'WR_Net%':>7} | {'MFE_BBO':>8} | {'MAE_BBO':>8} | {'Liq100x%':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    sections = [("ALL_10", decay["all_10_symbols"])] + [
        (f"Group {g}", decay["by_group"][g]) for g in ("A", "B", "C")
    ]
    for sec_name, curve in sections:
        for h in decay["horizons_sec"]:
            m = curve.get(str(h), {})
            if m.get("n", 0) == 0:
                continue
            print(
                f"{sec_name:<8} | {h:5d} | {m['n']:4d} | {m['gross_mid_mean_bp']:+8.2f} | "
                f"{m['gross_bbo_mean_bp']:+8.2f} | {m['net_mean_bp']:+8.2f} | "
                f"{m['wr_gross_mid_pct']:6.1f}% | {m['wr_net_pct']:6.1f}% | "
                f"{m['mfe_bbo_mean_bp']:+8.2f} | {m['mae_bbo_mean_bp']:+8.2f} | "
                f"{m['liq_100x_arena_pct']:7.2f}%",
                flush=True,
            )
        print("-" * len(hdr), flush=True)


def print_closed_loop_table(
    grid_res: dict[str, dict[str, Any]],
    policies: list[tuple[str, str]],
    title: str,
) -> None:
    print(f"\n{'=' * 132}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * 132}", flush=True)
    hdr = (
        f"{'Policy':<26} | {'T_max':>5} | {'Rnds':>4} | {'WR %':>6} | {'EV(bp)':>7} | "
        f"{'EV($)':>8} | {'TU %':>6} | {'Hold(s)':>7} | {'MFE/MAE ROE%':>14} | "
        f"{'P05($)':>8} | {'MaxDD%':>6} | {'Grp A/B/C EV(bp)':>21}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for pid, plabel in policies:
        for t_max in T_MAX_GRID_SEC:
            r = grid_res[pid][str(t_max)]
            if r.get("rounds", 0) == 0:
                continue
            ga = r["by_group"].get("A", {}).get("ev_bp", float("nan"))
            gb = r["by_group"].get("B", {}).get("ev_bp", float("nan"))
            gc = r["by_group"].get("C", {}).get("ev_bp", float("nan"))
            mfe_mae = f"+{r['mfe_roe_pct']:.1f}/{r['mae_roe_pct']:.1f}"
            g_str = f"{ga:+.2f}/{gb:+.2f}/{gc:+.2f}"
            print(
                f"{plabel:<26} | {t_max:4d}s | {r['rounds']:4d} | {r['win_rate_pct']:5.1f}% | "
                f"{r['ev_bp']:+7.2f} | {r['ev_usdt']:+8.4f} | {r['time_up_pct']:5.1f}% | "
                f"{r['mean_hold_sec']:6.1f}s | {mfe_mae:>14} | "
                f"{r['bootstrap_p05_usdt']:+8.4f} | {r['max_drawdown_pct']:5.2f}% | {g_str:>21}",
                flush=True,
            )
        print("-" * len(hdr), flush=True)


def main() -> None:
    t0 = time.time()

    # Load frozen Layer 2 Q-Socket checkpoint (`microfm_lifecycle_q_v1.pt`)
    q_ckpt = torch.load(DEFAULT_Q_SOCKET_PATH, map_location="cpu", weights_only=False)
    q_cfg = q_ckpt["arch_config"]
    repr_mode = str(q_cfg.get("repr_mode", "h2_penult"))
    q_socket = LifecycleQSocket(
        h2_dim=int(q_cfg["h2_dim"]),
        d_dir=int(q_cfg["d_dir"]),
        d_reg=int(q_cfg["d_reg"]),
        d_hid=int(q_cfg["d_hid"]),
        dropout=float(q_cfg.get("dropout", 0.25)),
        clip_margin=float(q_cfg.get("clip_margin", DEFAULT_CLIP_MARGIN_USDT)),
        base_leverage=float(q_cfg.get("base_leverage", DEFAULT_BASE_LEVERAGE)),
    )
    q_socket.load_state_dict(q_ckpt["state_dict"])
    q_socket.eval()
    for p in q_socket.parameters():
        p.requires_grad_(False)
    np_q = FastNumpyQSocket(q_socket)

    print(
        f"Loaded frozen Q-Socket: {DEFAULT_Q_SOCKET_PATH.name} "
        f"(repr_mode={repr_mode}, params={sum(p.numel() for p in q_socket.parameters()):,})",
        flush=True,
    )

    # Load all 30 OOS symbol-days (`2026-12-25..27` x 10 symbols) in parallel (gentle 10 workers)
    tasks = [(sym, day, repr_mode) for day in OOS_DAYS for sym in SYMBOLS_10]
    with ProcessPoolExecutor(max_workers=10) as ex:
        day_bundles = [r for r in ex.map(_worker_load_oos_day_full, tasks) if r is not None]

    # Precompute Q-Socket `h2` projections once per symbol-day
    precomp_q: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for db in day_bundles:
        key = f"{db['sym']}:{db['day']}"
        precomp_q[key] = np_q.precompute_episode_h2(db["h2_v"])

    n_paired_tot = sum(len(db["paired_cands_185"]) for db in day_bundles)
    n_raw_600_tot = sum(len(db["all_raw_cands_600"]) for db in day_bundles)
    print(
        f"Loaded {len(day_bundles)} OOS symbol-days in {time.time() - t0:.2f}s | "
        f"Canonical OOS paired entries={n_paired_tot} | Raw 1s triggers (>=600s)={n_raw_600_tot}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Part 1: Raw Markout Decay Curve
    # -----------------------------------------------------------------------
    decay_paired_bal = compute_raw_markout_decay(day_bundles, entry_mode="paired_balanced_600")
    decay_paired_avail = compute_raw_markout_decay(day_bundles, entry_mode="paired_all_available")
    decay_all_raw = compute_raw_markout_decay(day_bundles, entry_mode="all_raw_triggers_600")

    print_raw_markout_table(
        decay_paired_bal,
        "PART 1: OOS RAW MARKOUT DECAY CURVE — BALANCED CANONICAL ENTRIES (2026-12-25..27)",
    )

    # -----------------------------------------------------------------------
    # Part 2: Closed-Loop Holding Horizon Sweep (`T_max in {60, 120, 180, 300, 600}`)
    # -----------------------------------------------------------------------
    policies: list[tuple[str, str]] = [
        ("A_static_20_18_10", "(A) Static TP20/SL18/LK10"),
        ("C_q_socket_norm", "(C) Q-Socket (rem/T_max)"),
        ("C_q_socket_norenew", "(C-NoRenew) Q-Socket 1x"),
        ("D_static_40_25_15", "(D) Static TP40/SL25/LK15"),
        ("E_pure_hold_to_tmax", "(Hold) Passive TIME_UP"),
    ]

    stream_results: dict[str, dict[str, Any]] = {pid: {} for pid, _ in policies}
    paired_results: dict[str, dict[str, Any]] = {pid: {} for pid, _ in policies}

    for pid, _plabel in policies:
        for t_max in T_MAX_GRID_SEC:
            stream_results[pid][str(t_max)] = evaluate_closed_loop_stream(
                day_bundles, precomp_q, np_q, policy_id=pid, t_max=t_max, cooldown_sec=5
            )
            paired_results[pid][str(t_max)] = evaluate_closed_loop_paired(
                day_bundles, precomp_q, np_q, policy_id=pid, t_max=t_max
            )

    # Parity verification against `lifecycle_q_eval_results.json` at `T_max = 60`
    parity_check: dict[str, Any] = {"verified": False}
    if REF_EVAL_JSON_PATH.exists():
        ref = json.loads(REF_EVAL_JSON_PATH.read_text(encoding="utf-8"))
        ref_p_a = ref["oos_paired_abc"]["A"]
        ref_p_c = ref["oos_paired_abc"]["C"]
        ref_s_a = ref["oos_stream_abc"]["A"]
        ref_s_c = ref["oos_stream_abc"]["C"]

        got_p_a = paired_results["A_static_20_18_10"]["60"]
        got_p_c = paired_results["C_q_socket_norm"]["60"]
        got_s_a = stream_results["A_static_20_18_10"]["60"]
        got_s_c = stream_results["C_q_socket_norm"]["60"]

        diffs = {
            "paired_A_rounds_diff": got_p_a["rounds"] - ref_p_a["rounds"],
            "paired_A_ev_usdt_diff": round(got_p_a["ev_usdt"] - ref_p_a["ev_usdt"], 6),
            "paired_C_rounds_diff": got_p_c["rounds"] - ref_p_c["rounds"],
            "paired_C_ev_usdt_diff": round(got_p_c["ev_usdt"] - ref_p_c["ev_usdt"], 6),
            "stream_A_rounds_diff": got_s_a["rounds"] - ref_s_a["rounds"],
            "stream_A_ev_usdt_diff": round(got_s_a["ev_usdt"] - ref_s_a["ev_usdt"], 6),
            "stream_C_rounds_diff": got_s_c["rounds"] - ref_s_c["rounds"],
            "stream_C_ev_usdt_diff": round(got_s_c["ev_usdt"] - ref_s_c["ev_usdt"], 6),
        }
        parity_ok = all(abs(v) <= 1e-4 for v in diffs.values())
        parity_check = {"verified": parity_ok, "diffs_at_tmax_60": diffs}
        print(f"\n[T_max=60 Baseline Parity Check vs lifecycle_q_eval_results.json]: {parity_check}", flush=True)

    print_closed_loop_table(
        stream_results,
        policies,
        "PART 2A: CLOSED-LOOP HORIZON SWEEP — CONTINUOUS SEQUENTIAL STREAM (5s Cooldown, $10 @ 100x)",
    )
    print_closed_loop_table(
        paired_results,
        policies,
        "PART 2B: CLOSED-LOOP HORIZON SWEEP — PAIRED IDENTICAL OOS ENTRIES (188 Anchors, $10 @ 100x)",
    )

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "oos_window": {
            "days": list(OOS_DAYS),
            "symbols_10": list(SYMBOLS_10),
            "loaded_symbol_days": len(day_bundles),
            "fee_schedule_per_side_bp": {
                "Group_A_BTC_ETH_SOL": 1.50,
                "Group_B_SUI_HYPE_ZEC": 2.00,
                "Group_C_RWA_NVDA_TSLA_MSTR_MU": 0.65,
            },
            "clip_margin_usdt": DEFAULT_CLIP_MARGIN_USDT,
            "base_leverage": DEFAULT_BASE_LEVERAGE,
            "starting_bankroll_usdt": STARTING_BANKROLL_USDT,
            "backbone_ckpt": str(DEFAULT_BACKBONE_PATH),
            "q_socket_ckpt": str(DEFAULT_Q_SOCKET_PATH),
            "q_socket_repr_mode": repr_mode,
        },
        "parity_check_tmax_60": parity_check,
        "part1_raw_markout_decay": {
            "primary_paired_balanced_600s": decay_paired_bal,
            "paired_all_188_available": decay_paired_avail,
            "all_raw_1s_triggers_balanced_600s": decay_all_raw,
        },
        "part2_closed_loop_sweep": {
            "t_max_grid_sec": list(T_MAX_GRID_SEC),
            "policy_definitions": {
                "A_static_20_18_10": "Static Current: TP +20% / SL -18% / LOCK +10% (25% peak giveback ratchet), expiry TIME_UP",
                "C_q_socket_norm": "Layer 2 Q-Socket (microfm_lifecycle_q_v1.pt): remaining_sec / T_max normalized, full 5-action with proportional COMBO renewal window (rem/T_max <= 1/3) & -18% circuit breaker",
                "C_q_socket_norenew": "Layer 2 Q-Socket Single-Shot No-Renew: remaining_sec / T_max normalized, no COMBO add-stack or timer renewal ({HOLD, CLOSE, LOCK} up to T_max) & -18% circuit breaker",
                "D_static_40_25_15": "Static Relaxed: TP +40% / SL -25% / LOCK +15% (25% peak giveback ratchet), expiry TIME_UP",
                "E_pure_hold_to_tmax": "Pure Passive Hold-to-Expiry: hold 1x $10 @ 100x clip until T_max TIME_UP (only Arena +100% TARGET_HIT / -100% LIQUIDATED bounds)",
            },
            "continuous_stream_5s_cooldown": stream_results,
            "paired_identical_188_entries": paired_results,
        },
    }
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full horizon sweep JSON -> {OUT_JSON_PATH} ({time.time() - t0:.2f}s)", flush=True)

    loop_metrics_file = os.environ.get("LOOP_EXP_METRICS_FILE")
    if loop_metrics_file:
        p1 = decay_paired_bal["all_10_symbols"]
        s_a = stream_results["A_static_20_18_10"]
        s_c = stream_results["C_q_socket_norm"]
        s_cnr = stream_results["C_q_socket_norenew"]
        s_d = stream_results["D_static_40_25_15"]
        loop_summary = {
            "parity_tmax60_ok": int(bool(parity_check.get("verified", False))),
            "raw_entries_n": decay_paired_bal["entries_included"],
            "raw_mid_15s_bp": p1["15"]["gross_mid_mean_bp"],
            "raw_mid_60s_bp": p1["60"]["gross_mid_mean_bp"],
            "raw_mid_180s_bp": p1["180"]["gross_mid_mean_bp"],
            "raw_mid_300s_bp": p1["300"]["gross_mid_mean_bp"],
            "raw_mid_600s_bp": p1["600"]["gross_mid_mean_bp"],
            "raw_net_15s_bp": p1["15"]["net_mean_bp"],
            "raw_net_60s_bp": p1["60"]["net_mean_bp"],
            "raw_net_180s_bp": p1["180"]["net_mean_bp"],
            "raw_net_300s_bp": p1["300"]["net_mean_bp"],
            "raw_net_600s_bp": p1["600"]["net_mean_bp"],
            "stream_A_60s_ev_bp": s_a["60"]["ev_bp"],
            "stream_A_300s_ev_bp": s_a["300"]["ev_bp"],
            "stream_A_600s_ev_bp": s_a["600"]["ev_bp"],
            "stream_C_60s_ev_bp": s_c["60"]["ev_bp"],
            "stream_C_300s_ev_bp": s_c["300"]["ev_bp"],
            "stream_C_600s_ev_bp": s_c["600"]["ev_bp"],
            "stream_Cnr_60s_ev_bp": s_cnr["60"]["ev_bp"],
            "stream_Cnr_300s_ev_bp": s_cnr["300"]["ev_bp"],
            "stream_Cnr_600s_ev_bp": s_cnr["600"]["ev_bp"],
            "stream_D_60s_ev_bp": s_d["60"]["ev_bp"],
            "stream_D_300s_ev_bp": s_d["300"]["ev_bp"],
            "stream_D_600s_ev_bp": s_d["600"]["ev_bp"],
        }
        Path(loop_metrics_file).write_text(json.dumps(loop_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
