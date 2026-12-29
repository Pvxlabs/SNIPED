#!/usr/bin/env python3
"""Layer 2: SNIPED Lifecycle Q-Value Socket — Plug-and-Play Millisecond Inference Module.

Operates on top of the completely frozen `MicroFMSnipedV4R2` (`microfm_sniped_v4_r2.pt`)
backbone representation `h_2(t)` concatenated with the 9 dimensionless SNIPED position
lifecycle state features:

    s_t = [
        h_2(t),             # Frozen MicroFMSnipedV4R2 hidden representation (128d or 64d)
        side,               # +1.0 (LONG) or -1.0 (SHORT)
        unrealized_roe,     # Current net unrealized ROE before exit fee (roe_pct / 100.0)
        mfe_roe,            # Maximum favorable excursion ROE (mfe_roe_pct / 100.0)
        mae_roe,            # Maximum adverse excursion ROE (mae_roe_pct / 100.0)
        mfe_giveback,       # max(0.0, mfe_roe - unrealized_roe)
        remaining_sec / 60, # Remaining 60s countdown fraction in [0, 1]
        stacks / 5,         # Active COMBO shots fraction in [0.2, 1.0] (max 5 shots)
        fee_bp / 2,         # Exact Bitget per-side taker fee (bp) / 2.0 (A:0.75, B:1.0, C:0.325)
        spread_bp / 5,      # Real-time BBO spread (bp) / 5.0
    ]

Outputs 5-action expected round-settlement Net PnL Q-values (in USDT, $10 clip @ 100x):
    0: HOLD        — Keep holding current position (no wire order)
    1: CLOSE       — Immediately market-close at real BBO and settle round
    2: RENEW_SHOT  — Fire same-direction COMBO shot (up to 5 stacks) & reset 60s timer
    3: LOCK        — Arm SNIPED 25% trailing peak giveback ratchet (once per round, in profit)
    4: FLIP        — Close at real BBO and reverse 1.0x into opposite side & reset 60s timer

Supports `OMP_NUM_THREADS=1` single-core sub-millisecond inference and direct integration
with `sniped_agent_sdk.TickContext` / `run_microfm_agent.py`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Enforce single-threaded CPU execution when used as an inference module unless overridden.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR / ".pydeps") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / ".pydeps"))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if "/home/pvxlabs/dev/SNIPED/packages/agent-sdk" not in sys.path:
    sys.path.insert(0, "/home/pvxlabs/dev/SNIPED/packages/agent-sdk")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from train_v4_r2_sniped import MicroFMSnipedV4R2, SEQ_LEN  # noqa: E402

# `train_v4_r2_sniped` sets `torch.set_num_threads(16)` at import time; restore single-thread inference.
if os.environ.get("OMP_NUM_THREADS", "1") == "1":
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

DEFAULT_BACKBONE_PATH = BASE_DIR / "microfm_sniped_v4_r2.pt"
DEFAULT_Q_SOCKET_PATH = BASE_DIR / "microfm_lifecycle_q_v1.pt"

ACTION_HOLD = 0
ACTION_CLOSE = 1
ACTION_RENEW_SHOT = 2
ACTION_LOCK = 3
ACTION_FLIP = 4

ACTION_NAMES: tuple[str, ...] = ("HOLD", "CLOSE", "RENEW_SHOT", "LOCK", "FLIP")
NUM_ACTIONS = 5
LIFECYCLE_SCALAR_DIM = 9

# Exact Bitget per-side taker fee in basis points (matching sniped-arena/src/types.rs).
GROUP_A_BASES = {"BTC", "ETH", "SOL"}
GROUP_C_BASES = {
    "NVDA", "TSLA", "MSTR", "MU", "SKHY", "SKHYNIX", "ANT",
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "COIN", "SPY", "QQQ", "GLD",
}

MIN_RENEW_ELAPSED_SEC = 40.0  # Equivalent to remaining_sec <= 20.0 (Markov in s_t)
MAX_COMBO_STACKS = 5
DEFAULT_CLIP_MARGIN_USDT = 10.0
DEFAULT_BASE_LEVERAGE = 100.0


def resolve_fee_group_and_bp(symbol: str) -> tuple[str, float]:
    """Return `(fee_group, per_side_fee_bp)` for any SNIPED symbol (`BTC` or `BTC-USDT`)."""
    base = symbol.strip().upper().split("-")[0]
    if base in GROUP_A_BASES:
        return "A", 1.50
    if base in GROUP_C_BASES:
        return "C", 0.65
    return "B", 2.00


def freeze_backbone(backbone: MicroFMSnipedV4R2) -> MicroFMSnipedV4R2:
    """Ensure every parameter in `MicroFMSnipedV4R2` is frozen and in deterministic eval mode."""
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone


@torch.no_grad()
def extract_backbone_h2(
    backbone: MicroFMSnipedV4R2,
    xf: torch.Tensor,
    xs: torch.Tensor,
    repr_mode: str = "h2_film",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen `h_2(t)` representation, 3-class logits, and softmax probs.

    Args:
        backbone: Frozen `MicroFMSnipedV4R2` instance in `.eval()` mode.
        xf: Scaled fast microstructure window tensor of shape `(B, 32, 24)`.
        xs: Scaled slow regime vector tensor of shape `(B, 6)`.
        repr_mode:
            - `'h2_film'` (128d): FiLM-modulated Layer-2 CT-GatedSSM hidden state `h_mod`
              immediately preceding `taker_head`.
            - `'h2_penult'` (64d): Penultimate hidden state `taker_head[:3]([h_mod, xs])`
              immediately preceding the final `Linear(64, 3)` readout.
            - `'h2_raw'` (128d): Unmodulated Layer-2 CT-GatedSSM hidden state `h_2`.

    Returns:
        `(h2_t, logits, probs)` where `logits` and `probs` have shape `(B, 3)` (`[HOLD, LONG, SHORT]`).
    """
    z = backbone.sv_adapter(xf)
    h1 = backbone.layer1(z, dt=1.0)
    m1 = F.gelu(backbone.inter_proj(h1))
    h2_raw = backbone.layer2(m1, dt=1.0)[:, -1, :]
    gb = backbone.slow_film(xs)
    gamma, beta = gb[:, :128], gb[:, 128:]
    h2_film = h2_raw * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
    cat_in = torch.cat([h2_film, xs], dim=-1)
    h_penult = backbone.taker_head[2](backbone.taker_head[1](backbone.taker_head[0](cat_in)))
    logits = backbone.taker_head[4](h_penult)
    probs = torch.softmax(logits, dim=-1)

    if repr_mode == "h2_film":
        h2_out = h2_film
    elif repr_mode == "h2_penult":
        h2_out = h_penult
    elif repr_mode == "h2_raw":
        h2_out = h2_raw
    else:
        raise ValueError(f"Unsupported repr_mode={repr_mode!r}")
    return h2_out, logits, probs


def build_lifecycle_state(
    h2: np.ndarray,
    *,
    side: float | str,
    unrealized_roe_pct: float,
    mfe_roe_pct: float,
    mae_roe_pct: float,
    remaining_sec: float,
    stacks: int | float,
    fee_bp: float,
    spread_bp: float,
) -> np.ndarray:
    """Assemble exact 1D float32 lifecycle state vector `s_t`.

    Formula:
        s_t = [h_2(t), side, unrealized_roe, mfe_roe, mae_roe, mfe_giveback,
               remaining_sec/60, stacks/5, fee_bp/2, spread_bp/5]
    where ROE terms are dimensionless ratios (`roe_pct / 100.0`).
    """
    if isinstance(side, str):
        side_val = 1.0 if side.upper() == "LONG" else -1.0
    else:
        side_val = 1.0 if float(side) >= 0.0 else -1.0

    u_roe = float(np.clip(unrealized_roe_pct / 100.0, -1.2, 2.0))
    mfe_roe = float(np.clip(max(0.0, mfe_roe_pct, unrealized_roe_pct) / 100.0, 0.0, 2.0))
    mae_roe = float(np.clip(min(0.0, mae_roe_pct, unrealized_roe_pct) / 100.0, -1.2, 0.0))
    giveback = float(np.clip(max(0.0, mfe_roe - u_roe), 0.0, 2.0))
    rem_norm = float(np.clip(remaining_sec / 60.0, 0.0, 1.0))
    stk_norm = float(np.clip(float(stacks) / 5.0, 0.2, 1.0))
    fee_norm = float(np.clip(fee_bp / 2.0, 0.0, 2.5))
    spr_norm = float(np.clip(spread_bp / 5.0, 0.0, 2.5))

    h2_1d = np.asarray(h2, dtype=np.float32).reshape(-1)
    out = np.empty(h2_1d.shape[0] + LIFECYCLE_SCALAR_DIM, dtype=np.float32)
    out[: h2_1d.shape[0]] = h2_1d
    out[h2_1d.shape[0] :] = (
        side_val,
        u_roe,
        mfe_roe,
        mae_roe,
        giveback,
        rem_norm,
        stk_norm,
        fee_norm,
        spr_norm,
    )
    return out


def is_net_ratchet_profitable(unrealized_roe_pct: float, fee_bp: float, buffer_roe_pct: float = 2.0) -> bool:
    """Check `0.75 * gross_upnl >= entry_fee + exit_fee + buffer` so SNIPED's 25% TRAIL_LOCK floor is net-positive.

    In SNIPED Arena (`engine.rs`), `unrealized_roe_pct` already deducts `entry_fee` (`roe_pct = (upnl - entry_fee)/M * 100`),
    while `close_fee_roe_pct = fee_bp * 0.01 * 100 = fee_bp` (at 100x base leverage).
    Gross `upnl_roe_pct = unrealized_roe_pct + fee_bp`, and `rt_fee_roe_pct = 2.0 * fee_bp`.
    Requiring `0.75 * upnl_roe_pct >= rt_fee_roe_pct + buffer_roe_pct` guarantees `TRAIL_LOCK` never locks in a fee loss!
    """
    upnl_roe_pct = float(unrealized_roe_pct) + float(fee_bp)
    rt_fee_roe_pct = 2.0 * float(fee_bp)
    return (0.75 * upnl_roe_pct) >= (rt_fee_roe_pct + buffer_roe_pct)


def compute_valid_action_mask(
    *,
    stacks: int,
    remaining_sec: float,
    lock_ready: bool,
    flip_ready: bool,
    upnl_positive: bool,
    unrealized_roe_pct: float | None = None,
    fee_bp: float = 1.5,
    max_stacks: int = MAX_COMBO_STACKS,
    min_renew_elapsed_sec: float = MIN_RENEW_ELAPSED_SEC,
) -> np.ndarray:
    """Return 5-element boolean legality mask for `[HOLD, CLOSE, RENEW_SHOT, LOCK, FLIP]`."""
    if unrealized_roe_pct is not None:
        net_floor_ok = bool(upnl_positive) and is_net_ratchet_profitable(unrealized_roe_pct, fee_bp, buffer_roe_pct=2.0)
        renew_profit_ok = bool(upnl_positive) and (float(unrealized_roe_pct) > float(fee_bp) + 1.0)
    else:
        net_floor_ok = bool(upnl_positive)
        renew_profit_ok = bool(upnl_positive)

    can_hold = remaining_sec > 0.0
    can_close = True
    can_renew = (
        int(stacks) < int(max_stacks)
        and renew_profit_ok
        and remaining_sec <= (60.0 - min_renew_elapsed_sec + 1e-6)
        and remaining_sec > 0.0
    )
    can_lock = bool(lock_ready) and net_floor_ok and remaining_sec > 1.0
    can_flip = bool(flip_ready) and remaining_sec > 0.0
    return np.array([can_hold, can_close, can_renew, can_lock, can_flip], dtype=np.bool_)


class LifecycleQSocket(nn.Module):
    """Lightweight (4,075 params for 128d `h2_film`) Side-Aligned CLOSE-Anchored Q-Value Socket.

    Architecture:
      1. Analytic Close-Value Anchor `Q_close(s_t)` computed directly from
         `(unrealized_roe, stacks, fee_bp)` inside `s_t` (zero future leakage), anchoring
         action `CLOSE` identically (`adv[CLOSE] == 0`) with zero masked-action mean crosstalk.
      2. Scale-Regularized Side-Aligned Microstructure Bottleneck (no internal LayerNorm so
         decoupled AdamW weight decay provides exact ridge shrinkage on 128d `h_2`, while biases
         remain unpenalized for unbiased conditional expectation):
         - `z_dir = side * tanh(Linear(h2_dim -> d_dir, bias=False)(h_2))` aligns signed
           orderflow & BBO channels with held position direction (`+1` LONG / `-1` SHORT).
         - `z_reg = GELU(Linear(h2_dim -> d_reg, bias=True)(h_2))` extracts unsigned volatility,
           spread regime, and liquidity exhaustion features.
      3. Per-Margin Advantage Readout:
         - Fuses `[z_dir, z_reg, lifecycle_scalars(9)]` -> `Linear -> GELU -> Dropout`
         - Predicts dimensionless incremental ROE `adv_roe(s_t, a)` over immediate `CLOSE`,
           returning `Q(s_t, a) = Q_close(s_t) + init_margin * adv_roe(s_t, a)` in USDT.
    """

    def __init__(
        self,
        h2_dim: int = 128,
        d_dir: int = 12,
        d_reg: int = 12,
        d_hid: int = 24,
        dropout: float = 0.25,
        clip_margin: float = DEFAULT_CLIP_MARGIN_USDT,
        base_leverage: float = DEFAULT_BASE_LEVERAGE,
    ) -> None:
        super().__init__()
        self.h2_dim = int(h2_dim)
        self.d_dir = int(d_dir)
        self.d_reg = int(d_reg)
        self.d_hid = int(d_hid)
        self.clip_margin = float(clip_margin)
        self.base_leverage = float(base_leverage)

        self.proj_dir = nn.Linear(self.h2_dim, self.d_dir, bias=False)
        self.proj_reg = nn.Linear(self.h2_dim, self.d_reg, bias=True)

        fusion_dim = self.d_dir + self.d_reg + LIFECYCLE_SCALAR_DIM
        self.fc1 = nn.Linear(fusion_dim, self.d_hid)
        self.drop = nn.Dropout(dropout)

        self.adv_head = nn.Linear(self.d_hid, NUM_ACTIONS)
        self.lc_skip = nn.Linear(LIFECYCLE_SCALAR_DIM, NUM_ACTIONS)
        self.register_buffer(
            "non_close_mask",
            torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        )

    def analytic_close_anchor(self, lc: torch.Tensor) -> torch.Tensor:
        """Compute exact immediate-CLOSE net USDT PnL baseline from `s_t` lifecycle scalars."""
        u_roe = lc[..., 1:2]
        stacks = lc[..., 6:7] * 5.0
        fee_bp = lc[..., 7:8] * 2.0
        init_margin = self.clip_margin * stacks
        notional = init_margin * self.base_leverage
        net_before_exit_fee = u_roe * init_margin
        exit_fee_usdt = notional * (fee_bp * 1e-4)
        return net_before_exit_fee - exit_fee_usdt

    def precompute_h2_embeddings(self, h2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute `(z_dir_raw, z_reg)` on `(N, h2_dim)` for fast rollout evaluation."""
        z_dir_raw = torch.tanh(self.proj_dir(h2))
        z_reg = F.gelu(self.proj_reg(h2))
        return z_dir_raw, z_reg

    def forward_from_precomputed(
        self,
        z_dir_raw: torch.Tensor,
        z_reg: torch.Tensor,
        lc: torch.Tensor,
    ) -> torch.Tensor:
        side = lc[..., 0:1]
        stacks = lc[..., 6:7] * 5.0
        init_margin = self.clip_margin * stacks
        z_dir = side * z_dir_raw
        u = torch.cat([z_dir, z_reg, lc], dim=-1)
        hid = self.drop(F.gelu(self.fc1(u)))
        raw_adv = self.adv_head(hid) + self.lc_skip(lc)
        adv_roe = raw_adv * self.non_close_mask
        q_anchor = self.analytic_close_anchor(lc)
        return q_anchor + init_margin * adv_roe

    def forward(self, s_t: torch.Tensor) -> torch.Tensor:
        """Predict 5-action round-settlement Q-values `(..., 5)` in USDT from `s_t`."""
        h2 = s_t[..., : self.h2_dim]
        lc = s_t[..., self.h2_dim :]
        z_dir_raw, z_reg = self.precompute_h2_embeddings(h2)
        return self.forward_from_precomputed(z_dir_raw, z_reg, lc)


def extract_bars_fast_slow_window(
    bars: list[Any],
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, float, bool] | None:
    """Extract causal `(fast_window[seq_len, 24], slow[6], spread_bp, bbo_live)` from SDK `Bar` list.

    Bit-exact match with `run_microfm_agent.py` `_infer` feature construction.
    """
    m = len(bars)
    if m < max(seq_len + 2, 65):
        return None
    # Slice at most last 305 bars to guarantee sub-millisecond O(1) runtime
    if m > 305:
        bars = bars[-305:]
        m = len(bars)

    c = np.array([float(b.close) for b in bars], dtype=np.float64)
    o = np.array([float(b.open) for b in bars], dtype=np.float64)
    h = np.array([float(b.high) for b in bars], dtype=np.float64)
    l = np.array([float(b.low) for b in bars], dtype=np.float64)
    v = np.array([float(b.volume) for b in bars], dtype=np.float64)
    fl = np.array([float(b.flow) for b in bars], dtype=np.float64)

    bid = np.array([float(getattr(b, "bid", 0.0) or 0.0) for b in bars], dtype=np.float64)
    ask = np.array([float(getattr(b, "ask", 0.0) or 0.0) for b in bars], dtype=np.float64)
    bsz = np.array([float(getattr(b, "bid_qty", 0.0) or 0.0) for b in bars], dtype=np.float64)
    asz = np.array([float(getattr(b, "ask_qty", 0.0) or 0.0) for b in bars], dtype=np.float64)

    eps = 1e-9
    lcs = np.log(np.maximum(c, eps))
    vls = np.log1p(np.maximum(v, 0.0))

    has_bbo = (bid > 0.0) & (ask >= bid) & ((bsz + asz) > 0.0)
    bbo_live = bool(has_bbo[-1])
    tot_sz = np.maximum(bsz + asz, eps)
    bi_real = (bsz - asz) / tot_sz
    micro_px = (bid * asz + ask * bsz) / tot_sz
    mb_real = (micro_px - c) / np.maximum(c, eps) * 1e4
    spb_real = (ask - bid) / np.maximum(c, eps) * 1e4

    bi_proxy = np.clip(fl, -1.0, 1.0)
    spb_proxy = np.clip((h - l) / np.maximum(c, eps) * 1e4, 0.5, 5.0)
    mb_proxy = bi_proxy * 0.5 * spb_proxy

    bi = np.where(has_bbo, bi_real, bi_proxy)
    spb = np.where(has_bbo, spb_real, spb_proxy)
    mb = np.where(has_bbo, mb_real, mb_proxy)

    r1 = np.zeros(m); r1[1:] = (lcs[1:] - lcs[:-1]) * 1e4
    r3 = np.zeros(m); r3[3:] = (lcs[3:] - lcs[:-3]) * 1e4
    r10 = np.zeros(m); r10[10:] = (lcs[10:] - lcs[:-10]) * 1e4
    r30 = np.zeros(m); r30[30:] = (lcs[30:] - lcs[:-30]) * 1e4
    r60 = np.zeros(m); r60[60:] = (lcs[60:] - lcs[:-60]) * 1e4

    body = (c - o) / np.maximum(c, eps) * 1e4
    rng = (h - l) / np.maximum(c, eps) * 1e4
    uwick = (h - np.maximum(o, c)) / np.maximum(c, eps) * 1e4
    lwick = (np.minimum(o, c) - l) / np.maximum(c, eps) * 1e4
    wick_imb = (lwick - uwick) / np.maximum(rng, 0.1)

    cs_r = np.cumsum(r1); cs_r2 = np.cumsum(r1 * r1)
    cs_vl = np.cumsum(vls); cs_vl2 = np.cumsum(vls * vls)
    cs_fl = np.cumsum(fl); cs_bi = np.cumsum(bi)

    idx_arr = np.arange(1, m + 1, dtype=np.float64)

    def rmean(csum: np.ndarray, w: int) -> np.ndarray:
        s = csum.copy()
        if m > w:
            s[w:] -= csum[:-w]
        return s / np.minimum(idx_arr, w)

    def rstd(csum: np.ndarray, csum2: np.ndarray, w: int) -> np.ndarray:
        mu = rmean(csum, w)
        mu2 = rmean(csum2, w)
        return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    vol15 = rstd(cs_r, cs_r2, 15)
    vol60 = rstd(cs_r, cs_r2, 60)
    vol300 = rstd(cs_r, cs_r2, min(300, m))
    v_z = (vls - rmean(cs_vl, 60)) / np.maximum(rstd(cs_vl, cs_vl2, 60), 0.1)
    fl5 = rmean(cs_fl, 5); fl15 = rmean(cs_fl, 15)
    bi5 = rmean(cs_bi, 5); bi_diff = bi - bi5
    bbo_div = bi - fl

    pv = np.cumsum(c * np.maximum(v, 1e-6))
    vv = np.cumsum(np.maximum(v, 1e-6))
    pv60 = pv.copy(); vv60 = vv.copy()
    if m > 60:
        pv60[60:] -= pv[:-60]
        vv60[60:] -= vv[:-60]
    vwap60 = pv60 / np.maximum(vv60, eps)
    vwap_diff = (c - vwap60) / np.maximum(vwap60, eps) * 1e4

    # Only need pos60 over the last seq_len steps and pos300 at the final step!
    start_w = m - seq_len
    h60_win = np.empty(seq_len, dtype=np.float64)
    l60_win = np.empty(seq_len, dtype=np.float64)
    for k in range(seq_len):
        i = start_w + k
        a = 0 if i < 59 else i - 59
        h60_win[k] = h[a : i + 1].max()
        l60_win[k] = l[a : i + 1].min()
    pos60_win = (c[start_w:] - l60_win) / np.maximum(h60_win - l60_win, 1e-6)

    a300 = 0 if (m - 1) < 299 else (m - 300)
    h300_last = float(h[a300:].max())
    l300_last = float(l[a300:].min())
    pos300_last = (c[-1] - l300_last) / max(h300_last - l300_last, 1e-6)

    up = np.maximum(r1, 0.0); dn = np.maximum(-r1, 0.0)
    au = rmean(np.cumsum(up), 14); ad = rmean(np.cumsum(dn), 14)
    rsi14 = (100.0 * au / np.maximum(au + ad, 1e-6) - 50.0) / 50.0

    sl = slice(start_w, m)
    fast_win = np.empty((seq_len, 24), dtype=np.float32)
    fast_win[:, 0] = r1[sl]; fast_win[:, 1] = r3[sl]; fast_win[:, 2] = r10[sl]
    fast_win[:, 3] = r30[sl]; fast_win[:, 4] = r60[sl]
    fast_win[:, 5] = body[sl]; fast_win[:, 6] = rng[sl]; fast_win[:, 7] = wick_imb[sl]
    fast_win[:, 8] = v_z[sl]; fast_win[:, 9] = fl[sl]; fast_win[:, 10] = fl5[sl]
    fast_win[:, 11] = fl15[sl]; fast_win[:, 12] = (fl5 - fl15)[sl]
    fast_win[:, 13] = (fl * vls)[sl]; fast_win[:, 14] = vwap_diff[sl]
    fast_win[:, 15] = vol15[sl]; fast_win[:, 16] = rsi14[sl]; fast_win[:, 17] = pos60_win
    fast_win[:, 18] = bi[sl]; fast_win[:, 19] = bi5[sl]; fast_win[:, 20] = bi_diff[sl]
    fast_win[:, 21] = mb[sl]; fast_win[:, 22] = spb[sl]; fast_win[:, 23] = bbo_div[sl]

    r300 = (lcs[-1] - lcs[max(0, m - 301)]) * 1e4
    slow = np.array(
        [
            vol60[-1],
            vol300[-1],
            vol15[-1] / max(vol300[-1], 0.5),
            r300,
            pos60_win[-1],
            pos300_last,
        ],
        dtype=np.float32,
    )
    spread_bp_now = float(spb[-1]) if (bid[-1] > 0 and ask[-1] >= bid[-1]) else float(spb_proxy[-1])
    return fast_win, slow, spread_bp_now, bbo_live


@dataclass(frozen=True)
class LifecycleQDecision:
    """Structured decision output of `LifecycleQPolicy`."""

    action_idx: int
    lifecycle_action: str  # HOLD | CLOSE | RENEW_SHOT | LOCK | FLIP
    arena_wire_action: str | None  # None | CLOSE | LONG | SHORT | LOCK | FLIP
    q_values: dict[str, float]
    valid_actions: tuple[str, ...]
    q_best: float
    q_close: float
    q_hold: float
    q_advantage_vs_close: float
    confidence: float
    reason: str
    probs_backbone: tuple[float, float, float]
    latency_ms: float

    def to_sdk_decision(self) -> Any:
        """Convert directly into `sniped_agent_sdk.ActionDecision | None` (`None` == `HOLD`)."""
        if self.arena_wire_action is None:
            return None
        import sniped_agent_sdk as sdk

        return sdk.ActionDecision(
            action=self.arena_wire_action,
            confidence=self.confidence,
            reason=self.reason[:110],
        )


@dataclass
class _TrackedRoundExcursion:
    round_id: str
    side: str
    mfe_roe_pct: float = 0.0
    mae_roe_pct: float = 0.0


class LifecycleQPolicy:
    """Plug-and-play Layer 2 SNIPED Lifecycle Q-Value Policy (`OMP_NUM_THREADS=1`)."""

    def __init__(
        self,
        q_socket_path: Path | str = DEFAULT_Q_SOCKET_PATH,
        backbone_path: Path | str = DEFAULT_BACKBONE_PATH,
        *,
        shared_bundle: Any | None = None,
        enforce_single_thread: bool = True,
        hard_sl_roe_pct: float | None = -18.0,
    ) -> None:
        if enforce_single_thread:
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass

        self.q_socket_path = Path(q_socket_path)
        self.backbone_path = Path(backbone_path)
        self.hard_sl_roe_pct = hard_sl_roe_pct

        if shared_bundle is not None:
            self.backbone = freeze_backbone(shared_bundle.model)
            self.f_med = np.asarray(shared_bundle.f_med, dtype=np.float32)
            self.f_iqr = np.asarray(shared_bundle.f_iqr, dtype=np.float32)
            self.s_med = np.asarray(shared_bundle.s_med, dtype=np.float32)
            self.s_iqr = np.asarray(shared_bundle.s_iqr, dtype=np.float32)
            self.seq_len = int(shared_bundle.seq_len)
        else:
            b_ckpt = torch.load(self.backbone_path, map_location="cpu", weights_only=False)
            backbone = MicroFMSnipedV4R2(load_v04_weights=False)
            backbone.load_state_dict(b_ckpt["state_dict"])
            self.backbone = freeze_backbone(backbone)
            self.f_med = np.asarray(b_ckpt["f_med"], dtype=np.float32)
            self.f_iqr = np.asarray(b_ckpt["f_iqr"], dtype=np.float32)
            self.s_med = np.asarray(b_ckpt["s_med"], dtype=np.float32)
            self.s_iqr = np.asarray(b_ckpt["s_iqr"], dtype=np.float32)
            self.seq_len = int(b_ckpt.get("seq_len", SEQ_LEN))

        q_ckpt = torch.load(self.q_socket_path, map_location="cpu", weights_only=False)
        cfg = q_ckpt["arch_config"]
        self.repr_mode: str = str(cfg.get("repr_mode", "h2_film"))
        self.min_renew_elapsed_sec: float = float(
            cfg.get("min_renew_elapsed_sec", MIN_RENEW_ELAPSED_SEC)
        )
        self.socket = LifecycleQSocket(
            h2_dim=int(cfg["h2_dim"]),
            d_dir=int(cfg["d_dir"]),
            d_reg=int(cfg["d_reg"]),
            d_hid=int(cfg["d_hid"]),
            dropout=float(cfg.get("dropout", 0.15)),
            clip_margin=float(cfg.get("clip_margin", DEFAULT_CLIP_MARGIN_USDT)),
            base_leverage=float(cfg.get("base_leverage", DEFAULT_BASE_LEVERAGE)),
        )
        self.socket.load_state_dict(q_ckpt["state_dict"])
        self.socket.eval()
        for p in self.socket.parameters():
            p.requires_grad_(False)

        self._trackers: dict[str, _TrackedRoundExcursion] = {}

    @torch.no_grad()
    def decide_from_h2(
        self,
        h2: np.ndarray,
        *,
        side: str,
        unrealized_roe_pct: float,
        mfe_roe_pct: float,
        mae_roe_pct: float,
        remaining_sec: float,
        stacks: int,
        fee_bp: float,
        spread_bp: float,
        lock_ready: bool = True,
        flip_ready: bool = True,
        upnl_positive: bool | None = None,
        max_stacks: int = MAX_COMBO_STACKS,
        probs_backbone: tuple[float, float, float] = (0.0, 0.0, 0.0),
        t0_ns: int | None = None,
    ) -> LifecycleQDecision:
        """Pure Q-Socket decision (`< 0.1 ms`) given pre-extracted frozen `h_2(t)`."""
        start_ns = time.perf_counter_ns() if t0_ns is None else t0_ns
        side_up = side.strip().upper()
        if side_up not in ("LONG", "SHORT"):
            raise ValueError(f"Expected active side LONG or SHORT, got {side!r}")

        # Optional tail-risk flash-crash circuit breaker parity with Arena SL guard
        entry_fee_roe_pct = fee_bp * 1e-4 * DEFAULT_BASE_LEVERAGE * 100.0
        if upnl_positive is None:
            upnl_positive = (unrealized_roe_pct + entry_fee_roe_pct) > 1e-6

        s_t = build_lifecycle_state(
            h2,
            side=side_up,
            unrealized_roe_pct=unrealized_roe_pct,
            mfe_roe_pct=mfe_roe_pct,
            mae_roe_pct=mae_roe_pct,
            remaining_sec=remaining_sec,
            stacks=stacks,
            fee_bp=fee_bp,
            spread_bp=spread_bp,
        )
        valid_mask = compute_valid_action_mask(
            stacks=stacks,
            remaining_sec=remaining_sec,
            lock_ready=lock_ready,
            flip_ready=flip_ready,
            upnl_positive=bool(upnl_positive),
            unrealized_roe_pct=unrealized_roe_pct,
            fee_bp=fee_bp,
            max_stacks=max_stacks,
            min_renew_elapsed_sec=self.min_renew_elapsed_sec,
        )

        q_tensor = self.socket(torch.from_numpy(s_t[None, :]))[0]
        q_raw = q_tensor.numpy().astype(np.float64)

        if self.hard_sl_roe_pct is not None and unrealized_roe_pct <= self.hard_sl_roe_pct:
            best_idx = ACTION_CLOSE
            tag_prefix = "L2_Q_BREAKER"
        else:
            q_masked = np.where(valid_mask, q_raw, -1e9)
            best_idx = int(np.argmax(q_masked))
            tag_prefix = "L2_Q_SOCKET"

        lifecycle_act = ACTION_NAMES[best_idx]
        if best_idx == ACTION_HOLD:
            wire_act = None
        elif best_idx == ACTION_RENEW_SHOT:
            wire_act = side_up
        else:
            wire_act = lifecycle_act

        q_dict = {name: round(float(q_raw[i]), 4) for i, name in enumerate(ACTION_NAMES)}
        q_best = float(q_raw[best_idx])
        q_close = float(q_raw[ACTION_CLOSE])
        q_hold = float(q_raw[ACTION_HOLD])
        q_adv = q_best - q_close

        # Calibrated confidence from softmax temperature over valid Q-values (0.20 USDT scale)
        valid_qs = q_raw[valid_mask]
        q_shift = (valid_qs - valid_qs.max()) / 0.20
        exp_q = np.exp(np.clip(q_shift, -30.0, 0.0))
        best_pos = int(np.sum(valid_mask[:best_idx]))
        conf = float(exp_q[best_pos] / max(exp_q.sum(), 1e-9)) if valid_mask[best_idx] else 0.95
        conf = float(np.clip(0.50 + 0.49 * conf, 0.50, 0.99))

        latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
        reason = (
            f"{tag_prefix}/{lifecycle_act} Q={q_best:+.3f}U dClose={q_adv:+.3f}U "
            f"roe={unrealized_roe_pct:+.1f}% mfe={mfe_roe_pct:+.1f}% rem={remaining_sec:.0f}s x{stacks}"
        )
        return LifecycleQDecision(
            action_idx=best_idx,
            lifecycle_action=lifecycle_act,
            arena_wire_action=wire_act,
            q_values=q_dict,
            valid_actions=tuple(ACTION_NAMES[i] for i in range(NUM_ACTIONS) if valid_mask[i]),
            q_best=round(q_best, 4),
            q_close=round(q_close, 4),
            q_hold=round(q_hold, 4),
            q_advantage_vs_close=round(q_adv, 4),
            confidence=round(conf, 3),
            reason=reason,
            probs_backbone=probs_backbone,
            latency_ms=round(latency_ms, 4),
        )

    @torch.no_grad()
    def decide_from_bars(
        self,
        bars: list[Any],
        *,
        symbol: str,
        side: str,
        unrealized_roe_pct: float,
        mfe_roe_pct: float,
        mae_roe_pct: float,
        remaining_sec: float,
        stacks: int = 1,
        fee_bp: float | None = None,
        spread_bp: float | None = None,
        lock_ready: bool = True,
        flip_ready: bool = True,
        upnl_positive: bool | None = None,
        max_stacks: int = MAX_COMBO_STACKS,
    ) -> LifecycleQDecision | None:
        """Full end-to-end frozen backbone `h_2(t)` + Q-Socket decision (`~0.7 - 1.2 ms`)."""
        t0_ns = time.perf_counter_ns()
        extracted = extract_bars_fast_slow_window(bars, seq_len=self.seq_len)
        if extracted is None:
            return None
        fast_win, slow, auto_spread_bp, _bbo_live = extracted
        xf = np.clip((fast_win - self.f_med) / self.f_iqr, -8.0, 8.0).astype(np.float32)
        xs = np.clip((slow - self.s_med) / self.s_iqr, -8.0, 8.0).astype(np.float32)

        h2_t, _logits, probs_t = extract_backbone_h2(
            self.backbone,
            torch.from_numpy(xf[None, :, :]),
            torch.from_numpy(xs[None, :]),
            repr_mode=self.repr_mode,
        )
        probs_np = probs_t[0].numpy()
        if fee_bp is None:
            _, fee_bp = resolve_fee_group_and_bp(symbol)
        if spread_bp is None:
            spread_bp = auto_spread_bp

        return self.decide_from_h2(
            h2_t[0].numpy(),
            side=side,
            unrealized_roe_pct=unrealized_roe_pct,
            mfe_roe_pct=mfe_roe_pct,
            mae_roe_pct=mae_roe_pct,
            remaining_sec=remaining_sec,
            stacks=stacks,
            fee_bp=float(fee_bp),
            spread_bp=float(spread_bp),
            lock_ready=lock_ready,
            flip_ready=flip_ready,
            upnl_positive=upnl_positive,
            max_stacks=max_stacks,
            probs_backbone=(float(probs_np[0]), float(probs_np[1]), float(probs_np[2])),
            t0_ns=t0_ns,
        )

    def decide_on_tick(
        self,
        ctx: Any,
        *,
        mfe_roe_pct: float | None = None,
        mae_roe_pct: float | None = None,
    ) -> LifecycleQDecision | None:
        """Plug-and-play hook for `sniped_agent_sdk.TickContext` while holding `LONG`/`SHORT`."""
        side = str(ctx.side).upper()
        sym = str(ctx.symbol).upper()
        if side not in ("LONG", "SHORT") or str(ctx.status).upper() != "RUNNING":
            self._trackers.pop(sym, None)
            return None

        rid = str(ctx.round_summary.get("round_id") or "")
        roe_now = float(ctx.roe_pct)
        tr = self._trackers.get(sym)
        if tr is None or tr.side != side or (rid and tr.round_id and tr.round_id != rid):
            tr = _TrackedRoundExcursion(
                round_id=rid,
                side=side,
                mfe_roe_pct=max(0.0, roe_now),
                mae_roe_pct=min(0.0, roe_now),
            )
            self._trackers[sym] = tr
        else:
            tr.mfe_roe_pct = max(tr.mfe_roe_pct, roe_now)
            tr.mae_roe_pct = min(tr.mae_roe_pct, roe_now)

        eff_mfe = tr.mfe_roe_pct if mfe_roe_pct is None else max(float(mfe_roe_pct), roe_now)
        eff_mae = tr.mae_roe_pct if mae_roe_pct is None else min(float(mae_roe_pct), roe_now)
        if ctx.peak_roe_pct is not None:
            eff_mfe = max(eff_mfe, float(ctx.peak_roe_pct))

        raw_rem = ctx.round_summary.get("remaining_seconds")
        if raw_rem is None:
            raw_rem = ctx.round_summary.get("duration_seconds", 60.0)
        remaining_sec = max(0.0, float(raw_rem))

        fee_rate = float(ctx.round_summary.get("taker_fee_rate") or 0.0)
        fee_bp = (fee_rate * 1e4) if fee_rate > 0 else resolve_fee_group_and_bp(sym)[1]

        upnl_raw = ctx.round_summary.get("unrealized_pnl")
        upnl_pos = (float(upnl_raw) > 0.0) if upnl_raw is not None else None

        return self.decide_from_bars(
            ctx.bars,
            symbol=sym,
            side=side,
            unrealized_roe_pct=roe_now,
            mfe_roe_pct=eff_mfe,
            mae_roe_pct=eff_mae,
            remaining_sec=remaining_sec,
            stacks=max(1, int(ctx.stacks or 1)),
            fee_bp=fee_bp,
            lock_ready=bool(ctx.skill_ready("LOCK")),
            flip_ready=bool(ctx.skill_ready("FLIP")),
            upnl_positive=upnl_pos,
        )


def _run_benchmark(q_path: Path, backbone_path: Path, n_iters: int = 500) -> None:
    import sniped_agent_sdk as sdk

    print(
        f"[LifecycleQPolicy Benchmark] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
        f"torch_threads={torch.get_num_threads()}",
        flush=True,
    )
    policy = LifecycleQPolicy(q_socket_path=q_path, backbone_path=backbone_path)
    n_params = sum(p.numel() for p in policy.socket.parameters())
    n_backbone = sum(p.numel() for p in policy.backbone.parameters())
    print(
        f"Loaded frozen backbone ({n_backbone:,} params) + LifecycleQSocket "
        f"({n_params:,} params, repr_mode={policy.repr_mode})",
        flush=True,
    )

    rng = np.random.default_rng(42)
    px = 100.0
    bars = []
    for i in range(120):
        px *= 1.0 + float(rng.normal(0.0, 1.5e-4))
        bars.append(
            sdk.Bar(
                open=px * 0.99995,
                high=px * 1.00015,
                low=px * 0.99985,
                close=px,
                volume=float(rng.uniform(1.0, 25.0)),
                flow=float(rng.uniform(-0.8, 0.8)),
                timestamp=f"2026-12-27T12:00:{i%60:02d}Z",
                bid=px * 0.99996,
                ask=px * 1.00004,
                bid_qty=12.0,
                ask_qty=10.0,
            )
        )

    # Warmup
    h2_dummy = np.zeros(policy.socket.h2_dim, dtype=np.float32)
    for _ in range(20):
        policy.decide_from_h2(
            h2_dummy,
            side="LONG",
            unrealized_roe_pct=6.5,
            mfe_roe_pct=9.2,
            mae_roe_pct=-1.4,
            remaining_sec=34.0,
            stacks=1,
            fee_bp=1.5,
            spread_bp=0.8,
        )
        policy.decide_from_bars(
            bars,
            symbol="ETH-USDT",
            side="LONG",
            unrealized_roe_pct=6.5,
            mfe_roe_pct=9.2,
            mae_roe_pct=-1.4,
            remaining_sec=34.0,
            stacks=1,
        )

    lat_socket = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        dec = policy.decide_from_h2(
            h2_dummy,
            side="LONG",
            unrealized_roe_pct=6.5,
            mfe_roe_pct=9.2,
            mae_roe_pct=-1.4,
            remaining_sec=34.0,
            stacks=1,
            fee_bp=1.5,
            spread_bp=0.8,
        )
        lat_socket.append((time.perf_counter_ns() - t0) / 1e6)

    lat_e2e = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        dec = policy.decide_from_bars(
            bars,
            symbol="ETH-USDT",
            side="LONG",
            unrealized_roe_pct=6.5,
            mfe_roe_pct=9.2,
            mae_roe_pct=-1.4,
            remaining_sec=34.0,
            stacks=1,
        )
        lat_e2e.append((time.perf_counter_ns() - t0) / 1e6)

    s_arr = np.asarray(lat_socket)
    e_arr = np.asarray(lat_e2e)
    print(
        f"Socket-only (from h_2)  : P50={np.percentile(s_arr, 50):.3f}ms "
        f"P95={np.percentile(s_arr, 95):.3f}ms P99={np.percentile(s_arr, 99):.3f}ms",
        flush=True,
    )
    print(
        f"End-to-end (1s bars->Q) : P50={np.percentile(e_arr, 50):.3f}ms "
        f"P95={np.percentile(e_arr, 95):.3f}ms P99={np.percentile(e_arr, 99):.3f}ms",
        flush=True,
    )
    print(f"Sample decision         : {dec}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="SNIPED Layer 2 Lifecycle Q-Value Policy CLI")
    ap.add_argument("--q-model", type=Path, default=DEFAULT_Q_SOCKET_PATH)
    ap.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE_PATH)
    ap.add_argument("--benchmark", action="store_true", help="Run OMP_NUM_THREADS=1 latency benchmark")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()
    if args.benchmark:
        _run_benchmark(args.q_model, args.backbone, n_iters=args.iters)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
