#!/usr/bin/env python3
"""Train & Strictly Out-of-Sample Validate 180s Layer 2 Lifecycle Q-Value Socket v2.

Saves:
  - /work/dev/sniped-microfm-player/microfm_lifecycle_q_v2.pt
  - /work/dev/sniped-microfm-player/lifecycle_q_v2_eval_results.json

Design:
  1. Frozen Backbone (`microfm_sniped_v4_r2.pt`): 100% frozen 64-dim `h2_penult`
     representation (0.0 logit error vs backbone forward).
  2. 16-Dim Cost & Group-Aware Lifecycle State (`80d` total = `64d h2_penult + 16d`):
     side, curr_roe, mfe_roe, mae_roe, mfe_drawdown (mfe - curr_roe),
     remaining_sec/180, stacks/5, rt_fee_bp/4 (bilateral RT fee), curr_spread_bp/5,
     entry_spread_bp/5, is_group_a, is_group_b, is_group_c, elapsed_sec/180,
     post_120s_decay, net_roe_after_fee.
  3. 180s Trajectory Construction Without Narrow Stop-Loss Truncation:
     Strict chronological split (Train 2026-12-14..21 / Val 2026-12-23..24 / OOS 2026-12-25..27),
     Real-BBO + exact Bitget Top-Tier Taker fees (A: 1.5bp, B: 2.0bp, C: 0.65bp/side),
     $10 base clip @ 100x leverage, T_max = 180s, SLICE_HORIZON = 905s,
     NO -18%/-25% static narrow stop-loss truncation (only real 100x Arena liquidation).
  4. 180s Non-Myopic CLOSE-Anchored Fitted Q-Iteration (Stage 1 full-180s + Stage 2
     18s-commit pure & lambda=0.5 multi-horizon Bellman backup) with strict Validation-only
     model selection & stopping-margin calibration (zero OOS leakage).
  5. Strict OOS Evaluation (2026-12-25..27, Paired 188 & Continuous Stream 5s cooldown):
     Compares A_static_60s, A_static_180s, E_pure_hold_180s, C_v1_180s,
     C_v2_180s (5-action), and C_v2_180s_norenew (4-action) with 0-ULP baseline parity
     verification vs `horizon_sweep_results.json`, plus All-10, Group B+C (7 symbols),
     and Group A/B/C breakdowns + OMP_NUM_THREADS=1 latency benchmark.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Enforce single-threaded CPU execution at import time unless explicitly overridden.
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
from scipy.special import erf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from build_and_train_v3 import SEQ_LEN, load_sym_day_bbo_trade  # noqa: E402
from train_v4_r2_sniped import MicroFMSnipedV4R2  # noqa: E402

# `train_v4_r2_sniped` sets `torch.set_num_threads(16)` on import; immediately restore 1 thread
# to preserve single-core SLA and avoid OpenMP fork deadlocks in ProcessPoolExecutor.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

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
    DEFAULT_Q_SOCKET_PATH as DEFAULT_Q_SOCKET_V1_PATH,
    MAX_COMBO_STACKS,
    NUM_ACTIONS,
    LifecycleQDecision,
    LifecycleQSocket,
    extract_backbone_h2,
    extract_bars_fast_slow_window,
    freeze_backbone,
    is_net_ratchet_profitable,
    resolve_fee_group_and_bp,
)
from train_lifecycle_q_socket import (  # noqa: E402
    OOS_DAYS,
    STARTING_BANKROLL_USDT,
    SYMBOLS_10,
    TRAIN_DAYS,
    TRAILING_GIVEBACK_FRAC,
    VAL_DAYS,
    FastNumpyQSocket,
    compute_sniped_bootstrap_p05_usdt,
    extract_features_and_arena_telemetry,
    fast_frozen_backbone_day_pass,
)
from eval_horizon_sweep import (  # noqa: E402
    _make_lc9_tmax as _make_lc9_v1_tmax,
    compute_valid_action_mask_tmax as compute_valid_action_mask_v1_tmax,
)

# Re-assert 1 thread after all local imports.
torch.set_num_threads(1)

SEED = 42
T_MAX_V2_SEC = 180
SLICE_HORIZON_V2_SEC = 905  # Covers up to 5 stacks * 180s = 900s without artificial cutoff
LIFECYCLE_V2_SCALAR_DIM = 16
H2_PENULT_DIM = 64
STATE_V2_DIM = H2_PENULT_DIM + LIFECYCLE_V2_SCALAR_DIM  # 80
LOCK_BUFFER_V2_ROE_PCT = 3.5

DEFAULT_Q_SOCKET_V2_PATH = BASE_DIR / "microfm_lifecycle_q_v2.pt"
RESULTS_V2_JSON_PATH = BASE_DIR / "lifecycle_q_v2_eval_results.json"
REF_HORIZON_SWEEP_JSON = BASE_DIR / "horizon_sweep_results.json"

GROUP_BC_SYMBOLS: tuple[str, ...] = ("SUI", "HYPE", "ZEC", "NVDA", "TSLA", "MSTR", "MU")

ARCH_CANDIDATES_V2: dict[str, dict[str, int]] = {
    "compact_3k6": {"d_dir": 12, "d_reg": 12, "d_hid": 32, "d_hid2": 16},  # 3,558 params
    "standard_4k6": {"d_dir": 16, "d_reg": 16, "d_hid": 32, "d_hid2": 24},  # 4,634 params
}


# ---------------------------------------------------------------------------
# Cost & Group-Aware Lifecycle State Vector v2 (`80d = 64d h2_penult + 16d`)
# ---------------------------------------------------------------------------

def build_lifecycle_scalars_v2(
    *,
    side: float | str,
    unrealized_roe_pct: float,
    mfe_roe_pct: float,
    mae_roe_pct: float,
    remaining_sec: float,
    stacks: int | float,
    fee_bp: float,
    curr_spread_bp: float,
    entry_spread_bp: float,
    fee_group: str,
    hold_total_sec: float,
    t_max: float = float(T_MAX_V2_SEC),
) -> np.ndarray:
    """Build exact 16-dim float32 cost & group-aware lifecycle scalar vector."""
    if isinstance(side, str):
        side_val = 1.0 if side.strip().upper() == "LONG" else -1.0
    else:
        side_val = 1.0 if float(side) >= 0.0 else -1.0

    u_roe = float(np.clip(unrealized_roe_pct / 100.0, -1.2, 2.0))
    mfe_roe = float(np.clip(max(0.0, mfe_roe_pct, unrealized_roe_pct) / 100.0, 0.0, 2.0))
    mae_roe = float(np.clip(min(0.0, mae_roe_pct, unrealized_roe_pct) / 100.0, -1.2, 0.0))
    mfe_dd = float(np.clip(max(0.0, mfe_roe - u_roe), 0.0, 2.0))
    rem_frac = float(np.clip(remaining_sec / max(float(t_max), 1.0), 0.0, 1.0))
    stk_norm = float(np.clip(float(stacks) / 5.0, 0.2, 1.0))
    # Explicit bilateral round-trip fee bp / 4.0 (A: 3.0/4=0.75, B: 4.0/4=1.0, C: 1.3/4=0.325)
    rt_fee_norm = float(np.clip((2.0 * float(fee_bp)) / 4.0, 0.0, 2.5))
    curr_sp_norm = float(np.clip(float(curr_spread_bp) / 5.0, 0.0, 2.5))
    entry_sp_norm = float(np.clip(float(entry_spread_bp) / 5.0, 0.0, 2.5))

    grp = str(fee_group).strip().upper()
    is_a = 1.0 if grp == "A" else 0.0
    is_b = 1.0 if grp == "B" else 0.0
    is_c = 1.0 if grp == "C" else 0.0

    elapsed_frac = float(np.clip(float(hold_total_sec) / max(float(t_max), 1.0), 0.0, 2.0))
    post_120s_decay = float(np.clip(max(0.0, float(hold_total_sec) - 110.0) / 70.0, 0.0, 1.5))
    net_roe_after_fee = float(np.clip(u_roe - (float(fee_bp) / 100.0), -1.2, 2.0))

    return np.array(
        [
            side_val,
            u_roe,
            mfe_roe,
            mae_roe,
            mfe_dd,
            rem_frac,
            stk_norm,
            rt_fee_norm,
            curr_sp_norm,
            entry_sp_norm,
            is_a,
            is_b,
            is_c,
            elapsed_frac,
            post_120s_decay,
            net_roe_after_fee,
        ],
        dtype=np.float32,
    )


def build_lifecycle_state_v2(
    h2: np.ndarray,
    *,
    side: float | str,
    unrealized_roe_pct: float,
    mfe_roe_pct: float,
    mae_roe_pct: float,
    remaining_sec: float,
    stacks: int | float,
    fee_bp: float,
    curr_spread_bp: float,
    entry_spread_bp: float,
    fee_group: str,
    hold_total_sec: float,
    t_max: float = float(T_MAX_V2_SEC),
) -> np.ndarray:
    """Assemble exact 1D float32 `80d` (`64d h2_penult + 16d scalars`) state vector `s_t`."""
    h2_1d = np.asarray(h2, dtype=np.float32).reshape(-1)
    lc = build_lifecycle_scalars_v2(
        side=side,
        unrealized_roe_pct=unrealized_roe_pct,
        mfe_roe_pct=mfe_roe_pct,
        mae_roe_pct=mae_roe_pct,
        remaining_sec=remaining_sec,
        stacks=stacks,
        fee_bp=fee_bp,
        curr_spread_bp=curr_spread_bp,
        entry_spread_bp=entry_spread_bp,
        fee_group=fee_group,
        hold_total_sec=hold_total_sec,
        t_max=t_max,
    )
    out = np.empty(h2_1d.shape[0] + LIFECYCLE_V2_SCALAR_DIM, dtype=np.float32)
    out[: h2_1d.shape[0]] = h2_1d
    out[h2_1d.shape[0] :] = lc
    return out


def compute_valid_action_mask_v2(
    *,
    stacks: int,
    remaining_sec: float,
    lock_ready: bool,
    flip_ready: bool,
    upnl_positive: bool,
    unrealized_roe_pct: float,
    fee_bp: float,
    t_max: float = float(T_MAX_V2_SEC),
    allow_renew: bool = True,
    allow_flip: bool = True,
    max_stacks: int = MAX_COMBO_STACKS,
    lock_buffer_roe_pct: float = LOCK_BUFFER_V2_ROE_PCT,
) -> np.ndarray:
    """Return 5-element boolean legality mask for `[HOLD, CLOSE, RENEW_SHOT, LOCK, FLIP]`.

    - `C_v2_180s (5-action)`: `allow_renew=True, allow_flip=True`
    - `C_v2_180s_norenew (4-action)`: `allow_renew=False, allow_flip=True`
    """
    net_floor_ok = bool(upnl_positive) and is_net_ratchet_profitable(
        unrealized_roe_pct, fee_bp, buffer_roe_pct=lock_buffer_roe_pct
    )
    renew_profit_ok = bool(upnl_positive) and (float(unrealized_roe_pct) > float(fee_bp) + 2.0)

    can_hold = float(remaining_sec) > 0.0
    can_close = True
    can_renew = (
        bool(allow_renew)
        and int(stacks) < int(max_stacks)
        and renew_profit_ok
        and (0.0 < float(remaining_sec) <= float(t_max) / 3.0 + 1e-6)
    )
    can_lock = bool(lock_ready) and net_floor_ok and (float(remaining_sec) > 2.0)
    can_flip = bool(allow_flip) and bool(flip_ready) and (float(remaining_sec) > 0.0)
    return np.array([can_hold, can_close, can_renew, can_lock, can_flip], dtype=np.bool_)


# ---------------------------------------------------------------------------
# Lightweight CLOSE-Anchored Q-Socket v2 (`3,558` / `4,634` params) + NumPy Mirror
# ---------------------------------------------------------------------------

class LifecycleQSocketV2(nn.Module):
    """Lightweight 180s Cost & Group-Aware Side-Aligned CLOSE-Anchored Q-Socket.

    Input: `s_t` of shape `(..., h2_dim + 16)` where `h2_dim = 64` (`h2_penult`).
    Output: 5-action expected round-settlement Net PnL in USDT (`$10` base clip @ `100x`).
    """

    def __init__(
        self,
        h2_dim: int = H2_PENULT_DIM,
        lc_dim: int = LIFECYCLE_V2_SCALAR_DIM,
        d_dir: int = 16,
        d_reg: int = 16,
        d_hid: int = 32,
        d_hid2: int = 24,
        dropout: float = 0.20,
        clip_margin: float = DEFAULT_CLIP_MARGIN_USDT,
        base_leverage: float = DEFAULT_BASE_LEVERAGE,
    ) -> None:
        super().__init__()
        self.h2_dim = int(h2_dim)
        self.lc_dim = int(lc_dim)
        self.d_dir = int(d_dir)
        self.d_reg = int(d_reg)
        self.d_hid = int(d_hid)
        self.d_hid2 = int(d_hid2)
        self.dropout_p = float(dropout)
        self.clip_margin = float(clip_margin)
        self.base_leverage = float(base_leverage)

        self.proj_dir = nn.Linear(self.h2_dim, self.d_dir, bias=False)
        self.proj_reg = nn.Linear(self.h2_dim, self.d_reg, bias=True)

        fusion_dim = self.d_dir + self.d_reg + self.lc_dim
        self.fc1 = nn.Linear(fusion_dim, self.d_hid)
        self.drop1 = nn.Dropout(self.dropout_p)
        self.fc2 = nn.Linear(self.d_hid, self.d_hid2)
        self.drop2 = nn.Dropout(self.dropout_p)

        self.adv_head = nn.Linear(self.d_hid2, NUM_ACTIONS)
        self.lc_skip = nn.Linear(self.lc_dim, NUM_ACTIONS)

        self.register_buffer(
            "non_close_mask",
            torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        )
        self.register_buffer(
            "action_prior",
            torch.zeros(NUM_ACTIONS, dtype=torch.float32),
        )

    def analytic_close_anchor(self, lc: torch.Tensor) -> torch.Tensor:
        """Exact immediate-CLOSE net USDT PnL baseline from `lc` scalars."""
        u_roe = lc[..., 1:2]
        stacks = lc[..., 6:7] * 5.0
        # lc[..., 7] = (2 * fee_bp) / 4.0 => per-side fee_bp = lc[..., 7] * 2.0
        fee_bp = lc[..., 7:8] * 2.0
        init_margin = self.clip_margin * stacks
        notional = init_margin * self.base_leverage
        exit_fee_usdt = notional * (fee_bp * 1e-4)
        return u_roe * init_margin - exit_fee_usdt

    def precompute_h2_embeddings(self, h2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        h1 = self.drop1(F.gelu(self.fc1(u)))
        h2 = self.drop2(F.gelu(self.fc2(h1)))
        raw_adv = self.adv_head(h2) + self.lc_skip(lc) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        q_anchor = self.analytic_close_anchor(lc)
        return q_anchor + init_margin * adv_roe

    def forward(self, s_t: torch.Tensor) -> torch.Tensor:
        h2 = s_t[..., : self.h2_dim]
        lc = s_t[..., self.h2_dim :]
        z_dir_raw, z_reg = self.precompute_h2_embeddings(h2)
        return self.forward_from_precomputed(z_dir_raw, z_reg, lc)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + erf(x * 0.7071067811865475))).astype(np.float32)


class FastNumpyQSocketV2:
    """0-ULP NumPy/SciPy mirror of `LifecycleQSocketV2` for fast FQI rollouts & evals."""

    def __init__(self, socket: LifecycleQSocketV2) -> None:
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in socket.state_dict().items()}
        self.h2_dim = socket.h2_dim
        self.lc_dim = socket.lc_dim
        self.clip_margin = socket.clip_margin
        self.base_leverage = socket.base_leverage

        self.proj_dir_w = sd["proj_dir.weight"].T
        self.proj_reg_w = sd["proj_reg.weight"].T
        self.proj_reg_b = sd["proj_reg.bias"]

        self.fc1_w = sd["fc1.weight"].T
        self.fc1_b = sd["fc1.bias"]
        self.fc2_w = sd["fc2.weight"].T
        self.fc2_b = sd["fc2.bias"]

        self.ah_w = sd["adv_head.weight"].T
        self.ah_b = sd["adv_head.bias"]
        self.skip_w = sd["lc_skip.weight"].T
        self.skip_b = sd["lc_skip.bias"]
        self.non_close_mask = sd["non_close_mask"].copy()
        self.action_prior = sd["action_prior"].copy()

    def set_action_prior(self, prior: np.ndarray) -> None:
        self.action_prior = np.asarray(prior, dtype=np.float32).copy()

    def precompute_episode_h2(self, h2_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_dir_raw = np.tanh(h2_seq @ self.proj_dir_w).astype(np.float32)
        z_reg = _np_gelu(h2_seq @ self.proj_reg_w + self.proj_reg_b)
        return z_dir_raw, z_reg

    def predict_q_step(
        self,
        z_dir_raw_t: np.ndarray,
        z_reg_t: np.ndarray,
        lc_16: np.ndarray,
    ) -> np.ndarray:
        side = lc_16[0]
        u = np.concatenate([side * z_dir_raw_t, z_reg_t, lc_16])
        h1 = _np_gelu(u @ self.fc1_w + self.fc1_b)
        h2 = _np_gelu(h1 @ self.fc2_w + self.fc2_b)
        raw_adv = (h2 @ self.ah_w + self.ah_b) + (lc_16 @ self.skip_w + self.skip_b) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc_16[6] * 5.0
        fee_bp = lc_16[7] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc_16[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return q_anchor + init_m * adv_roe


@dataclass
class _TrackedRoundV2:
    round_id: str
    side: str
    mfe_roe_pct: float = 0.0
    mae_roe_pct: float = 0.0
    entry_spread_bp: float = 0.5
    hold_ticks: int = 0


class LifecycleQPolicyV2:
    """Plug-and-play single-core (`OMP_NUM_THREADS=1`) 180s Layer 2 Q-Socket v2 Policy."""

    def __init__(
        self,
        q_socket_path: Path | str = DEFAULT_Q_SOCKET_V2_PATH,
        backbone_path: Path | str = DEFAULT_BACKBONE_PATH,
        *,
        shared_bundle: Any | None = None,
        enforce_single_thread: bool = True,
        allow_renew: bool = True,
        allow_flip: bool = True,
        hard_sl_roe_pct: float | None = None,
    ) -> None:
        if enforce_single_thread:
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass

        self.q_socket_path = Path(q_socket_path)
        self.backbone_path = Path(backbone_path)
        self.allow_renew = bool(allow_renew)
        self.allow_flip = bool(allow_flip)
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
        self.repr_mode: str = str(cfg.get("repr_mode", "h2_penult"))
        self.t_max: float = float(cfg.get("t_max_sec", T_MAX_V2_SEC))
        self.lock_buffer_roe_pct: float = float(cfg.get("lock_buffer_roe_pct", LOCK_BUFFER_V2_ROE_PCT))
        self.socket = LifecycleQSocketV2(
            h2_dim=int(cfg["h2_dim"]),
            lc_dim=int(cfg.get("lc_dim", LIFECYCLE_V2_SCALAR_DIM)),
            d_dir=int(cfg["d_dir"]),
            d_reg=int(cfg["d_reg"]),
            d_hid=int(cfg["d_hid"]),
            d_hid2=int(cfg["d_hid2"]),
            dropout=float(cfg.get("dropout", 0.20)),
            clip_margin=float(cfg.get("clip_margin", DEFAULT_CLIP_MARGIN_USDT)),
            base_leverage=float(cfg.get("base_leverage", DEFAULT_BASE_LEVERAGE)),
        )
        self.socket.load_state_dict(q_ckpt["state_dict"])
        self.socket.eval()
        for p in self.socket.parameters():
            p.requires_grad_(False)

        self._trackers: dict[str, _TrackedRoundV2] = {}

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
        curr_spread_bp: float,
        entry_spread_bp: float,
        fee_group: str,
        hold_total_sec: float,
        lock_ready: bool = True,
        flip_ready: bool = True,
        upnl_positive: bool | None = None,
        max_stacks: int = MAX_COMBO_STACKS,
        probs_backbone: tuple[float, float, float] = (0.0, 0.0, 0.0),
        t0_ns: int | None = None,
    ) -> LifecycleQDecision:
        """Pure Q-Socket v2 PyTorch forward (`< 0.5 ms` single-core) given frozen `h2_penult[64]`."""
        start_ns = time.perf_counter_ns() if t0_ns is None else t0_ns
        side_up = side.strip().upper()
        if side_up not in ("LONG", "SHORT"):
            raise ValueError(f"Expected active side LONG or SHORT, got {side!r}")

        entry_fee_roe_pct = fee_bp * 1e-4 * DEFAULT_BASE_LEVERAGE * 100.0
        if upnl_positive is None:
            upnl_positive = (unrealized_roe_pct + entry_fee_roe_pct) > 1e-6

        s_t = build_lifecycle_state_v2(
            h2,
            side=side_up,
            unrealized_roe_pct=unrealized_roe_pct,
            mfe_roe_pct=mfe_roe_pct,
            mae_roe_pct=mae_roe_pct,
            remaining_sec=remaining_sec,
            stacks=stacks,
            fee_bp=fee_bp,
            curr_spread_bp=curr_spread_bp,
            entry_spread_bp=entry_spread_bp,
            fee_group=fee_group,
            hold_total_sec=hold_total_sec,
            t_max=self.t_max,
        )
        valid_mask = compute_valid_action_mask_v2(
            stacks=stacks,
            remaining_sec=remaining_sec,
            lock_ready=lock_ready,
            flip_ready=flip_ready,
            upnl_positive=bool(upnl_positive),
            unrealized_roe_pct=unrealized_roe_pct,
            fee_bp=fee_bp,
            t_max=self.t_max,
            allow_renew=self.allow_renew,
            allow_flip=self.allow_flip,
            max_stacks=max_stacks,
            lock_buffer_roe_pct=self.lock_buffer_roe_pct,
        )

        q_raw = self.socket(torch.from_numpy(s_t[None, :]))[0].numpy().astype(np.float64)

        if self.hard_sl_roe_pct is not None and unrealized_roe_pct <= self.hard_sl_roe_pct:
            best_idx = ACTION_CLOSE
            tag_prefix = "L2_QV2_BREAKER"
        else:
            q_masked = np.where(valid_mask, q_raw, -1e9)
            best_idx = int(np.argmax(q_masked))
            tag_prefix = "L2_QV2_SOCKET"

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

        valid_qs = q_raw[valid_mask]
        q_shift = (valid_qs - valid_qs.max()) / 0.20
        exp_q = np.exp(np.clip(q_shift, -30.0, 0.0))
        best_pos = int(np.sum(valid_mask[:best_idx]))
        conf = float(exp_q[best_pos] / max(exp_q.sum(), 1e-9)) if valid_mask[best_idx] else 0.95
        conf = float(np.clip(0.50 + 0.49 * conf, 0.50, 0.99))

        latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
        reason = (
            f"{tag_prefix}/{lifecycle_act} grp={fee_group} Q={q_best:+.3f}U dClose={q_adv:+.3f}U "
            f"roe={unrealized_roe_pct:+.1f}% mfe={mfe_roe_pct:+.1f}% elap={hold_total_sec:.0f}s rem={remaining_sec:.0f}s"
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
        hold_total_sec: float | None = None,
        fee_bp: float | None = None,
        curr_spread_bp: float | None = None,
        entry_spread_bp: float | None = None,
        fee_group: str | None = None,
        lock_ready: bool = True,
        flip_ready: bool = True,
        upnl_positive: bool | None = None,
        max_stacks: int = MAX_COMBO_STACKS,
    ) -> LifecycleQDecision | None:
        """Full end-to-end frozen backbone `h2_penult[64]` + Q-Socket v2 decision (`< 2.0 ms`)."""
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
        auto_group, auto_fee_bp = resolve_fee_group_and_bp(symbol)
        eff_group = auto_group if fee_group is None else fee_group
        eff_fee_bp = auto_fee_bp if fee_bp is None else float(fee_bp)
        eff_curr_sp = auto_spread_bp if curr_spread_bp is None else float(curr_spread_bp)
        eff_entry_sp = eff_curr_sp if entry_spread_bp is None else float(entry_spread_bp)
        eff_hold = max(0.0, self.t_max - float(remaining_sec)) if hold_total_sec is None else float(hold_total_sec)

        return self.decide_from_h2(
            h2_t[0].numpy(),
            side=side,
            unrealized_roe_pct=unrealized_roe_pct,
            mfe_roe_pct=mfe_roe_pct,
            mae_roe_pct=mae_roe_pct,
            remaining_sec=remaining_sec,
            stacks=stacks,
            fee_bp=eff_fee_bp,
            curr_spread_bp=eff_curr_sp,
            entry_spread_bp=eff_entry_sp,
            fee_group=eff_group,
            hold_total_sec=eff_hold,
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

        # Infer current spread from latest bar BBO if available
        cur_sp = 0.5
        if ctx.bars:
            b_last = ctx.bars[-1]
            bid_l = float(getattr(b_last, "bid", 0.0) or 0.0)
            ask_l = float(getattr(b_last, "ask", 0.0) or 0.0)
            px_l = float(getattr(b_last, "close", 0.0) or 1.0)
            if bid_l > 0.0 and ask_l >= bid_l:
                cur_sp = (ask_l - bid_l) / max(px_l, 1e-9) * 1e4

        tr = self._trackers.get(sym)
        if tr is None or tr.side != side or (rid and tr.round_id and tr.round_id != rid):
            tr = _TrackedRoundV2(
                round_id=rid,
                side=side,
                mfe_roe_pct=max(0.0, roe_now),
                mae_roe_pct=min(0.0, roe_now),
                entry_spread_bp=cur_sp,
                hold_ticks=1,
            )
            self._trackers[sym] = tr
        else:
            tr.mfe_roe_pct = max(tr.mfe_roe_pct, roe_now)
            tr.mae_roe_pct = min(tr.mae_roe_pct, roe_now)
            tr.hold_ticks += 1

        eff_mfe = tr.mfe_roe_pct if mfe_roe_pct is None else max(float(mfe_roe_pct), roe_now)
        eff_mae = tr.mae_roe_pct if mae_roe_pct is None else min(float(mae_roe_pct), roe_now)
        if ctx.peak_roe_pct is not None:
            eff_mfe = max(eff_mfe, float(ctx.peak_roe_pct))

        raw_rem = ctx.round_summary.get("remaining_seconds")
        dur_sec = float(ctx.round_summary.get("duration_seconds") or self.t_max)
        if raw_rem is None:
            raw_rem = dur_sec
        remaining_sec = max(0.0, float(raw_rem))
        elapsed_sec = float(ctx.round_summary.get("elapsed_seconds") or max(dur_sec - remaining_sec, float(tr.hold_ticks)))

        fee_group, default_fee_bp = resolve_fee_group_and_bp(sym)
        fee_rate = float(ctx.round_summary.get("taker_fee_rate") or 0.0)
        fee_bp = (fee_rate * 1e4) if fee_rate > 0 else default_fee_bp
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
            hold_total_sec=elapsed_sec,
            fee_bp=fee_bp,
            curr_spread_bp=cur_sp,
            entry_spread_bp=tr.entry_spread_bp,
            fee_group=fee_group,
            lock_ready=bool(ctx.skill_ready("LOCK")),
            flip_ready=bool(ctx.skill_ready("FLIP")),
            upnl_positive=upnl_pos,
        )


# ---------------------------------------------------------------------------
# Exact SNIPED Arena Round Physics (`T_max` generalized, tracking entry_spread_bp)
# ---------------------------------------------------------------------------

@dataclass
class ArenaSimStateV2:
    side: int
    stacks: int
    clip_margin: float
    initial_margin: float
    target_profit: float
    base_leverage: float
    balance: float
    entry_price: float
    entry_notional: float
    fee_rate: float
    fee_group: str
    fees_paid: float
    entry_spread_bp: float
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

    def clone(self) -> ArenaSimStateV2:
        return ArenaSimStateV2(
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
            fee_group=self.fee_group,
            fees_paid=self.fees_paid,
            entry_spread_bp=self.entry_spread_bp,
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


def open_arena_sim_state_v2(
    side0: int,
    bid0: float,
    ask0: float,
    fee_bp: float,
    fee_group: str,
    p_l0: float,
    p_s0: float,
    t_max: int = T_MAX_V2_SEC,
    clip_margin: float = DEFAULT_CLIP_MARGIN_USDT,
    base_leverage: float = DEFAULT_BASE_LEVERAGE,
) -> ArenaSimStateV2:
    fee_rate = fee_bp * 1e-4
    fill_px = ask0 if side0 == 1 else bid0
    mid0 = 0.5 * (bid0 + ask0)
    entry_sp_bp = (ask0 - bid0) / max(mid0, 1e-9) * 1e4
    notional = clip_margin * base_leverage
    open_fee = notional * fee_rate
    balance = max(0.0, clip_margin - open_fee)
    exit_px = bid0 if side0 == 1 else ask0
    upnl0 = notional * ((exit_px - fill_px) / max(fill_px, 1e-9)) * float(side0)
    net0 = max(0.0, balance + upnl0) - clip_margin
    roe0 = (net0 / clip_margin) * 100.0
    close_fee_roe = base_leverage * fee_rate * 100.0
    edge0 = (p_l0 - p_s0) if side0 == 1 else (p_s0 - p_l0)
    return ArenaSimStateV2(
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
        fee_group=fee_group,
        fees_paid=open_fee,
        entry_spread_bp=float(entry_sp_bp),
        remaining_sec=int(t_max),
        hold_total_sec=0,
        mfe_roe_pct=max(0.0, roe0),
        mae_roe_pct=min(0.0, roe0),
        peak_net_roe_after_close_fee=max(0.0, roe0 - close_fee_roe),
        entry_edge=edge0,
    )


def mark_sim_state_v2(st: ArenaSimStateV2, bid: float, ask: float) -> tuple[float, float, float]:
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


def settle_close_now_v2(st: ArenaSimStateV2, bid: float, ask: float, end_reason: str) -> dict[str, Any]:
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


def apply_arena_action_and_advance_1s_v2(
    st: ArenaSimStateV2,
    action_idx: int,
    bid_t: float,
    ask_t: float,
    bid_next: float,
    ask_next: float,
    is_last_bar: bool,
    t_max: int = T_MAX_V2_SEC,
) -> dict[str, Any] | None:
    """Exact SNIPED Arena 1s transition parameterized by `t_max` (real 100x liquidation only)."""
    if action_idx == ACTION_CLOSE:
        return settle_close_now_v2(st, bid_t, ask_t, "AGENT_CLOSE")

    if action_idx == ACTION_RENEW_SHOT and st.stacks < MAX_COMBO_STACKS:
        fill_px = ask_t if st.side == 1 else bid_t
        mid_t = 0.5 * (bid_t + ask_t)
        sp_t = (ask_t - bid_t) / max(mid_t, 1e-9) * 1e4
        add_margin = st.clip_margin
        add_notional = add_margin * st.base_leverage
        old_qty = st.entry_notional / max(st.entry_price, 1e-9)
        add_qty = add_notional / max(fill_px, 1e-9)
        new_notional = st.entry_notional + add_notional
        new_entry = new_notional / max(old_qty + add_qty, 1e-12)
        add_fee = add_notional * st.fee_rate
        st.entry_spread_bp = float(
            (st.entry_spread_bp * st.entry_notional + sp_t * add_notional) / max(new_notional, 1e-9)
        )
        st.initial_margin += add_margin
        st.target_profit += add_margin
        st.balance = max(0.0, st.balance + add_margin - add_fee)
        st.fees_paid += add_fee
        st.entry_notional = new_notional
        st.entry_price = new_entry
        st.stacks += 1
        st.remaining_sec = int(t_max)

    elif action_idx == ACTION_LOCK and (not st.lock_used):
        upnl_t, _, _ = mark_sim_state_v2(st, bid_t, ask_t)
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
        mid_t = 0.5 * (bid_t + ask_t)
        st.entry_spread_bp = float((ask_t - bid_t) / max(mid_t, 1e-9) * 1e4)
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
    upnl_n, equity_n, _roe_n = mark_sim_state_v2(st, bid_next, ask_next)

    if st.trailing_lock_armed:
        peak = max(st.trailing_peak_pnl, upnl_n)
        st.trailing_peak_pnl = peak
        floor = max(st.trailing_floor_pnl, peak * (1.0 - TRAILING_GIVEBACK_FRAC))
        st.trailing_floor_pnl = floor
        if upnl_n <= floor:
            return settle_close_now_v2(st, bid_next, ask_next, "TRAIL_LOCK")

    if equity_n >= st.initial_margin + st.target_profit:
        return settle_close_now_v2(st, bid_next, ask_next, "TARGET_HIT")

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
        return settle_close_now_v2(st, bid_next, ask_next, "TIME_UP")

    if is_last_bar:
        return settle_close_now_v2(st, bid_next, ask_next, "SEGMENT_END")

    return None


def _make_lc16_from_state(
    st: ArenaSimStateV2,
    roe_pct: float,
    fee_bp: float,
    curr_spread_bp: float,
    t_max: int = T_MAX_V2_SEC,
) -> np.ndarray:
    return build_lifecycle_scalars_v2(
        side=float(st.side),
        unrealized_roe_pct=roe_pct,
        mfe_roe_pct=st.mfe_roe_pct,
        mae_roe_pct=st.mae_roe_pct,
        remaining_sec=float(st.remaining_sec),
        stacks=st.stacks,
        fee_bp=fee_bp,
        curr_spread_bp=curr_spread_bp,
        entry_spread_bp=st.entry_spread_bp,
        fee_group=st.fee_group,
        hold_total_sec=float(st.hold_total_sec),
        t_max=float(t_max),
    )


# ---------------------------------------------------------------------------
# Parallel 10-Symbol 1s BBO+Trade + Frozen `h2_penult[64]` Extraction (`905s` horizon)
# ---------------------------------------------------------------------------

def _worker_load_and_extract_day_v2(args: tuple[str, str, str]) -> dict[str, Any] | None:
    """Load 1s BBO+Trade day, run frozen `MicroFMSnipedV4R2` (`h2_penult[64]`), pack 905s slices."""
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sym, day, split_name = args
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

    _h2_film_v, h_penult_v, probs_v = fast_frozen_backbone_day_pass(backbone, f_sc, s_sc, valid_idx)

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

    strict_cands: list[tuple[int, int]] = []
    for k, i in enumerate(valid_idx):
        end_i = int(seg_end[i])
        if end_i - int(i) < 185:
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
            strict_cands.append((int(i), int(side)))

    def _canonical_slice_ok(i0: int) -> bool:
        end_seg = int(seg_end[i0])
        i1_chk = min(end_seg, i0 + 251)
        vp_chk = v_pos[i0:i1_chk]
        if (vp_chk < 0).any():
            bad = int(np.where(vp_chk < 0)[0][0])
            return bad >= 70
        return (i1_chk - i0) >= 70

    def pack_slice_v2(i0: int, side0: int, tag: str) -> dict[str, Any] | None:
        if not _canonical_slice_ok(i0):
            return None
        end_seg = int(seg_end[i0])
        i1 = min(end_seg, i0 + SLICE_HORIZON_V2_SEC + 1)
        vp = v_pos[i0:i1]
        if (vp < 0).any():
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
            "bid": bid_arr[i0:i1].astype(np.float64),
            "ask": ask_arr[i0:i1].astype(np.float64),
            "spread_bp": sp_arr[i0:i1].astype(np.float32),
            "probs": probs_v[vp].astype(np.float32),
            "h2_penult": h_penult_v[vp].astype(np.float32),
        }

    paired_episodes: list[dict[str, Any]] = []
    train_episodes: list[dict[str, Any]] = []
    nxt_strict = -1
    nxt_train = -1
    for i0, s0 in strict_cands:
        if split_name == "train" and i0 >= nxt_train:
            ep = pack_slice_v2(i0, s0, "canonical_train")
            if ep is not None:
                train_episodes.append(ep)
                nxt_train = i0 + 50
        if i0 >= nxt_strict:
            ep = pack_slice_v2(i0, s0, f"canonical_{split_name}")
            if ep is not None:
                paired_episodes.append(ep)
                nxt_strict = i0 + 65

    # Compact sparse day stream for Val & OOS continuous sequential stream (5s cooldown)
    day_stream = None
    if split_name in ("val", "oos"):
        keep_mask = np.zeros(n_tot, dtype=np.bool_)
        for ci, _cs in strict_cands:
            i1 = min(int(seg_end[ci]), ci + SLICE_HORIZON_V2_SEC + 1)
            keep_mask[ci:i1] = True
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
            "sec": bars["sec"].astype(np.int64),
            "seg": seg.astype(np.int32),
            "g2l": g2l,
            "strict_cands": strict_cands,
            "bid": bid_arr[active_bars].astype(np.float64),
            "ask": ask_arr[active_bars].astype(np.float64),
            "spread_bp": sp_arr[active_bars].astype(np.float32),
            "probs": probs_v[vp_act].astype(np.float32),
            "h2_penult": h_penult_v[vp_act].astype(np.float32),
        }

    return {
        "sym": sym,
        "day": day,
        "split": split_name,
        "p_th_base": p_th_base,
        "train_episodes": train_episodes if split_name == "train" else paired_episodes,
        "paired_episodes": paired_episodes,
        "day_stream": day_stream,
    }


# ---------------------------------------------------------------------------
# 180s Unclipped Counterfactual Rollout & Non-Myopic FQI Dataset Builder
# ---------------------------------------------------------------------------

def _step_unclipped_hold_window(
    ep: dict[str, Any],
    st: ArenaSimStateV2,
    t_from: int,
    n_hold_steps: int,
    t_max: int = T_MAX_V2_SEC,
) -> tuple[dict[str, Any] | None, int]:
    """Hold position for `n_hold_steps` real 1s BBO ticks with ZERO narrow SL truncation."""
    bids = ep["bid"]
    asks = ep["ask"]
    L = len(bids)
    cur = t_from
    steps_done = 0
    while steps_done < n_hold_steps and cur < L - 1:
        mark_sim_state_v2(st, float(bids[cur]), float(asks[cur]))
        res = apply_arena_action_and_advance_1s_v2(
            st,
            ACTION_HOLD,
            float(bids[cur]),
            float(asks[cur]),
            float(bids[cur + 1]),
            float(asks[cur + 1]),
            is_last_bar=(cur + 1 >= L - 1),
            t_max=t_max,
        )
        cur += 1
        steps_done += 1
        if res is not None:
            return res, cur
    return None, cur


def _simulate_continuation_v2(
    ep: dict[str, Any],
    st_init: ArenaSimStateV2,
    t_start: int,
    cont_mode: str,
    np_q_v2: FastNumpyQSocketV2 | None = None,
    z_dir_seq: np.ndarray | None = None,
    z_reg_seq: np.ndarray | None = None,
    t_max: int = T_MAX_V2_SEC,
) -> dict[str, Any]:
    """Roll forward causally from `t_start` to 180s settlement (ZERO narrow SL truncation)."""
    st = st_init
    bids = ep["bid"]
    asks = ep["ask"]
    sp_arr = ep["spread_bp"]
    fee_bp = ep["fee_bp"]
    L = len(bids)
    t = t_start

    while t < L - 1:
        upnl, _eq, roe_pct = mark_sim_state_v2(st, float(bids[t]), float(asks[t]))
        if cont_mode == "pure_hold_180":
            act = ACTION_HOLD
        elif cont_mode == "q_socket_v2":
            assert np_q_v2 is not None and z_dir_seq is not None and z_reg_seq is not None
            lc16 = _make_lc16_from_state(st, roe_pct, fee_bp, float(sp_arr[t]), t_max=t_max)
            vmask = compute_valid_action_mask_v2(
                stacks=st.stacks,
                remaining_sec=float(st.remaining_sec),
                lock_ready=(not st.lock_used),
                flip_ready=(not st.flip_used),
                upnl_positive=(upnl > 0.0),
                unrealized_roe_pct=roe_pct,
                fee_bp=fee_bp,
                t_max=float(t_max),
                allow_renew=True,
                allow_flip=True,
            )
            qv = np_q_v2.predict_q_step(z_dir_seq[t], z_reg_seq[t], lc16)
            act = int(np.argmax(np.where(vmask, qv, -1e9)))
        else:
            raise ValueError(f"Unknown cont_mode={cont_mode!r}")

        res = apply_arena_action_and_advance_1s_v2(
            st,
            act,
            float(bids[t]),
            float(asks[t]),
            float(bids[t + 1]),
            float(asks[t + 1]),
            is_last_bar=(t + 1 >= L - 1),
            t_max=t_max,
        )
        if res is not None:
            return res
        t += 1

    return settle_close_now_v2(st, float(bids[-1]), float(asks[-1]), "SEGMENT_END")


def _worker_build_counterfactual_v2_chunk(
    args: tuple[list[dict[str, Any]], float, int, FastNumpyQSocketV2 | None, int],
) -> dict[str, np.ndarray]:
    """Build 180s unclipped counterfactual targets for Stage 1 or Stage 2 FQI.

    Stage 1 (`stage == 1`):
      Unbiased full-180s continuation (`pure_hold_180`, gamma=1.0, ZERO narrow SL).
    Stage 2 (`stage == 2`):
      18s unclipped commitment window + computes BOTH pure Stage-1 rollout (`y_q_pure`, lambda=0.0)
      and 50/50 convex multi-horizon backup (`y_q_blend = 0.5*R_q1 + 0.5*R_hold180`, lambda=0.5).
    """
    episodes, p_th, stage, np_q_s1, seed_offset = args
    rng = np.random.default_rng(SEED + seed_offset)

    s_list: list[np.ndarray] = []
    yq_pure_list: list[np.ndarray] = []
    yq_blend_list: list[np.ndarray] = []
    vm_list: list[np.ndarray] = []
    wt_list: list[float] = []

    commit_steps_s2 = {
        ACTION_HOLD: 18,
        ACTION_CLOSE: 0,
        ACTION_RENEW_SHOT: 18,
        ACTION_LOCK: 18,
        ACTION_FLIP: 18,
    }

    for ep in episodes:
        bids = ep["bid"]
        asks = ep["ask"]
        probs = ep["probs"]
        sp_arr = ep["spread_bp"]
        h2_seq = ep["h2_penult"]
        fee_bp = ep["fee_bp"]
        fee_group = ep["fee_group"]
        L = len(bids)
        if L < 70:
            continue

        z_dir_seq = z_reg_seq = None
        if np_q_s1 is not None:
            z_dir_seq, z_reg_seq = np_q_s1.precompute_episode_h2(h2_seq)

        regimes = ["pure_hold_180", "explore_180"]
        if stage == 2 and np_q_s1 is not None:
            regimes.append("on_policy_q")

        for reg in regimes:
            st = open_arena_sim_state_v2(
                side0=ep["side0"],
                bid0=float(bids[0]),
                ask0=float(asks[0]),
                fee_bp=fee_bp,
                fee_group=fee_group,
                p_l0=float(probs[0, 1]),
                p_s0=float(probs[0, 2]),
                t_max=T_MAX_V2_SEC,
            )
            t = 1
            offset_mod = int(rng.integers(0, 6))
            ep_start_idx = len(yq_pure_list)

            while t < L - 2:
                upnl, _eq, roe_pct = mark_sim_state_v2(st, float(bids[t]), float(asks[t]))
                vmask = compute_valid_action_mask_v2(
                    stacks=st.stacks,
                    remaining_sec=float(st.remaining_sec),
                    lock_ready=(not st.lock_used),
                    flip_ready=(not st.flip_used),
                    upnl_positive=(upnl > 0.0),
                    unrealized_roe_pct=roe_pct,
                    fee_bp=fee_bp,
                    t_max=float(T_MAX_V2_SEC),
                    allow_renew=True,
                    allow_flip=True,
                )

                in_dense_win = (st.hold_total_sec >= 100) or (st.remaining_sec <= 60)
                should_sample = (t % 4 == (offset_mod % 4)) if in_dense_win else (t % 6 == offset_mod)

                if should_sample:
                    yq_pure = np.zeros(NUM_ACTIONS, dtype=np.float32)
                    yq_blend = np.zeros(NUM_ACTIONS, dtype=np.float32)

                    for a in range(NUM_ACTIONS):
                        if not vmask[a]:
                            continue
                        st_b = st.clone()
                        res_step = apply_arena_action_and_advance_1s_v2(
                            st_b,
                            a,
                            float(bids[t]),
                            float(asks[t]),
                            float(bids[t + 1]),
                            float(asks[t + 1]),
                            is_last_bar=(t + 1 >= L - 1),
                            t_max=T_MAX_V2_SEC,
                        )
                        if res_step is not None:
                            v_p = float(res_step["net_pnl_usdt"])
                            v_b = v_p
                        elif stage == 1:
                            res_h = _simulate_continuation_v2(
                                ep, st_b, t + 1, cont_mode="pure_hold_180", t_max=T_MAX_V2_SEC
                            )
                            v_p = float(res_h["net_pnl_usdt"])
                            v_b = v_p
                        else:
                            # Stage 2: 18s unclipped commitment window, then dual continuation
                            c_steps = max(0, commit_steps_s2[a] - 1)
                            res_comm, next_t = _step_unclipped_hold_window(
                                ep, st_b, t + 1, c_steps, t_max=T_MAX_V2_SEC
                            )
                            if res_comm is not None:
                                v_p = float(res_comm["net_pnl_usdt"])
                                v_b = v_p
                            else:
                                st_h = st_b.clone()
                                res_q1 = _simulate_continuation_v2(
                                    ep,
                                    st_b,
                                    next_t,
                                    cont_mode="q_socket_v2",
                                    np_q_v2=np_q_s1,
                                    z_dir_seq=z_dir_seq,
                                    z_reg_seq=z_reg_seq,
                                    t_max=T_MAX_V2_SEC,
                                )
                                res_h180 = _simulate_continuation_v2(
                                    ep,
                                    st_h,
                                    next_t,
                                    cont_mode="pure_hold_180",
                                    t_max=T_MAX_V2_SEC,
                                )
                                v_q1 = float(res_q1["net_pnl_usdt"])
                                v_h180 = float(res_h180["net_pnl_usdt"])
                                v_p = v_q1
                                v_b = 0.5 * v_q1 + 0.5 * v_h180

                        yq_pure[a] = v_p
                        yq_blend[a] = v_b

                    lc16 = _make_lc16_from_state(st, roe_pct, fee_bp, float(sp_arr[t]), t_max=T_MAX_V2_SEC)
                    s_list.append(np.concatenate([h2_seq[t], lc16]))
                    yq_pure_list.append(yq_pure)
                    yq_blend_list.append(yq_blend)
                    vm_list.append(vmask)

                # Step behavior trajectory forward 1s (ZERO narrow -18%/-25% SL!)
                if reg == "pure_hold_180":
                    b_act = ACTION_HOLD
                elif reg == "explore_180":
                    p_opp = float(probs[t, 2] if st.side == 1 else probs[t, 1])
                    if vmask[ACTION_RENEW_SHOT] and rng.random() < 0.25:
                        b_act = ACTION_RENEW_SHOT
                    elif vmask[ACTION_LOCK] and st.hold_total_sec >= 90 and rng.random() < 0.15:
                        b_act = ACTION_LOCK
                    elif (
                        vmask[ACTION_FLIP]
                        and st.hold_total_sec >= 45
                        and roe_pct < -4.0
                        and p_opp >= p_th
                        and rng.random() < 0.10
                    ):
                        b_act = ACTION_FLIP
                    else:
                        b_act = ACTION_HOLD
                else:  # on_policy_q
                    assert np_q_s1 is not None and z_dir_seq is not None and z_reg_seq is not None
                    lc16_now = _make_lc16_from_state(st, roe_pct, fee_bp, float(sp_arr[t]), t_max=T_MAX_V2_SEC)
                    qv = np_q_s1.predict_q_step(z_dir_seq[t], z_reg_seq[t], lc16_now)
                    b_act = int(np.argmax(np.where(vmask, qv, -1e9)))

                done = apply_arena_action_and_advance_1s_v2(
                    st,
                    b_act,
                    float(bids[t]),
                    float(asks[t]),
                    float(bids[t + 1]),
                    float(asks[t + 1]),
                    is_last_bar=(t + 1 >= L - 1),
                    t_max=T_MAX_V2_SEC,
                )
                if done is not None:
                    break
                t += 1

            n_added = len(yq_pure_list) - ep_start_idx
            if n_added > 0:
                wt_list.extend([1.0 / float(n_added)] * n_added)

    if not yq_pure_list:
        return {
            "s_v2": np.zeros((0, STATE_V2_DIM), dtype=np.float32),
            "y_q_pure": np.zeros((0, NUM_ACTIONS), dtype=np.float32),
            "y_q_blend": np.zeros((0, NUM_ACTIONS), dtype=np.float32),
            "vmask": np.zeros((0, NUM_ACTIONS), dtype=np.bool_),
            "weights": np.zeros(0, dtype=np.float32),
        }
    return {
        "s_v2": np.stack(s_list, axis=0),
        "y_q_pure": np.stack(yq_pure_list, axis=0),
        "y_q_blend": np.stack(yq_blend_list, axis=0),
        "vmask": np.stack(vm_list, axis=0),
        "weights": np.asarray(wt_list, dtype=np.float32),
    }


def build_counterfactual_v2_parallel(
    episodes: list[dict[str, Any]],
    p_th: float,
    stage: int,
    np_q_s1: FastNumpyQSocketV2 | None = None,
    n_workers: int = 12,
) -> dict[str, np.ndarray]:
    if not episodes:
        raise RuntimeError("Empty episodes passed to v2 counterfactual builder")
    chunks = [episodes[i::n_workers] for i in range(n_workers) if episodes[i::n_workers]]
    tasks = [(ch, p_th, stage, np_q_s1, idx * 17 + stage * 1000) for idx, ch in enumerate(chunks)]
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
        parts = list(ex.map(_worker_build_counterfactual_v2_chunk, tasks))
    w_cat = np.concatenate([p["weights"] for p in parts], axis=0)
    if len(w_cat) > 0:
        w_cat = w_cat / max(float(w_cat.mean()), 1e-9)
    return {
        "s_v2": np.concatenate([p["s_v2"] for p in parts], axis=0),
        "y_q_pure": np.concatenate([p["y_q_pure"] for p in parts], axis=0),
        "y_q_blend": np.concatenate([p["y_q_blend"] for p in parts], axis=0),
        "vmask": np.concatenate([p["vmask"] for p in parts], axis=0),
        "weights": w_cat,
    }


# ---------------------------------------------------------------------------
# Weighted CLOSE-Anchored Huber Training
# ---------------------------------------------------------------------------

def compute_weighted_q_loss_v2(
    q_pred: torch.Tensor,
    y_true: torch.Tensor,
    vmask: torch.Tensor,
    lc_tensor: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Per-sample weighted CLOSE-Anchored SmoothL1 loss (`beta=0.80` ROE)."""
    stacks = lc_tensor[:, 6:7] * 5.0
    init_margin = DEFAULT_CLIP_MARGIN_USDT * stacks

    adv_pred = (q_pred - q_pred[:, ACTION_CLOSE : ACTION_CLOSE + 1]) / init_margin
    adv_true = (y_true - y_true[:, ACTION_CLOSE : ACTION_CLOSE + 1]) / init_margin

    adv_mask = vmask.float().clone()
    adv_mask[:, ACTION_CLOSE] = 0.0
    elem_loss = F.smooth_l1_loss(adv_pred, adv_true, reduction="none", beta=0.80)
    w = sample_weights.view(-1, 1) * adv_mask
    return (elem_loss * w).sum() / torch.clamp(w.sum(), min=1.0)


def train_q_socket_v2_once(
    tr_ds: dict[str, np.ndarray],
    va_ds: dict[str, np.ndarray],
    *,
    y_key: str,
    arch_name: str,
    weight_decay: float,
    epochs: int = 18,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    dropout: float = 0.20,
    seed: int = SEED,
) -> tuple[LifecycleQSocketV2, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    acfg = ARCH_CANDIDATES_V2[arch_name]
    socket = LifecycleQSocketV2(
        h2_dim=H2_PENULT_DIM,
        lc_dim=LIFECYCLE_V2_SCALAR_DIM,
        d_dir=acfg["d_dir"],
        d_reg=acfg["d_reg"],
        d_hid=acfg["d_hid"],
        d_hid2=acfg["d_hid2"],
        dropout=dropout,
    )

    x_tr = tr_ds["s_v2"]
    y_tr = tr_ds[y_key]
    m_tr = tr_ds["vmask"]
    w_tr = tr_ds["weights"]

    x_va = torch.from_numpy(va_ds["s_v2"])
    y_va = torch.from_numpy(va_ds[y_key])
    m_va = torch.from_numpy(va_ds["vmask"])
    w_va = torch.from_numpy(va_ds["weights"])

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
    n_va = len(x_va)
    best_val_loss = 1e9
    best_sd = None

    for _ep in range(1, epochs + 1):
        socket.train()
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, batch_size):
            b = perm[st : st + batch_size]
            xb = torch.from_numpy(x_tr[b])
            yb = torch.from_numpy(y_tr[b])
            mb = torch.from_numpy(m_tr[b])
            wb = torch.from_numpy(w_tr[b])

            qp = socket(xb)
            loss = compute_weighted_q_loss_v2(qp, yb, mb, xb[:, H2_PENULT_DIM:], wb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(socket.parameters(), 1.0)
            opt.step()

        socket.eval()
        with torch.no_grad():
            val_loss = 0.0
            for st in range(0, n_va, 4096):
                xsl = x_va[st : st + 4096]
                qp = socket(xsl)
                vl = compute_weighted_q_loss_v2(
                    qp,
                    y_va[st : st + 4096],
                    m_va[st : st + 4096],
                    xsl[:, H2_PENULT_DIM:],
                    w_va[st : st + 4096],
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
# Unified Policy Simulation & Comprehensive Summarization (All-10, B+C, A/B/C)
# ---------------------------------------------------------------------------

def _select_action_unified(
    policy_id: str,
    st: ArenaSimStateV2,
    roe_pct: float,
    upnl: float,
    fee_bp: float,
    curr_spread_bp: float,
    t_max: int,
    np_q_v1: FastNumpyQSocket | None = None,
    z_dir_v1_t: np.ndarray | None = None,
    z_reg_v1_t: np.ndarray | None = None,
    np_q_v2: FastNumpyQSocketV2 | None = None,
    z_dir_v2_t: np.ndarray | None = None,
    z_reg_v2_t: np.ndarray | None = None,
) -> int:
    close_fee_roe = st.base_leverage * st.fee_rate * 100.0

    if policy_id in ("A_static_60s", "A_static_180s"):
        if roe_pct >= (20.0 + close_fee_roe):
            return ACTION_CLOSE
        if roe_pct <= -18.0:
            return ACTION_CLOSE
        if (not st.lock_used) and upnl > 0.0 and roe_pct >= 10.0:
            return ACTION_LOCK
        return ACTION_HOLD

    if policy_id == "E_pure_hold_180s":
        return ACTION_HOLD

    if policy_id == "C_v1_180s":
        assert np_q_v1 is not None and z_dir_v1_t is not None and z_reg_v1_t is not None
        if roe_pct <= -18.0:
            return ACTION_CLOSE
        lc9 = _make_lc9_v1_tmax(st, roe_pct, fee_bp, curr_spread_bp, t_max=t_max)  # type: ignore[arg-type]
        vmask = compute_valid_action_mask_v1_tmax(
            stacks=st.stacks,
            remaining_sec=float(st.remaining_sec),
            t_max=t_max,
            lock_ready=(not st.lock_used),
            flip_ready=(not st.flip_used),
            upnl_positive=(upnl > 0.0),
            unrealized_roe_pct=roe_pct,
            fee_bp=fee_bp,
            allow_renew=True,
            allow_flip=True,
        )
        qv = np_q_v1.predict_q_step(z_dir_v1_t, z_reg_v1_t, lc9)
        return int(np.argmax(np.where(vmask, qv, -1e9)))

    if policy_id in ("C_v2_180s", "C_v2_180s_norenew"):
        assert np_q_v2 is not None and z_dir_v2_t is not None and z_reg_v2_t is not None
        allow_renew = policy_id == "C_v2_180s"
        lc16 = _make_lc16_from_state(st, roe_pct, fee_bp, curr_spread_bp, t_max=t_max)
        vmask = compute_valid_action_mask_v2(
            stacks=st.stacks,
            remaining_sec=float(st.remaining_sec),
            lock_ready=(not st.lock_used),
            flip_ready=(not st.flip_used),
            upnl_positive=(upnl > 0.0),
            unrealized_roe_pct=roe_pct,
            fee_bp=fee_bp,
            t_max=float(t_max),
            allow_renew=allow_renew,
            allow_flip=True,
        )
        qv = np_q_v2.predict_q_step(z_dir_v2_t, z_reg_v2_t, lc16)
        return int(np.argmax(np.where(vmask, qv, -1e9)))

    raise ValueError(f"Unknown policy_id={policy_id!r}")


def _summarize_slice_records(records: list[dict[str, Any]]) -> dict[str, Any]:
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
    action_counts = {name: 0 for name in ACTION_NAMES}
    for r in records:
        er = str(r["end_reason"])
        end_reasons[er] = end_reasons.get(er, 0) + 1
        rac = r.get("round_action_counts", {})
        for name in ACTION_NAMES:
            action_counts[name] += int(rac.get(name, 0))

    tot_acts = max(1, sum(action_counts.values()))
    action_pct = {name: round(action_counts[name] / tot_acts * 100.0, 3) for name in ACTION_NAMES}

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
        "action_pct": action_pct,
    }


def summarize_v2_records(records: list[dict[str, Any]], *, include_breakdowns: bool = True) -> dict[str, Any]:
    """Summarize chronological round records for All-10, Group B+C (7 symbols), A/B/C, and per-symbol."""
    ordered = sorted(records, key=lambda r: (r["entry_sec"], r["sym"]))
    top = _summarize_slice_records(ordered)
    if top.get("rounds", 0) == 0:
        return top

    bc_recs = [r for r in ordered if r["fee_group"] in ("B", "C")]
    if include_breakdowns:
        top["group_bc_7_symbols"] = _summarize_slice_records(bc_recs)
    else:
        if bc_recs:
            bp = np.array([r["net_pnl_usdt"] for r in bc_recs], dtype=np.float64)
            bn = np.array([r["notional_usdt"] for r in bc_recs], dtype=np.float64)
            top["group_bc_7_symbols"] = {
                "rounds": len(bc_recs),
                "ev_bp": round((float(bp.mean()) / max(float(bn.mean()), 1e-9)) * 1e4, 2),
            }
        else:
            top["group_bc_7_symbols"] = {"rounds": 0, "ev_bp": 0.0}
        return top

    by_group: dict[str, dict[str, Any]] = {}
    for grp in ("A", "B", "C"):
        g_recs = [r for r in ordered if r["fee_group"] == grp]
        if g_recs:
            by_group[grp] = _summarize_slice_records(g_recs)
    top["by_group"] = by_group

    by_symbol: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS_10:
        s_recs = [r for r in ordered if r["sym"] == sym]
        if s_recs:
            s_sum = _summarize_slice_records(s_recs)
            s_sum["fee_group"] = s_recs[0]["fee_group"]
            by_symbol[sym] = s_sum
    top["by_symbol"] = by_symbol
    return top


def evaluate_paired_v2(
    episodes: list[dict[str, Any]],
    policy_id: str,
    t_max: int,
    *,
    np_q_v1: FastNumpyQSocket | None = None,
    precomp_v1: list[tuple[np.ndarray, np.ndarray]] | None = None,
    np_q_v2: FastNumpyQSocketV2 | None = None,
    precomp_v2: list[tuple[np.ndarray, np.ndarray]] | None = None,
    include_breakdowns: bool = True,
) -> dict[str, Any]:
    """Evaluate any policy on identical paired episodes (chronologically ordered)."""
    ordered_indices = sorted(range(len(episodes)), key=lambda idx: (episodes[idx]["entry_sec"], episodes[idx]["sym"]))
    records: list[dict[str, Any]] = []

    for idx in ordered_indices:
        ep = episodes[idx]
        bids = ep["bid"]
        asks = ep["ask"]
        probs = ep["probs"]
        sp_arr = ep["spread_bp"]
        fee_bp = ep["fee_bp"]
        fee_group = ep["fee_group"]
        L = len(bids)

        zd1 = zr1 = zd2 = zr2 = None
        if np_q_v1 is not None:
            if precomp_v1 is not None:
                zd1, zr1 = precomp_v1[idx]
            else:
                zd1, zr1 = np_q_v1.precompute_episode_h2(ep["h2_penult"])
        if np_q_v2 is not None:
            if precomp_v2 is not None:
                zd2, zr2 = precomp_v2[idx]
            else:
                zd2, zr2 = np_q_v2.precompute_episode_h2(ep["h2_penult"])

        st = open_arena_sim_state_v2(
            side0=ep["side0"],
            bid0=float(bids[0]),
            ask0=float(asks[0]),
            fee_bp=fee_bp,
            fee_group=fee_group,
            p_l0=float(probs[0, 1]),
            p_s0=float(probs[0, 2]),
            t_max=t_max,
        )
        round_acts = {name: 0 for name in ACTION_NAMES}
        settled = None
        t = 1
        while t < L - 1:
            upnl, _eq, roe_pct = mark_sim_state_v2(st, float(bids[t]), float(asks[t]))
            act = _select_action_unified(
                policy_id=policy_id,
                st=st,
                roe_pct=roe_pct,
                upnl=upnl,
                fee_bp=fee_bp,
                curr_spread_bp=float(sp_arr[t]),
                t_max=t_max,
                np_q_v1=np_q_v1,
                z_dir_v1_t=zd1[t] if zd1 is not None else None,
                z_reg_v1_t=zr1[t] if zr1 is not None else None,
                np_q_v2=np_q_v2,
                z_dir_v2_t=zd2[t] if zd2 is not None else None,
                z_reg_v2_t=zr2[t] if zr2 is not None else None,
            )
            round_acts[ACTION_NAMES[act]] += 1
            settled = apply_arena_action_and_advance_1s_v2(
                st,
                act,
                float(bids[t]),
                float(asks[t]),
                float(bids[t + 1]),
                float(asks[t + 1]),
                is_last_bar=(t + 1 >= L - 1),
                t_max=t_max,
            )
            if settled is not None:
                break
            t += 1

        if settled is None:
            settled = settle_close_now_v2(st, float(bids[-1]), float(asks[-1]), "SEGMENT_END")
        settled["sym"] = ep["sym"]
        settled["fee_group"] = fee_group
        settled["day"] = ep["day"]
        settled["entry_sec"] = ep["entry_sec"]
        settled["round_action_counts"] = round_acts
        records.append(settled)

    return summarize_v2_records(records, include_breakdowns=include_breakdowns)


def evaluate_stream_v2(
    day_streams: list[dict[str, Any]],
    policy_id: str,
    t_max: int,
    *,
    np_q_v1: FastNumpyQSocket | None = None,
    precomp_v1: list[tuple[np.ndarray, np.ndarray]] | None = None,
    np_q_v2: FastNumpyQSocketV2 | None = None,
    precomp_v2: list[tuple[np.ndarray, np.ndarray]] | None = None,
    cooldown_sec: int = 5,
) -> dict[str, Any]:
    """Evaluate any policy on natural continuous sequential per-symbol stream (5s cooldown)."""
    all_records: list[dict[str, Any]] = []

    for ds_idx, ds in enumerate(day_streams):
        g2l = ds["g2l"]
        seg = ds["seg"]
        sec = ds["sec"]
        bids = ds["bid"]
        asks = ds["ask"]
        sp_arr = ds["spread_bp"]
        probs = ds["probs"]
        fee_bp = ds["fee_bp"]
        fee_group = ds["fee_group"]
        n_tot = ds["n_tot"]

        zd1 = zr1 = zd2 = zr2 = None
        if np_q_v1 is not None:
            if precomp_v1 is not None:
                zd1, zr1 = precomp_v1[ds_idx]
            else:
                zd1, zr1 = np_q_v1.precompute_episode_h2(ds["h2_penult"])
        if np_q_v2 is not None:
            if precomp_v2 is not None:
                zd2, zr2 = precomp_v2[ds_idx]
            else:
                zd2, zr2 = np_q_v2.precompute_episode_h2(ds["h2_penult"])

        next_ok_bar = -1
        for i0, side0 in ds["strict_cands"]:
            if i0 < next_ok_bar:
                continue
            l0 = int(g2l[i0])
            if l0 < 0:
                continue
            st = open_arena_sim_state_v2(
                side0=side0,
                bid0=float(bids[l0]),
                ask0=float(asks[l0]),
                fee_bp=fee_bp,
                fee_group=fee_group,
                p_l0=float(probs[l0, 1]),
                p_s0=float(probs[l0, 2]),
                t_max=t_max,
            )
            round_acts = {name: 0 for name in ACTION_NAMES}
            cur = i0 + 1
            settled = None
            exit_bar = cur

            while cur < n_tot - 1 and seg[cur] == seg[i0] and seg[cur + 1] == seg[i0]:
                lc_idx = int(g2l[cur])
                ln_idx = int(g2l[cur + 1])
                if lc_idx < 0 or ln_idx < 0:
                    settled = settle_close_now_v2(
                        st,
                        float(bids[int(g2l[cur - 1])]),
                        float(asks[int(g2l[cur - 1])]),
                        "SEGMENT_END",
                    )
                    exit_bar = cur
                    break

                upnl, _eq, roe_pct = mark_sim_state_v2(st, float(bids[lc_idx]), float(asks[lc_idx]))
                act = _select_action_unified(
                    policy_id=policy_id,
                    st=st,
                    roe_pct=roe_pct,
                    upnl=upnl,
                    fee_bp=fee_bp,
                    curr_spread_bp=float(sp_arr[lc_idx]),
                    t_max=t_max,
                    np_q_v1=np_q_v1,
                    z_dir_v1_t=zd1[lc_idx] if zd1 is not None else None,
                    z_reg_v1_t=zr1[lc_idx] if zr1 is not None else None,
                    np_q_v2=np_q_v2,
                    z_dir_v2_t=zd2[lc_idx] if zd2 is not None else None,
                    z_reg_v2_t=zr2[lc_idx] if zr2 is not None else None,
                )
                round_acts[ACTION_NAMES[act]] += 1
                is_last = (cur + 2 >= n_tot) or (seg[cur + 2] != seg[i0]) or (g2l[cur + 2] < 0)
                settled = apply_arena_action_and_advance_1s_v2(
                    st,
                    act,
                    float(bids[lc_idx]),
                    float(asks[lc_idx]),
                    float(bids[ln_idx]),
                    float(asks[ln_idx]),
                    is_last_bar=is_last,
                    t_max=t_max,
                )
                if settled is not None:
                    exit_bar = cur + 1 if act != ACTION_CLOSE else cur
                    break
                cur += 1

            if settled is None:
                last_l = int(g2l[max(i0, cur - 1)])
                settled = settle_close_now_v2(st, float(bids[last_l]), float(asks[last_l]), "SEGMENT_END")
                exit_bar = cur

            settled["sym"] = ds["sym"]
            settled["fee_group"] = fee_group
            settled["day"] = ds["day"]
            settled["entry_sec"] = int(sec[i0])
            settled["round_action_counts"] = round_acts
            all_records.append(settled)
            next_ok_bar = exit_bar + cooldown_sec

    return summarize_v2_records(all_records)


# ---------------------------------------------------------------------------
# Strict Validation-Only Prior Calibration & Model Selection (ZERO OOS TOUCH)
# ---------------------------------------------------------------------------

def _val_selection_score(val_paired: dict[str, Any], val_stream: dict[str, Any]) -> tuple[float, bool]:
    """Val-only ranking score + non-degeneracy check (75s <= hold <= 172s, TIME_UP <= 92%)."""
    hold_s = float(val_paired["mean_hold_sec"])
    tu_pct = float(val_paired["time_up_pct"])
    non_degen = (75.0 <= hold_s <= 172.0) and (tu_pct <= 92.0)
    bc_ev = float(val_paired.get("group_bc_7_symbols", {}).get("ev_bp", 0.0))
    score = (
        0.50 * float(val_paired["ev_bp"])
        + 0.50 * float(val_stream["ev_bp"])
        + 0.25 * bc_ev
        + 4.00 * float(val_paired["bootstrap_p05_usdt"])
        - 0.15 * float(val_paired["max_drawdown_pct"])
    )
    return score, non_degen


_VAL_CAL_STATE: dict[str, Any] = {}


def _worker_screen_prior_chunk(prior_chunk: list[np.ndarray]) -> list[tuple[float, bool, np.ndarray]]:
    np_q: FastNumpyQSocketV2 = _VAL_CAL_STATE["np_q"]
    val_eps: list[dict[str, Any]] = _VAL_CAL_STATE["val_eps"]
    pre_ep: list[tuple[np.ndarray, np.ndarray]] = _VAL_CAL_STATE["pre_ep"]
    out: list[tuple[float, bool, np.ndarray]] = []
    for cand in prior_chunk:
        np_q.set_action_prior(cand)
        vp = evaluate_paired_v2(
            val_eps,
            "C_v2_180s",
            T_MAX_V2_SEC,
            np_q_v2=np_q,
            precomp_v2=pre_ep,
            include_breakdowns=False,
        )
        hold_s = float(vp["mean_hold_sec"])
        tu_pct = float(vp["time_up_pct"])
        nd = (75.0 <= hold_s <= 172.0) and (tu_pct <= 92.0)
        bc_ev = float(vp.get("group_bc_7_symbols", {}).get("ev_bp", 0.0))
        proxy = (
            float(vp["ev_bp"])
            + 0.25 * bc_ev
            + 4.00 * float(vp["bootstrap_p05_usdt"])
            - 0.15 * float(vp["max_drawdown_pct"])
        )
        out.append((proxy, nd, cand))
    return out


def calibrate_action_prior_on_val(
    socket: LifecycleQSocketV2,
    val_eps: list[dict[str, Any]],
    val_streams: list[dict[str, Any]],
    n_workers: int = 12,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], float, bool]:
    """Calibrate 5-dim stopping-margin `action_prior` strictly on Validation (`2026-12-23..24`)."""
    np_q = FastNumpyQSocketV2(socket)
    pre_ep = [np_q.precompute_episode_h2(ep["h2_penult"]) for ep in val_eps]
    pre_st = [np_q.precompute_episode_h2(ds["h2_penult"]) for ds in val_streams]

    grid: list[np.ndarray] = [np.zeros(NUM_ACTIONS, dtype=np.float32)]
    seen = {(0.0, 0.0, 0.0, 0.0, 0.0)}
    for b_hold in (0.0, 0.010, 0.020, 0.035):
        for b_lock in (-0.015, 0.0, 0.010):
            for b_renew in (-0.025, -0.010, 0.0):
                for b_flip in (-0.030, -0.015, 0.0):
                    key = (b_hold, 0.0, b_renew, b_lock, b_flip)
                    if key not in seen:
                        seen.add(key)
                        grid.append(np.array(key, dtype=np.float32))

    # Stage A: 12-worker parallel screen across all grid priors on Val Paired (402 episodes)
    _VAL_CAL_STATE["np_q"] = np_q
    _VAL_CAL_STATE["val_eps"] = val_eps
    _VAL_CAL_STATE["pre_ep"] = pre_ep
    chunks = [grid[i::n_workers] for i in range(n_workers) if grid[i::n_workers]]
    with ProcessPoolExecutor(max_workers=min(n_workers, len(chunks))) as ex:
        screened = [item for part in ex.map(_worker_screen_prior_chunk, chunks) for item in part]
    _VAL_CAL_STATE.clear()

    # Always include zero-prior plus top 10 non-degenerate (and top 4 overall fallback)
    nd_sorted = sorted([x for x in screened if x[1]], key=lambda x: x[0], reverse=True)
    all_sorted = sorted(screened, key=lambda x: x[0], reverse=True)
    top_priors: list[np.ndarray] = [grid[0]]
    chosen_keys = {(0.0, 0.0, 0.0, 0.0, 0.0)}
    for item in (nd_sorted[:10] + all_sorted[:4]):
        k = tuple(float(v) for v in item[2])
        if k not in chosen_keys:
            chosen_keys.add(k)
            top_priors.append(item[2])

    # Stage B: full Val Paired + Val Stream scoring on top shortlisted priors
    best_nd_tuple = None
    best_any_tuple = None
    for cand in top_priors:
        np_q.set_action_prior(cand)
        vp = evaluate_paired_v2(val_eps, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_q, precomp_v2=pre_ep)
        vs = evaluate_stream_v2(val_streams, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_q, precomp_v2=pre_st)
        sc, nd = _val_selection_score(vp, vs)
        entry = (sc, nd, cand, vp, vs)
        if best_any_tuple is None or sc > best_any_tuple[0]:
            best_any_tuple = entry
        if nd and (best_nd_tuple is None or sc > best_nd_tuple[0]):
            best_nd_tuple = entry

    winner = best_nd_tuple if best_nd_tuple is not None else best_any_tuple
    assert winner is not None
    w_score, w_nd, w_prior, w_vp, w_vs = winner
    with torch.no_grad():
        socket.action_prior.copy_(torch.from_numpy(w_prior))
    return w_prior, w_vp, w_vs, float(w_score), bool(w_nd)


# ---------------------------------------------------------------------------
# Single-Core (`OMP_NUM_THREADS=1`) Latency Benchmark
# ---------------------------------------------------------------------------

def run_single_core_latency_benchmark(
    q_v2_path: Path,
    backbone_path: Path,
    n_iters: int = 500,
) -> dict[str, Any]:
    import sniped_agent_sdk as sdk

    torch.set_num_threads(1)
    policy = LifecycleQPolicyV2(
        q_socket_path=q_v2_path,
        backbone_path=backbone_path,
        enforce_single_thread=True,
    )

    rng = np.random.default_rng(SEED)
    px = 2500.0
    bars: list[Any] = []
    for i in range(120):
        px *= 1.0 + float(rng.normal(0.0, 1.5e-4))
        bars.append(
            sdk.Bar(
                open=px * 0.99995,
                high=px * 1.00015,
                low=px * 0.99985,
                close=px,
                volume=float(rng.uniform(2.0, 25.0)),
                flow=float(rng.uniform(-0.8, 0.8)),
                timestamp=f"2026-12-27T12:{(i // 60) % 60:02d}:{i % 60:02d}Z",
                bid=px * 0.99996,
                ask=px * 1.00004,
                bid_qty=12.0,
                ask_qty=10.0,
            )
        )

    h2_dummy = np.zeros(H2_PENULT_DIM, dtype=np.float32)
    ctx = sdk.TickContext(
        round_summary={
            "symbol": "ZEC-USDT",
            "round_id": "bench-v2",
            "round_number": 1,
            "status": "RUNNING",
            "position_side": "LONG",
            "position_stacks": 1,
            "remaining_seconds": 95.0,
            "duration_seconds": 180.0,
            "elapsed_seconds": 85.0,
            "effective_leverage": 100,
            "base_leverage": 100,
            "taker_fee_rate": 0.00020,
            "mark_price": bars[-1].close,
            "skills": [
                {"code": "LOCK", "status": "READY"},
                {"code": "FLIP", "status": "READY"},
            ],
        },
        features={"unrealized_roe_pct": 8.5, "vol_15s_bps": 10.0, "delta_1s": 0.2},
        policy={},
        bars=bars,
    )

    # Warmup
    for _ in range(30):
        policy.decide_from_h2(
            h2_dummy,
            side="LONG",
            unrealized_roe_pct=8.5,
            mfe_roe_pct=11.0,
            mae_roe_pct=-2.5,
            remaining_sec=95.0,
            stacks=1,
            fee_bp=2.0,
            curr_spread_bp=0.4,
            entry_spread_bp=0.35,
            fee_group="B",
            hold_total_sec=85.0,
        )
        policy.decide_on_tick(ctx)

    lat_sock = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter_ns()
        policy.decide_from_h2(
            h2_dummy,
            side="LONG",
            unrealized_roe_pct=8.5,
            mfe_roe_pct=11.0,
            mae_roe_pct=-2.5,
            remaining_sec=95.0,
            stacks=1,
            fee_bp=2.0,
            curr_spread_bp=0.4,
            entry_spread_bp=0.35,
            fee_group="B",
            hold_total_sec=85.0,
        )
        lat_sock[i] = (time.perf_counter_ns() - t0) / 1e6

    lat_e2e = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter_ns()
        policy.decide_on_tick(ctx)
        lat_e2e[i] = (time.perf_counter_ns() - t0) / 1e6

    return {
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "1"),
        "torch_num_threads": int(torch.get_num_threads()),
        "n_iters": int(n_iters),
        "socket_only_ms": {
            "mean": round(float(lat_sock.mean()), 4),
            "p50": round(float(np.percentile(lat_sock, 50)), 4),
            "p95": round(float(np.percentile(lat_sock, 95)), 4),
            "p99": round(float(np.percentile(lat_sock, 99)), 4),
        },
        "e2e_tick_120bars_ms": {
            "mean": round(float(lat_e2e.mean()), 4),
            "p50": round(float(np.percentile(lat_e2e, 50)), 4),
            "p95": round(float(np.percentile(lat_e2e, 95)), 4),
            "p99": round(float(np.percentile(lat_e2e, 99)), 4),
        },
    }


# ---------------------------------------------------------------------------
# Pretty Console Printing
# ---------------------------------------------------------------------------

def print_comparison_table(title: str, results_map: dict[str, dict[str, Any]], slice_key: str | None = None) -> None:
    print(f"\n{'=' * 136}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * 136}", flush=True)
    hdr = (
        f"{'Policy':<24} | {'Rnds':>4} | {'WR %':>6} | {'EV(bp)':>7} | {'EV($)':>8} | "
        f"{'TU %':>6} | {'Hold':>6} | {'MFE/MAE ROE%':>14} | {'P05($)':>8} | {'MaxDD%':>6} | {'Grp A/B/C EV(bp)':>21}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for label, res in results_map.items():
        r = res if slice_key is None else res.get(slice_key, {})
        if r.get("rounds", 0) == 0:
            continue
        if slice_key is None:
            ga = res.get("by_group", {}).get("A", {}).get("ev_bp", float("nan"))
            gb = res.get("by_group", {}).get("B", {}).get("ev_bp", float("nan"))
            gc = res.get("by_group", {}).get("C", {}).get("ev_bp", float("nan"))
            g_str = f"{ga:+.2f}/{gb:+.2f}/{gc:+.2f}"
        else:
            gb = res.get("by_group", {}).get("B", {}).get("ev_bp", float("nan"))
            gc = res.get("by_group", {}).get("C", {}).get("ev_bp", float("nan"))
            g_str = f"--/{gb:+.2f}/{gc:+.2f}"
        mfe_mae = f"+{r['mfe_roe_pct']:.1f}/{r['mae_roe_pct']:.1f}"
        print(
            f"{label:<24} | {r['rounds']:4d} | {r['win_rate_pct']:5.1f}% | "
            f"{r['ev_bp']:+7.2f} | {r['ev_usdt']:+8.4f} | {r['time_up_pct']:5.1f}% | "
            f"{r['mean_hold_sec']:5.1f}s | {mfe_mae:>14} | {r['bootstrap_p05_usdt']:+8.4f} | "
            f"{r['max_drawdown_pct']:5.2f}% | {g_str:>21}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)

    print("=== STEP 1: Parallel 10-Symbol 1s BBO+Trade + Frozen `h2_penult[64]` Extraction (905s Horizon) ===", flush=True)
    tasks: list[tuple[str, str, str]] = []
    for d in TRAIN_DAYS:
        for s in SYMBOLS_10:
            tasks.append((s, d, "train"))
    for d in VAL_DAYS:
        for s in SYMBOLS_10:
            tasks.append((s, d, "val"))
    for d in OOS_DAYS:
        for s in SYMBOLS_10:
            tasks.append((s, d, "oos"))

    with ProcessPoolExecutor(max_workers=12) as ex:
        day_results = [r for r in ex.map(_worker_load_and_extract_day_v2, tasks) if r is not None]

    p_th_base = float(day_results[0]["p_th_base"])
    train_eps = [ep for r in day_results if r["split"] == "train" for ep in r["train_episodes"]]
    val_eps = [ep for r in day_results if r["split"] == "val" for ep in r["paired_episodes"]]
    oos_eps = [ep for r in day_results if r["split"] == "oos" for ep in r["paired_episodes"]]
    val_streams = [r["day_stream"] for r in day_results if r["split"] == "val" and r["day_stream"] is not None]
    oos_streams = [r["day_stream"] for r in day_results if r["split"] == "oos" and r["day_stream"] is not None]

    print(
        f"Extracted in {time.time() - t0:.1f}s | "
        f"Train eps={len(train_eps):,} | Val paired={len(val_eps):,} | OOS paired={len(oos_eps):,} | "
        f"Val streams={len(val_streams)} | OOS streams={len(oos_streams)}",
        flush=True,
    )

    # Load frozen v1 Q-Socket for OOS baseline comparison & parity verification
    v1_ckpt = torch.load(DEFAULT_Q_SOCKET_V1_PATH, map_location="cpu", weights_only=False)
    v1_cfg = v1_ckpt["arch_config"]
    q_socket_v1 = LifecycleQSocket(
        h2_dim=int(v1_cfg["h2_dim"]),
        d_dir=int(v1_cfg["d_dir"]),
        d_reg=int(v1_cfg["d_reg"]),
        d_hid=int(v1_cfg["d_hid"]),
        dropout=float(v1_cfg.get("dropout", 0.25)),
        clip_margin=float(v1_cfg.get("clip_margin", DEFAULT_CLIP_MARGIN_USDT)),
        base_leverage=float(v1_cfg.get("base_leverage", DEFAULT_BASE_LEVERAGE)),
    )
    q_socket_v1.load_state_dict(v1_ckpt["state_dict"])
    q_socket_v1.eval()
    for p in q_socket_v1.parameters():
        p.requires_grad_(False)
    np_q_v1 = FastNumpyQSocket(q_socket_v1)

    # Validation reference baselines (Val-only, zero OOS touch!)
    val_hold180_p = evaluate_paired_v2(val_eps, "E_pure_hold_180s", T_MAX_V2_SEC)
    val_hold180_s = evaluate_stream_v2(val_streams, "E_pure_hold_180s", T_MAX_V2_SEC)
    val_v1_180_p = evaluate_paired_v2(val_eps, "C_v1_180s", T_MAX_V2_SEC, np_q_v1=np_q_v1)
    val_v1_180_s = evaluate_stream_v2(val_streams, "C_v1_180s", T_MAX_V2_SEC, np_q_v1=np_q_v1)
    print(
        f"[Val Reference 180s] E_pure_hold_180s: Paired EV={val_hold180_p['ev_bp']:+.2f}bp (B+C={val_hold180_p['group_bc_7_symbols']['ev_bp']:+.2f}bp) "
        f"Stream EV={val_hold180_s['ev_bp']:+.2f}bp | "
        f"C_v1_180s: Paired EV={val_v1_180_p['ev_bp']:+.2f}bp (hold={val_v1_180_p['mean_hold_sec']:.1f}s) "
        f"Stream EV={val_v1_180_s['ev_bp']:+.2f}bp",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 2: FQI Stage 1 — Unclipped 180s Full-Horizon Continuation (gamma=1.0)
    # -----------------------------------------------------------------------
    print("\n=== STEP 2: FQI Stage 1 — 180s Unclipped Counterfactual Construction (pi_0 = Pure Hold 180s) ===", flush=True)
    t_s1 = time.time()
    tr_ds_s1 = build_counterfactual_v2_parallel(train_eps, p_th_base, stage=1, n_workers=12)
    va_ds_s1 = build_counterfactual_v2_parallel(val_eps, p_th_base, stage=1, n_workers=12)
    print(
        f"Stage 1 dataset ready in {time.time() - t_s1:.1f}s | "
        f"Train states={len(tr_ds_s1['y_q_pure']):,} | Val states={len(va_ds_s1['y_q_pure']):,}",
        flush=True,
    )

    candidates: list[dict[str, Any]] = []
    s1_raw_best = None

    for arch_name in ("compact_3k6", "standard_4k6"):
        for wd in (0.05, 0.12):
            sock, vloss = train_q_socket_v2_once(
                tr_ds_s1,
                va_ds_s1,
                y_key="y_q_pure",
                arch_name=arch_name,
                weight_decay=wd,
                epochs=18,
                seed=SEED,
            )
            n_p = sum(p.numel() for p in sock.parameters())
            # Evaluate zero-prior first, then Val-only prior calibration
            np_zero = FastNumpyQSocketV2(sock)
            vp0 = evaluate_paired_v2(val_eps, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_zero)
            vs0 = evaluate_stream_v2(val_streams, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_zero)
            sc0, nd0 = _val_selection_score(vp0, vs0)

            prior, vp_cal, vs_cal, sc_cal, nd_cal = calibrate_action_prior_on_val(sock, val_eps, val_streams)
            print(
                f"  [S1 lam=1.0 | {arch_name:12s} wd={wd:.2f} | {n_p:,}p] vloss={vloss:.5f} | "
                f"Raw0: P={vp0['ev_bp']:+.2f}bp S={vs0['ev_bp']:+.2f}bp hold={vp0['mean_hold_sec']:.1f}s | "
                f"CalVal: P={vp_cal['ev_bp']:+.2f}bp(BC={vp_cal['group_bc_7_symbols']['ev_bp']:+.2f}) "
                f"S={vs_cal['ev_bp']:+.2f}bp hold={vp_cal['mean_hold_sec']:.1f}s TU={vp_cal['time_up_pct']:.1f}% "
                f"sc={sc_cal:+.2f} nd={nd_cal} prior={np.round(prior, 3).tolist()}",
                flush=True,
            )
            cand_rec = {
                "stage": "stage1_hold180",
                "lambda_horizon": 1.0,
                "arch_name": arch_name,
                "weight_decay": wd,
                "params": n_p,
                "val_huber_loss": float(vloss),
                "socket": sock,
                "prior": prior,
                "val_paired_raw0": vp0,
                "val_stream_raw0": vs0,
                "val_paired": vp_cal,
                "val_stream": vs_cal,
                "val_score": sc_cal,
                "non_degenerate": nd_cal,
            }
            candidates.append(cand_rec)
            if s1_raw_best is None or (nd_cal, sc_cal) > (s1_raw_best["non_degenerate"], s1_raw_best["val_score"]):
                s1_raw_best = cand_rec

    assert s1_raw_best is not None
    print(
        f">> Stage 1 Bootstrapper selected on Val: {s1_raw_best['arch_name']} wd={s1_raw_best['weight_decay']} "
        f"(Val P={s1_raw_best['val_paired']['ev_bp']:+.2f}bp, hold={s1_raw_best['val_paired']['mean_hold_sec']:.1f}s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 3: FQI Stage 2 — 18s Unclipped Commit + Pure (lam=0.0) & Blend (lam=0.5)
    # -----------------------------------------------------------------------
    print("\n=== STEP 3: FQI Stage 2 — 18s Unclipped Commit & Multi-Horizon Bellman Backup ===", flush=True)
    t_s2 = time.time()
    np_q_s1_boot = FastNumpyQSocketV2(s1_raw_best["socket"])
    tr_ds_s2 = build_counterfactual_v2_parallel(train_eps, p_th_base, stage=2, np_q_s1=np_q_s1_boot, n_workers=12)
    va_ds_s2 = build_counterfactual_v2_parallel(val_eps, p_th_base, stage=2, np_q_s1=np_q_s1_boot, n_workers=12)
    print(
        f"Stage 2 dataset ready in {time.time() - t_s2:.1f}s | "
        f"Train states={len(tr_ds_s2['y_q_pure']):,} | Val states={len(va_ds_s2['y_q_pure']):,}",
        flush=True,
    )

    for stage_tag, y_key, lam_val, seed_bump in [
        ("stage2_pure_fqi", "y_q_pure", 0.0, 11),
        ("stage2_blend_fqi", "y_q_blend", 0.5, 23),
    ]:
        for arch_name in ("compact_3k6", "standard_4k6"):
            for wd in (0.05, 0.12):
                sock, vloss = train_q_socket_v2_once(
                    tr_ds_s2,
                    va_ds_s2,
                    y_key=y_key,
                    arch_name=arch_name,
                    weight_decay=wd,
                    epochs=18,
                    seed=SEED + seed_bump,
                )
                n_p = sum(p.numel() for p in sock.parameters())
                np_zero = FastNumpyQSocketV2(sock)
                vp0 = evaluate_paired_v2(val_eps, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_zero)
                vs0 = evaluate_stream_v2(val_streams, "C_v2_180s", T_MAX_V2_SEC, np_q_v2=np_zero)

                prior, vp_cal, vs_cal, sc_cal, nd_cal = calibrate_action_prior_on_val(sock, val_eps, val_streams)
                print(
                    f"  [{stage_tag:16s} lam={lam_val:.1f} | {arch_name:12s} wd={wd:.2f} | {n_p:,}p] "
                    f"vloss={vloss:.5f} | Raw0: P={vp0['ev_bp']:+.2f}bp S={vs0['ev_bp']:+.2f}bp hold={vp0['mean_hold_sec']:.1f}s | "
                    f"CalVal: P={vp_cal['ev_bp']:+.2f}bp(BC={vp_cal['group_bc_7_symbols']['ev_bp']:+.2f}) "
                    f"S={vs_cal['ev_bp']:+.2f}bp hold={vp_cal['mean_hold_sec']:.1f}s TU={vp_cal['time_up_pct']:.1f}% "
                    f"sc={sc_cal:+.2f} nd={nd_cal} prior={np.round(prior, 3).tolist()}",
                    flush=True,
                )
                candidates.append(
                    {
                        "stage": stage_tag,
                        "lambda_horizon": lam_val,
                        "arch_name": arch_name,
                        "weight_decay": wd,
                        "params": n_p,
                        "val_huber_loss": float(vloss),
                        "socket": sock,
                        "prior": prior,
                        "val_paired_raw0": vp0,
                        "val_stream_raw0": vs0,
                        "val_paired": vp_cal,
                        "val_stream": vs_cal,
                        "val_score": sc_cal,
                        "non_degenerate": nd_cal,
                    }
                )

    # Strict Zero-Leakage Winner Selection Purely on Validation (2026-12-23..24)
    nd_cands = [c for c in candidates if c["non_degenerate"]]
    pool = nd_cands if nd_cands else candidates
    winner = max(pool, key=lambda c: c["val_score"])
    winner_sock: LifecycleQSocketV2 = winner["socket"]
    np_q_v2 = FastNumpyQSocketV2(winner_sock)

    print(
        f"\n>> SELECTED WINNER STRICTLY ON VAL (ZERO OOS TOUCH): "
        f"stage={winner['stage']} lam={winner['lambda_horizon']} arch={winner['arch_name']} "
        f"wd={winner['weight_decay']} params={winner['params']:,} "
        f"prior={np.round(winner['prior'], 4).tolist()} non_degen={winner['non_degenerate']}",
        flush=True,
    )
    print(
        f"   Val Paired (402r): EV={winner['val_paired']['ev_bp']:+.2f}bp (B+C={winner['val_paired']['group_bc_7_symbols']['ev_bp']:+.2f}bp) "
        f"Hold={winner['val_paired']['mean_hold_sec']:.1f}s TU={winner['val_paired']['time_up_pct']:.1f}% "
        f"P05={winner['val_paired']['bootstrap_p05_usdt']:+.4f}U DD={winner['val_paired']['max_drawdown_pct']:.2f}%",
        flush=True,
    )
    print(
        f"   Val Stream       : EV={winner['val_stream']['ev_bp']:+.2f}bp (B+C={winner['val_stream']['group_bc_7_symbols']['ev_bp']:+.2f}bp) "
        f"Hold={winner['val_stream']['mean_hold_sec']:.1f}s TU={winner['val_stream']['time_up_pct']:.1f}%",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 4: Save Finalized `microfm_lifecycle_q_v2.pt` BEFORE Touching OOS
    # -----------------------------------------------------------------------
    acfg = ARCH_CANDIDATES_V2[winner["arch_name"]]
    ckpt_payload = {
        "version": "microfm_lifecycle_q_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone_ckpt": str(DEFAULT_BACKBONE_PATH),
        "backbone_frozen": True,
        "action_names": list(ACTION_NAMES),
        "arch_config": {
            "repr_mode": "h2_penult",
            "h2_dim": H2_PENULT_DIM,
            "lc_dim": LIFECYCLE_V2_SCALAR_DIM,
            "state_dim": STATE_V2_DIM,
            "arch_name": winner["arch_name"],
            "d_dir": acfg["d_dir"],
            "d_reg": acfg["d_reg"],
            "d_hid": acfg["d_hid"],
            "d_hid2": acfg["d_hid2"],
            "dropout": 0.20,
            "weight_decay": winner["weight_decay"],
            "t_max_sec": T_MAX_V2_SEC,
            "lock_buffer_roe_pct": LOCK_BUFFER_V2_ROE_PCT,
            "clip_margin": DEFAULT_CLIP_MARGIN_USDT,
            "base_leverage": DEFAULT_BASE_LEVERAGE,
            "n_trainable_params": winner["params"],
        },
        "state_dict": {k: v.detach().cpu() for k, v in winner_sock.state_dict().items()},
        "split_charter": {
            "symbols": list(SYMBOLS_10),
            "group_bc_symbols": list(GROUP_BC_SYMBOLS),
            "train_days": list(TRAIN_DAYS),
            "val_days": list(VAL_DAYS),
            "oos_days": list(OOS_DAYS),
        },
        "selected_fqi_stage": winner["stage"],
        "selected_lambda_horizon": winner["lambda_horizon"],
        "selected_action_prior": [round(float(x), 5) for x in winner["prior"]],
        "val_huber_loss": round(float(winner["val_huber_loss"]), 6),
        "val_paired_summary": winner["val_paired"],
        "val_stream_summary": winner["val_stream"],
    }
    torch.save(ckpt_payload, DEFAULT_Q_SOCKET_V2_PATH)
    print(f"\nSaved locked v2 checkpoint -> {DEFAULT_Q_SOCKET_V2_PATH} ({winner['params']:,} params)", flush=True)

    # -----------------------------------------------------------------------
    # STEP 5: STRICT OUT-OF-SAMPLE (OOS) EVALUATION (2026-12-25..27, Touched ONCE!)
    # -----------------------------------------------------------------------
    print("\n=== STEP 5: STRICT OUT-OF-SAMPLE (OOS) EVALUATION (2026-12-25..2026-12-27) ===", flush=True)
    policy_specs: list[tuple[str, int]] = [
        ("A_static_60s", 60),
        ("A_static_180s", 180),
        ("E_pure_hold_180s", 180),
        ("C_v1_180s", 180),
        ("C_v2_180s", 180),
        ("C_v2_180s_norenew", 180),
    ]

    oos_paired: dict[str, dict[str, Any]] = {}
    oos_stream: dict[str, dict[str, Any]] = {}
    for pid, tmax in policy_specs:
        oos_paired[pid] = evaluate_paired_v2(
            oos_eps,
            pid,
            tmax,
            np_q_v1=np_q_v1 if pid == "C_v1_180s" else None,
            np_q_v2=np_q_v2 if pid.startswith("C_v2_") else None,
        )
        oos_stream[pid] = evaluate_stream_v2(
            oos_streams,
            pid,
            tmax,
            np_q_v1=np_q_v1 if pid == "C_v1_180s" else None,
            np_q_v2=np_q_v2 if pid.startswith("C_v2_") else None,
            cooldown_sec=5,
        )

    # 0-ULP Baseline Parity Check against `horizon_sweep_results.json`
    parity_check: dict[str, Any] = {"verified": False}
    if REF_HORIZON_SWEEP_JSON.exists():
        ref = json.loads(REF_HORIZON_SWEEP_JSON.read_text(encoding="utf-8"))
        ref_p = ref["part2_closed_loop_sweep"]["paired_identical_188_entries"]
        ref_s = ref["part2_closed_loop_sweep"]["continuous_stream_5s_cooldown"]
        pairs_to_check = [
            ("A_static_60s", "A_static_20_18_10", "60"),
            ("A_static_180s", "A_static_20_18_10", "180"),
            ("E_pure_hold_180s", "E_pure_hold_to_tmax", "180"),
            ("C_v1_180s", "C_q_socket_norm", "180"),
        ]
        diffs: dict[str, Any] = {}
        for our_pid, ref_pid, t_key in pairs_to_check:
            rp = ref_p[ref_pid][t_key]
            rs = ref_s[ref_pid][t_key]
            op = oos_paired[our_pid]
            os_ = oos_stream[our_pid]
            diffs[f"paired_{our_pid}_rounds_diff"] = op["rounds"] - rp["rounds"]
            diffs[f"paired_{our_pid}_ev_usdt_diff"] = round(op["ev_usdt"] - rp["ev_usdt"], 6)
            diffs[f"stream_{our_pid}_rounds_diff"] = os_["rounds"] - rs["rounds"]
            diffs[f"stream_{our_pid}_ev_usdt_diff"] = round(os_["ev_usdt"] - rs["ev_usdt"], 6)
        parity_ok = all(abs(v) <= 1e-4 for v in diffs.values())
        parity_check = {"verified": parity_ok, "diffs": diffs}
        print(f"\n[180s Baseline Parity Check vs horizon_sweep_results.json]: {parity_check}", flush=True)

    print_comparison_table("OOS PAIRED 188 — ALL 10 SYMBOLS (2026-12-25..27)", oos_paired, slice_key=None)
    print_comparison_table("OOS PAIRED 188 — GROUP B+C (7 SYMBOLS, EXCLUDING GROUP A)", oos_paired, slice_key="group_bc_7_symbols")
    print_comparison_table("OOS CONTINUOUS STREAM (5s COOLDOWN) — ALL 10 SYMBOLS", oos_stream, slice_key=None)
    print_comparison_table("OOS CONTINUOUS STREAM (5s COOLDOWN) — GROUP B+C (7 SYMBOLS)", oos_stream, slice_key="group_bc_7_symbols")

    # Single-Core Latency Benchmark (`OMP_NUM_THREADS=1`)
    print("\n=== STEP 6: Single-Core (`OMP_NUM_THREADS=1`) Inference Latency Benchmark ===", flush=True)
    lat_bench = run_single_core_latency_benchmark(DEFAULT_Q_SOCKET_V2_PATH, DEFAULT_BACKBONE_PATH, n_iters=500)
    print(f"Latency Benchmark: {json.dumps(lat_bench)}", flush=True)

    # Save Complete Evaluation JSON
    ablation_log = [
        {
            "stage": c["stage"],
            "lambda_horizon": c["lambda_horizon"],
            "arch_name": c["arch_name"],
            "weight_decay": c["weight_decay"],
            "params": c["params"],
            "val_huber_loss": round(c["val_huber_loss"], 6),
            "non_degenerate": c["non_degenerate"],
            "val_score": round(c["val_score"], 4),
            "action_prior": [round(float(x), 4) for x in c["prior"]],
            "val_paired_raw0_ev_bp": c["val_paired_raw0"]["ev_bp"],
            "val_paired_raw0_hold_sec": c["val_paired_raw0"]["mean_hold_sec"],
            "val_paired_ev_bp": c["val_paired"]["ev_bp"],
            "val_paired_bc_ev_bp": c["val_paired"]["group_bc_7_symbols"]["ev_bp"],
            "val_paired_hold_sec": c["val_paired"]["mean_hold_sec"],
            "val_paired_tu_pct": c["val_paired"]["time_up_pct"],
            "val_paired_p05_usdt": c["val_paired"]["bootstrap_p05_usdt"],
            "val_paired_max_dd_pct": c["val_paired"]["max_drawdown_pct"],
            "val_stream_ev_bp": c["val_stream"]["ev_bp"],
            "val_stream_bc_ev_bp": c["val_stream"]["group_bc_7_symbols"]["ev_bp"],
        }
        for c in candidates
    ]

    full_results = {
        "version": "microfm_lifecycle_q_v2",
        "created_at_utc": ckpt_payload["created_at_utc"],
        "elapsed_sec": round(time.time() - t0, 2),
        "split_charter": ckpt_payload["split_charter"],
        "arch_config": ckpt_payload["arch_config"],
        "selected_model": {
            "stage": winner["stage"],
            "lambda_horizon": winner["lambda_horizon"],
            "arch_name": winner["arch_name"],
            "weight_decay": winner["weight_decay"],
            "params": winner["params"],
            "val_huber_loss": round(winner["val_huber_loss"], 6),
            "action_prior": [round(float(x), 5) for x in winner["prior"]],
            "non_degenerate": winner["non_degenerate"],
            "val_score": round(winner["val_score"], 4),
        },
        "dataset_counts": {
            "train_episodes": len(train_eps),
            "val_paired_episodes": len(val_eps),
            "oos_paired_episodes": len(oos_eps),
            "train_states_s1": int(len(tr_ds_s1["y_q_pure"])),
            "train_states_s2": int(len(tr_ds_s2["y_q_pure"])),
            "val_states_s1": int(len(va_ds_s1["y_q_pure"])),
            "val_states_s2": int(len(va_ds_s2["y_q_pure"])),
        },
        "parity_check_vs_horizon_sweep": parity_check,
        "val_reference_180s": {
            "E_pure_hold_180s_paired": val_hold180_p,
            "E_pure_hold_180s_stream": val_hold180_s,
            "C_v1_180s_paired": val_v1_180_p,
            "C_v1_180s_stream": val_v1_180_s,
            "C_v2_180s_paired": winner["val_paired"],
            "C_v2_180s_stream": winner["val_stream"],
        },
        "val_ablation_candidates": ablation_log,
        "oos_paired_188": oos_paired,
        "oos_continuous_stream": oos_stream,
        "latency_benchmark": lat_bench,
    }
    RESULTS_V2_JSON_PATH.write_text(json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export key metrics to `LOOP_EXP_METRICS_FILE` when run under `loop-exp run`
    loop_metrics_file = os.environ.get("LOOP_EXP_METRICS_FILE")
    if loop_metrics_file:
        loop_summary = {
            "parity_ok": int(bool(parity_check.get("verified", False))),
            "n_params": winner["params"],
            "selected_stage": winner["stage"],
            "selected_arch": winner["arch_name"],
            "val_v2_paired_ev_bp": winner["val_paired"]["ev_bp"],
            "val_v2_stream_ev_bp": winner["val_stream"]["ev_bp"],
            "oos_paired_hold180_ev_bp": oos_paired["E_pure_hold_180s"]["ev_bp"],
            "oos_paired_v1_ev_bp": oos_paired["C_v1_180s"]["ev_bp"],
            "oos_paired_v2_ev_bp": oos_paired["C_v2_180s"]["ev_bp"],
            "oos_paired_v2_norenew_ev_bp": oos_paired["C_v2_180s_norenew"]["ev_bp"],
            "oos_paired_v2_bc_ev_bp": oos_paired["C_v2_180s"]["group_bc_7_symbols"]["ev_bp"],
            "oos_paired_v2_hold_sec": oos_paired["C_v2_180s"]["mean_hold_sec"],
            "oos_stream_hold180_ev_bp": oos_stream["E_pure_hold_180s"]["ev_bp"],
            "oos_stream_v1_ev_bp": oos_stream["C_v1_180s"]["ev_bp"],
            "oos_stream_v2_ev_bp": oos_stream["C_v2_180s"]["ev_bp"],
            "oos_stream_v2_norenew_ev_bp": oos_stream["C_v2_180s_norenew"]["ev_bp"],
            "oos_stream_v2_bc_ev_bp": oos_stream["C_v2_180s"]["group_bc_7_symbols"]["ev_bp"],
            "oos_stream_v2_hold_sec": oos_stream["C_v2_180s"]["mean_hold_sec"],
            "lat_socket_p50_ms": lat_bench["socket_only_ms"]["p50"],
            "lat_e2e_p50_ms": lat_bench["e2e_tick_120bars_ms"]["p50"],
        }
        Path(loop_metrics_file).write_text(json.dumps(loop_summary, indent=2), encoding="utf-8")

    print(f"\nSaved full v2 evaluation JSON -> {RESULTS_V2_JSON_PATH} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
