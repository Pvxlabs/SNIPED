#!/usr/bin/env python3
"""
Zero-PyTorch / Zero-SciPy / Zero-Pandas Pure-NumPy Inference & Causal Execution Engine
(`numpy_models_v2.py` for `shadow_v2_tokyo` on `p620` and GCP Tokyo `sniped-prod`).

Runtime Dependencies: Python 3.10+ stdlib + `numpy` + compiled C99 MesoFM feature `.so` kernels.
Verified `< 1e-5` numerical parity (`< 2e-6` actual) vs PyTorch across:
  1. `MesoFM v2 Step 4` (`mesofm_v2_step4_frozen.pt`, 170,589 params)
  2. `MicroFMSnipedV4R2` (`microfm_sniped_v4_r2.pt`, CT-GatedSSM + Slow FiLM + Taker Head)
  3. `MesoLifecycleQSocket` (`mesofm_microfm_socket_v1.pt`, 4,182 params, zero static group ID)
  4. `LifecycleQSocketV2` (`microfm_lifecycle_q_v2.pt`, 4,634 params)
  5. `RidgeMesoMicroEntryScorer` (`alpha=120`, `tau_v=+0.08`)
and exact `0.0` trade/PnL parity on Blind OOS Continuous Stream (`Arm 0`, `Arm 2`, `Arm 5`, `Hybrid`).
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_NPZ = THIS_DIR / "shadow_v2_models_frozen.npz"
DEFAULT_SEED_1M_NPZ = THIS_DIR / "meso_1m_seed_post_oct2026.npz"
DEFAULT_MANIFEST_JSON = THIS_DIR / "shadow_v2_bundle_manifest.json"
DEFAULT_KERNELS_DIR = THIS_DIR / "kernels"

ONE_MIN_MS: int = 60_000
FIVE_MIN_MS: int = 5 * ONE_MIN_MS
TS_VAL_END_MS: int = 1790812800000  # 2026-10-01T00:00:00Z
CLOCK_MIN_V2: int = 5
SEQ_LENS_MESO: dict[int, int] = {1: 15, 3: 10, 5: 12, 15: 24}
N_TF_FEAT_STEP2: int = 34
N_CTX_FEAT_STEP2: int = 32
N_REGIME_FEAT_STEP3: int = 20

SNIPED_10: tuple[str, ...] = (
    "BTC", "ETH", "SOL", "SUI", "HYPE", "ZEC", "NVDA", "TSLA", "MSTR", "MU"
)
GROUP_A_SYMS: frozenset[str] = frozenset({"BTC", "ETH", "SOL"})
GROUP_B_SYMS: frozenset[str] = frozenset({"SUI", "HYPE", "ZEC"})
GROUP_C_SYMS: frozenset[str] = frozenset({"NVDA", "TSLA", "MSTR", "MU"})
CRYPTO_AB_SYMS: frozenset[str] = GROUP_A_SYMS | GROUP_B_SYMS

SNIPED_SYMBOL_MAP: dict[str, tuple[str, str, float]] = {
    # base_sym -> (sniped_pair, fee_group, per_side_fee_bp)
    "BTC": ("BTC-USDT", "A", 1.50),    # 3.00 bp RT
    "ETH": ("ETH-USDT", "A", 1.50),    # 3.00 bp RT
    "SOL": ("SOL-USDT", "A", 1.50),    # 3.00 bp RT
    "SUI": ("SUI-USDT", "B", 2.00),    # 4.00 bp RT
    "HYPE": ("HYPE-USDT", "B", 2.00),  # 4.00 bp RT
    "ZEC": ("ZEC-USDT", "B", 2.00),    # 4.00 bp RT
    "NVDA": ("NVDA-USDT", "C", 0.65),  # 1.30 bp RT
    "TSLA": ("TSLA-USDT", "C", 0.65),  # 1.30 bp RT
    "MSTR": ("MSTR-USDT", "C", 0.65),  # 1.30 bp RT
    "MU": ("MU-USDT", "C", 0.65),      # 1.30 bp RT
}

ACTION_HOLD = 0
ACTION_CLOSE = 1
ACTION_RENEW_SHOT = 2
ACTION_LOCK = 3
ACTION_FLIP = 4
ACTION_NAMES: tuple[str, ...] = ("HOLD", "CLOSE", "RENEW_SHOT", "LOCK", "FLIP")
NUM_ACTIONS = 5

H2_PENULT_DIM = 64
LC16_DIM = 16
MESO_SUMMARY_8_DIM = 8

T_MAX_V2_SEC: int = 180
MAX_COMBO_STACKS: int = 5
DEFAULT_CLIP_MARGIN_USDT: float = 10.0
DEFAULT_BASE_LEVERAGE: float = 100.0
LOCK_BUFFER_V2_ROE_PCT: float = 3.5
TRAILING_GIVEBACK_FRAC: float = 0.25

# 50x Isolated Margin Physics ($20 isolated margin @ 50x = $1,000 notional)
ISOLATED_50X_MARGIN_USDT: float = 20.0
ISOLATED_50X_LEVERAGE: float = 50.0
ISOLATED_50X_NOTIONAL_USDT: float = ISOLATED_50X_MARGIN_USDT * ISOLATED_50X_LEVERAGE  # 1000.0
BITGET_50X_MMR_RATE: float = 0.004  # 0.40% maintenance margin ($4.00 on $1,000 notional)
SL_HARD_CAP_MAX_BPS: float = 145.0
MAX_QUOTE_GAP_SEC: int = 180


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_fee_group_and_bp(symbol: str) -> tuple[str, float]:
    base = symbol.strip().upper().split("-")[0]
    if base in SNIPED_SYMBOL_MAP:
        _, grp, bp = SNIPED_SYMBOL_MAP[base]
        return grp, bp
    if base in GROUP_A_SYMS:
        return "A", 1.50
    if base in GROUP_C_SYMS:
        return "C", 0.65
    return "B", 2.00


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Mathematical Primitives (Zero SciPy / Zero PyTorch)
# ---------------------------------------------------------------------------

def np_erf_f64(x: np.ndarray) -> np.ndarray:
    """
    Abramowitz & Stegun 7.1.26 vectorized float64 `erf(x)` with exact `erf(0) == 0`.
    Max absolute error across `(-inf, +inf)` is `<= 1.5e-7` (< 1.3 float32 ULPs).
    """
    x64 = np.asarray(x, dtype=np.float64)
    ax = np.abs(x64)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
    )
    y = 1.0 - poly * np.exp(-np.minimum(ax * ax, 700.0))
    y = np.where(ax == 0.0, 0.0, y)
    return np.where(x64 >= 0.0, y, -y)


def np_gelu(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (0.5 * x64 * (1.0 + np_erf_f64(x64 * 0.7071067811865475))).astype(np.float32)


def np_silu(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0)))
    return (x64 * sig).astype(np.float32)


def np_sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0)))).astype(np.float32)


def np_softplus(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (np.maximum(x64, 0.0) + np.log1p(np.exp(-np.abs(x64)))).astype(np.float32)


def np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    shifted = x64 - np.max(x64, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=axis, keepdims=True)).astype(np.float32)


def np_layernorm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mu = np.mean(x64, axis=-1, keepdims=True)
    diff = x64 - mu
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    normed = diff / np.sqrt(var + eps)
    return (normed * weight.astype(np.float64) + bias.astype(np.float64)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy MesoFM v2 Step 4 (170,589 params) + C99 Multi-TF Feature Extraction
# ---------------------------------------------------------------------------

class PureNumpyCausalTCNV2:
    """Exact pure-NumPy mirror of `CausalTCNEncoderV2` + `CausalEventAttentionPool`."""

    def __init__(self, z: Any, prefix: str, seq_len: int, d_model: int = 44, d_attn: int = 9) -> None:
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.d_attn = int(d_attn)
        self.attn_scale = float(d_attn ** -0.5)

        self.idx1 = np.asarray(z[f"{prefix}.idx1"], dtype=np.int64)
        self.idx2 = np.asarray(z[f"{prefix}.idx2"], dtype=np.int64)
        self.idx3 = np.asarray(z[f"{prefix}.idx3"], dtype=np.int64)

        self.proj_wT = np.ascontiguousarray(z[f"{prefix}.proj.weight"].T, dtype=np.float32)
        self.proj_b = np.ascontiguousarray(z[f"{prefix}.proj.bias"], dtype=np.float32)
        self.c1_wT = np.ascontiguousarray(z[f"{prefix}.c1.weight"].T, dtype=np.float32)
        self.c1_b = np.ascontiguousarray(z[f"{prefix}.c1.bias"], dtype=np.float32)
        self.c2_wT = np.ascontiguousarray(z[f"{prefix}.c2.weight"].T, dtype=np.float32)
        self.c2_b = np.ascontiguousarray(z[f"{prefix}.c2.bias"], dtype=np.float32)
        self.c3_wT = np.ascontiguousarray(z[f"{prefix}.c3.weight"].T, dtype=np.float32)
        self.c3_b = np.ascontiguousarray(z[f"{prefix}.c3.bias"], dtype=np.float32)

        self.has_pool = f"{prefix}.pool.qkv_proj.weight" in z.files
        if self.has_pool:
            self.qkv_wT = np.ascontiguousarray(z[f"{prefix}.pool.qkv_proj.weight"].T, dtype=np.float32)
            self.pos_k = np.ascontiguousarray(z[f"{prefix}.pool.pos_k"], dtype=np.float32)
            self.out_wT = np.ascontiguousarray(z[f"{prefix}.pool.out_proj.weight"].T, dtype=np.float32)
            self.out_b = np.ascontiguousarray(z[f"{prefix}.pool.out_proj.bias"], dtype=np.float32)
            self.gate = np.float32(float(np.asarray(z[f"{prefix}.pool.gate"]).reshape(-1)[0]))

        self.skip_wT = np.ascontiguousarray(z[f"{prefix}.skip.weight"].T, dtype=np.float32)
        self.skip_b = np.ascontiguousarray(z[f"{prefix}.skip.bias"], dtype=np.float32)
        self.norm_w = np.ascontiguousarray(z[f"{prefix}.norm.weight"], dtype=np.float32)
        self.norm_b = np.ascontiguousarray(z[f"{prefix}.norm.bias"], dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        B, L, _ = x.shape
        d = self.d_model
        zero_pad = np.zeros((B, 1, d), dtype=np.float32)

        h = np_silu(x @ self.proj_wT + self.proj_b)
        b0 = np.concatenate((zero_pad, h), axis=1)
        h = h + np_silu(b0[:, self.idx1, :].reshape(B, L, 3 * d) @ self.c1_wT + self.c1_b)

        b1 = np.concatenate((zero_pad, h), axis=1)
        h = h + np_silu(b1[:, self.idx2, :].reshape(B, L, 3 * d) @ self.c2_wT + self.c2_b)

        b2 = np.concatenate((zero_pad, h), axis=1)
        h = h + np_silu(b2[:, self.idx3, :].reshape(B, L, 3 * d) @ self.c3_wT + self.c3_b)

        if self.has_pool:
            da = self.d_attn
            qkv = h @ self.qkv_wT
            q = qkv[:, -1:, :da]
            k = qkv[:, :, da : 2 * da] + self.pos_k
            v = qkv[:, :, 2 * da :]
            attn = np_softmax(np.matmul(q, np.swapaxes(k, 1, 2)) * self.attn_scale, axis=-1)
            ctx = np.matmul(attn, v)[:, 0, :] @ self.out_wT + self.out_b
            pooled = h[:, -1, :] + self.gate * ctx
        else:
            pooled = h[:, -1, :]

        skip_out = x[:, -1, :] @ self.skip_wT + self.skip_b
        return np_layernorm(pooled + skip_out, self.norm_w, self.norm_b)


class PureNumpyMesoFMV2Step4:
    """Exact pure-NumPy mirror of frozen `MesoFMV2Step4Model` (ZERO static `asset_group_id`)."""

    def __init__(self, z: Any) -> None:
        cfg = json.loads(str(z["meso__model_config_json"]))
        self.cfg = cfg
        self.d = int(cfg["d_scale"])
        self.nh = int(cfg["attn_heads"])
        self.hd = self.d // self.nh
        self.attn_scale = float(self.hd ** -0.5)
        self.input_clip = float(cfg["input_clip"])
        self.sigma_min_bps = float(cfg["sigma_min_bps"])
        self.sigma_max_bps = float(cfg["sigma_max_bps"])
        self.log1p_exc_max = float(cfg["log1p_exc_max"])
        self.log_temp_min = float(math.log(float(cfg["liq_temp_min"])))
        self.log_temp_max = float(math.log(float(cfg["liq_temp_max"])))
        self.liq_bias_clip = float(cfg["liq_bias_clip"])

        self.seq_med = np.ascontiguousarray(z["meso__seq_med"], dtype=np.float32)
        self.seq_iqr = np.ascontiguousarray(z["meso__seq_iqr"], dtype=np.float32)
        self.ctx_med = np.ascontiguousarray(z["meso__ctx_med"], dtype=np.float32)
        self.ctx_iqr = np.ascontiguousarray(z["meso__ctx_iqr"], dtype=np.float32)
        self.reg_med = np.ascontiguousarray(z["meso__reg_med"], dtype=np.float32)
        self.reg_iqr = np.ascontiguousarray(z["meso__reg_iqr"], dtype=np.float32)
        self.h_sqrt_scale = np.ascontiguousarray(z["meso__h_sqrt_scale"], dtype=np.float32)

        ea_dim = int(cfg["event_attn_dim"])
        self.enc_1m = PureNumpyCausalTCNV2(z, "meso__enc_1m", int(cfg["seq_len_1m"]), self.d, ea_dim)
        self.enc_3m = PureNumpyCausalTCNV2(z, "meso__enc_3m", int(cfg["seq_len_3m"]), self.d, ea_dim)
        self.enc_5m = PureNumpyCausalTCNV2(z, "meso__enc_5m", int(cfg["seq_len_5m"]), self.d, ea_dim)
        self.enc_15m = PureNumpyCausalTCNV2(z, "meso__enc_15m", int(cfg["seq_len_15m"]), self.d, ea_dim)

        self.ctx_lin_wT = np.ascontiguousarray(z["meso__ctx_lin.weight"].T, dtype=np.float32)
        self.ctx_lin_b = np.ascontiguousarray(z["meso__ctx_lin.bias"], dtype=np.float32)
        self.ctx_norm_w = np.ascontiguousarray(z["meso__ctx_norm.weight"], dtype=np.float32)
        self.ctx_norm_b = np.ascontiguousarray(z["meso__ctx_norm.bias"], dtype=np.float32)

        self.reg_fc1_wT = np.ascontiguousarray(z["meso__regime_encoder.fc1.weight"].T, dtype=np.float32)
        self.reg_fc1_b = np.ascontiguousarray(z["meso__regime_encoder.fc1.bias"], dtype=np.float32)
        self.reg_norm_w = np.ascontiguousarray(z["meso__regime_encoder.norm.weight"], dtype=np.float32)
        self.reg_norm_b = np.ascontiguousarray(z["meso__regime_encoder.norm.bias"], dtype=np.float32)
        self.reg_fc2_wT = np.ascontiguousarray(z["meso__regime_encoder.fc2.weight"].T, dtype=np.float32)
        self.reg_fc2_b = np.ascontiguousarray(z["meso__regime_encoder.fc2.bias"], dtype=np.float32)
        self.reg_out_norm_w = np.ascontiguousarray(z["meso__regime_encoder.out_norm.weight"], dtype=np.float32)
        self.reg_out_norm_b = np.ascontiguousarray(z["meso__regime_encoder.out_norm.bias"], dtype=np.float32)
        self.reg_z_scale = np.float32(float(np.asarray(z["meso__regime_encoder.z_scale"]).reshape(-1)[0]))

        self.liq_temp_wT = np.ascontiguousarray(z["meso__liq_calibrator.temp_head.weight"].T, dtype=np.float32)
        self.liq_temp_b = np.ascontiguousarray(z["meso__liq_calibrator.temp_head.bias"], dtype=np.float32)
        self.liq_bias_wT = np.ascontiguousarray(z["meso__liq_calibrator.bias_head.weight"].T, dtype=np.float32)
        self.liq_bias_b = np.ascontiguousarray(z["meso__liq_calibrator.bias_head.bias"], dtype=np.float32)

        self.attn_qkv_wT = np.ascontiguousarray(z["meso__attn_qkv.weight"].T, dtype=np.float32)
        self.attn_qkv_b = np.ascontiguousarray(z["meso__attn_qkv.bias"], dtype=np.float32)
        self.attn_out_wT = np.ascontiguousarray(z["meso__attn_out.weight"].T, dtype=np.float32)
        self.attn_out_b = np.ascontiguousarray(z["meso__attn_out.bias"], dtype=np.float32)
        self.attn_norm_w = np.ascontiguousarray(z["meso__attn_norm.weight"], dtype=np.float32)
        self.attn_norm_b = np.ascontiguousarray(z["meso__attn_norm.bias"], dtype=np.float32)

        self.film1_wT = np.ascontiguousarray(z["meso__film1.weight"].T, dtype=np.float32)
        self.film1_b = np.ascontiguousarray(z["meso__film1.bias"], dtype=np.float32)
        self.film2_wT = np.ascontiguousarray(z["meso__film2.weight"].T, dtype=np.float32)
        self.film2_b = np.ascontiguousarray(z["meso__film2.bias"], dtype=np.float32)

        self.tr1_wT = np.ascontiguousarray(z["meso__tr1.weight"].T, dtype=np.float32)
        self.tr1_b = np.ascontiguousarray(z["meso__tr1.bias"], dtype=np.float32)
        self.tr_norm1_w = np.ascontiguousarray(z["meso__tr_norm1.weight"], dtype=np.float32)
        self.tr_norm1_b = np.ascontiguousarray(z["meso__tr_norm1.bias"], dtype=np.float32)
        self.tr2_wT = np.ascontiguousarray(z["meso__tr2.weight"].T, dtype=np.float32)
        self.tr2_b = np.ascontiguousarray(z["meso__tr2.bias"], dtype=np.float32)
        self.tr_norm2_w = np.ascontiguousarray(z["meso__tr_norm2.weight"], dtype=np.float32)
        self.tr_norm2_b = np.ascontiguousarray(z["meso__tr_norm2.bias"], dtype=np.float32)

        self.head_film_wT = np.ascontiguousarray(z["meso__head_film.weight"].T, dtype=np.float32)
        self.head_film_b = np.ascontiguousarray(z["meso__head_film.bias"], dtype=np.float32)

        self.ret_fc1_wT = np.ascontiguousarray(z["meso__ret_fc1.weight"].T, dtype=np.float32)
        self.ret_fc1_b = np.ascontiguousarray(z["meso__ret_fc1.bias"], dtype=np.float32)
        self.ret_fc2_wT = np.ascontiguousarray(z["meso__ret_fc2.weight"].T, dtype=np.float32)
        self.ret_fc2_b = np.ascontiguousarray(z["meso__ret_fc2.bias"], dtype=np.float32)

        self.risk_fc1_wT = np.ascontiguousarray(z["meso__risk_fc1.weight"].T, dtype=np.float32)
        self.risk_fc1_b = np.ascontiguousarray(z["meso__risk_fc1.bias"], dtype=np.float32)
        self.risk_fc2_wT = np.ascontiguousarray(z["meso__risk_fc2.weight"].T, dtype=np.float32)
        self.risk_fc2_b = np.ascontiguousarray(z["meso__risk_fc2.bias"], dtype=np.float32)

        self.tox_fc1_wT = np.ascontiguousarray(z["meso__tox_fc1.weight"].T, dtype=np.float32)
        self.tox_fc1_b = np.ascontiguousarray(z["meso__tox_fc1.bias"], dtype=np.float32)
        self.tox_fc2_wT = np.ascontiguousarray(z["meso__tox_fc2.weight"].T, dtype=np.float32)
        self.tox_fc2_b = np.ascontiguousarray(z["meso__tox_fc2.bias"], dtype=np.float32)

    def forward(
        self,
        x1: np.ndarray,
        x3: np.ndarray,
        x5: np.ndarray,
        x15: np.ndarray,
        xctx: np.ndarray,
        x_regime: np.ndarray,
    ) -> dict[str, np.ndarray]:
        B = x1.shape[0]
        atr15_bps = np.clip(
            np.expm1(np.clip(x15[:, -1, 15].astype(np.float64) + 3.0, 0.1, 7.5)),
            5.0,
            200.0,
        ).astype(np.float32)
        atr_scale = atr15_bps[:, None] * self.h_sqrt_scale[None, :]  # [B, 4]

        c = self.input_clip
        n1 = np.clip((x1 - self.seq_med) / self.seq_iqr, -c, c).astype(np.float32)
        n3 = np.clip((x3 - self.seq_med) / self.seq_iqr, -c, c).astype(np.float32)
        n5 = np.clip((x5 - self.seq_med) / self.seq_iqr, -c, c).astype(np.float32)
        n15 = np.clip((x15 - self.seq_med) / self.seq_iqr, -c, c).astype(np.float32)
        nc = np.clip((xctx - self.ctx_med) / self.ctx_iqr, -c, c).astype(np.float32)
        nreg = np.clip((x_regime - self.reg_med) / self.reg_iqr, -c, c).astype(np.float32)

        t_ctx = np_layernorm(np_silu(nc @ self.ctx_lin_wT + self.ctx_lin_b), self.ctx_norm_w, self.ctx_norm_b)
        tokens = np.stack(
            (
                self.enc_1m.forward(n1),
                self.enc_3m.forward(n3),
                self.enc_5m.forward(n5),
                self.enc_15m.forward(n15),
                t_ctx,
            ),
            axis=1,
        )  # [B, 5, 44]

        qkv = (tokens @ self.attn_qkv_wT + self.attn_qkv_b).reshape(B, 5, 3, self.nh, self.hd)
        q = np.transpose(qkv[:, :, 0], (0, 2, 1, 3))  # [B, nh, 5, hd]
        k = np.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = np.transpose(qkv[:, :, 2], (0, 2, 1, 3))
        aw = np_softmax(np.matmul(q, np.swapaxes(k, -2, -1)) * self.attn_scale, axis=-1)
        ao = np.transpose(np.matmul(aw, v), (0, 2, 1, 3)).reshape(B, 5, self.d) @ self.attn_out_wT + self.attn_out_b
        flat = np_layernorm(tokens + ao, self.attn_norm_w, self.attn_norm_b).reshape(B, -1)

        # RegimeEncoderV2Step4 (eval mode: zero input jitter, zero dropout)
        rh = np_layernorm(np_silu(nreg @ self.reg_fc1_wT + self.reg_fc1_b), self.reg_norm_w, self.reg_norm_b)
        z_regime = (
            np_layernorm(rh @ self.reg_fc2_wT + self.reg_fc2_b, self.reg_out_norm_w, self.reg_out_norm_b)
            * self.reg_z_scale
        )

        film_in = np.concatenate((z_regime, xctx[:, -8:]), axis=-1)
        film_gb = np_silu(film_in @ self.film1_wT + self.film1_b) @ self.film2_wT + self.film2_b
        f_half = film_gb.shape[-1] // 2
        ga, be = film_gb[:, :f_half], film_gb[:, f_half:]
        flat_mod = flat * (1.0 + ga) + be

        tr_in = np.concatenate((flat_mod, z_regime), axis=-1)
        tr_h = np_silu(np_layernorm(tr_in @ self.tr1_wT + self.tr1_b, self.tr_norm1_w, self.tr_norm1_b))
        z_meso = np_layernorm(tr_h @ self.tr2_wT + self.tr2_b, self.tr_norm2_w, self.tr_norm2_b)

        h_gb = z_regime @ self.head_film_wT + self.head_film_b
        z_dim = z_meso.shape[-1]
        hg, hb = h_gb[:, :z_dim], h_gb[:, z_dim:]
        h = np_silu(z_meso) * (1.0 + hg) + hb

        vol_ctx = np.concatenate(
            (
                np.log(atr15_bps / 25.0).astype(np.float32)[:, None],
                np.clip(x15[:, -1, 16:17], -0.8, 3.0).astype(np.float32),
                xctx[:, -1:].astype(np.float32),
            ),
            axis=-1,
        )
        h_vol = np.concatenate((h, vol_ctx), axis=-1)

        # Head 1: Heteroscedastic Student-t
        ret_raw = np_silu(h_vol @ self.ret_fc1_wT + self.ret_fc1_b) @ self.ret_fc2_wT + self.ret_fc2_b
        mu_ret_bps = ret_raw[:, 0:4].astype(np.float32)
        raw_log_sigma = (ret_raw[:, 4:8] * 2.0 + 0.55 * atr_scale).astype(np.float32)
        sigma_ret_bps = np.clip(
            np_softplus(raw_log_sigma) + self.sigma_min_bps,
            self.sigma_min_bps,
            self.sigma_max_bps,
        ).astype(np.float32)
        z_edge_h = (mu_ret_bps / np.maximum(sigma_ret_bps, 1e-6)).astype(np.float32)

        # Head 2: Non-Crossing Quantiles + Calibrated Liq Hazard
        rr = np_silu(h_vol @ self.risk_fc1_wT + self.risk_fc1_b) @ self.risk_fc2_wT + self.risk_fc2_b
        log1p_atr_prior = np.log1p(0.60 * atr_scale).astype(np.float32)
        log1p_up_q50 = np.clip(log1p_atr_prior + rr[:, 0:4], 0.0, self.log1p_exc_max).astype(np.float32)
        log1p_up_q80 = np.clip(log1p_up_q50 + np_softplus(rr[:, 4:8]), 0.0, self.log1p_exc_max).astype(np.float32)
        log1p_dn_q50 = np.clip(log1p_atr_prior + rr[:, 8:12], 0.0, self.log1p_exc_max).astype(np.float32)
        log1p_dn_q80 = np.clip(log1p_dn_q50 + np_softplus(rr[:, 12:16]), 0.0, self.log1p_exc_max).astype(np.float32)

        up_q50_bps = np.expm1(log1p_up_q50).astype(np.float32)
        up_q80_bps = np.expm1(log1p_up_q80).astype(np.float32)
        dn_q50_bps = np.expm1(log1p_dn_q50).astype(np.float32)
        dn_q80_bps = np.expm1(log1p_dn_q80).astype(np.float32)

        vp100 = (2.0 * np.log(np.clip(atr_scale / 55.0, 0.15, 6.0))).astype(np.float32)
        vp50 = (2.0 * np.log(np.clip(atr_scale / 110.0, 0.15, 6.0))).astype(np.float32)
        raw_liq_logits = rr[:, 16:32].reshape(B, 4, 4) + np.stack((vp100, vp100, vp50, vp50), axis=-1)

        raw_log_t = z_regime @ self.liq_temp_wT + self.liq_temp_b  # [B, 1]
        liq_temp = np.exp(np.clip(raw_log_t, self.log_temp_min, self.log_temp_max)).astype(np.float32)[:, :, None]
        liq_bias = np.clip(
            z_regime @ self.liq_bias_wT + self.liq_bias_b, -self.liq_bias_clip, self.liq_bias_clip
        ).astype(np.float32)[:, None, :]
        pred_liq_logits = ((raw_liq_logits + liq_bias) / liq_temp).astype(np.float32)

        # Head 3: Extreme Toxic-Flow Breakout Logits
        pred_toxic_logits = (np_silu(h @ self.tox_fc1_wT + self.tox_fc1_b) @ self.tox_fc2_wT + self.tox_fc2_b).astype(
            np.float32
        )

        liq_probs = np_sigmoid(pred_liq_logits)
        tox_probs = np_sigmoid(pred_toxic_logits)

        return {
            "z_regime": z_regime,
            "z_meso": z_meso,
            "mu_ret_bps": mu_ret_bps,
            "sigma_ret_bps": sigma_ret_bps,
            "z_edge_h": z_edge_h,
            "up_q50_bps": up_q50_bps,
            "up_q80_bps": up_q80_bps,
            "dn_q50_bps": dn_q50_bps,
            "dn_q80_bps": dn_q80_bps,
            "pred_liq_logits": pred_liq_logits,
            "pred_toxic_logits": pred_toxic_logits,
            "p_liq50_1h": liq_probs[:, 2, 2:4].copy(),
            "p_liq50_3h": liq_probs[:, 3, 2:4].copy(),
            "p_liq100_1h": liq_probs[:, 2, 0:2].copy(),
            "p_tox": tox_probs,
        }


# ---------------------------------------------------------------------------
# 3. Pure-NumPy + C99 Multi-TF Causal 5m MesoFM Feature Pipeline (Zero Pandas)
# ---------------------------------------------------------------------------

_NY_OFFSET_CACHE: tuple[int, np.ndarray] | None = None
_C_LIBS_CACHE: dict[str, tuple[ctypes.CDLL, ctypes.CDLL]] = {}
_MICRO_C_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}


def get_micro_1hz_c_kernel(kernels_dir: Path = DEFAULT_KERNELS_DIR) -> ctypes.CDLL | None:
    key = str(kernels_dir.resolve())
    if key in _MICRO_C_LIB_CACHE:
        return _MICRO_C_LIB_CACHE[key]
    mic_so = kernels_dir / "libmicrofm_1hz.so"
    if not mic_so.exists():
        _MICRO_C_LIB_CACHE[key] = None
        return None
    lib = ctypes.CDLL(str(mic_so))
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.extract_micro_1hz_c.argtypes = [ctypes.c_int64, dp, fp, fp, fp, fp, fp, fp, dp]
    lib.extract_micro_1hz_c.restype = ctypes.c_int
    lib.microfm_v4r2_forward_batch_c.argtypes = [
        ctypes.c_int64,
        fp, fp,
        fp, fp, fp, fp,
        fp, fp, fp,
        fp, fp,
        fp, fp, fp,
        fp, fp, fp, fp,
        fp, fp, fp, fp, fp, fp,
        fp, fp, fp,
    ]
    lib.infer_micro_1hz_one_c.argtypes = [
        ctypes.c_int64,
        dp,
        fp, fp, fp, fp,
        fp, fp, fp, fp,
        fp, fp, fp,
        fp, fp,
        fp, fp, fp,
        fp, fp, fp, fp,
        fp, fp, fp, fp, fp, fp,
        fp, fp, fp,
        dp,
    ]
    lib.infer_micro_1hz_one_c.restype = ctypes.c_int
    lib.msock1_predict_one_c.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float,
        fp, fp, fp,
        fp, fp, fp, fp, fp,
        fp, fp, fp, fp,
        fp, fp, fp, fp,
        fp, fp,
        fp,
    ]
    _MICRO_C_LIB_CACHE[key] = lib
    return lib


def _get_ny_offset_table() -> tuple[int, np.ndarray]:
    global _NY_OFFSET_CACHE
    if _NY_OFFSET_CACHE is None:
        ny_tz = ZoneInfo("America/New_York")
        start_dt = datetime.datetime(2024, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)
        end_dt = datetime.datetime(2028, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)
        base_hour = int(start_dt.timestamp()) // 3600
        n_hours = int((end_dt - start_dt).total_seconds()) // 3600
        offsets = np.empty(n_hours, dtype=np.int32)
        for h in range(n_hours):
            dt = datetime.datetime.fromtimestamp((base_hour + h) * 3600, tz=datetime.timezone.utc).astimezone(ny_tz)
            offsets[h] = int(dt.utcoffset().total_seconds())
        _NY_OFFSET_CACHE = (base_hour, offsets)
    return _NY_OFFSET_CACHE


def compute_clock_features_np(t_dec_ms: np.ndarray, fee_rt_bps: float) -> np.ndarray:
    n = len(t_dec_ms)
    out = np.empty((n, 8), dtype=np.float32)
    sec = t_dec_ms // 1000
    utc_min = ((sec // 60) % 1440).astype(np.float64)
    utc_dow = (((sec // 86400) + 3) % 7).astype(np.float64)
    ang_tod = 2.0 * math.pi * (utc_min / 1440.0)
    ang_dow = 2.0 * math.pi * (utc_dow / 7.0)
    out[:, 0] = np.sin(ang_tod).astype(np.float32)
    out[:, 1] = np.cos(ang_tod).astype(np.float32)
    out[:, 2] = np.sin(ang_dow).astype(np.float32)
    out[:, 3] = np.cos(ang_dow).astype(np.float32)

    base_hour, offsets = _get_ny_offset_table()
    hour_idx = np.clip((sec // 3600) - base_hour, 0, len(offsets) - 1)
    ny_sec = sec + offsets[hour_idx].astype(np.int64)
    ny_dow = ((ny_sec // 86400) + 3) % 7
    ny_min = (ny_sec // 60) % 1440
    is_weekday = ny_dow < 5
    out[:, 4] = (ny_dow >= 5).astype(np.float32)
    out[:, 5] = (is_weekday & (ny_min > 570) & (ny_min <= 960)).astype(np.float32)
    out[:, 6] = (is_weekday & (ny_min > 570) & (ny_min <= 630)).astype(np.float32)
    out[:, 7] = np.float32(fee_rt_bps / 4.0)
    return out


def get_meso_c_kernels(kernels_dir: Path = DEFAULT_KERNELS_DIR) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    key = str(kernels_dir.resolve())
    if key in _C_LIBS_CACHE:
        return _C_LIBS_CACHE[key]

    smc_so = kernels_dir / "libmesofm_v2_smc.so"
    reg_so = kernels_dir / "libmesofm_v2_regime.so"
    assert smc_so.exists(), f"Missing compiled SMC kernel: {smc_so}"
    assert reg_so.exists(), f"Missing compiled Regime kernel: {reg_so}"

    lib_smc = ctypes.CDLL(str(smc_so))
    lib_smc.compute_tf_features_v2_step2.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]

    lib_reg = ctypes.CDLL(str(reg_so))
    lib_reg.compute_regime_features_v2_step3.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
    ]
    _C_LIBS_CACHE[key] = (lib_smc, lib_reg)
    return lib_smc, lib_reg


def prepare_1m_arrays_np(raw: dict[str, np.ndarray], max_ffill_gap_min: int = 5) -> dict[str, Any]:
    """Pure-NumPy `0.0 ULP` mirror of `mesofm_features.prepare_1m_arrays` (zero Pandas)."""
    ts = np.asarray(raw["open_time_ms"], dtype=np.int64)
    o = np.asarray(raw["open"], dtype=np.float64)
    h = np.asarray(raw["high"], dtype=np.float64)
    l = np.asarray(raw["low"], dtype=np.float64)
    c = np.asarray(raw["close"], dtype=np.float64)
    v = np.asarray(raw["volume"], dtype=np.float64)
    qv = np.asarray(raw["quote_volume"], dtype=np.float64) if "quote_volume" in raw else (v * c)
    has_exact_cvd = "taker_buy_base_vol" in raw
    if has_exact_cvd:
        tbv = np.asarray(raw["taker_buy_base_vol"], dtype=np.float64)
    else:
        rng = np.maximum(h - l, 1e-8 * np.maximum(c, 1e-8))
        ratio = np.where(h > l, np.clip(0.5 + 0.36 * (c - o) / rng, 0.0, 1.0), 0.5)
        tbv = v * ratio
    has_tcnt = "trade_count" in raw
    tcnt = np.asarray(raw["trade_count"], dtype=np.int64) if has_tcnt else np.zeros(len(ts), dtype=np.int64)

    if len(ts) > 1:
        diffs = np.diff(ts)
        gap_locs = np.flatnonzero((diffs > ONE_MIN_MS) & (diffs <= (max_ffill_gap_min + 1) * ONE_MIN_MS))
        if len(gap_locs) > 0:
            add_counts = (diffs[gap_locs] // ONE_MIN_MS) - 1
            total_add = int(add_counts.sum())
            n_new = len(ts) + total_add
            n_ts = np.empty(n_new, dtype=np.int64)
            n_o = np.empty(n_new, dtype=np.float64)
            n_h = np.empty(n_new, dtype=np.float64)
            n_l = np.empty(n_new, dtype=np.float64)
            n_c = np.empty(n_new, dtype=np.float64)
            n_v = np.empty(n_new, dtype=np.float64)
            n_qv = np.empty(n_new, dtype=np.float64)
            n_tbv = np.empty(n_new, dtype=np.float64)
            n_tc = np.empty(n_new, dtype=np.int64)

            src = 0
            dst = 0
            for g, k_add in zip(gap_locs, add_counts):
                seg = int(g) - src + 1
                n_ts[dst : dst + seg] = ts[src : src + seg]
                n_o[dst : dst + seg] = o[src : src + seg]
                n_h[dst : dst + seg] = h[src : src + seg]
                n_l[dst : dst + seg] = l[src : src + seg]
                n_c[dst : dst + seg] = c[src : src + seg]
                n_v[dst : dst + seg] = v[src : src + seg]
                n_qv[dst : dst + seg] = qv[src : src + seg]
                n_tbv[dst : dst + seg] = tbv[src : src + seg]
                n_tc[dst : dst + seg] = tcnt[src : src + seg]
                dst += seg
                src += seg
                pc = c[g]
                t0 = ts[g]
                for step in range(1, int(k_add) + 1):
                    n_ts[dst] = t0 + step * ONE_MIN_MS
                    n_o[dst] = pc
                    n_h[dst] = pc
                    n_l[dst] = pc
                    n_c[dst] = pc
                    n_v[dst] = 0.0
                    n_qv[dst] = 0.0
                    n_tbv[dst] = 0.0
                    n_tc[dst] = 0
                    dst += 1
            rem = len(ts) - src
            if rem > 0:
                n_ts[dst : dst + rem] = ts[src:]
                n_o[dst : dst + rem] = o[src:]
                n_h[dst : dst + rem] = h[src:]
                n_l[dst : dst + rem] = l[src:]
                n_c[dst : dst + rem] = c[src:]
                n_v[dst : dst + rem] = v[src:]
                n_qv[dst : dst + rem] = qv[src:]
                n_tbv[dst : dst + rem] = tbv[src:]
                n_tc[dst : dst + rem] = tcnt[src:]
            ts, o, h, l, c, v, qv, tbv, tcnt = n_ts, n_o, n_h, n_l, n_c, n_v, n_qv, n_tbv, n_tc

    return {
        "ts": np.ascontiguousarray(ts, dtype=np.int64),
        "close_ts": np.ascontiguousarray(ts + ONE_MIN_MS, dtype=np.int64),
        "o": np.ascontiguousarray(o, dtype=np.float64),
        "h": np.ascontiguousarray(h, dtype=np.float64),
        "l": np.ascontiguousarray(l, dtype=np.float64),
        "c": np.ascontiguousarray(c, dtype=np.float64),
        "v": np.ascontiguousarray(v, dtype=np.float64),
        "qv": np.ascontiguousarray(qv, dtype=np.float64),
        "tbv": np.ascontiguousarray(tbv, dtype=np.float64),
        "tcnt": np.ascontiguousarray(tcnt, dtype=np.int64),
        "has_exact_cvd": has_exact_cvd,
        "has_tcnt": has_tcnt,
    }


def resample_from_1m_np(bars_1m: dict[str, Any], tf_min: int) -> dict[str, Any]:
    if tf_min == 1:
        return bars_1m
    ts = bars_1m["ts"]
    tf_ms = tf_min * ONE_MIN_MS
    bkt = (ts // tf_ms) * tf_ms
    change = np.empty(len(bkt), dtype=np.bool_)
    change[0] = True
    change[1:] = bkt[1:] != bkt[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = len(bkt) - 1
    keep = ((ends - starts) + 1) == tf_min
    r_ts = bkt[starts][keep]
    return {
        "ts": np.ascontiguousarray(r_ts, dtype=np.int64),
        "close_ts": np.ascontiguousarray(r_ts + tf_ms, dtype=np.int64),
        "o": np.ascontiguousarray(bars_1m["o"][starts][keep], dtype=np.float64),
        "h": np.ascontiguousarray(np.maximum.reduceat(bars_1m["h"], starts)[keep], dtype=np.float64),
        "l": np.ascontiguousarray(np.minimum.reduceat(bars_1m["l"], starts)[keep], dtype=np.float64),
        "c": np.ascontiguousarray(bars_1m["c"][ends][keep], dtype=np.float64),
        "v": np.ascontiguousarray(np.add.reduceat(bars_1m["v"], starts)[keep], dtype=np.float64),
        "qv": np.ascontiguousarray(np.add.reduceat(bars_1m["qv"], starts)[keep], dtype=np.float64),
        "tbv": np.ascontiguousarray(np.add.reduceat(bars_1m["tbv"], starts)[keep], dtype=np.float64),
        "tcnt": np.ascontiguousarray(np.add.reduceat(bars_1m["tcnt"], starts)[keep], dtype=np.int64),
        "has_exact_cvd": bars_1m["has_exact_cvd"],
        "has_tcnt": bars_1m["has_tcnt"],
    }


def compute_symbol_5m_packets_numpy(
    meso_model: PureNumpyMesoFMV2Step4,
    raw_1m: dict[str, np.ndarray],
    entry_meta: dict[str, Any],
    *,
    min_t_dec_ms: int | None = None,
    max_t_dec_ms: int | None = None,
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
) -> dict[str, np.ndarray]:
    """
    Strictly causal 5m MesoFM v2 Step 4 packet computation in pure NumPy + C99 `.so` kernels.
    Every packet at `t_dec_ms[k]` consumes ONLY 1m bars with `open_time_ms + 60_000 <= t_dec_ms[k]`.
    """
    lib_smc, lib_reg = get_meso_c_kernels(kernels_dir)
    bars_1m = prepare_1m_arrays_np(raw_1m)
    bars_tf: dict[int, dict[str, Any]] = {1: bars_1m}
    feats_tf: dict[int, np.ndarray] = {}
    atr_tf: dict[int, np.ndarray] = {}

    for tf in (1, 3, 5, 15, 60):
        if tf != 1:
            bars_tf[tf] = resample_from_1m_np(bars_1m, tf)
        b = bars_tf[tf]
        n = len(b["ts"])
        feat = np.empty((n, N_TF_FEAT_STEP2), dtype=np.float32)
        atr_bps = np.empty(n, dtype=np.float32)
        if n > 0:
            lib_smc.compute_tf_features_v2_step2(
                n,
                b["ts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                b["o"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["h"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["l"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["v"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["qv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["tbv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b["tcnt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_uint8(1 if b["has_tcnt"] else 0),
                ctypes.c_int32(tf),
                feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                atr_bps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        feats_tf[tf] = feat
        atr_tf[tf] = atr_bps

    t_dec = bars_tf[CLOCK_MIN_V2]["close_ts"]
    if len(t_dec) == 0:
        raise RuntimeError(f"No complete {CLOCK_MIN_V2}m bars for {entry_meta['symbol']}")

    idx_map = {tf: np.searchsorted(bars_tf[tf]["close_ts"], t_dec, side="right") - 1 for tf in (1, 3, 5, 15, 60)}
    valid_dec = (
        (idx_map[1] >= SEQ_LENS_MESO[1] - 1)
        & (idx_map[3] >= SEQ_LENS_MESO[3] - 1)
        & (idx_map[5] >= SEQ_LENS_MESO[5] - 1)
        & (idx_map[15] >= SEQ_LENS_MESO[15] - 1)
        & (idx_map[60] >= 8)
    )
    v_idx = np.flatnonzero(valid_dec)
    t_dec_v = t_dec[v_idx]
    i1 = idx_map[1][v_idx]
    i3 = idx_map[3][v_idx]
    i5 = idx_map[5][v_idx]
    i15 = idx_map[15][v_idx]
    i60 = idx_map[60][v_idx]

    fresh = (
        (bars_tf[1]["close_ts"][i1] == t_dec_v)
        & ((t_dec_v - bars_tf[3]["close_ts"][i3]) < 3 * ONE_MIN_MS)
        & ((t_dec_v - bars_tf[5]["close_ts"][i5]) < 5 * ONE_MIN_MS)
        & ((t_dec_v - bars_tf[15]["close_ts"][i15]) < 15 * ONE_MIN_MS)
        & ((t_dec_v - bars_tf[60]["close_ts"][i60]) < 60 * ONE_MIN_MS)
    )
    t_dec_v = np.ascontiguousarray(t_dec_v[fresh], dtype=np.int64)
    i1 = np.ascontiguousarray(i1[fresh], dtype=np.int64)
    i3 = np.ascontiguousarray(i3[fresh], dtype=np.int64)
    i5 = np.ascontiguousarray(i5[fresh], dtype=np.int64)
    i15 = np.ascontiguousarray(i15[fresh], dtype=np.int64)
    i60 = np.ascontiguousarray(i60[fresh], dtype=np.int64)

    m_all = len(t_dec_v)
    if m_all == 0:
        raise RuntimeError(f"No aligned 5m bars for {entry_meta['symbol']}")

    fee_rt = float(entry_meta["bitget_taker_fee_bps_roundtrip"])
    a15_all = np.ascontiguousarray(atr_tf[15][i15], dtype=np.float32)

    # Compute 20-dim x_regime across aligned decision grid via C99 block-sum kernel
    x_regime_all = np.empty((m_all, N_REGIME_FEAT_STEP3), dtype=np.float32)
    ofi15_bar = np.ascontiguousarray(feats_tf[15][:, 0], dtype=np.float32)
    b5 = bars_tf[5]
    b15 = bars_tf[15]
    lib_reg.compute_regime_features_v2_step3(
        len(bars_1m["c"]),
        bars_1m["h"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bars_1m["l"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bars_1m["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bars_1m["v"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bars_1m["qv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(b5["c"]),
        b5["o"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["h"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["l"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["qv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(b15["c"]),
        b15["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ofi15_bar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_all,
        t_dec_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i5.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i15.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        a15_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_double(fee_rt),
        x_regime_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    mask = np.ones(m_all, dtype=np.bool_)
    if min_t_dec_ms is not None:
        mask &= t_dec_v >= int(min_t_dec_ms)
    if max_t_dec_ms is not None:
        mask &= t_dec_v <= int(max_t_dec_ms)
    sel = np.flatnonzero(mask)
    m = len(sel)
    if m == 0:
        raise RuntimeError(f"No valid 5m MesoFM decision bars in requested range for {entry_meta['symbol']}")

    t_sel = np.ascontiguousarray(t_dec_v[sel], dtype=np.int64)
    i1_s = i1[sel]
    i3_s = i3[sel]
    i5_s = i5[sel]
    i15_s = i15[sel]
    i60_s = i60[sel]
    assert np.all(bars_1m["close_ts"][i1_s] <= t_sel)

    # Assemble x_ctx ONLY for selected decision indices (saves RAM!)
    f1 = feats_tf[1][i1_s]
    f3 = feats_tf[3][i3_s]
    f5 = feats_tf[5][i5_s]
    f15 = feats_tf[15][i15_s]
    f60 = feats_tf[60][i60_s]

    a1 = atr_tf[1][i1_s]
    a3 = atr_tf[3][i3_s]
    a5 = atr_tf[5][i5_s]
    a15 = a15_all[sel]
    a60 = atr_tf[60][i60_s]
    denom15 = np.maximum(a15, 0.5)
    denom60 = np.maximum(a60, 0.5)

    x_ctx = np.empty((m, N_CTX_FEAT_STEP2), dtype=np.float32)
    x_ctx[:, 0] = f60[:, 11]
    x_ctx[:, 1] = f60[:, 12]
    x_ctx[:, 2] = f60[:, 4]
    x_ctx[:, 3] = f60[:, 5]
    x_ctx[:, 4] = f60[:, 6]
    x_ctx[:, 5] = f60[:, 0]
    x_ctx[:, 6] = f1[:, 0] - f15[:, 0]
    x_ctx[:, 7] = f3[:, 0] - f15[:, 0]
    x_ctx[:, 8] = f5[:, 0] - f15[:, 0]
    x_ctx[:, 9] = f5[:, 1] - f15[:, 1]
    x_ctx[:, 10] = f5[:, 13] - f15[:, 13]
    x_ctx[:, 11] = f5[:, 4] - f15[:, 4]
    x_ctx[:, 12] = np.clip((a1 * math.sqrt(15.0)) / denom15 - 1.0, -0.9, 3.0)
    x_ctx[:, 13] = np.clip((a3 * math.sqrt(5.0)) / denom15 - 1.0, -0.9, 3.0)
    x_ctx[:, 14] = np.clip((a5 * math.sqrt(3.0)) / denom15 - 1.0, -0.9, 3.0)
    x_ctx[:, 15] = np.clip((a15 * 2.0) / denom60 - 1.0, -0.9, 3.0)
    x_ctx[:, 16:24] = f60[:, 26:34]
    x_ctx[:, 24:32] = compute_clock_features_np(t_sel, fee_rt)

    off1 = np.arange(-SEQ_LENS_MESO[1] + 1, 1, dtype=np.int64)
    off3 = np.arange(-SEQ_LENS_MESO[3] + 1, 1, dtype=np.int64)
    off5 = np.arange(-SEQ_LENS_MESO[5] + 1, 1, dtype=np.int64)
    off15 = np.arange(-SEQ_LENS_MESO[15] + 1, 1, dtype=np.int64)

    x1 = np.ascontiguousarray(feats_tf[1][i1_s[:, None] + off1[None, :]], dtype=np.float32)
    x3 = np.ascontiguousarray(feats_tf[3][i3_s[:, None] + off3[None, :]], dtype=np.float32)
    x5 = np.ascontiguousarray(feats_tf[5][i5_s[:, None] + off5[None, :]], dtype=np.float32)
    x15 = np.ascontiguousarray(feats_tf[15][i15_s[:, None] + off15[None, :]], dtype=np.float32)
    xreg = np.ascontiguousarray(x_regime_all[sel], dtype=np.float32)

    out = meso_model.forward(x1, x3, x5, x15, x_ctx, xreg)
    return {
        "t_dec_ms": t_sel,
        "z_meso": out["z_meso"],
        "z_regime": out["z_regime"],
        "z_edge_h": out["z_edge_h"],
        "mu_h": out["mu_ret_bps"],
        "sigma_h": out["sigma_ret_bps"],
        "up_q50": out["up_q50_bps"],
        "up_q80": out["up_q80_bps"],
        "dn_q50": out["dn_q50_bps"],
        "dn_q80": out["dn_q80_bps"],
        "p_liq50_1h": out["p_liq50_1h"],
        "p_liq50_3h": out["p_liq50_3h"],
        "p_liq100_1h": out["p_liq100_1h"],
        "p_tox": out["p_tox"],
        "atr15_bps": np.ascontiguousarray(a15, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# 4. Pure-NumPy MicroFM-SNIPED v4-r2 + Fast L1-Cached 1Hz Feature Extractor
# ---------------------------------------------------------------------------

class PureNumpyMicroFMSnipedV4R2:
    """
    Exact pure-NumPy mirror of frozen `MicroFMSnipedV4R2` + `extract_backbone_h2(repr_mode='h2_penult')`.
    Fuses `[w_g, w_s, w_tau]` per CT-GatedSSM layer into a single contiguous SGEMM for `< 0.15 ms` latency.
    """

    def __init__(self, z: Any) -> None:
        self.f_med = np.ascontiguousarray(z["micro__f_med"], dtype=np.float32)
        self.f_iqr = np.ascontiguousarray(z["micro__f_iqr"], dtype=np.float32)
        self.s_med = np.ascontiguousarray(z["micro__s_med"], dtype=np.float32)
        self.s_iqr = np.ascontiguousarray(z["micro__s_iqr"], dtype=np.float32)
        self.p_th_base = float(z["micro__p_th_q90"])
        self.seq_len = int(z["micro__seq_len"])
        self.margin_base = 0.05

        self.sv_lin_wT = np.ascontiguousarray(z["micro__sv_adapter.0.weight"].T, dtype=np.float32)
        self.sv_lin_b = np.ascontiguousarray(z["micro__sv_adapter.0.bias"], dtype=np.float32)
        self.sv_ln_w = np.ascontiguousarray(z["micro__sv_adapter.1.weight"], dtype=np.float32)
        self.sv_ln_b = np.ascontiguousarray(z["micro__sv_adapter.1.bias"], dtype=np.float32)

        # Layer 1 fused projection: [w_g (128, 64); w_s (128, 64); w_tau (128, 64)] -> (64, 384)
        self.l1_w_fusedT = np.ascontiguousarray(
            np.concatenate(
                (
                    z["micro__layer1.w_g.weight"],
                    z["micro__layer1.w_s.weight"],
                    z["micro__layer1.w_tau.weight"],
                ),
                axis=0,
            ).T,
            dtype=np.float32,
        )
        self.l1_ws_b = np.ascontiguousarray(z["micro__layer1.w_s.bias"], dtype=np.float32)
        self.l1_log_tau_base = np.ascontiguousarray(z["micro__layer1.log_tau_base"], dtype=np.float32)

        self.inter_wT = np.ascontiguousarray(z["micro__inter_proj.weight"].T, dtype=np.float32)
        self.inter_b = np.ascontiguousarray(z["micro__inter_proj.bias"], dtype=np.float32)

        # Layer 2 fused projection: [w_g (128, 40); w_s (128, 40); w_tau (128, 40)] -> (40, 384)
        self.l2_w_fusedT = np.ascontiguousarray(
            np.concatenate(
                (
                    z["micro__layer2.w_g.weight"],
                    z["micro__layer2.w_s.weight"],
                    z["micro__layer2.w_tau.weight"],
                ),
                axis=0,
            ).T,
            dtype=np.float32,
        )
        self.l2_ws_b = np.ascontiguousarray(z["micro__layer2.w_s.bias"], dtype=np.float32)
        self.l2_log_tau_base = np.ascontiguousarray(z["micro__layer2.log_tau_base"], dtype=np.float32)

        self.sf0_wT = np.ascontiguousarray(z["micro__slow_film.0.weight"].T, dtype=np.float32)
        self.sf0_b = np.ascontiguousarray(z["micro__slow_film.0.bias"], dtype=np.float32)
        self.sf2_wT = np.ascontiguousarray(z["micro__slow_film.2.weight"].T, dtype=np.float32)
        self.sf2_b = np.ascontiguousarray(z["micro__slow_film.2.bias"], dtype=np.float32)

        self.th_ln_w = np.ascontiguousarray(z["micro__taker_head.0.weight"], dtype=np.float32)
        self.th_ln_b = np.ascontiguousarray(z["micro__taker_head.0.bias"], dtype=np.float32)
        self.th1_wT = np.ascontiguousarray(z["micro__taker_head.1.weight"].T, dtype=np.float32)
        self.th1_b = np.ascontiguousarray(z["micro__taker_head.1.bias"], dtype=np.float32)
        self.th4_wT = np.ascontiguousarray(z["micro__taker_head.4.weight"].T, dtype=np.float32)
        self.th4_b = np.ascontiguousarray(z["micro__taker_head.4.bias"], dtype=np.float32)

        fp = ctypes.POINTER(ctypes.c_float)
        self._scaler_ptrs = (
            self.f_med.ctypes.data_as(fp),
            self.f_iqr.ctypes.data_as(fp),
            self.s_med.ctypes.data_as(fp),
            self.s_iqr.ctypes.data_as(fp),
        )
        self._weight_ptrs = (
            self.sv_lin_wT.ctypes.data_as(fp),
            self.sv_lin_b.ctypes.data_as(fp),
            self.sv_ln_w.ctypes.data_as(fp),
            self.sv_ln_b.ctypes.data_as(fp),
            self.l1_w_fusedT.ctypes.data_as(fp),
            self.l1_ws_b.ctypes.data_as(fp),
            self.l1_log_tau_base.ctypes.data_as(fp),
            self.inter_wT.ctypes.data_as(fp),
            self.inter_b.ctypes.data_as(fp),
            self.l2_w_fusedT.ctypes.data_as(fp),
            self.l2_ws_b.ctypes.data_as(fp),
            self.l2_log_tau_base.ctypes.data_as(fp),
            self.sf0_wT.ctypes.data_as(fp),
            self.sf0_b.ctypes.data_as(fp),
            self.sf2_wT.ctypes.data_as(fp),
            self.sf2_b.ctypes.data_as(fp),
            self.th_ln_w.ctypes.data_as(fp),
            self.th_ln_b.ctypes.data_as(fp),
            self.th1_wT.ctypes.data_as(fp),
            self.th1_b.ctypes.data_as(fp),
            self.th4_wT.ctypes.data_as(fp),
            self.th4_b.ctypes.data_as(fp),
        )

    def forward_batch_pure_numpy(self, xf: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure-NumPy reference forward pass of `MicroFMSnipedV4R2`."""
        B, T, _ = xf.shape
        z = np_gelu(np_layernorm(xf @ self.sv_lin_wT + self.sv_lin_b, self.sv_ln_w, self.sv_ln_b))

        p1 = z @ self.l1_w_fusedT  # [B, T, 384]
        g1 = np_sigmoid(p1[:, :, :128])
        s1 = np.tanh(p1[:, :, 128:256] + self.l1_ws_b).astype(np.float32)
        tau1 = np_softplus(self.l1_log_tau_base + p1[:, :, 256:]) + np.float32(1e-3)
        alpha1 = np.exp(-1.0 / tau1).astype(np.float32)
        inp1 = ((1.0 - alpha1) * (g1 * s1)).astype(np.float32)

        h1_seq = np.empty((B, T, 128), dtype=np.float32)
        h = np.zeros((B, 128), dtype=np.float32)
        for t in range(T):
            h = alpha1[:, t, :] * h + inp1[:, t, :]
            h1_seq[:, t, :] = h

        m1 = np_gelu(h1_seq @ self.inter_wT + self.inter_b)

        p2 = m1 @ self.l2_w_fusedT  # [B, T, 384]
        g2 = np_sigmoid(p2[:, :, :128])
        s2 = np.tanh(p2[:, :, 128:256] + self.l2_ws_b).astype(np.float32)
        tau2 = np_softplus(self.l2_log_tau_base + p2[:, :, 256:]) + np.float32(1e-3)
        alpha2 = np.exp(-1.0 / tau2).astype(np.float32)
        inp2 = ((1.0 - alpha2) * (g2 * s2)).astype(np.float32)

        h2_raw = np.zeros((B, 128), dtype=np.float32)
        for t in range(T):
            h2_raw = alpha2[:, t, :] * h2_raw + inp2[:, t, :]

        gb = np_gelu(xs @ self.sf0_wT + self.sf0_b) @ self.sf2_wT + self.sf2_b
        gamma, beta = gb[:, :128], gb[:, 128:]
        h2_film = (h2_raw * (1.0 + 0.25 * np.tanh(gamma)) + 0.25 * beta).astype(np.float32)

        cat_in = np.concatenate((h2_film, xs), axis=-1)
        h_penult = np_gelu(np_layernorm(cat_in, self.th_ln_w, self.th_ln_b) @ self.th1_wT + self.th1_b)
        logits = (h_penult @ self.th4_wT + self.th4_b).astype(np.float32)
        probs = np_softmax(logits, axis=-1)
        return h_penult, logits, probs

    def forward_batch(self, xf: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Args:
            xf: scaled fast window `(B, 32, 24)` float32
            xs: scaled slow vector `(B, 6)` float32
        Returns:
            `(h2_penult [B, 64], logits [B, 3], probs [B, 3])`
        """
        lib = get_micro_1hz_c_kernel()
        if lib is None or xf.shape[1] != 32:
            return self.forward_batch_pure_numpy(xf, xs)

        xf_c = np.ascontiguousarray(xf, dtype=np.float32)
        xs_c = np.ascontiguousarray(xs, dtype=np.float32)
        B = xf_c.shape[0]
        h2_out = np.empty((B, 64), dtype=np.float32)
        logits_out = np.empty((B, 3), dtype=np.float32)
        probs_out = np.empty((B, 3), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)

        lib.microfm_v4r2_forward_batch_c(
            ctypes.c_int64(B),
            xf_c.ctypes.data_as(fp),
            xs_c.ctypes.data_as(fp),
            *self._weight_ptrs,
            h2_out.ctypes.data_as(fp),
            logits_out.ctypes.data_as(fp),
            probs_out.ctypes.data_as(fp),
        )
        return h2_out, logits_out, probs_out


# Bar matrix column layout (13 float64 columns):
# 0:sec, 1:open, 2:high, 3:low, 4:close, 5:volume, 6:flow,
# 7:bid, 8:ask, 9:bid_qty, 10:ask_qty, 11:min_bid, 12:max_ask
BAR_COL_SEC = 0
BAR_COL_OPEN = 1
BAR_COL_HIGH = 2
BAR_COL_LOW = 3
BAR_COL_CLOSE = 4
BAR_COL_VOL = 5
BAR_COL_FLOW = 6
BAR_COL_BID = 7
BAR_COL_ASK = 8
BAR_COL_BID_QTY = 9
BAR_COL_ASK_QTY = 10
BAR_COL_MIN_BID = 11
BAR_COL_MAX_ASK = 12
BAR_NUM_COLS = 13


def bars_dicts_to_matrix(bars_seq: list[dict[str, Any]]) -> np.ndarray:
    m = len(bars_seq)
    mat = np.empty((m, BAR_NUM_COLS), dtype=np.float64)
    for i, b in enumerate(bars_seq):
        bid = float(b["bid"])
        ask = float(b["ask"])
        mat[i, 0] = float(b["sec"])
        mat[i, 1] = float(b["open"])
        mat[i, 2] = float(b["high"])
        mat[i, 3] = float(b["low"])
        mat[i, 4] = float(b["close"])
        mat[i, 5] = float(b["volume"])
        mat[i, 6] = float(b["flow"])
        mat[i, 7] = bid
        mat[i, 8] = ask
        mat[i, 9] = float(b.get("bid_qty", 0.0))
        mat[i, 10] = float(b.get("ask_qty", 0.0))
        mat[i, 11] = float(b.get("min_bid", bid))
        mat[i, 12] = float(b.get("max_ask", ask))
    return mat


def extract_micro_1hz_window_from_matrix(
    bar_mat: np.ndarray,
    seq_len: int = 32,
) -> dict[str, Any] | None:
    """
    Fast L1-cached causal 1Hz MicroFM feature extractor operating directly on `(M, 13)` float64 matrix.
    Bit-exact (`0.0 ULP`) match with `shadow_runner_v1.infer_micro_1hz` feature math.
    """
    m = bar_mat.shape[0]
    if m < max(seq_len + 2, 65):
        return None

    o = bar_mat[:, BAR_COL_OPEN]
    h = bar_mat[:, BAR_COL_HIGH]
    l = bar_mat[:, BAR_COL_LOW]
    c = bar_mat[:, BAR_COL_CLOSE]
    v = bar_mat[:, BAR_COL_VOL]
    fl = bar_mat[:, BAR_COL_FLOW]
    bid = bar_mat[:, BAR_COL_BID]
    ask = bar_mat[:, BAR_COL_ASK]
    bsz = bar_mat[:, BAR_COL_BID_QTY]
    asz = bar_mat[:, BAR_COL_ASK_QTY]

    eps = 1e-9
    lcs = np.log(np.maximum(c, eps))
    vls = np.log1p(np.maximum(v, 0.0))

    tot_sz = np.maximum(bsz + asz, eps)
    has_bbo = (bid > 0.0) & (ask >= bid) & (tot_sz > 1e-8)
    bi_real = (bsz - asz) / tot_sz
    micro_px = (bid * asz + ask * bsz) / tot_sz
    mb_real = (micro_px - c) / np.maximum(c, eps) * 1e4
    spb_real = (ask - bid) / np.maximum(c, eps) * 1e4

    bi_proxy = np.clip(fl, -1.0, 1.0)
    spb_proxy = np.clip((h - l) / np.maximum(c, eps) * 1e4, 0.5, 5.0)
    mb_proxy = bi_proxy * 0.5 * spb_proxy

    bi = np.where(has_bbo, bi_real, bi_proxy)
    spb = np.where((bid > 0.0) & (ask >= bid), spb_real, spb_proxy)
    mb = np.where(has_bbo, mb_real, mb_proxy)

    r1 = np.zeros(m, dtype=np.float64)
    r1[1:] = (lcs[1:] - lcs[:-1]) * 1e4

    sl_start = m - seq_len
    sl = slice(sl_start, m)

    # Exact lagged returns only over [sl_start .. m-1]
    r3_tail = (lcs[sl_start:] - lcs[sl_start - 3 : m - 3]) * 1e4
    r10_tail = (lcs[sl_start:] - lcs[sl_start - 10 : m - 10]) * 1e4
    r30_tail = (lcs[sl_start:] - lcs[sl_start - 30 : m - 30]) * 1e4
    r60_tail = np.empty(seq_len, dtype=np.float64)
    for k_off in range(seq_len):
        idx_i = sl_start + k_off
        r60_tail[k_off] = (lcs[idx_i] - lcs[idx_i - 60]) * 1e4 if idx_i >= 60 else 0.0

    c_sl = c[sl]
    o_sl = o[sl]
    h_sl = h[sl]
    l_sl = l[sl]
    c_safe_sl = np.maximum(c_sl, eps)
    body_tail = (c_sl - o_sl) / c_safe_sl * 1e4
    rng_tail = (h_sl - l_sl) / c_safe_sl * 1e4
    uwick_tail = (h_sl - np.maximum(o_sl, c_sl)) / c_safe_sl * 1e4
    lwick_tail = (np.minimum(o_sl, c_sl) - l_sl) / c_safe_sl * 1e4
    wick_imb_tail = (lwick_tail - uwick_tail) / np.maximum(rng_tail, 0.1)

    cs_r = np.cumsum(r1)
    cs_r2 = np.cumsum(r1 * r1)
    cs_vl = np.cumsum(vls)
    cs_vl2 = np.cumsum(vls * vls)
    cs_fl = np.cumsum(fl)
    cs_bi = np.cumsum(bi)
    denom_idx = np.arange(1, m + 1, dtype=np.float64)

    def rmean_tail(csum: np.ndarray, w: int) -> np.ndarray:
        s = csum[sl].copy()
        # For indices >= w, subtract csum[idx - w]
        for k_off in range(seq_len):
            idx_i = sl_start + k_off
            if idx_i >= w:
                s[k_off] -= csum[idx_i - w]
        return s / np.minimum(denom_idx[sl], w)

    if sl_start >= 60:
        # Fast completely loop-free vectorized tail differences when m >= 92!
        def rmean_tail_fast(csum: np.ndarray, w: int) -> np.ndarray:
            return (csum[sl_start:m] - csum[sl_start - w : m - w]) / float(w)
        rm_fn = rmean_tail_fast
    else:
        rm_fn = rmean_tail

    def rstd_tail(csum: np.ndarray, csum2: np.ndarray, w: int) -> np.ndarray:
        mu = rm_fn(csum, w)
        mu2 = rm_fn(csum2, w)
        return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    vol15_tail = rstd_tail(cs_r, cs_r2, 15)
    v_z_tail = (vls[sl] - rm_fn(cs_vl, 60)) / np.maximum(rstd_tail(cs_vl, cs_vl2, 60), 0.1)
    fl5_tail = rm_fn(cs_fl, 5)
    fl15_tail = rm_fn(cs_fl, 15)
    bi5_tail = rm_fn(cs_bi, 5)

    # Scalar vol60[-1] and vol300[-1]
    d60 = min(float(m), 60.0)
    s_r60 = cs_r[-1] - (cs_r[m - 61] if m > 60 else 0.0)
    s_r2_60 = cs_r2[-1] - (cs_r2[m - 61] if m > 60 else 0.0)
    mu_r60 = s_r60 / d60
    vol60_last = math.sqrt(max(s_r2_60 / d60 - mu_r60 * mu_r60, 0.0))

    d300 = min(float(m), 300.0)
    s_r300 = cs_r[-1] - (cs_r[m - 301] if m > 300 else 0.0)
    s_r2_300 = cs_r2[-1] - (cs_r2[m - 301] if m > 300 else 0.0)
    mu_r300 = s_r300 / d300
    vol300_last = math.sqrt(max(s_r2_300 / d300 - mu_r300 * mu_r300, 0.0))

    v_clamped = np.maximum(v, 1e-6)
    pv = np.cumsum(c * v_clamped)
    vv = np.cumsum(v_clamped)
    if sl_start >= 60:
        pv60_tail = pv[sl_start:m] - pv[sl_start - 60 : m - 60]
        vv60_tail = vv[sl_start:m] - vv[sl_start - 60 : m - 60]
    else:
        pv60_tail = rm_fn(pv, 60) * np.minimum(denom_idx[sl], 60.0)
        vv60_tail = rm_fn(vv, 60) * np.minimum(denom_idx[sl], 60.0)
    vwap60_tail = pv60_tail / np.maximum(vv60_tail, eps)
    vwap_diff_tail = (c_sl - vwap60_tail) / np.maximum(vwap60_tail, eps) * 1e4

    if sl_start >= 59:
        sw_h = np.lib.stride_tricks.sliding_window_view(h[sl_start - 59 : m], 60)
        sw_l = np.lib.stride_tricks.sliding_window_view(l[sl_start - 59 : m], 60)
        h60_tail = sw_h.max(axis=1)
        l60_tail = sw_l.min(axis=1)
        pos60_tail = np.clip((c_sl - l60_tail) / np.maximum(h60_tail - l60_tail, 1e-6), 0.0, 1.0)
        h60_last = float(h60_tail[-1])
        l60_last = float(l60_tail[-1])
    else:
        pos60_tail = np.empty(seq_len, dtype=np.float64)
        for k_off in range(seq_len):
            idx_i = sl_start + k_off
            h60_i = float(h[max(0, idx_i - 59) : idx_i + 1].max())
            l60_i = float(l[max(0, idx_i - 59) : idx_i + 1].min())
            pos60_tail[k_off] = np.clip((c[idx_i] - l60_i) / max(h60_i - l60_i, 1e-6), 0.0, 1.0)
        h60_last = float(h[max(0, m - 60) :].max())
        l60_last = float(l[max(0, m - 60) :].min())

    h15_last = float(h[max(0, m - 15) :].max())
    l15_last = float(l[max(0, m - 15) :].min())
    h300_last = float(h[max(0, m - 300) :].max())
    l300_last = float(l[max(0, m - 300) :].min())
    pos60_last = float(pos60_tail[-1])
    pos300_last = float(np.clip((c[-1] - l300_last) / max(h300_last - l300_last, 1e-6), 0.0, 1.0))

    up = np.maximum(r1, 0.0)
    dn = np.maximum(-r1, 0.0)
    au_tail = rm_fn(np.cumsum(up), 14)
    ad_tail = rm_fn(np.cumsum(dn), 14)
    rsi14_tail = (100.0 * au_tail / np.maximum(au_tail + ad_tail, 1e-6) - 50.0) / 50.0

    fl_sl = fl[sl]
    bi_sl = bi[sl]
    spb_sl = spb[sl]

    fast_win = np.empty((seq_len, 24), dtype=np.float32)
    fast_win[:, 0] = r1[sl]
    fast_win[:, 1] = r3_tail
    fast_win[:, 2] = r10_tail
    fast_win[:, 3] = r30_tail
    fast_win[:, 4] = r60_tail
    fast_win[:, 5] = body_tail
    fast_win[:, 6] = rng_tail
    fast_win[:, 7] = wick_imb_tail
    fast_win[:, 8] = v_z_tail
    fast_win[:, 9] = fl_sl
    fast_win[:, 10] = fl5_tail
    fast_win[:, 11] = fl15_tail
    fast_win[:, 12] = fl5_tail - fl15_tail
    fast_win[:, 13] = fl_sl * vls[sl]
    fast_win[:, 14] = vwap_diff_tail
    fast_win[:, 15] = vol15_tail
    fast_win[:, 16] = rsi14_tail
    fast_win[:, 17] = pos60_tail
    fast_win[:, 18] = bi_sl
    fast_win[:, 19] = bi5_tail
    fast_win[:, 20] = bi_sl - bi5_tail
    fast_win[:, 21] = mb[sl]
    fast_win[:, 22] = spb_sl
    fast_win[:, 23] = bi_sl - fl_sl

    r300_last = float((lcs[-1] - lcs[m - 301]) * 1e4) if m >= 301 else 0.0
    slow = np.array(
        [
            vol60_last,
            vol300_last,
            float(vol15_tail[-1]) / max(vol300_last, 0.5),
            r300_last,
            pos60_last,
            pos300_last,
        ],
        dtype=np.float32,
    )

    c_last_safe = max(float(c[-1]), eps)
    return {
        "fast_win": fast_win,
        "slow": slow,
        "spread_bps": float(spb[-1]),
        "arena_vol15": float((h15_last - l15_last) / c_last_safe * 1e4),
        "arena_range60": float((h60_last - l60_last) / c_last_safe * 1e4),
        "arena_pos60": pos60_last,
        "bid": float(bid[-1]),
        "ask": float(ask[-1]),
        "min_bid": float(bar_mat[-1, BAR_COL_MIN_BID]),
        "max_ask": float(bar_mat[-1, BAR_COL_MAX_ASK]),
    }


def infer_micro_1hz_numpy(
    micro_model: PureNumpyMicroFMSnipedV4R2,
    bars_input: np.ndarray | list[dict[str, Any]],
) -> dict[str, Any] | None:
    mat = bars_input if isinstance(bars_input, np.ndarray) else bars_dicts_to_matrix(bars_input)
    lib = get_micro_1hz_c_kernel()
    if lib is not None and micro_model.seq_len == 32:
        mat_c = mat if (mat.dtype == np.float64 and mat.flags.c_contiguous) else np.ascontiguousarray(mat, dtype=np.float64)
        if mat_c.shape[0] < 65:
            return None
        h2_1 = np.empty(64, dtype=np.float32)
        logits_1 = np.empty(3, dtype=np.float32)
        probs_1 = np.empty(3, dtype=np.float32)
        telem = np.empty(8, dtype=np.float64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        ok = lib.infer_micro_1hz_one_c(
            ctypes.c_int64(mat_c.shape[0]),
            mat_c.ctypes.data_as(dp),
            *micro_model._scaler_ptrs,
            *micro_model._weight_ptrs,
            h2_1.ctypes.data_as(fp),
            logits_1.ctypes.data_as(fp),
            probs_1.ctypes.data_as(fp),
            telem.ctypes.data_as(dp),
        )
        if not ok:
            return None
        return {
            "probs": probs_1,
            "logits": logits_1,
            "h2_penult": h2_1,
            "spread_bps": float(telem[0]),
            "arena_vol15": float(telem[1]),
            "arena_range60": float(telem[2]),
            "arena_pos60": float(telem[3]),
            "bid": float(telem[4]),
            "ask": float(telem[5]),
            "min_bid": float(telem[6]),
            "max_ask": float(telem[7]),
        }

    feat = extract_micro_1hz_window_from_matrix(mat, seq_len=micro_model.seq_len)
    if feat is None:
        return None
    xf = np.clip((feat["fast_win"] - micro_model.f_med) / micro_model.f_iqr, -8.0, 8.0).astype(np.float32)
    xs = np.clip((feat["slow"] - micro_model.s_med) / micro_model.s_iqr, -8.0, 8.0).astype(np.float32)
    h2_b, logits_b, probs_b = micro_model.forward_batch(xf[None, :, :], xs[None, :])
    return {
        "probs": probs_b[0],
        "logits": logits_b[0],
        "h2_penult": h2_b[0],
        "spread_bps": feat["spread_bps"],
        "arena_vol15": feat["arena_vol15"],
        "arena_range60": feat["arena_range60"],
        "arena_pos60": feat["arena_pos60"],
        "bid": feat["bid"],
        "ask": feat["ask"],
        "min_bid": feat["min_bid"],
        "max_ask": feat["max_ask"],
    }


def infer_micro_1hz_batch_numpy(
    micro_model: PureNumpyMicroFMSnipedV4R2,
    bar_mats: list[np.ndarray],
) -> list[dict[str, Any] | None]:
    """Batched single-core 1Hz MicroFM extraction + forward pass across up to 10 symbols at once."""
    n = len(bar_mats)
    lib = get_micro_1hz_c_kernel()
    if lib is not None and micro_model.seq_len == 32:
        valid_idx = [i for i, mat in enumerate(bar_mats) if mat.shape[0] >= 65]
        out: list[dict[str, Any] | None] = [None] * n
        if not valid_idx:
            return out
        b = len(valid_idx)
        xf_batch = np.empty((b, 32, 24), dtype=np.float32)
        xs_batch = np.empty((b, 6), dtype=np.float32)
        telem_batch = np.empty((b, 8), dtype=np.float64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        for k, i in enumerate(valid_idx):
            mat_c = np.ascontiguousarray(bar_mats[i], dtype=np.float64)
            lib.extract_micro_1hz_c(
                ctypes.c_int64(mat_c.shape[0]),
                mat_c.ctypes.data_as(dp),
                micro_model.f_med.ctypes.data_as(fp),
                micro_model.f_iqr.ctypes.data_as(fp),
                micro_model.s_med.ctypes.data_as(fp),
                micro_model.s_iqr.ctypes.data_as(fp),
                xf_batch[k].ctypes.data_as(fp),
                xs_batch[k].ctypes.data_as(fp),
                telem_batch[k].ctypes.data_as(dp),
            )
        h2_b, logits_b, probs_b = micro_model.forward_batch(xf_batch, xs_batch)
        for k, i in enumerate(valid_idx):
            trow = telem_batch[k]
            out[i] = {
                "probs": probs_b[k],
                "logits": logits_b[k],
                "h2_penult": h2_b[k],
                "spread_bps": float(trow[0]),
                "arena_vol15": float(trow[1]),
                "arena_range60": float(trow[2]),
                "arena_pos60": float(trow[3]),
                "bid": float(trow[4]),
                "ask": float(trow[5]),
                "min_bid": float(trow[6]),
                "max_ask": float(trow[7]),
            }
        return out

    feats: list[dict[str, Any] | None] = [
        extract_micro_1hz_window_from_matrix(mat, seq_len=micro_model.seq_len) for mat in bar_mats
    ]
    valid_idx = [i for i, f in enumerate(feats) if f is not None]
    out = [None] * n
    if not valid_idx:
        return out

    b = len(valid_idx)
    xf_batch = np.empty((b, micro_model.seq_len, 24), dtype=np.float32)
    xs_batch = np.empty((b, 6), dtype=np.float32)
    for k, i in enumerate(valid_idx):
        f = feats[i]
        assert f is not None
        xf_batch[k] = np.clip((f["fast_win"] - micro_model.f_med) / micro_model.f_iqr, -8.0, 8.0)
        xs_batch[k] = np.clip((f["slow"] - micro_model.s_med) / micro_model.s_iqr, -8.0, 8.0)

    h2_b, logits_b, probs_b = micro_model.forward_batch(xf_batch, xs_batch)
    for k, i in enumerate(valid_idx):
        f = feats[i]
        assert f is not None
        out[i] = {
            "probs": probs_b[k],
            "logits": logits_b[k],
            "h2_penult": h2_b[k],
            "spread_bps": f["spread_bps"],
            "arena_vol15": f["arena_vol15"],
            "arena_range60": f["arena_range60"],
            "arena_pos60": f["arena_pos60"],
            "bid": f["bid"],
            "ask": f["ask"],
            "min_bid": f["min_bid"],
            "max_ask": f["max_ask"],
        }
    return out


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Q-Sockets (`mesofm_microfm_socket_v1`, `microfm_lifecycle_q_v2`) & Ridge Scorer
# ---------------------------------------------------------------------------

def sanitize_lc16_zero_group_id(lc16: np.ndarray) -> np.ndarray:
    out = np.array(lc16, dtype=np.float32, copy=True)
    out[..., 10:13] = 0.0
    return out


class PureNumpyMesoQSocketV1:
    """Exact pure-NumPy mirror of `MesoLifecycleQSocket` (`mesofm_microfm_socket_v1.pt`, 4,182 params)."""

    def __init__(self, z: Any) -> None:
        acfg = json.loads(str(z["msock1__arch_config_json"]))
        self.arch_config = acfg
        self.h2_dim = int(acfg["h2_dim"])
        self.lc_dim = int(acfg["lc_dim"])
        self.meso_dim = int(acfg["meso_dim"])
        self.clip_margin = float(acfg["clip_margin"])
        self.base_leverage = float(acfg["base_leverage"])

        self.proj_dir_w = np.ascontiguousarray(z["msock1__proj_dir.weight"].T, dtype=np.float32)
        self.proj_reg_w = np.ascontiguousarray(z["msock1__proj_reg.weight"].T, dtype=np.float32)
        self.proj_reg_b = np.ascontiguousarray(z["msock1__proj_reg.bias"], dtype=np.float32)
        self.proj_meso_w = np.ascontiguousarray(z["msock1__proj_meso.weight"].T, dtype=np.float32)
        self.proj_meso_b = np.ascontiguousarray(z["msock1__proj_meso.bias"], dtype=np.float32)

        self.fc1_w = np.ascontiguousarray(z["msock1__fc1.weight"].T, dtype=np.float32)
        self.fc1_b = np.ascontiguousarray(z["msock1__fc1.bias"], dtype=np.float32)
        self.fc2_w = np.ascontiguousarray(z["msock1__fc2.weight"].T, dtype=np.float32)
        self.fc2_b = np.ascontiguousarray(z["msock1__fc2.bias"], dtype=np.float32)

        self.ah_w = np.ascontiguousarray(z["msock1__adv_head.weight"].T, dtype=np.float32)
        self.ah_b = np.ascontiguousarray(z["msock1__adv_head.bias"], dtype=np.float32)
        self.skip_w = np.ascontiguousarray(z["msock1__skip_head.weight"].T, dtype=np.float32)
        self.skip_b = np.ascontiguousarray(z["msock1__skip_head.bias"], dtype=np.float32)

        self.non_close_mask = np.ascontiguousarray(z["msock1__non_close_mask"], dtype=np.float32)
        self.action_prior = np.ascontiguousarray(z["msock1__action_prior"], dtype=np.float32)

        fp = ctypes.POINTER(ctypes.c_float)
        self._c_dims = (
            ctypes.c_int32(int(self.proj_dir_w.shape[1])),
            ctypes.c_int32(int(self.proj_reg_w.shape[1])),
            ctypes.c_int32(int(self.proj_meso_w.shape[1])),
            ctypes.c_int32(int(self.fc1_w.shape[1])),
            ctypes.c_int32(int(self.fc2_w.shape[1])),
            ctypes.c_float(self.clip_margin),
            ctypes.c_float(self.base_leverage),
        )
        self._c_weight_ptrs = (
            self.proj_dir_w.ctypes.data_as(fp),
            self.proj_reg_w.ctypes.data_as(fp),
            self.proj_reg_b.ctypes.data_as(fp),
            self.proj_meso_w.ctypes.data_as(fp),
            self.proj_meso_b.ctypes.data_as(fp),
            self.fc1_w.ctypes.data_as(fp),
            self.fc1_b.ctypes.data_as(fp),
            self.fc2_w.ctypes.data_as(fp),
            self.fc2_b.ctypes.data_as(fp),
            self.ah_w.ctypes.data_as(fp),
            self.ah_b.ctypes.data_as(fp),
            self.skip_w.ctypes.data_as(fp),
            self.skip_b.ctypes.data_as(fp),
            self.non_close_mask.ctypes.data_as(fp),
            self.action_prior.ctypes.data_as(fp),
        )

    def predict_one_from_h2(
        self,
        h2_64: np.ndarray,
        lc_16: np.ndarray,
        meso_8: np.ndarray,
    ) -> np.ndarray:
        lib = get_micro_1hz_c_kernel()
        if lib is not None:
            h2_c = h2_64 if (h2_64.dtype == np.float32 and h2_64.flags.c_contiguous) else np.ascontiguousarray(h2_64, dtype=np.float32)
            lc_c = lc_16 if (lc_16.dtype == np.float32 and lc_16.flags.c_contiguous) else np.ascontiguousarray(lc_16, dtype=np.float32)
            m8_c = meso_8 if (meso_8.dtype == np.float32 and meso_8.flags.c_contiguous) else np.ascontiguousarray(meso_8, dtype=np.float32)
            q_out = np.empty(5, dtype=np.float32)
            fp = ctypes.POINTER(ctypes.c_float)
            lib.msock1_predict_one_c(
                *self._c_dims,
                h2_c.ctypes.data_as(fp),
                lc_c.ctypes.data_as(fp),
                m8_c.ctypes.data_as(fp),
                *self._c_weight_ptrs,
                q_out.ctypes.data_as(fp),
            )
            return q_out
        zdm, zrm = self.precompute_episode_h2(h2_64[None, :])
        return self.predict_q_step(zdm[0], zrm[0], lc_16, meso_8)

    def precompute_episode_h2(self, h2_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_dir_raw = np.tanh(h2_seq @ self.proj_dir_w).astype(np.float32)
        z_reg = np_gelu(h2_seq @ self.proj_reg_w + self.proj_reg_b)
        return z_dir_raw, z_reg

    def predict_q_step(
        self,
        z_dir_raw_t: np.ndarray,
        z_reg_t: np.ndarray,
        lc_16: np.ndarray,
        meso_8: np.ndarray,
    ) -> np.ndarray:
        lc_c = sanitize_lc16_zero_group_id(lc_16)
        side = lc_c[0]
        z_meso = np_gelu(meso_8 @ self.proj_meso_w + self.proj_meso_b)
        u = np.concatenate((side * z_dir_raw_t, z_reg_t, lc_c, z_meso, meso_8))
        h1 = np_gelu(u @ self.fc1_w + self.fc1_b)
        h2 = np_gelu(h1 @ self.fc2_w + self.fc2_b)
        skip_in = np.concatenate((lc_c, meso_8))
        raw_adv = (h2 @ self.ah_w + self.ah_b) + (skip_in @ self.skip_w + self.skip_b) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc_c[6] * 5.0
        fee_bp = lc_c[7] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc_c[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return (q_anchor + init_m * adv_roe).astype(np.float32)

    def forward_batch(self, s_t: np.ndarray) -> np.ndarray:
        h2 = s_t[:, : self.h2_dim]
        lc = sanitize_lc16_zero_group_id(s_t[:, self.h2_dim : self.h2_dim + self.lc_dim])
        meso = s_t[:, self.h2_dim + self.lc_dim :]
        side = lc[:, 0:1]
        z_dir = side * np.tanh(h2 @ self.proj_dir_w).astype(np.float32)
        z_reg = np_gelu(h2 @ self.proj_reg_w + self.proj_reg_b)
        z_meso = np_gelu(meso @ self.proj_meso_w + self.proj_meso_b)
        u = np.concatenate((z_dir, z_reg, lc, z_meso, meso), axis=-1)
        hid1 = np_gelu(u @ self.fc1_w + self.fc1_b)
        hid2 = np_gelu(hid1 @ self.fc2_w + self.fc2_b)
        skip_in = np.concatenate((lc, meso), axis=-1)
        raw_adv = (hid2 @ self.ah_w + self.ah_b) + (skip_in @ self.skip_w + self.skip_b) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc[:, 6:7] * 5.0
        fee_bp = lc[:, 7:8] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc[:, 1:2] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return (q_anchor + init_m * adv_roe).astype(np.float32)


class PureNumpyLifecycleQSocketV2:
    """Exact pure-NumPy mirror of `LifecycleQSocketV2` (`microfm_lifecycle_q_v2.pt`, 4,634 params)."""

    def __init__(self, z: Any) -> None:
        acfg = json.loads(str(z["qsock2__arch_config_json"]))
        self.arch_config = acfg
        self.h2_dim = int(acfg["h2_dim"])
        self.lc_dim = int(acfg["lc_dim"])
        self.clip_margin = float(acfg["clip_margin"])
        self.base_leverage = float(acfg["base_leverage"])

        self.proj_dir_w = np.ascontiguousarray(z["qsock2__proj_dir.weight"].T, dtype=np.float32)
        self.proj_reg_w = np.ascontiguousarray(z["qsock2__proj_reg.weight"].T, dtype=np.float32)
        self.proj_reg_b = np.ascontiguousarray(z["qsock2__proj_reg.bias"], dtype=np.float32)

        self.fc1_w = np.ascontiguousarray(z["qsock2__fc1.weight"].T, dtype=np.float32)
        self.fc1_b = np.ascontiguousarray(z["qsock2__fc1.bias"], dtype=np.float32)
        self.fc2_w = np.ascontiguousarray(z["qsock2__fc2.weight"].T, dtype=np.float32)
        self.fc2_b = np.ascontiguousarray(z["qsock2__fc2.bias"], dtype=np.float32)

        self.ah_w = np.ascontiguousarray(z["qsock2__adv_head.weight"].T, dtype=np.float32)
        self.ah_b = np.ascontiguousarray(z["qsock2__adv_head.bias"], dtype=np.float32)
        self.skip_w = np.ascontiguousarray(z["qsock2__lc_skip.weight"].T, dtype=np.float32)
        self.skip_b = np.ascontiguousarray(z["qsock2__lc_skip.bias"], dtype=np.float32)

        self.non_close_mask = np.ascontiguousarray(z["qsock2__non_close_mask"], dtype=np.float32)
        self.action_prior = np.ascontiguousarray(z["qsock2__action_prior"], dtype=np.float32)

    def precompute_episode_h2(self, h2_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_dir_raw = np.tanh(h2_seq @ self.proj_dir_w).astype(np.float32)
        z_reg = np_gelu(h2_seq @ self.proj_reg_w + self.proj_reg_b)
        return z_dir_raw, z_reg

    def predict_one_from_h2(self, h2_64: np.ndarray, lc_16: np.ndarray) -> np.ndarray:
        z_dir_raw = np.tanh(h2_64.astype(np.float32) @ self.proj_dir_w).astype(np.float32)
        z_reg = np_gelu(h2_64.astype(np.float32) @ self.proj_reg_w + self.proj_reg_b)
        return self.predict_q_step(z_dir_raw, z_reg, lc_16)

    def predict_q_step(
        self,
        z_dir_raw_t: np.ndarray,
        z_reg_t: np.ndarray,
        lc_16: np.ndarray,
    ) -> np.ndarray:
        side = lc_16[0]
        u = np.concatenate((side * z_dir_raw_t, z_reg_t, lc_16))
        h1 = np_gelu(u @ self.fc1_w + self.fc1_b)
        h2 = np_gelu(h1 @ self.fc2_w + self.fc2_b)
        raw_adv = (h2 @ self.ah_w + self.ah_b) + (lc_16 @ self.skip_w + self.skip_b) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc_16[6] * 5.0
        fee_bp = lc_16[7] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc_16[1] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return (q_anchor + init_m * adv_roe).astype(np.float32)

    def forward_batch(self, s_t: np.ndarray) -> np.ndarray:
        h2 = s_t[:, : self.h2_dim]
        lc = s_t[:, self.h2_dim :]
        side = lc[:, 0:1]
        z_dir = side * np.tanh(h2 @ self.proj_dir_w).astype(np.float32)
        z_reg = np_gelu(h2 @ self.proj_reg_w + self.proj_reg_b)
        u = np.concatenate((z_dir, z_reg, lc), axis=-1)
        h1 = np_gelu(u @ self.fc1_w + self.fc1_b)
        hid2 = np_gelu(h1 @ self.fc2_w + self.fc2_b)
        raw_adv = (hid2 @ self.ah_w + self.ah_b) + (lc @ self.skip_w + self.skip_b) + self.action_prior
        adv_roe = raw_adv * self.non_close_mask
        stacks = lc[:, 6:7] * 5.0
        fee_bp = lc[:, 7:8] * 2.0
        init_m = self.clip_margin * stacks
        q_anchor = lc[:, 1:2] * init_m - (init_m * self.base_leverage) * (fee_bp * 1e-4)
        return (q_anchor + init_m * adv_roe).astype(np.float32)


@dataclass
class PureNumpyRidgeScorer:
    h2_mean: np.ndarray
    h2_vt8T: np.ndarray
    feat_mean: np.ndarray
    feat_std: np.ndarray
    weights: np.ndarray
    bias: float
    l2_alpha: float
    tau_v_usdt: float

    @classmethod
    def from_npz(cls, z: Any) -> "PureNumpyRidgeScorer":
        return cls(
            h2_mean=np.ascontiguousarray(z["ridge__h2_mean"], dtype=np.float32),
            h2_vt8T=np.ascontiguousarray(z["ridge__h2_vt8"].T, dtype=np.float32),
            feat_mean=np.ascontiguousarray(z["ridge__feat_mean"], dtype=np.float32),
            feat_std=np.ascontiguousarray(z["ridge__feat_std"], dtype=np.float32),
            weights=np.ascontiguousarray(z["ridge__weights"], dtype=np.float32),
            bias=float(z["ridge__bias"]),
            l2_alpha=float(z["ridge__l2_alpha"]),
            tau_v_usdt=float(z["ridge__tau_v_usdt"]),
        )

    def predict_one(
        self,
        h2_0: np.ndarray,
        side_0: int,
        probs_0: np.ndarray,
        fee_bp: float,
        spread_bp: float,
        meso8_0: np.ndarray,
    ) -> float:
        sd = 1.0 if side_0 >= 0 else -1.0
        h2_pc8 = ((h2_0.astype(np.float32) - self.h2_mean) @ self.h2_vt8T) * sd
        rt_fee_n = np.float32((2.0 * float(fee_bp)) / 4.0)
        sp_n = np.float32(min(max(float(spread_bp), 0.0), 10.0) / 5.0)
        m_edge = np.float32((float(probs_0[1]) - float(probs_0[2])) * sd)
        x_raw = np.empty(19, dtype=np.float32)
        x_raw[:8] = meso8_0
        x_raw[8] = rt_fee_n
        x_raw[9] = sp_n
        x_raw[10] = m_edge
        x_raw[11:] = h2_pc8
        x_norm = (x_raw - self.feat_mean) / self.feat_std
        return float(np.dot(x_norm, self.weights) + self.bias)


# ---------------------------------------------------------------------------
# 6. MesoFM Summary Vectors, Entry Gates, & Dual-Track Position Steppers
# ---------------------------------------------------------------------------

def directional_risk_from_packets(
    p_liq50_1h_2: np.ndarray,
    p_tox_2: np.ndarray,
    side: int | float,
) -> tuple[float, float]:
    if float(side) > 0.0:
        return float(p_liq50_1h_2[0]), float(p_tox_2[1])
    return float(p_liq50_1h_2[1]), float(p_tox_2[0])


def compute_meso_z_edge_scalar(z_edge_h: np.ndarray, edge_mode: str = "60m_180m_blend") -> float:
    if edge_mode == "180m_pure":
        return float(z_edge_h[3])
    if edge_mode == "60m_180m_blend":
        return float(0.35 * z_edge_h[2] + 0.65 * z_edge_h[3])
    raise ValueError(f"Unsupported edge_mode={edge_mode!r}")


def build_meso8_summary_vector(
    z_edge_h: np.ndarray,
    sigma_h: np.ndarray,
    p_liq50_1h_2: np.ndarray,
    p_tox_2: np.ndarray,
    side: float,
) -> np.ndarray:
    sd = 1.0 if float(side) >= 0.0 else -1.0
    ze2 = float(z_edge_h[2])
    ze3 = float(z_edge_h[3])
    sg2 = max(float(sigma_h[2]), 5.0)
    sg3 = max(float(sigma_h[3]), 5.0)
    p_liq_dir, p_tox_dir = directional_risk_from_packets(p_liq50_1h_2, p_tox_2, sd)
    return np.array(
        [
            min(max(ze2 * 10.0, -4.0), 4.0),
            min(max(ze3 * 10.0, -4.0), 4.0),
            min(max(sd * ze2 * 10.0, -4.0), 4.0),
            min(max(sd * ze3 * 10.0, -4.0), 4.0),
            min(max(math.log(sg2 / 50.0), -3.0), 3.0),
            min(max(math.log(sg3 / 90.0), -3.0), 3.0),
            min(max(p_liq_dir / 0.15, 0.0), 4.0),
            min(max(p_tox_dir / 0.30, 0.0), 4.0),
        ],
        dtype=np.float32,
    )


def compute_physical_sl_roe_cap_pct(atr15_bps: float, sl_cap_mode: str) -> float | None:
    if sl_cap_mode == "arena_100x_only":
        return None
    if sl_cap_mode == "phys_2atr_cap":
        eff_atr = min(max(float(atr15_bps), 10.0), 100.0)
        sl_bps = min(2.0 * eff_atr, SL_HARD_CAP_MAX_BPS)
        return -float(sl_bps)
    raise ValueError(f"Unknown sl_cap_mode={sl_cap_mode!r}")


@dataclass(frozen=True)
class MesoEntryGateConfig:
    edge_mode: str = "60m_180m_blend"
    tau_align: float = 0.0
    tau_liq: float = 0.20
    tau_tox: float = 0.35
    sl_cap_mode: str = "arena_100x_only"


@dataclass(frozen=True)
class HighRRTrailingConfig:
    edge_mode: str = "60m_180m_blend"
    z_min: float = 0.0
    tau_liq: float = 0.20
    tau_tox: float = 0.35
    ridge_tau: float | None = 0.08
    scale_mode: str = "fixed_bp"
    sl_param: float = 22.0
    act_param: float = 50.0
    trail_param: float = 22.0
    be_floor_bp: float = 2.0
    stall_sec: int = 120
    stall_loss_bp: float = 6.0
    stall_mfe_cap_bp: float = 5.0
    meso_flip_th: float | None = None
    max_hold_sec: int = 1800

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_trade_exit_thresholds_bps(
    atr15_bps_0: float,
    rt_fee_bp: float,
    cfg: HighRRTrailingConfig,
) -> tuple[float, float, float, float]:
    eff_atr = min(max(float(atr15_bps_0), 10.0), 100.0)
    phys_cap_bps = min(2.0 * eff_atr, SL_HARD_CAP_MAX_BPS)
    if cfg.scale_mode == "fixed_bp":
        raw_sl = float(cfg.sl_param)
        raw_act = float(cfg.act_param)
        raw_trail = float(cfg.trail_param)
    elif cfg.scale_mode == "atr_scale":
        raw_sl = float(cfg.sl_param) * eff_atr
        raw_act = float(cfg.act_param) * eff_atr
        raw_trail = float(cfg.trail_param) * eff_atr
    else:
        raise ValueError(f"Unsupported scale_mode={cfg.scale_mode!r}")

    sl_bps = float(min(max(raw_sl, rt_fee_bp + 3.0), phys_cap_bps))
    be_floor = float(cfg.be_floor_bp)
    act_bps = float(max(raw_act, be_floor + 4.0, rt_fee_bp + 5.0))
    trail_dist_bps = float(max(raw_trail, 3.0))
    return eff_atr, sl_bps, act_bps, trail_dist_bps


class HighRRLivePositionStepper:
    """
    Strictly causal `0.0 ULP` 1Hz online High-R:R Trailing Stop position manager
    (exact mirror of `high_rr_engine.HighRRLivePositionStepper`).
    """

    __slots__ = (
        "side",
        "entry_sec",
        "entry_px",
        "fee_bp",
        "fee_rate",
        "margin_usdt",
        "notional_usdt",
        "open_fee",
        "rem_margin",
        "mmr_usdt",
        "eff_atr",
        "sl_bps",
        "act_bps",
        "trail_dist_bps",
        "be_floor_bp",
        "stall_sec",
        "stall_loss_bp",
        "stall_mfe_cap_bp",
        "meso_flip_th",
        "max_hold_sec",
        "max_quote_gap_sec",
        "prev_sec",
        "prev_bid",
        "prev_ask",
        "hwm_net_bp",
        "mae_net_bp",
        "trail_armed",
        "stop_floor_bp",
        "min_maint_headroom_usdt",
    )

    def __init__(
        self,
        *,
        side: int,
        entry_sec: int,
        bid0: float,
        ask0: float,
        fee_bp: float,
        atr15_bps_0: float,
        cfg: HighRRTrailingConfig,
        max_quote_gap_sec: int = MAX_QUOTE_GAP_SEC,
    ) -> None:
        self.side = int(side)
        self.entry_sec = int(entry_sec)
        self.entry_px = float(ask0 if side == 1 else bid0)
        self.fee_bp = float(fee_bp)
        self.fee_rate = float(fee_bp) * 1e-4
        self.margin_usdt = ISOLATED_50X_MARGIN_USDT
        self.notional_usdt = ISOLATED_50X_NOTIONAL_USDT
        self.open_fee = self.notional_usdt * self.fee_rate
        self.rem_margin = self.margin_usdt - self.open_fee
        self.mmr_usdt = BITGET_50X_MMR_RATE * self.notional_usdt

        eff_atr, sl_bps, act_bps, trail_dist_bps = resolve_trade_exit_thresholds_bps(
            atr15_bps_0, 2.0 * float(fee_bp), cfg
        )
        self.eff_atr = eff_atr
        self.sl_bps = sl_bps
        self.act_bps = act_bps
        self.trail_dist_bps = trail_dist_bps
        self.be_floor_bp = float(cfg.be_floor_bp)
        self.stall_sec = int(cfg.stall_sec)
        self.stall_loss_bp = float(cfg.stall_loss_bp)
        self.stall_mfe_cap_bp = float(cfg.stall_mfe_cap_bp)
        self.meso_flip_th = cfg.meso_flip_th
        self.max_hold_sec = int(cfg.max_hold_sec)
        self.max_quote_gap_sec = int(max_quote_gap_sec)

        self.prev_sec = int(entry_sec)
        self.prev_bid = float(bid0)
        self.prev_ask = float(ask0)

        ex0 = float(bid0 if side == 1 else ask0)
        upnl0 = self.notional_usdt * ((ex0 - self.entry_px) / self.entry_px) * float(side)
        cfee0 = max(0.0, self.notional_usdt * (ex0 / self.entry_px)) * self.fee_rate
        net0_bp = ((upnl0 - self.open_fee - cfee0) / self.notional_usdt) * 1e4
        self.hwm_net_bp = max(0.0, float(net0_bp))
        self.mae_net_bp = min(0.0, float(net0_bp))
        self.trail_armed = False
        self.stop_floor_bp = -self.sl_bps
        self.min_maint_headroom_usdt = float((self.rem_margin + upnl0 - cfee0) - self.mmr_usdt)

    def mark_net_usdt_and_bp(self, bid: float, ask: float) -> tuple[float, float]:
        ex_px = float(bid if self.side == 1 else ask)
        upnl = self.notional_usdt * ((ex_px - self.entry_px) / self.entry_px) * float(self.side)
        cfee = max(0.0, self.notional_usdt * (ex_px / self.entry_px)) * self.fee_rate
        net_pnl = upnl - self.open_fee - cfee
        return float(net_pnl), float((net_pnl / self.notional_usdt) * 1e4)

    def _settle_at(self, exit_sec: int, bid_px: float, ask_px: float, reason: str) -> dict[str, Any]:
        ex_px = float(bid_px if self.side == 1 else ask_px)
        upnl = self.notional_usdt * ((ex_px - self.entry_px) / self.entry_px) * float(self.side)
        cfee = max(0.0, self.notional_usdt * (ex_px / self.entry_px)) * self.fee_rate
        raw_net_pnl = upnl - self.open_fee - cfee
        if raw_net_pnl <= -self.margin_usdt:
            net_pnl = -self.margin_usdt
            reason = "LIQUIDATED"
        else:
            net_pnl = float(raw_net_pnl)
        net_bp = (net_pnl / self.notional_usdt) * 1e4
        hwm = max(self.hwm_net_bp, net_bp)
        mae = min(self.mae_net_bp, net_bp)
        return {
            "exit_sec": int(exit_sec),
            "hold_sec": int(exit_sec - self.entry_sec),
            "net_pnl_usdt": float(net_pnl),
            "net_roe_pct": float(net_bp),
            "trade_ret_bp": float(net_bp),
            "mfe_roe_pct": float(hwm),
            "mfe_net_roe_pct": float(hwm),
            "mae_roe_pct": float(mae),
            "mfe_giveback_roe_pct": float(max(0.0, hwm - net_bp)),
            "notional_usdt": float(self.notional_usdt),
            "stacks": 1,
            "fees_usdt": float(self.open_fee + cfee),
            "sl_bps_used": float(self.sl_bps),
            "act_bps_used": float(self.act_bps),
            "trail_bps_used": float(self.trail_dist_bps),
            "trail_armed": bool(self.trail_armed),
            "min_maint_headroom_usdt": float(self.min_maint_headroom_usdt),
            "end_reason": reason,
        }

    def step_1hz(
        self,
        t_sec: int,
        bid_t: float,
        ask_t: float,
        min_bid_t: float,
        max_ask_t: float,
        meso_z_blend_t: float,
    ) -> dict[str, Any] | None:
        t_i = int(t_sec)
        if t_i - self.prev_sec > self.max_quote_gap_sec:
            return self._settle_at(self.prev_sec, self.prev_bid, self.prev_ask, "FEED_GAP_END")

        # 1. Sub-second pessimistic 50x isolated Bitget maintenance-margin liquidation check FIRST
        worst_px = float(min_bid_t if self.side == 1 else max_ask_t)
        upnl_w = self.notional_usdt * ((worst_px - self.entry_px) / self.entry_px) * float(self.side)
        cfee_w = max(0.0, self.notional_usdt * (worst_px / self.entry_px)) * self.fee_rate
        headroom = (self.rem_margin + upnl_w - cfee_w) - self.mmr_usdt
        if headroom < self.min_maint_headroom_usdt:
            self.min_maint_headroom_usdt = float(headroom)
        if headroom <= 0.0:
            return {
                "exit_sec": t_i,
                "hold_sec": int(t_i - self.entry_sec),
                "net_pnl_usdt": float(-self.margin_usdt),
                "net_roe_pct": -200.0,
                "trade_ret_bp": -200.0,
                "mfe_roe_pct": float(self.hwm_net_bp),
                "mfe_net_roe_pct": float(self.hwm_net_bp),
                "mae_roe_pct": -200.0,
                "mfe_giveback_roe_pct": float(self.hwm_net_bp + 200.0),
                "notional_usdt": float(self.notional_usdt),
                "stacks": 1,
                "fees_usdt": float(self.open_fee + cfee_w),
                "sl_bps_used": float(self.sl_bps),
                "act_bps_used": float(self.act_bps),
                "trail_bps_used": float(self.trail_dist_bps),
                "trail_armed": bool(self.trail_armed),
                "min_maint_headroom_usdt": float(self.min_maint_headroom_usdt),
                "end_reason": "LIQUIDATED",
            }

        # 2. Causal Real-BBO mark at t_sec
        ex_px = float(bid_t if self.side == 1 else ask_t)
        upnl = self.notional_usdt * ((ex_px - self.entry_px) / self.entry_px) * float(self.side)
        cfee = max(0.0, self.notional_usdt * (ex_px / self.entry_px)) * self.fee_rate
        net_pnl = upnl - self.open_fee - cfee
        net_bp = (net_pnl / self.notional_usdt) * 1e4

        if net_bp > self.hwm_net_bp:
            self.hwm_net_bp = float(net_bp)
        if net_bp < self.mae_net_bp:
            self.mae_net_bp = float(net_bp)

        self.prev_sec = t_i
        self.prev_bid = float(bid_t)
        self.prev_ask = float(ask_t)
        elapsed = int(t_i - self.entry_sec)

        # 3. Fast-Cut Hard Stop-Loss
        if net_bp <= -self.sl_bps:
            return self._settle_at(t_i, bid_t, ask_t, "FAST_SL")

        # 4. Breakeven + Dynamic Trailing Stop
        if (not self.trail_armed) and (self.hwm_net_bp >= self.act_bps):
            self.trail_armed = True
        if self.trail_armed:
            self.stop_floor_bp = max(self.be_floor_bp, self.hwm_net_bp - self.trail_dist_bps)
            if net_bp <= self.stop_floor_bp:
                return self._settle_at(t_i, bid_t, ask_t, "TRAIL_STOP")

        # 5. Early Stall Cut for unarmed failed impulses
        if (
            (not self.trail_armed)
            and (self.stall_sec > 0)
            and (elapsed >= self.stall_sec)
            and (self.hwm_net_bp < self.stall_mfe_cap_bp)
            and (net_bp <= -self.stall_loss_bp)
        ):
            return self._settle_at(t_i, bid_t, ask_t, "STALL_CUT")

        # 6. Optional Causal 5m MesoFM Direction-Flip Exit
        if (self.meso_flip_th is not None) and (elapsed >= 300):
            if float(self.side) * float(meso_z_blend_t) < float(self.meso_flip_th):
                return self._settle_at(t_i, bid_t, ask_t, "MESO_FLIP")

        # 7. Max Hold Horizon (1800s)
        if elapsed >= self.max_hold_sec:
            return self._settle_at(t_i, bid_t, ask_t, "MAX_HOLD")

        return None

    def force_close(self, reason: str = "DAY_END") -> dict[str, Any]:
        return self._settle_at(self.prev_sec, self.prev_bid, self.prev_ask, reason)


# ---------------------------------------------------------------------------
# 7. Pure-NumPy 180s SNIPED Arena Lifecycle State & Stepper (`Arm 0` & `Arm 2`)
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


def make_lc16_from_state(
    st: ArenaSimStateV2,
    roe_pct: float,
    fee_bp: float,
    curr_spread_bp: float,
    t_max: int = T_MAX_V2_SEC,
) -> np.ndarray:
    side_val = 1.0 if st.side >= 0 else -1.0
    u_roe = min(max(roe_pct / 100.0, -1.2), 2.0)
    mfe_roe = min(max(max(0.0, st.mfe_roe_pct, roe_pct) / 100.0, 0.0), 2.0)
    mae_roe = min(max(min(0.0, st.mae_roe_pct, roe_pct) / 100.0, -1.2), 0.0)
    mfe_dd = min(max(max(0.0, mfe_roe - u_roe), 0.0), 2.0)
    rem_frac = min(max(float(st.remaining_sec) / max(float(t_max), 1.0), 0.0), 1.0)
    stk_norm = min(max(float(st.stacks) / 5.0, 0.2), 1.0)
    rt_fee_norm = min(max((2.0 * float(fee_bp)) / 4.0, 0.0), 2.5)
    curr_sp_norm = min(max(float(curr_spread_bp) / 5.0, 0.0), 2.5)
    entry_sp_norm = min(max(float(st.entry_spread_bp) / 5.0, 0.0), 2.5)
    grp = st.fee_group.strip().upper()
    is_a = 1.0 if grp == "A" else 0.0
    is_b = 1.0 if grp == "B" else 0.0
    is_c = 1.0 if grp == "C" else 0.0
    elapsed_frac = min(max(float(st.hold_total_sec) / max(float(t_max), 1.0), 0.0), 2.0)
    post_120s_decay = min(max(max(0.0, float(st.hold_total_sec) - 110.0) / 70.0, 0.0), 1.5)
    net_roe_after_fee = min(max(u_roe - (float(fee_bp) / 100.0), -1.2), 2.0)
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
    upnl_roe_pct = float(unrealized_roe_pct) + float(fee_bp)
    rt_fee_roe_pct = 2.0 * float(fee_bp)
    net_floor_ok = bool(upnl_positive) and ((0.75 * upnl_roe_pct) >= (rt_fee_roe_pct + lock_buffer_roe_pct))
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


def compute_50x_isolated_headroom_usdt(
    *,
    side: int,
    entry_price: float,
    notional_usdt: float,
    fee_rate: float,
    min_bid_t: float,
    max_ask_t: float,
) -> float:
    """50x isolated maintenance-margin headroom ($20 margin per $1,000 notional, 0.40% MMR)."""
    margin_50x = notional_usdt / ISOLATED_50X_LEVERAGE
    open_fee = notional_usdt * fee_rate
    rem_margin = margin_50x - open_fee
    mmr_usdt = BITGET_50X_MMR_RATE * notional_usdt
    worst_px = float(min_bid_t if side == 1 else max_ask_t)
    upnl_w = notional_usdt * ((worst_px - entry_price) / max(entry_price, 1e-9)) * float(side)
    cfee_w = max(0.0, notional_usdt * (worst_px / max(entry_price, 1e-9))) * fee_rate
    return float((rem_margin + upnl_w - cfee_w) - mmr_usdt)


# ---------------------------------------------------------------------------
# 8. Self-Contained Pure-NumPy Frozen Bundle Loader
# ---------------------------------------------------------------------------

@dataclass
class PureNumpyShadowBundle:
    models_npz_path: Path
    models_npz_sha256: str
    meso_model: PureNumpyMesoFMV2Step4
    micro_model: PureNumpyMicroFMSnipedV4R2
    meso_q_socket_v1: PureNumpyMesoQSocketV1
    micro_q_socket_v2: PureNumpyLifecycleQSocketV2
    ridge_scorer: PureNumpyRidgeScorer
    high_rr_cfg: HighRRTrailingConfig
    arm2_gate_cfg: MesoEntryGateConfig
    arm0_gate_cfg: MesoEntryGateConfig
    universe_meta_10: dict[str, dict[str, Any]]
    source_sha256: dict[str, str]


def load_pure_numpy_shadow_bundle(
    models_npz_path: Path = DEFAULT_MODELS_NPZ,
    manifest_path: Path | None = DEFAULT_MANIFEST_JSON,
) -> PureNumpyShadowBundle:
    assert models_npz_path.exists(), f"Missing exported pure-NumPy models bundle: {models_npz_path}"
    npz_sha = sha256_file(models_npz_path)
    if manifest_path is not None and manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        exp_sha = m["exported_artifacts"]["shadow_v2_models_frozen.npz"]["sha256"]
        assert npz_sha == exp_sha, f"Bundle SHA256 mismatch: {npz_sha} != {exp_sha}"

    z = np.load(models_npz_path, allow_pickle=False)
    meso_model = PureNumpyMesoFMV2Step4(z)
    micro_model = PureNumpyMicroFMSnipedV4R2(z)
    meso_q_v1 = PureNumpyMesoQSocketV1(z)
    micro_q_v2 = PureNumpyLifecycleQSocketV2(z)
    ridge_scorer = PureNumpyRidgeScorer.from_npz(z)

    spec = json.loads(str(z["meta__strategy_spec_json"]))
    univ_10 = json.loads(str(z["meta__universe_10_json"]))
    src_sha = json.loads(str(z["meta__source_sha256_json"]))

    high_rr_cfg = HighRRTrailingConfig(**spec["arm5_high_rr_config"])
    a2_raw = spec["arm2_hard_mode2_gate_config"]
    arm2_gate_cfg = MesoEntryGateConfig(
        edge_mode=str(a2_raw["edge_mode"]),
        tau_align=float(a2_raw["tau_align"]),
        tau_liq=float(a2_raw["tau_liq"]),
        tau_tox=float(a2_raw["tau_tox"]),
        sl_cap_mode=str(a2_raw["sl_cap_mode"]),
    )
    a0_raw = spec["arm0_mode1_gate_config"]
    arm0_gate_cfg = MesoEntryGateConfig(
        edge_mode=str(a0_raw["edge_mode"]),
        tau_align=float(a0_raw["tau_align"]),
        tau_liq=float(a0_raw["tau_liq"]),
        tau_tox=float(a0_raw["tau_tox"]),
        sl_cap_mode=str(a0_raw["sl_cap_mode"]),
    )

    return PureNumpyShadowBundle(
        models_npz_path=models_npz_path,
        models_npz_sha256=npz_sha,
        meso_model=meso_model,
        micro_model=micro_model,
        meso_q_socket_v1=meso_q_v1,
        micro_q_socket_v2=micro_q_v2,
        ridge_scorer=ridge_scorer,
        high_rr_cfg=high_rr_cfg,
        arm2_gate_cfg=arm2_gate_cfg,
        arm0_gate_cfg=arm0_gate_cfg,
        universe_meta_10=univ_10,
        source_sha256=src_sha,
    )
