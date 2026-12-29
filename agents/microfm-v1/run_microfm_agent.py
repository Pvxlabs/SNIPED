#!/usr/bin/env python3
"""SNIPED 10-symbol live player: frozen MicroFM v4-r2 -> SNIPED Arena WS sessions.

Layer 1 engine: real-time MicroFM probability stream + volatility-adaptive exits.
Each selected symbol runs in its own independent asyncio session/connection
(`.../api/v1/arena/agent/stream?symbol=<SYM>`) with isolated per-position lifecycle
state (entry_edge / peak_net_roe / peak_p_dir / hold_elapsed_sec, 250ms probability &
vol_15s_bps tracking), model-driven exits (MODEL_REVERSAL, ALPHA_DECAY_HARVEST,
VOL_ENV_TP, MODEL_STALE_CUT), 5-shot combo renewal and exponential-backoff reconnect.
A single frozen `microfm_sniped_v4_r2.pt` model instance is shared by all symbols.

Every closed live position is persisted to `live_data/trades.sqlite` (WAL mode)
with entry microstructure features, model logits/probabilities and arena result
metadata so future MicroFM offline retraining can consume real Arena trajectories.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Single-threaded CPU inference (must be set before torch import).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, "/home/pvxlabs/dev/SNIPED/packages/agent-sdk")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

from train_v4_r2_sniped import MicroFMSnipedV4R2, SEQ_LEN  # noqa: E402
import sniped_agent_sdk as sdk  # noqa: E402

# training modules set torch threads at import time; force single-thread inference again
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

try:
    import websockets  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit("websockets missing; ensure .pydeps/websockets is available") from exc

V4_R2_MODEL_PATH = BASE_DIR / "microfm_sniped_v4_r2.pt"
LIVE_DATA_DIR = BASE_DIR / "live_data"
LIVE_DB_PATH = LIVE_DATA_DIR / "trades.sqlite"

SUPPORTED_SYMBOLS: tuple[str, ...] = (
    "BTC-USDT",
    "ETH-USDT",
    "SOL-USDT",
    "SUI-USDT",
    "HYPE-USDT",
    "ZEC-USDT",
    "NVDA-USDT",
    "TSLA-USDT",
    "MSTR-USDT",
    "MU-USDT",
)
SYMBOL_FEE_RATES: dict[str, tuple[str, float]] = {
    "BTC-USDT": ("A", 0.00015),
    "ETH-USDT": ("A", 0.00015),
    "SOL-USDT": ("A", 0.00015),
    "SUI-USDT": ("B", 0.00020),
    "HYPE-USDT": ("B", 0.00020),
    "ZEC-USDT": ("B", 0.00020),
    "NVDA-USDT": ("C", 0.000065),
    "TSLA-USDT": ("C", 0.000065),
    "MSTR-USDT": ("C", 0.000065),
    "MU-USDT": ("C", 0.000065),
}

DEFAULT_ACTOR_PREFIX = "MICROFM-V4R2"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_symbols_arg(raw: str) -> list[str]:
    """Parse `--symbols ALL` or a comma-separated subset of the 10 SNIPED symbols."""
    text = (raw or "ALL").strip()
    if not text or text.upper() == "ALL":
        return list(SUPPORTED_SYMBOLS)
    selected: list[str] = []
    invalid: list[str] = []
    for chunk in text.split(","):
        sym = chunk.strip().upper()
        if not sym:
            continue
        if sym == "ALL":
            return list(SUPPORTED_SYMBOLS)
        if sym not in SUPPORTED_SYMBOLS:
            invalid.append(sym)
            continue
        if sym not in selected:
            selected.append(sym)
    if invalid:
        raise SystemExit(
            f"Unsupported symbol(s): {', '.join(invalid)}. "
            f"Supported: {', '.join(SUPPORTED_SYMBOLS)}"
        )
    if not selected:
        raise SystemExit("No symbols selected. Pass --symbols ALL or a comma-separated list.")
    return selected


def build_symbol_ws_url(base_ws_url: str, symbol: str) -> str:
    """Attach/replace `symbol=<SYM>` query parameter while preserving existing params."""
    parts = urlsplit(base_ws_url)
    params = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "symbol"]
    params.append(("symbol", symbol))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))


@dataclass
class SharedModelBundle:
    """Single in-process load of the frozen v4-r2 checkpoint shared by all symbols."""

    model: MicroFMSnipedV4R2
    f_med: np.ndarray
    f_iqr: np.ndarray
    s_med: np.ndarray
    s_iqr: np.ndarray
    seq_len: int
    base_p_th: float


def load_shared_bundle(model_path: Path = V4_R2_MODEL_PATH) -> SharedModelBundle:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = MicroFMSnipedV4R2(load_v04_weights=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return SharedModelBundle(
        model=model,
        f_med=np.asarray(ckpt["f_med"], dtype=np.float32),
        f_iqr=np.asarray(ckpt["f_iqr"], dtype=np.float32),
        s_med=np.asarray(ckpt["s_med"], dtype=np.float32),
        s_iqr=np.asarray(ckpt["s_iqr"], dtype=np.float32),
        seq_len=int(ckpt.get("seq_len", SEQ_LEN)),
        base_p_th=float(ckpt.get("p_th_q90", 0.1985)),
    )


# ---------------------------------------------------------------------------
# Live trade persistence (WAL SQLite)
# ---------------------------------------------------------------------------

LIVE_TRADES_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL DEFAULT 'sniped_arena_live',
    symbol TEXT NOT NULL,
    round_id TEXT,
    round_number INTEGER,
    fee_group TEXT,
    side TEXT NOT NULL,
    entry_ts REAL NOT NULL,
    entry_ts_iso TEXT NOT NULL,
    exit_ts REAL NOT NULL,
    exit_ts_iso TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    entry_bid REAL,
    entry_ask REAL,
    exit_bid REAL,
    exit_ask REAL,
    bbo_spread_bps REAL,
    exit_spread_bps REAL,
    fee_bps REAL,
    fee_usdt REAL,
    gross_pnl_usdt REAL,
    gross_roe_pct REAL,
    net_pnl_usdt REAL NOT NULL,
    net_roe_pct REAL NOT NULL,
    hold_seconds REAL,
    close_reason TEXT,
    exit_reason TEXT,
    trimmed INTEGER DEFAULT 0,
    trim_ts REAL,
    trim_price REAL,
    trim_roe_pct REAL,
    stacks INTEGER DEFAULT 1,
    max_stacks INTEGER DEFAULT 1,
    initial_margin REAL,
    base_leverage INTEGER,
    effective_leverage INTEGER,
    taker_fee_rate REAL,
    mae_roe_pct REAL,
    peak_roe_pct REAL,
    policy_version INTEGER,
    features_json TEXT,
    logits_json TEXT,
    exit_features_json TEXT,
    events_json TEXT,
    markout_15s_bp REAL,
    markout_30s_bp REAL,
    markout_60s_bp REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_live_trades_symbol_entry_ts ON trades(symbol, entry_ts);
CREATE INDEX IF NOT EXISTS idx_live_trades_entry_ts ON trades(entry_ts);
"""


class LiveTradeDB:
    def __init__(self, path: Path = LIVE_DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), timeout=10.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(LIVE_TRADES_SCHEMA)
        # Smooth migration for pre-Layer1 databases that lack the model exit_reason column.
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(trades)")}
        if "exit_reason" not in cols:
            self.conn.execute("ALTER TABLE trades ADD COLUMN exit_reason TEXT")
        self.conn.commit()

    def insert_trade(self, row: dict[str, Any]) -> int:
        cols = ", ".join(row.keys())
        placeholders = ", ".join("?" for _ in row)
        with self._lock:
            cur = self.conn.execute(
                f"INSERT INTO trades ({cols}) VALUES ({placeholders})",
                list(row.values()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def count_trades(self) -> int:
        with self._lock:
            row = self.conn.execute("SELECT COUNT(*) AS n FROM trades").fetchone()
            return int(row["n"])

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# MicroFM strategy (one instance per symbol, shared frozen model weights)
# ---------------------------------------------------------------------------

TRACK_INTERVAL_SEC = 0.25
MAX_TRACK_SAMPLES = 512


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class PositionLifecycleState:
    """Per-symbol single-position lifecycle state for Layer 1 adaptive exits."""

    side: str
    round_id: str
    entry_mono: float
    entry_edge: float
    peak_net_roe: float
    peak_p_dir: float
    entry_net_roe: float = 0.0
    hold_elapsed_sec: float = 0.0
    last_p_hold: float = 0.0
    last_p_dir: float = 0.0
    last_p_opp: float = 0.0
    last_vol_15s_bps: float = 0.0
    last_net_roe: float = 0.0
    last_track_mono: float = 0.0
    prob_stream: list[dict[str, Any]] = field(default_factory=list)


class MicroFMSnipedV4R2Strategy(sdk.SnipedStrategy):
    actor_name = DEFAULT_ACTOR_PREFIX

    def __init__(
        self,
        symbol: str,
        bundle: SharedModelBundle,
        p_th: float | None = None,
        margin: float = 0.05,
        tp_roe: float = 20.0,
        sl_roe: float = -18.0,
    ) -> None:
        super().__init__()
        self.symbol = symbol
        self.actor_name = f"{DEFAULT_ACTOR_PREFIX}-{symbol}"
        self.model = bundle.model
        self.f_med = bundle.f_med
        self.f_iqr = bundle.f_iqr
        self.s_med = bundle.s_med
        self.s_iqr = bundle.s_iqr
        self.seq_len = bundle.seq_len
        self.base_p_th = float(p_th if p_th is not None else bundle.base_p_th)
        self.base_margin = float(margin)
        self.p_th = self.base_p_th
        self.margin = self.base_margin
        self.tp_roe = tp_roe
        self.sl_roe = sl_roe
        self.aegis_roe = -10.0
        self.lock_arm_roe = 10.0
        self.combo_max_stacks = 5
        self.flip_on_choch = True
        self.overdrive_on_bos = True
        self.directional_bias = "BOTH"
        self.max_vol_bps = 60.0
        self.auto_next_round = True
        self.policy_version = 0
        self.last_p_hold = 0.0
        self.last_p_long = 0.0
        self.last_p_short = 0.0
        self.last_probs = [0.0, 0.0, 0.0]
        self.last_logits = [0.0, 0.0, 0.0]
        self.last_fast_last: list[float] = []
        self.last_slow: list[float] = []
        self.last_bbo_live = False
        self._tick_n = 0
        self.position_state: PositionLifecycleState | None = None
        self.last_exit_tag: str | None = None
        self.last_exit_reason: str = ""
        self.last_exit_action: str = ""
        self.last_exit_side: str = ""
        self.last_exit_round_id: str = ""
        self.last_exit_mono: float = 0.0

        self.register_indicator(
            "MFM_LONG",
            lambda _bars: round(self.last_p_long * 100.0, 1),
            color="#22c55e",
            overlay=False,
        )
        self.register_indicator(
            "MFM_SHORT",
            lambda _bars: round(self.last_p_short * 100.0, 1),
            color="#ef4444",
            overlay=False,
        )

    def _now(self) -> float:
        return time.monotonic()

    def position_state_snapshot(self) -> dict[str, Any] | None:
        st = self.position_state
        if st is None:
            return None
        return {
            "side": st.side,
            "round_id": st.round_id,
            "entry_edge": round(st.entry_edge, 6),
            "entry_net_roe": round(st.entry_net_roe, 4),
            "peak_net_roe": round(st.peak_net_roe, 4),
            "peak_p_dir": round(st.peak_p_dir, 6),
            "hold_elapsed_sec": round(st.hold_elapsed_sec, 3),
            "last_p_hold": round(st.last_p_hold, 6),
            "last_p_dir": round(st.last_p_dir, 6),
            "last_p_opp": round(st.last_p_opp, 6),
            "last_vol_15s_bps": round(st.last_vol_15s_bps, 3),
            "last_net_roe": round(st.last_net_roe, 4),
            "samples": len(st.prob_stream),
        }

    def feature_snapshot(self) -> dict[str, Any]:
        return {
            "fast_last": self.last_fast_last,
            "slow": self.last_slow,
            "p_hold": round(self.last_p_hold, 6),
            "p_long": round(self.last_p_long, 6),
            "p_short": round(self.last_p_short, 6),
            "p_th": round(self.p_th, 6),
            "margin": round(self.margin, 6),
            "bbo_live": self.last_bbo_live,
            "policy_version": self.policy_version,
            "position_state": self.position_state_snapshot(),
        }

    def logits_snapshot(self) -> dict[str, Any]:
        return {
            "logits": [round(float(x), 6) for x in self.last_logits],
            "probs": [round(float(x), 6) for x in self.last_probs],
            "p_th": round(self.p_th, 6),
        }

    def on_policy(self, policy: dict) -> None:
        if not policy:
            return
        ver = int(policy.get("policy_version") or 0)
        raw_th = float(policy.get("microfm_threshold", 0.60))
        th = max(0.50, min(0.95, raw_th))
        # Map API policy microfm_threshold [0.50, 0.95] onto 3-class softmax probability scale:
        # 0.50 -> aggressive weekend scalp (p_th=0.060, margin=0.015)
        # 0.60 -> calibrated q90 default  (p_th=base_p_th~0.198, margin=0.050)
        # 0.95 -> ultra-selective         (p_th=0.450, margin=0.120)
        if th <= 0.60:
            t = (th - 0.50) / 0.10
            self.p_th = round(0.060 + t * (self.base_p_th - 0.060), 4)
            self.margin = round(0.015 + t * (self.base_margin - 0.015), 4)
        else:
            t = (th - 0.60) / 0.35
            self.p_th = round(self.base_p_th + t * (0.450 - self.base_p_th), 4)
            self.margin = round(self.base_margin + t * (0.120 - self.base_margin), 4)

        self.tp_roe = float(policy.get("tp_roe_pct", self.tp_roe))
        self.sl_roe = float(policy.get("sl_roe_pct", self.sl_roe))
        self.aegis_roe = float(policy.get("aegis_roe_pct", self.aegis_roe))
        self.lock_arm_roe = float(policy.get("lock_arm_roe_pct", self.lock_arm_roe))
        # SNIPED hard combo cap is 5; strategy always allows up to 5 shots (policy value clamped for logging).
        _policy_stacks = max(1, min(5, int(policy.get("combo_max_stacks", 5) or 5)))
        self.combo_max_stacks = 5
        self.flip_on_choch = bool(policy.get("flip_on_choch", True))
        self.overdrive_on_bos = bool(policy.get("overdrive_on_bos", True))
        self.directional_bias = str(policy.get("directional_bias", "BOTH")).upper()
        self.max_vol_bps = float(policy.get("max_vol_bps", 60.0))
        self.auto_next_round = bool(policy.get("auto_next_round", True))
        self.policy_version = ver
        print(
            f"[MICROFM-V4R2][{self.symbol}] POLICY HOT-RELOAD v{ver} (by={policy.get('updated_by')}): "
            f"api_th={th:.2f}->p_th={self.p_th:.3f} m={self.margin:.3f} "
            f"sl_breaker={self.sl_roe:.1f}% [vol-adaptive exits ON, static tp={self.tp_roe:.1f}% ignored] "
            f"aegis={self.aegis_roe:.1f}% combo_max={self.combo_max_stacks} bias={self.directional_bias} max_vol={self.max_vol_bps:.0f}bp",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Layer 1: per-symbol position lifecycle telemetry + model exit hook
    # ------------------------------------------------------------------

    def _reset_position_state(self) -> None:
        self.position_state = None

    @staticmethod
    def _make_track_sample(
        now: float,
        elapsed: float,
        p_hold: float,
        p_l: float,
        p_s: float,
        vol_bps: float,
        net_roe: float,
    ) -> dict[str, Any]:
        return {
            "ts": round(now, 3),
            "hold_elapsed_sec": round(elapsed, 3),
            "p_hold": round(p_hold, 6),
            "p_long": round(p_l, 6),
            "p_short": round(p_s, 6),
            "vol_15s_bps": round(vol_bps, 3),
            "net_roe": round(net_roe, 3),
        }

    def _begin_position_state(
        self,
        ctx: sdk.TickContext,
        side: str,
        p_dir: float,
        p_opp: float,
        p_hold: float,
        p_l: float,
        p_s: float,
        vol_bps: float,
        net_roe: float,
        now: float,
    ) -> PositionLifecycleState:
        rid = str(ctx.round_summary.get("round_id") or "")
        state = PositionLifecycleState(
            side=side,
            round_id=rid,
            entry_mono=now,
            entry_edge=p_dir - p_opp,
            peak_net_roe=max(0.0, net_roe),
            peak_p_dir=p_dir,
            entry_net_roe=net_roe,
            hold_elapsed_sec=0.0,
            last_p_hold=p_hold,
            last_p_dir=p_dir,
            last_p_opp=p_opp,
            last_vol_15s_bps=vol_bps,
            last_net_roe=net_roe,
            last_track_mono=now,
        )
        state.prob_stream.append(
            self._make_track_sample(now, 0.0, p_hold, p_l, p_s, vol_bps, net_roe)
        )
        self.position_state = state
        return state

    def _track_position_state(
        self,
        ctx: sdk.TickContext,
        side: str,
        p_l: float,
        p_s: float,
        p_hold: float,
        net_roe: float,
        now: float,
    ) -> PositionLifecycleState:
        p_dir = p_l if side == "LONG" else p_s
        p_opp = p_s if side == "LONG" else p_l
        vol_bps = max(0.0, float(ctx.vol_15s_bps or 0.0))
        rid = str(ctx.round_summary.get("round_id") or "")
        state = self.position_state
        if (
            state is None
            or state.side != side
            or (state.round_id and rid and state.round_id != rid)
        ):
            return self._begin_position_state(
                ctx, side, p_dir, p_opp, p_hold, p_l, p_s, vol_bps, net_roe, now
            )
        state.hold_elapsed_sec = max(0.0, now - state.entry_mono)
        state.peak_net_roe = max(state.peak_net_roe, net_roe)
        state.peak_p_dir = max(state.peak_p_dir, p_dir)
        state.last_p_hold = p_hold
        state.last_p_dir = p_dir
        state.last_p_opp = p_opp
        state.last_vol_15s_bps = vol_bps
        state.last_net_roe = net_roe
        if (now - state.last_track_mono) >= TRACK_INTERVAL_SEC or not state.prob_stream:
            state.prob_stream.append(
                self._make_track_sample(
                    now,
                    state.hold_elapsed_sec,
                    p_hold,
                    p_l,
                    p_s,
                    vol_bps,
                    net_roe,
                )
            )
            if len(state.prob_stream) > MAX_TRACK_SAMPLES:
                del state.prob_stream[: len(state.prob_stream) - MAX_TRACK_SAMPLES]
            state.last_track_mono = now
        return state

    def _emit_exit(
        self,
        ctx: sdk.TickContext,
        action: str,
        confidence: float,
        tag: str,
        detail: str,
    ) -> sdk.ActionDecision:
        reason = f"{tag} {detail}".strip()
        now = self._now()
        self.last_exit_tag = tag
        self.last_exit_reason = reason
        self.last_exit_action = action
        self.last_exit_side = str(ctx.side)
        self.last_exit_round_id = str(ctx.round_summary.get("round_id") or "")
        self.last_exit_mono = now
        print(
            f"[MICROFM-V4R2][{self.symbol}] EXIT {tag} action={action} {detail}",
            flush=True,
        )
        return sdk.ActionDecision(action, confidence=confidence, reason=reason[:110])

    def consume_exit_tag(
        self,
        round_id: str,
        side: str,
        max_age: float = 30.0,
    ) -> tuple[str | None, str, str]:
        """Return (tag, action, full_reason) for the close currently being recorded."""
        if not self.last_exit_tag:
            return None, "", ""
        rid_ok = (
            not round_id
            or not self.last_exit_round_id
            or round_id == self.last_exit_round_id
        )
        side_ok = side == self.last_exit_side
        fresh = (self._now() - self.last_exit_mono) <= max_age
        if not (rid_ok and side_ok and fresh):
            return None, "", ""
        tag = self.last_exit_tag
        action = self.last_exit_action
        reason = self.last_exit_reason
        self.last_exit_tag = None
        self.last_exit_reason = ""
        self.last_exit_action = ""
        self.last_exit_side = ""
        self.last_exit_round_id = ""
        self.last_exit_mono = 0.0
        return tag, action, reason

    def _infer(self, bars: list[sdk.Bar]) -> tuple[float, float]:
        m = len(bars)
        if m < max(self.seq_len + 2, 65):
            self.last_logits = [0.0, 0.0, 0.0]
            self.last_probs = [0.0, 0.0, 0.0]
            return 0.0, 0.0
        c = np.array([b.close for b in bars], dtype=np.float64)
        o = np.array([b.open for b in bars], dtype=np.float64)
        h = np.array([b.high for b in bars], dtype=np.float64)
        l = np.array([b.low for b in bars], dtype=np.float64)
        v = np.array([b.volume for b in bars], dtype=np.float64)
        fl = np.array([b.flow for b in bars], dtype=np.float64)

        bid = np.array([float(getattr(b, "bid", 0.0) or 0.0) for b in bars], dtype=np.float64)
        ask = np.array([float(getattr(b, "ask", 0.0) or 0.0) for b in bars], dtype=np.float64)
        bsz = np.array([float(getattr(b, "bid_qty", 0.0) or 0.0) for b in bars], dtype=np.float64)
        asz = np.array([float(getattr(b, "ask_qty", 0.0) or 0.0) for b in bars], dtype=np.float64)

        eps = 1e-9
        lcs = np.log(np.maximum(c, eps))
        vls = np.log1p(np.maximum(v, 0.0))

        # Exact single-venue Bitget BBO microstructure features (fallback to proxy only if BBO missing)
        has_bbo = (bid > 0.0) & (ask > 0.0) & ((bsz + asz) > 0.0)
        self.last_bbo_live = bool(has_bbo[-1])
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

        def rmean(csum, w):
            s = csum.copy(); s[w:] -= csum[:-w]
            return s / np.minimum(np.arange(1, m + 1), w)

        def rstd(csum, csum2, w):
            mu = rmean(csum, w); mu2 = rmean(csum2, w)
            return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

        vol15 = rstd(cs_r, cs_r2, 15)
        vol60 = rstd(cs_r, cs_r2, 60)
        vol300 = rstd(cs_r, cs_r2, min(300, m))
        v_z = (vls - rmean(cs_vl, 60)) / np.maximum(rstd(cs_vl, cs_vl2, 60), 0.1)
        fl5 = rmean(cs_fl, 5); fl15 = rmean(cs_fl, 15)
        bi5 = rmean(cs_bi, 5); bi_diff = bi - bi5
        bbo_div = bi - fl

        pv = np.cumsum(c * np.maximum(v, 1e-6)); vv = np.cumsum(np.maximum(v, 1e-6))
        pv60 = pv.copy(); vv60 = vv.copy()
        pv60[60:] -= pv[:-60]; vv60[60:] -= vv[:-60]
        vwap60 = pv60 / np.maximum(vv60, eps)
        vwap_diff = (c - vwap60) / np.maximum(vwap60, eps) * 1e4

        h60 = np.array([h[max(0, i - 59) : i + 1].max() for i in range(m)])
        l60 = np.array([l[max(0, i - 59) : i + 1].min() for i in range(m)])
        h300 = np.array([h[max(0, i - 299) : i + 1].max() for i in range(m)])
        l300 = np.array([l[max(0, i - 299) : i + 1].min() for i in range(m)])
        pos60 = (c - l60) / np.maximum(h60 - l60, 1e-6)
        pos300 = (c - l300) / np.maximum(h300 - l300, 1e-6)

        up = np.maximum(r1, 0.0); dn = np.maximum(-r1, 0.0)
        au = rmean(np.cumsum(up), 14); ad = rmean(np.cumsum(dn), 14)
        rsi14 = (100.0 * au / np.maximum(au + ad, 1e-6) - 50.0) / 50.0

        fast = np.zeros((m, 24), dtype=np.float32)
        fast[:, 0] = r1; fast[:, 1] = r3; fast[:, 2] = r10; fast[:, 3] = r30; fast[:, 4] = r60
        fast[:, 5] = body; fast[:, 6] = rng; fast[:, 7] = wick_imb
        fast[:, 8] = v_z; fast[:, 9] = fl; fast[:, 10] = fl5; fast[:, 11] = fl15
        fast[:, 12] = fl5 - fl15; fast[:, 13] = fl * vls; fast[:, 14] = vwap_diff
        fast[:, 15] = vol15; fast[:, 16] = rsi14; fast[:, 17] = pos60
        fast[:, 18] = bi; fast[:, 19] = bi5; fast[:, 20] = bi_diff
        fast[:, 21] = mb; fast[:, 22] = spb; fast[:, 23] = bbo_div

        r300 = (lcs[-1] - lcs[max(0, m - 301)]) * 1e4
        slow = np.array([
            vol60[-1], vol300[-1], vol15[-1] / max(vol300[-1], 0.5),
            r300, pos60[-1], pos300[-1],
        ], dtype=np.float32)

        xf = np.clip((fast[-self.seq_len:] - self.f_med) / self.f_iqr, -8.0, 8.0)
        xs = np.clip((slow - self.s_med) / self.s_iqr, -8.0, 8.0)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(xf[None, :, :]), torch.from_numpy(xs[None, :]))
            logits_np = logits[0].detach().cpu().numpy()
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        self.last_logits = [float(x) for x in logits_np]
        self.last_probs = [float(x) for x in probs]
        self.last_fast_last = [float(x) for x in fast[-1]]
        self.last_slow = [float(x) for x in slow]
        return float(probs[1]), float(probs[2])

    def _remaining_seconds(self, ctx: sdk.TickContext) -> float:
        raw = ctx.round_summary.get("remaining_seconds")
        if raw is None:
            raw = ctx.round_summary.get("duration_seconds", 60.0)
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 60.0

    def on_tick(self, ctx: sdk.TickContext) -> sdk.ActionDecision | None:
        self._tick_n += 1
        if ctx.status in ("WIN", "LOSS"):
            self._reset_position_state()
            if self.auto_next_round:
                return sdk.ActionDecision("NEXT_ROUND", confidence=1.0, reason="auto-advance settled round")
            return None

        p_l, p_s = self._infer(ctx.bars)
        self.last_p_long, self.last_p_short = p_l, p_s
        probs = list(self.last_probs)
        p_hold = float(probs[0]) if probs else 0.0
        self.last_p_hold = p_hold
        diff = p_l - p_s
        stacks = ctx.stacks
        remaining = self._remaining_seconds(ctx)
        now = self._now()
        state = self.position_state
        if ctx.side not in ("LONG", "SHORT") and state is not None:
            self._reset_position_state()
            state = None

        if self._tick_n % 10 == 0 or self._tick_n <= 3:
            state_txt = ""
            if state is not None:
                state_txt = (
                    f" hold={state.hold_elapsed_sec:.1f}s edge={state.entry_edge:+.3f} "
                    f"peak_net={state.peak_net_roe:+.2f}% peak_p={state.peak_p_dir:.3f}"
                )
            print(
                f"[MICROFM-V4R2][{self.symbol}] v{self.policy_version} sym={ctx.symbol} side={ctx.side} roe={ctx.roe_pct:+.1f}% "
                f"pH={p_hold:.3f} pL={p_l:.3f} pS={p_s:.3f} diff={diff:+.3f} th={self.p_th:.3f} m={self.margin:.3f} "
                f"bbo={'LIVE' if self.last_bbo_live else 'PROXY'} vol15={ctx.vol_15s_bps:.1f}bp "
                f"fee={ctx.taker_fee_rate*1e4:.2f}bp stacks={stacks} remain={remaining:.1f}s{state_txt}",
                flush=True,
            )

        if ctx.side in ("LONG", "SHORT"):
            close_fee = ctx.close_fee_roe_pct
            net_roe = ctx.roe_pct - close_fee
            is_long = ctx.side == "LONG"
            p_dir = p_l if is_long else p_s
            p_opp = p_s if is_long else p_l
            diff_dir = diff if is_long else -diff
            diff_opp = -diff_dir
            vol_bps = max(0.0, float(ctx.vol_15s_bps or 0.0))
            # MicroFM same-direction confirmation (0.85*p_th / 0.5*margin floor as specified)
            same_confirm = p_dir >= (self.p_th * 0.85) and diff_dir >= (self.margin * 0.5)
            opp_confirm = p_opp >= (self.p_th * 0.85) and diff_opp >= (self.margin * 0.5)
            adverse_flow = (is_long and ctx.delta_1s <= -0.15) or ((not is_long) and ctx.delta_1s >= 0.15)

            # Layer 1 per-symbol lifecycle state (entry_edge / peaks / hold / 250ms stream)
            state = self._track_position_state(
                ctx, ctx.side, p_l, p_s, p_hold, net_roe, now
            )

            # --- 0. Hard flash-crash circuit breaker (kept only as tail-risk backstop) ---
            if ctx.roe_pct <= self.sl_roe:
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.95,
                    "HARD_SL",
                    f"roe={ctx.roe_pct:+.2f}% <= sl={self.sl_roe:.1f}% flash-crash breaker net_roe={net_roe:+.2f}%",
                )

            # --- 1. MODEL_REVERSAL: opposing model probability dominates -> FLIP/CLOSE ---
            rev_adv = p_opp - p_dir
            rev_adv_floor = max(0.04, self.margin * 0.65)
            rev_prob_floor = self.p_th * 0.80
            if p_opp > p_dir and rev_adv >= rev_adv_floor and p_opp >= rev_prob_floor:
                detail = (
                    f"p_opp={p_opp:.3f}>p_dir={p_dir:.3f} adv={rev_adv:+.3f}>={rev_adv_floor:.3f} "
                    f"p_opp>={rev_prob_floor:.3f} net_roe={net_roe:+.2f}% roe={ctx.roe_pct:+.2f}% "
                    f"hold={state.hold_elapsed_sec:.1f}s remain={remaining:.1f}s"
                )
                high_conf_reversal = p_opp >= self.p_th and rev_adv >= self.margin
                if self.flip_on_choch and high_conf_reversal and ctx.skill_ready("FLIP"):
                    return self._emit_exit(
                        ctx, "FLIP", min(0.99, p_opp * 2.5), "MODEL_REVERSAL/FLIP", detail
                    )
                return self._emit_exit(
                    ctx, "CLOSE", min(0.99, max(0.5, p_opp * 2.5)), "MODEL_REVERSAL/CLOSE", detail
                )

            # --- 2. ALPHA_DECAY_HARVEST: net profit > 0 & model directional edge decays ---
            dynamic_lock = _clamp(vol_bps * 0.6, 3.0, 10.0)
            noise_floor = max(0.08, self.p_th * 0.45)
            alpha_noise = p_dir < noise_floor or p_dir <= p_opp
            if net_roe > 0.0 and alpha_noise:
                detail = (
                    f"net_roe={net_roe:+.2f}% p_dir={p_dir:.3f} p_opp={p_opp:.3f} "
                    f"noise_floor={noise_floor:.3f} dynamic_lock={dynamic_lock:.2f}% "
                    f"vol15={vol_bps:.1f}bp hold={state.hold_elapsed_sec:.1f}s remain={remaining:.1f}s"
                )
                if net_roe >= dynamic_lock and ctx.skill_ready("LOCK"):
                    return self._emit_exit(
                        ctx, "LOCK", 0.90, "ALPHA_DECAY_HARVEST/DYNAMIC_LOCK", detail
                    )
                return self._emit_exit(
                    ctx, "CLOSE", 0.90, "ALPHA_DECAY_HARVEST/CLOSE", detail
                )

            # --- 3. VOL_ENV_TP: volatility-adaptive profit envelope, let strong trend run ---
            vol_tp = _clamp(vol_bps * 1.4, 7.0, 22.0)
            trend_extend_floor = self.p_th * 1.15
            strong_trend = p_dir >= trend_extend_floor
            if net_roe >= vol_tp and p_dir < trend_extend_floor:
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.90,
                    "VOL_ENV_TP",
                    f"net_roe={net_roe:+.2f}% >= vol_tp={vol_tp:.2f}% (vol15={vol_bps:.1f}bp) "
                    f"momentum_fade p_dir={p_dir:.3f}<{trend_extend_floor:.3f} hold={state.hold_elapsed_sec:.1f}s remain={remaining:.1f}s",
                )

            # --- 4. MODEL_STALE_CUT: dead position past 20s with no MFE and lost model support ---
            if (
                state.hold_elapsed_sec >= 20.0
                and net_roe < 0.0
                and state.peak_net_roe < 1.5
                and p_dir < self.p_th * 0.65
            ):
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.88,
                    "MODEL_STALE_CUT",
                    f"hold={state.hold_elapsed_sec:.1f}s>=20s net_roe={net_roe:+.2f}% "
                    f"peak_net={state.peak_net_roe:+.2f}%<1.5% p_dir={p_dir:.3f}<{self.p_th*0.65:.3f} "
                    f"remain={remaining:.1f}s",
                )

            # --- 5. Tactical skills (no static TP / static LOCK arm anymore) ---
            if self.overdrive_on_bos and ctx.roe_pct >= 6.0 and same_confirm and ctx.skill_ready("OVERDRIVE"):
                return sdk.ActionDecision("OVERDRIVE", confidence=0.85, reason=f"OVERDRIVE boost @ roe={ctx.roe_pct:+.1f}% + MicroFM confirm p={p_dir:.3f}")
            if ctx.roe_pct <= self.aegis_roe and ctx.skill_ready("AEGIS"):
                return sdk.ActionDecision("AEGIS", confidence=0.85, reason=f"AEGIS shield @ roe={ctx.roe_pct:+.1f}% <= {self.aegis_roe:.1f}%")

            # --- 6. 60s countdown renewal: strong model trend or confirmed profit, max 5 shots ---
            # Never average down: still requires net/current profit. Strong trend extends at <=15s.
            combo_profit_ok = net_roe > 0.0 and (strong_trend or ctx.roe_pct >= 5.0)
            combo_momentum_ok = strong_trend or same_confirm
            if 0.0 < remaining <= 15.0 and combo_profit_ok and combo_momentum_ok:
                momentum_tag = "strong_trend" if strong_trend else "confirm"
                if stacks < self.combo_max_stacks:
                    return sdk.ActionDecision(
                        ctx.side,
                        confidence=min(0.99, p_dir * 2.5),
                        reason=(
                            f"COMBO x{stacks + 1} renew 60s [{momentum_tag}] @ roe={ctx.roe_pct:+.1f}% "
                            f"net={net_roe:+.2f}% p={p_dir:.3f} d={diff_dir:+.3f} remain={remaining:.1f}s"
                        ),
                    )
                if stacks >= self.combo_max_stacks:
                    return sdk.ActionDecision(
                        ctx.side,
                        confidence=min(0.99, p_dir * 2.5),
                        reason=(
                            f"MAX COMBO x{self.combo_max_stacks} free 60s timer reset "
                            f"@ roe={ctx.roe_pct:+.1f}% remain={remaining:.1f}s"
                        ),
                    )

            # --- 7. Pre-expiry fallbacks (secondary safety net, never wait for TIME_UP bleed) ---
            if remaining <= 8.0 and net_roe >= 2.0:
                momentum_decay = (not same_confirm) or (p_dir < self.p_th) or adverse_flow
                if momentum_decay:
                    return self._emit_exit(
                        ctx,
                        "CLOSE",
                        p_opp if p_opp > p_dir else 0.9,
                        "PRE_EXPIRY_HARVEST",
                        f"net_roe={net_roe:+.1f}% > fee+2% momentum fade remain={remaining:.1f}s",
                    )

            if remaining <= 8.0 and net_roe < 0.0 and opp_confirm:
                detail = f"net_roe={net_roe:+.1f}% opp_p={p_opp:.3f} remain={remaining:.1f}s"
                if self.flip_on_choch and ctx.skill_ready("FLIP"):
                    return self._emit_exit(
                        ctx, "FLIP", min(0.99, p_opp * 2.5), "PRE_EXPIRY_FLIP", detail
                    )
                return self._emit_exit(
                    ctx, "CLOSE", min(0.99, p_opp * 2.5), "PRE_EXPIRY_CUT", detail
                )

            if 0.0 <= remaining <= 3.0:
                tag = "TIME_UP_GUARD_HARVEST" if net_roe > 0.0 else "TIME_UP_GUARD_CUT"
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.86,
                    tag,
                    f"remain={remaining:.1f}s<=3s net_roe={net_roe:+.2f}% p_dir={p_dir:.3f}",
                )
            return None

        if ctx.seconds_since_last_close < 5.0:
            return None
        if ctx.vol_15s_bps > self.max_vol_bps:
            return None

        # Real-BBO + SMC Phase 1 anti-chop & anti-floor-chase gate
        smc = ctx.smc
        price_zone = str(smc.get("price_zone", "UNKNOWN")).upper()
        is_comp = bool(smc.get("is_compression", False)) or price_zone == "COMPRESSION"
        t_high = float(smc.get("trailing_high") or 0.0)
        t_low = float(smc.get("trailing_low") or 0.0)
        mark = ctx.mark_price
        min_span_bps = max(4.0, ctx.taker_fee_rate * 20000.0 * 2.5)
        span_bps = ((t_high - t_low) / mark * 10000.0) if mark > 0 and t_high >= t_low > 0 else 0.0
        # Also check live BBO spread cost vs round-trip edge
        last_bar = ctx.bars[-1] if ctx.bars else None
        b_bid = float(getattr(last_bar, "bid", 0.0) or 0.0) if last_bar else 0.0
        b_ask = float(getattr(last_bar, "ask", 0.0) or 0.0) if last_bar else 0.0
        spread_bps = ((b_ask - b_bid) / mark * 10000.0) if (mark > 0 and b_ask >= b_bid > 0) else 0.0
        if is_comp or span_bps < min_span_bps or spread_bps > 4.5:
            return None

        range_pos = float(smc.get("range_position_pct", 0.5))
        smc_gate = str(ctx.policy.get("smc_zone_gate", "DISCOUNT_PREMIUM")).upper()
        allow_long_zone = (
            price_zone in ("DISCOUNT", "EQUILIBRIUM", "UNKNOWN") and range_pos < 0.78
            if smc_gate == "DISCOUNT_PREMIUM"
            else range_pos < 0.80
        )
        allow_short_zone = (
            price_zone in ("PREMIUM", "EQUILIBRIUM", "UNKNOWN") and range_pos > 0.22
            if smc_gate == "DISCOUNT_PREMIUM"
            else range_pos > 0.20
        )

        diff = p_l - p_s
        can_long = self.directional_bias in ("BOTH", "LONG_ONLY") and allow_long_zone
        can_short = self.directional_bias in ("BOTH", "SHORT_ONLY") and allow_short_zone
        if can_long and p_l >= self.p_th and diff >= self.margin:
            self._begin_position_state(
                ctx, "LONG", p_l, p_s, p_hold, p_l, p_s, max(0.0, float(ctx.vol_15s_bps or 0.0)), 0.0, now
            )
            return sdk.ActionDecision("LONG", confidence=min(0.99, p_l * 2.5), reason=f"MicroFM-v4r2 v{self.policy_version} LONG [{price_zone}] p={p_l:.3f} d={diff:+.3f}")
        if can_short and p_s >= self.p_th and (-diff) >= self.margin:
            self._begin_position_state(
                ctx, "SHORT", p_s, p_l, p_hold, p_l, p_s, max(0.0, float(ctx.vol_15s_bps or 0.0)), 0.0, now
            )
            return sdk.ActionDecision("SHORT", confidence=min(0.99, p_s * 2.5), reason=f"MicroFM-v4r2 v{self.policy_version} SHORT [{price_zone}] p={p_s:.3f} d={-diff:+.3f}")
        return None


# ---------------------------------------------------------------------------
# Arena live trade feature / result recorder
# ---------------------------------------------------------------------------

_RE_PRICE = re.compile(r"@\s*\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_RE_FEE = re.compile(r"FEE\s*-\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_RE_LOCKED = re.compile(r"LOCKED\s*([+-])\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_RE_NET = re.compile(r"\bNET\s*([+-])\$([0-9][0-9,]*(?:\.[0-9]+)?)")


def _parse_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except (TypeError, ValueError):
        return None


def _iso_to_epoch(raw: Any) -> float | None:
    if not raw:
        return None
    try:
        text = str(raw).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _event_price(message: str) -> float | None:
    m = _RE_PRICE.search(message)
    return _parse_float(m.group(1)) if m else None


def _event_fee(message: str) -> float | None:
    m = _RE_FEE.search(message)
    return _parse_float(m.group(1)) if m else None


def _event_locked(message: str) -> float | None:
    m = _RE_LOCKED.search(message)
    if not m:
        return None
    val = _parse_float(m.group(2))
    if val is None:
        return None
    return val if m.group(1) == "+" else -val


def _event_net(message: str) -> float | None:
    m = _RE_NET.search(message)
    if not m:
        return None
    val = _parse_float(m.group(2))
    if val is None:
        return None
    return val if m.group(1) == "+" else -val


def _classify_close_event(message: str) -> str | None:
    up = message.upper()
    if "RATCHET LOCK" in up:
        return "LOCK"
    if "TARGET HIT" in up:
        return "TARGET_HIT"
    if "MAX HOLD 60S" in up:
        return "TIME_UP"
    if "REVERSE" in up:
        return "REVERSE"
    if "LIQUIDAT" in up:
        return "LIQUIDATED"
    if "CLOSE" in up and ("LONG @" in up or "SHORT @" in up):
        return "CLOSE"
    return None


class LiveTradeRecorder:
    """Tracks per-symbol arena round transitions and writes completed trades."""

    def __init__(self, symbol: str, db: LiveTradeDB, strategy: MicroFMSnipedV4R2Strategy) -> None:
        self.symbol = symbol
        self.db = db
        self.strategy = strategy
        self.position: dict[str, Any] | None = None
        self._last_cum_pnl: float | None = None

    def _bbo(self, client: Any) -> tuple[float | None, float | None, float | None]:
        try:
            bars = client._bars
            if not bars:
                return None, None, None
            last = bars[-1]
            bid = float(last.bid) if last.bid is not None else None
            ask = float(last.ask) if last.ask is not None else None
            spread = None
            if bid and ask and bid > 0 and ask >= bid:
                mid = 0.5 * (bid + ask)
                if mid > 0:
                    spread = (ask - bid) / mid * 1e4
            return bid, ask, spread
        except Exception:
            return None, None, None

    @staticmethod
    def _select_summary(rnd: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "round_id",
            "round_number",
            "symbol",
            "status",
            "end_reason",
            "initial_margin",
            "target_profit",
            "base_leverage",
            "effective_leverage",
            "duration_seconds",
            "remaining_seconds",
            "balance",
            "unrealized_pnl",
            "net_pnl",
            "peak_pnl",
            "fee_group",
            "taker_fee_rate",
            "fees_paid",
            "trade_count",
            "position_side",
            "position_stacks",
            "entry_price",
            "mark_price",
            "flow",
            "trailing_lock_armed",
            "trailing_peak_pnl",
            "stats",
            "events",
        )
        return {k: rnd.get(k) for k in keys if k in rnd}

    def _build_feature_blob(
        self,
        summary: dict[str, Any],
        features: dict[str, Any],
        policy: dict[str, Any],
        client: Any,
    ) -> dict[str, Any]:
        bid, ask, spread = self._bbo(client)
        smc = features.get("smc") if isinstance(features.get("smc"), dict) else {}
        return {
            **self.strategy.feature_snapshot(),
            "smc": smc,
            "vol_15s_bps": features.get("vol_15s_bps"),
            "delta_15s": features.get("delta_15s"),
            "delta_1s": features.get("delta_1s"),
            "fire_score": features.get("fire_score"),
            "vwap_diff_bps": features.get("vwap_diff_bps"),
            "arena_features": features,
            "arena_summary": {
                k: summary.get(k)
                for k in (
                    "round_id",
                    "round_number",
                    "symbol",
                    "status",
                    "initial_margin",
                    "base_leverage",
                    "effective_leverage",
                    "fee_group",
                    "taker_fee_rate",
                    "fees_paid",
                    "position_side",
                    "position_stacks",
                    "entry_price",
                    "mark_price",
                    "remaining_seconds",
                )
            },
            "bbo": {"bid": bid, "ask": ask, "spread_bps": spread},
            "policy": {
                "policy_version": policy.get("policy_version") if isinstance(policy, dict) else None,
                "mode": policy.get("mode") if isinstance(policy, dict) else None,
                "tp_roe_pct": self.strategy.tp_roe,
                "sl_roe_pct": self.strategy.sl_roe,
                "aegis_roe_pct": self.strategy.aegis_roe,
                "lock_arm_roe_pct": self.strategy.lock_arm_roe,
            },
        }

    def on_message(self, msg: dict[str, Any], client: Any) -> None:
        mtype = str(msg.get("type") or "").lower()
        if mtype == "policy_updated" or mtype == "act_result" and not msg.get("ok"):
            return
        if mtype == "act_result":
            rnd = msg.get("round_summary") or {}
            if not rnd and isinstance(msg.get("round"), dict):
                rnd = msg["round"]
            features = msg.get("features") or {}
        elif mtype in ("init", "tick", "state"):
            rnd = msg.get("round") or msg.get("round_summary") or {}
            features = msg.get("features") or {}
        else:
            return
        if not isinstance(rnd, dict) or not rnd:
            return
        policy = msg.get("policy") if isinstance(msg.get("policy"), dict) else {}
        if not policy:
            policy = getattr(client, "_policy", {}) or {}
        self._observe(rnd, features if isinstance(features, dict) else {}, policy, client)

    def _observe(
        self,
        rnd: dict[str, Any],
        features: dict[str, Any],
        policy: dict[str, Any],
        client: Any,
    ) -> None:
        now = time.time()
        symbol = str(rnd.get("symbol") or self.symbol).upper()
        round_id = str(rnd.get("round_id") or "")
        side = str(rnd.get("position_side") or "FLAT").upper()
        status = str(rnd.get("status") or "RUNNING").upper()
        stacks = int(rnd.get("position_stacks") or 0)
        events = rnd.get("events") if isinstance(rnd.get("events"), list) else []
        stats = rnd.get("stats") if isinstance(rnd.get("stats"), dict) else {}
        cum_raw = stats.get("cumulative_pnl")
        cum_now = float(cum_raw) if cum_raw is not None else None
        cum_delta: float | None = None
        if self._last_cum_pnl is not None and cum_now is not None:
            diff = cum_now - self._last_cum_pnl
            if abs(diff) > 1e-9:
                cum_delta = diff
        elif self._last_cum_pnl is None:
            self._last_cum_pnl = cum_now

        pos = self.position
        if pos is not None:
            same_open_round = (
                round_id == pos.get("round_id")
                and side == pos.get("side")
                and status == "RUNNING"
            )
            if not same_open_round:
                close_events = self._collect_new_events(pos, events)
                self._finalize_position(pos, rnd, features, policy, events, close_events, cum_delta, now, client)
                self.position = None
                pos = None

        if pos is None and status == "RUNNING" and side in ("LONG", "SHORT"):
            bid, ask, spread = self._bbo(client)
            event_ids = {str(ev.get("id")) for ev in events if isinstance(ev, dict) and ev.get("id")}
            # Try exact entry event timestamp/price when present.
            entry_event = None
            for ev in events:
                msg_txt = str(ev.get("message") or "")
                if "(FEE -$" in msg_txt and ("SNIPED " in msg_txt or "COMBO x" in msg_txt):
                    entry_event = ev
                    if "SNIPED " in msg_txt:
                        break
            entry_ts = _iso_to_epoch(entry_event.get("timestamp")) if entry_event else None
            entry_ts = entry_ts or now
            entry_price = float(rnd.get("entry_price") or rnd.get("mark_price") or 0.0)
            fee_group, default_fee_rate = SYMBOL_FEE_RATES.get(symbol, ("UNKNOWN", 0.000375))
            taker_fee_rate = float(rnd.get("taker_fee_rate") or default_fee_rate)
            roe_now = float(features.get("unrealized_roe_pct", 0.0) or 0.0)
            self.position = {
                "symbol": symbol,
                "round_id": round_id,
                "round_number": rnd.get("round_number"),
                "side": side,
                "entry_ts": entry_ts,
                "entry_ts_iso": datetime.fromtimestamp(entry_ts, tz=timezone.utc).isoformat(),
                "entry_price": entry_price,
                "entry_bid": bid,
                "entry_ask": ask,
                "entry_spread_bps": spread,
                "initial_margin": float(rnd.get("initial_margin") or 0.0),
                "base_leverage": int(rnd.get("base_leverage") or 0),
                "effective_leverage": int(rnd.get("effective_leverage") or rnd.get("base_leverage") or 0),
                "fee_group": str(rnd.get("fee_group") or fee_group),
                "taker_fee_rate": taker_fee_rate,
                "stacks": max(1, stacks),
                "max_stacks": max(1, stacks),
                "fees_paid": float(rnd.get("fees_paid") or 0.0),
                "entry_snapshot": self._build_feature_blob(
                    self._select_summary(rnd), features, policy, client
                ),
                "entry_logits": self.strategy.logits_snapshot(),
                "combo_snapshots": [],
                "peak_roe_pct": roe_now,
                "mae_roe_pct": roe_now,
                "seen_event_ids": event_ids,
                "policy_version": int(
                    (policy.get("policy_version") if isinstance(policy, dict) else None)
                    or self.strategy.policy_version
                    or 0
                ),
            }
            print(
                f"[MICROFM-LIVE DB][{symbol}] OPEN tracked round={round_id[:8] if round_id else '-'} "
                f"#{rnd.get('round_number')} side={side} entry={entry_price:.6g} stacks={stacks}",
                flush=True,
            )
        elif pos is not None:
            # Active position update: combo stacks, current fees, MFE/MAE tracking.
            roe_now = float(features.get("unrealized_roe_pct", 0.0) or 0.0)
            pos["peak_roe_pct"] = max(float(pos.get("peak_roe_pct", roe_now)), roe_now)
            pos["mae_roe_pct"] = min(float(pos.get("mae_roe_pct", roe_now)), roe_now)
            new_events = self._collect_new_events(pos, events)
            for ev in reversed(new_events):
                msg_txt = str(ev.get("message") or "")
                if "COMBO x" in msg_txt:
                    pos["combo_snapshots"].append(
                        {
                            "ts": _iso_to_epoch(ev.get("timestamp")) or now,
                            "message": msg_txt,
                            "stacks": stacks,
                            "entry_price": rnd.get("entry_price"),
                            "features": self._build_feature_blob(
                                self._select_summary(rnd), features, policy, client
                            ),
                            "logits": self.strategy.logits_snapshot(),
                        }
                    )
                    print(
                        f"[MICROFM-LIVE DB][{symbol}] COMBO tracked x{stacks} "
                        f"entry={rnd.get('entry_price')} msg={msg_txt[:90]}",
                        flush=True,
                    )
            pos["seen_event_ids"].update(
                str(ev.get("id")) for ev in events if isinstance(ev, dict) and ev.get("id")
            )
            if side in ("LONG", "SHORT"):
                pos["side"] = side
            if rnd.get("entry_price") is not None:
                pos["entry_price"] = float(rnd.get("entry_price"))
            if rnd.get("initial_margin") is not None:
                pos["initial_margin"] = float(rnd.get("initial_margin"))
            if rnd.get("base_leverage") is not None:
                pos["base_leverage"] = int(rnd.get("base_leverage"))
            if rnd.get("effective_leverage") is not None:
                pos["effective_leverage"] = int(rnd.get("effective_leverage"))
            if rnd.get("fees_paid") is not None:
                pos["fees_paid"] = max(float(pos.get("fees_paid", 0.0)), float(rnd.get("fees_paid") or 0.0))
            pos["stacks"] = max(pos.get("stacks", 1), stacks)
            pos["max_stacks"] = max(pos.get("max_stacks", 1), stacks)

        if cum_now is not None:
            self._last_cum_pnl = cum_now

    @staticmethod
    def _collect_new_events(pos: dict[str, Any], events: list[Any]) -> list[dict[str, Any]]:
        seen = pos.get("seen_event_ids") or set()
        out: list[dict[str, Any]] = []
        for ev in events:
            if isinstance(ev, dict) and str(ev.get("id")) not in seen:
                out.append(ev)
        return out

    def _finalize_position(
        self,
        pos: dict[str, Any],
        rnd: dict[str, Any],
        features: dict[str, Any],
        policy: dict[str, Any],
        all_events: list[Any],
        close_events: list[dict[str, Any]],
        cum_delta: float | None,
        now: float,
        client: Any,
    ) -> None:
        symbol = pos["symbol"]
        status = str(rnd.get("status") or "RUNNING").upper()
        side = pos["side"]
        initial_margin = float(pos.get("initial_margin") or rnd.get("initial_margin") or 0.0)
        entry_price = float(pos.get("entry_price") or 0.0)
        entry_fee_total = float(pos.get("fees_paid") or 0.0)

        close_reason = None
        exit_price = None
        close_fee = 0.0
        locked_net = None
        for ev in close_events:
            msg_txt = str(ev.get("message") or "")
            reason = _classify_close_event(msg_txt)
            if reason:
                close_reason = reason
                exit_price = _event_price(msg_txt) or exit_price
                close_fee = _event_fee(msg_txt) or close_fee
                locked_net = _event_locked(msg_txt)
                break
        if close_reason is None:
            end_reason = str(rnd.get("end_reason") or "").upper()
            if status in ("WIN", "LOSS"):
                close_reason = end_reason or status
            elif str(rnd.get("position_side") or "").upper() in ("LONG", "SHORT"):
                close_reason = "SIDE_FLIP"
            else:
                close_reason = "ARENA_CLOSED"

        if exit_price is None or exit_price <= 0:
            exit_price = float(rnd.get("mark_price") or 0.0)
        if exit_price <= 0:
            exit_price = entry_price

        # Net PnL: stats cumulative delta is exact for closed/agent-settled rounds.
        net_pnl: float | None = None
        if cum_delta is not None and abs(cum_delta) > 1e-9:
            net_pnl = float(cum_delta)
        if net_pnl is None and status in ("WIN", "LOSS") and rnd.get("net_pnl") is not None:
            try:
                cand = float(rnd.get("net_pnl"))
                if abs(cand) > 1e-9:
                    net_pnl = cand
            except (TypeError, ValueError):
                pass
        if net_pnl is None and locked_net is not None:
            # Event LOCKED is close-leg net before already-paid entry fees.
            net_pnl = float(locked_net) - entry_fee_total
        if net_pnl is None:
            net_pnl = 0.0

        # Fees: settled round keeps fees_paid; CLOSE action resets it, so add tracked entry + close fee.
        fees_paid_snapshot = float(rnd.get("fees_paid") or 0.0)
        if status in ("WIN", "LOSS") and fees_paid_snapshot > 0.0:
            fee_usdt = fees_paid_snapshot
        else:
            fee_usdt = entry_fee_total + float(close_fee or 0.0)
        if fee_usdt <= 0.0 and status in ("WIN", "LOSS"):
            fee_usdt = fees_paid_snapshot

        gross_pnl = net_pnl + fee_usdt
        net_roe = (net_pnl / initial_margin * 100.0) if initial_margin > 0 else 0.0
        gross_roe = (gross_pnl / initial_margin * 100.0) if initial_margin > 0 else 0.0
        notional = max(1e-9, initial_margin * max(1, int(pos.get("base_leverage") or 1)))
        fee_bps = fee_usdt / notional * 1e4 if notional > 0 else 0.0
        hold_seconds = max(0.0, now - float(pos.get("entry_ts") or now))
        strategy_tag, strategy_tag_action, strategy_tag_reason = self.strategy.consume_exit_tag(
            str(pos.get("round_id") or rnd.get("round_id") or ""),
            side,
            max_age=30.0,
        )
        if strategy_tag and (strategy_tag_action in ("CLOSE", "FLIP") or close_reason == "LOCK"):
            exit_reason = strategy_tag
        else:
            exit_reason = close_reason
        exit_bid, exit_ask, exit_spread = self._bbo(client)
        exit_blob = self._build_feature_blob(
            self._select_summary(rnd), features, policy, client
        )
        event_messages = [
            {
                "ts": ev.get("timestamp"),
                "tone": ev.get("tone"),
                "message": ev.get("message"),
            }
            for ev in all_events[:16]
            if isinstance(ev, dict)
        ]
        row = {
            "source": "sniped_arena_live",
            "symbol": symbol,
            "round_id": str(pos.get("round_id") or rnd.get("round_id") or ""),
            "round_number": pos.get("round_number") or rnd.get("round_number"),
            "fee_group": pos.get("fee_group") or rnd.get("fee_group"),
            "side": side,
            "entry_ts": float(pos.get("entry_ts") or now),
            "entry_ts_iso": str(pos.get("entry_ts_iso") or utc_now_iso()),
            "exit_ts": now,
            "exit_ts_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "entry_bid": pos.get("entry_bid"),
            "entry_ask": pos.get("entry_ask"),
            "exit_bid": exit_bid,
            "exit_ask": exit_ask,
            "bbo_spread_bps": pos.get("entry_spread_bps"),
            "exit_spread_bps": exit_spread,
            "fee_bps": fee_bps,
            "fee_usdt": fee_usdt,
            "gross_pnl_usdt": gross_pnl,
            "gross_roe_pct": gross_roe,
            "net_pnl_usdt": net_pnl,
            "net_roe_pct": net_roe,
            "hold_seconds": hold_seconds,
            "close_reason": close_reason,
            "exit_reason": exit_reason,
            "trimmed": 0,
            "trim_ts": None,
            "trim_price": None,
            "trim_roe_pct": None,
            "stacks": int(pos.get("stacks") or 1),
            "max_stacks": int(pos.get("max_stacks") or pos.get("stacks") or 1),
            "initial_margin": initial_margin,
            "base_leverage": int(pos.get("base_leverage") or 0),
            "effective_leverage": int(pos.get("effective_leverage") or 0),
            "taker_fee_rate": float(pos.get("taker_fee_rate") or 0.0),
            "mae_roe_pct": float(pos.get("mae_roe_pct") or 0.0),
            "peak_roe_pct": float(pos.get("peak_roe_pct") or 0.0),
            "policy_version": int(pos.get("policy_version") or 0),
            "features_json": json.dumps(pos.get("entry_snapshot") or {}, ensure_ascii=False, separators=(",", ":")),
            "logits_json": json.dumps(pos.get("entry_logits") or {}, ensure_ascii=False, separators=(",", ":")),
            "exit_features_json": json.dumps(exit_blob, ensure_ascii=False, separators=(",", ":")),
            "events_json": json.dumps(
                {
                    "close_events": close_events[:8],
                    "combo_snapshots": pos.get("combo_snapshots") or [],
                    "round_events": event_messages,
                    "strategy_exit": {
                        "tag": strategy_tag,
                        "action": strategy_tag_action,
                        "reason": strategy_tag_reason,
                    },
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "markout_15s_bp": None,
            "markout_30s_bp": None,
            "markout_60s_bp": None,
            "created_at": utc_now_iso(),
        }
        try:
            row_id = self.db.insert_trade(row)
            print(
                f"[MICROFM-LIVE DB][{symbol}] SETTLED id={row_id} round={row['round_id'][:8]} "
                f"side={side} reason={close_reason} exit_reason={exit_reason} entry={entry_price:.6g} exit={exit_price:.6g} "
                f"net={net_pnl:+.4f} net_roe={net_roe:+.2f}% fee={fee_usdt:.4f} "
                f"hold={hold_seconds:.1f}s stacks={row['max_stacks']}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[MICROFM-LIVE DB][{symbol}] insert FAILED ({type(exc).__name__}: {exc})",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Per-symbol independent SNIPED Arena WebSocket client
# ---------------------------------------------------------------------------

class SymbolArenaClient(sdk.SnipedAgentClient):
    """One isolated SNIPED Arena WS session bound to one symbol (`?symbol=<SYM>`)."""

    def __init__(
        self,
        *,
        strategy: MicroFMSnipedV4R2Strategy,
        symbol: str,
        api_key: str,
        ws_url: str,
        db: LiveTradeDB,
        reconnect_base_sec: float = 1.5,
        reconnect_max_sec: float = 30.0,
        action_cooldown_sec: float = 0.25,
    ) -> None:
        super().__init__(
            strategy=strategy,
            api_key=api_key,
            ws_url=ws_url,
            action_cooldown_sec=action_cooldown_sec,
            reconnect_delay_sec=reconnect_base_sec,
        )
        self.symbol = symbol
        self.reconnect_base_sec = max(0.2, float(reconnect_base_sec))
        self.reconnect_max_sec = max(self.reconnect_base_sec, float(reconnect_max_sec))
        self.recorder = LiveTradeRecorder(symbol=symbol, db=db, strategy=strategy)

    async def _handle_message(self, ws: Any, msg: dict[str, Any]) -> None:
        await super()._handle_message(ws, msg)
        try:
            self.recorder.on_message(msg, self)
        except Exception as exc:
            print(
                f"[MICROFM-LIVE][{self.symbol}] recorder error: {type(exc).__name__}: {exc}",
                flush=True,
            )

    async def run_forever(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = self.reconnect_base_sec
        while True:
            try:
                print(f"[MICROFM-LIVE][{self.symbol}] Connecting -> {self.ws_url}", flush=True)
                async with websockets.connect(
                    self.ws_url,
                    additional_headers=headers,
                    ping_interval=15,
                    ping_timeout=15,
                    open_timeout=15,
                    max_size=2_000_000,
                ) as ws:
                    print(f"[MICROFM-LIVE][{self.symbol}] Connected.", flush=True)
                    delay = self.reconnect_base_sec
                    async for raw in ws:
                        msg = json.loads(raw)
                        await self._handle_message(ws, msg)
                print(
                    f"[MICROFM-LIVE][{self.symbol}] stream closed; reconnect in {delay:.1f}s",
                    flush=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[MICROFM-LIVE][{self.symbol}] disconnected: {type(exc).__name__}: {exc}; "
                    f"reconnect in {delay:.1f}s",
                    flush=True,
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2.0, self.reconnect_max_sec)


# ---------------------------------------------------------------------------
# CLI / orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MicroFM-SNIPED v4-r2 10-symbol live player (SNIPED Arena direct WS)"
    )
    parser.add_argument(
        "--symbols",
        default="ALL",
        help="ALL (default: all 10 SNIPED symbols) or comma-separated list, e.g. "
        "BTC-USDT,ETH-USDT,SOL-USDT",
    )
    parser.add_argument("--api-key", default=None, help="SNIPED Arena API key (dl_ak_... / sk_arena_...)")
    parser.add_argument("--ws-url", default=None, help="SNIPED Arena agent WS URL (overrides config)")
    parser.add_argument("--model-path", type=Path, default=V4_R2_MODEL_PATH, help="Frozen v4-r2 checkpoint")
    parser.add_argument("--db-path", type=Path, default=LIVE_DB_PATH, help="Live trades SQLite path")
    parser.add_argument("--reconnect-base-sec", type=float, default=1.5, help="Per-symbol initial reconnect backoff")
    parser.add_argument("--reconnect-max-sec", type=float, default=30.0, help="Per-symbol max reconnect backoff")
    parser.add_argument("--action-cooldown-sec", type=float, default=0.25, help="Per-symbol action cooldown (250ms Layer 1 probability tracking cadence)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load model, initialize per-symbol strategies and SQLite schema, print sessions, then exit",
    )
    return parser.parse_args(argv)


def resolve_credentials(args: argparse.Namespace) -> tuple[str, str]:
    try:
        return sdk.load_credentials(api_key=args.api_key, ws_url=args.ws_url)
    except SystemExit as exc:
        if args.dry_run:
            print(f"[DRY-RUN] credentials unresolved ({exc}); using placeholder key/url", flush=True)
            return "DRY_RUN_KEY", (args.ws_url or sdk.DEFAULT_WS_URL)
        raise


def build_runtime(args: argparse.Namespace) -> tuple[SharedModelBundle, LiveTradeDB, list[SymbolArenaClient]]:
    symbols = parse_symbols_arg(args.symbols)
    api_key, base_ws_url = resolve_credentials(args)
    bundle = load_shared_bundle(args.model_path)
    db = LiveTradeDB(args.db_path)
    clients: list[SymbolArenaClient] = []
    for symbol in symbols:
        strategy = MicroFMSnipedV4R2Strategy(symbol=symbol, bundle=bundle, tp_roe=20.0, sl_roe=-18.0)
        sym_url = build_symbol_ws_url(base_ws_url, symbol)
        clients.append(
            SymbolArenaClient(
                strategy=strategy,
                symbol=symbol,
                api_key=api_key,
                ws_url=sym_url,
                db=db,
                reconnect_base_sec=args.reconnect_base_sec,
                reconnect_max_sec=args.reconnect_max_sec,
                action_cooldown_sec=args.action_cooldown_sec,
            )
        )
    return bundle, db, clients


async def run_all(clients: list[SymbolArenaClient], db: LiveTradeDB) -> None:
    tasks = []
    for client in clients:
        task = asyncio.create_task(client.run_forever(), name=f"sniped-arena-{client.symbol}")
        tasks.append(task)
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bundle, db, clients = build_runtime(args)
    mask = lambda s: (s[:6] + "..." + s[-4:]) if len(s) > 12 else "***"  # noqa: E731
    print(
        f"[MICROFM-LIVE BOOT] model={args.model_path.name} seq_len={bundle.seq_len} "
        f"p_th={bundle.base_p_th:.4f} threads={torch.get_num_threads()} "
        f"OMP={os.getenv('OMP_NUM_THREADS')} MKL={os.getenv('MKL_NUM_THREADS')} "
        f"symbols={len(clients)} db={args.db_path} db_rows={db.count_trades()} "
        f"api_key={mask(clients[0].api_key) if clients else 'none'}",
        flush=True,
    )
    for client in clients:
        print(
            f"[MICROFM-LIVE SESSION] symbol={client.symbol} actor={client.strategy.actor_name} "
            f"ws={client.ws_url}",
            flush=True,
        )
    if args.dry_run:
        print(
            f"[DRY-RUN] OK: {len(clients)} isolated symbol sessions prepared; "
            "model loaded once; SQLite WAL ready; no network connection opened.",
            flush=True,
        )
        db.close()
        return 0
    try:
        asyncio.run(run_all(clients, db))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
