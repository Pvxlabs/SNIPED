#!/usr/bin/env python3
"""SNIPED Arena 10-Symbol Standalone Live AI Player: MESOMICRO-V2 (policy_version=2).

Pure-NumPy + C99 SIMD zero-PyTorch live Arena player coupling:
  - Frozen MesoFM v2 Step 4 (causal 5m multi-TF + endogenous regime encoder, zero static group ID)
  - Frozen MicroFM-SNIPED v4-r2 (1Hz CT-GatedSSM + Slow FiLM + Real-BBO Taker Head)
  - Frozen LifecycleQSocketV2 (true Group C lc16 + Arena rem_frac <= 0.333) & Ridge a=120 Scorer
  - Dual-Track Pure-Taker Strategy (policy_version=2):
      * Crypto Group A (BTC, ETH, SOL; max_concurrent=1 cross-symbol de-dup) & Group B (SUI, HYPE, ZEC)
        -> Arm 5 High-R:R Trailing Stop in pure 1x swing mode via native zero-fee `EXTEND`
           (SL=-22bp, 120s stall cut at <=-6bp & MFE<5bp, +50bp arm -> 22bp trail w/ +2bp BE, max_hold=1800s).
      * RWA Group C (NVDA, TSLA, MSTR, MU)
        -> Arm 2 Hard-Align Mode 2 180s in pure 1x mode via native zero-fee `EXTEND`
           (true lc16 Group-C one-hot + Arena rem_frac<=0.333 in LifecycleQSocketV2 gated at >=30s min-hold,
            phys_2atr_cap physical stop from t=0s, 180s hard exit, and >=30s / next-1m post-loss same-dir cooldown).

SNIPED Arena Native Zero-Add Zero-Fee 60s EXTEND Contract:
  - Each of the 10 symbols runs in an isolated WebSocket session (`?symbol=<SYM>-USDT`) with
    `actor_name = MESOMICRO-V2-<SYM>` against local loopback `ws://127.0.0.1:8000/api/v1/arena/agent/stream`.
  - Uses native `EXTEND` (`$0.00` fee, `1x` unchanged position) when `1.5s < remaining <= 10.0s` (5s debounce).
  - Enforces same-symbol same-direction cooldown (`>=30s` and next 1m candle) after any loss-making close.
  - Pushes `z_meso`, `ridge_v`, and `track` (`5.0` = Arm 5, `2.0` = Arm 2) to HUD (`overlay=False`).
  - Persists every settled live trade (`policy_version=2`) to WAL SQLite (`live_trades.sqlite`) and writes
    secret-free `heartbeat.json` telemetry. Zero credentials or tokens are ever printed or logged.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
sys.dont_write_bytecode = True

import argparse
import asyncio
import ctypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import signal
import sqlite3
import threading
import time
from typing import Any, Callable
import urllib.parse
import urllib.request

PLAYER_ROOT = Path(__file__).resolve().parent
if str(PLAYER_ROOT) not in sys.path:
    sys.path.insert(0, str(PLAYER_ROOT))
# Optional fallback on p620 workstation when `.pydeps` holds websockets
_P620_PYDEPS = Path("/work/dev/sniped-microfm-player/.pydeps")
if _P620_PYDEPS.is_dir() and str(_P620_PYDEPS) not in sys.path:
    sys.path.append(str(_P620_PYDEPS))

import numpy as np  # noqa: E402

if "torch" in sys.modules:  # pragma: no cover
    raise RuntimeError("PyTorch import detected! MESOMICRO-V2 must run 100% pure NumPy.")

try:
    import websockets  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit("websockets package missing; install websockets in isolated .venv") from exc

import sniped_agent_sdk as sdk  # noqa: E402
from numpy_models_v2 import (  # noqa: E402
    ACTION_CLOSE,
    ACTION_HOLD,
    ACTION_LOCK,
    ACTION_NAMES,
    ACTION_RENEW_SHOT,
    BAR_NUM_COLS,
    CRYPTO_AB_SYMS,
    DEFAULT_MANIFEST_JSON,
    DEFAULT_MODELS_NPZ,
    DEFAULT_SEED_1M_NPZ,
    FIVE_MIN_MS,
    GROUP_A_SYMS,
    GROUP_B_SYMS,
    GROUP_C_SYMS,
    LOCK_BUFFER_V2_ROE_PCT,
    MAX_COMBO_STACKS,
    ONE_MIN_MS,
    SNIPED_10,
    SNIPED_SYMBOL_MAP,
    T_MAX_V2_SEC,
    TS_VAL_END_MS,
    PureNumpyShadowBundle,
    build_meso8_summary_vector,
    compute_meso_z_edge_scalar,
    compute_physical_sl_roe_cap_pct,
    compute_symbol_5m_packets_numpy,
    directional_risk_from_packets,
    infer_micro_1hz_numpy,
    load_pure_numpy_shadow_bundle,
    resolve_fee_group_and_bp,
    resolve_trade_exit_thresholds_bps,
    sanitize_lc16_zero_group_id,
)

# ---------------------------------------------------------------------------
# Constants & Track Definitions
# ---------------------------------------------------------------------------

ACTOR_PREFIX = "MESOMICRO-V2"
CLIENT_POLICY_VERSION: int = 2
TRACK_ARM5_HIGH_RR = "arm5_high_rr_trailing"
TRACK_ARM2_HARD_MODE2 = "arm2_hard_mode2_180s"
TRACK_HUD_CODE: dict[str, float] = {
    TRACK_ARM5_HIGH_RR: 5.0,
    TRACK_ARM2_HARD_MODE2: 2.0,
}

SUPPORTED_SYMBOLS: tuple[str, ...] = tuple(SNIPED_SYMBOL_MAP[s][0] for s in SNIPED_10)
SYMBOL_FEE_RATES: dict[str, tuple[str, float]] = {
    pair: (grp, fee_bp * 1e-4) for _base, (pair, grp, fee_bp) in SNIPED_SYMBOL_MAP.items()
}

DEFAULT_ENV_PATH = PLAYER_ROOT / ".env"
DEFAULT_DB_PATH = PLAYER_ROOT / "live_trades.sqlite"
DEFAULT_HEARTBEAT_PATH = PLAYER_ROOT / "heartbeat.json"
DEFAULT_TAIL_DIR = PLAYER_ROOT / "meso_1m_tail"

PUBLIC_BINANCE_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
PUBLIC_BITGET_CANDLES_URL = "https://api.bitget.com/api/v2/mix/market/candles"

MAX_MESO_STALENESS_MS: int = 10 * 60_000  # 600s causal freshness cap
COOLDOWN_AFTER_EXIT_SEC: float = 5.0
LOSS_SAME_DIR_COOLDOWN_SEC: float = 30.0
MAX_SPREAD_BPS: float = 4.5
MAX_VOL_15S_BPS: float = 60.0
BAR_BUFFER_CAP: int = 360  # >= 301 for r300 feature & <= 512 C99 SIMD stack limit
EXTEND_WINDOW_SEC: float = 10.0
EXTEND_FALLBACK_GUARD_SEC: float = 1.5
RENEW_MIN_INTERVAL_SEC: float = 5.0
ARM2_MIN_HOLD_QSOCKET_SEC: float = 30.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ms_to_utc_iso(ts_ms: int | None) -> str | None:
    if ts_ms is None or ts_ms <= 0:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_sym_from_pair(symbol: str) -> str:
    return symbol.strip().upper().split("-")[0]


def normalize_sniped_pair(raw: str) -> str:
    base = base_sym_from_pair(raw)
    if base in SNIPED_SYMBOL_MAP:
        return SNIPED_SYMBOL_MAP[base][0]
    return raw.strip().upper()


def resolve_symbol_track(symbol: str) -> str:
    base = base_sym_from_pair(symbol)
    if base in CRYPTO_AB_SYMS:
        return TRACK_ARM5_HIGH_RR
    if base in GROUP_C_SYMS:
        return TRACK_ARM2_HARD_MODE2
    raise ValueError(f"Unsupported symbol for dual-track routing: {symbol!r}")


def parse_symbols_arg(raw: str) -> list[str]:
    text = (raw or "ALL").strip()
    if not text or text.upper() == "ALL":
        return list(SUPPORTED_SYMBOLS)
    selected: list[str] = []
    invalid: list[str] = []
    for chunk in text.split(","):
        tok = chunk.strip().upper()
        if not tok:
            continue
        if tok == "ALL":
            return list(SUPPORTED_SYMBOLS)
        pair = normalize_sniped_pair(tok)
        if pair not in SUPPORTED_SYMBOLS:
            invalid.append(tok)
            continue
        if pair not in selected:
            selected.append(pair)
    if invalid:
        raise SystemExit(
            f"Unsupported symbol(s): {', '.join(invalid)}. Supported: {', '.join(SUPPORTED_SYMBOLS)}"
        )
    if not selected:
        raise SystemExit("No symbols selected.")
    return selected


def build_symbol_ws_url(base_ws_url: str, symbol: str) -> str:
    parts = urllib.parse.urlsplit(base_ws_url)
    params = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if k != "symbol"
    ]
    params.append(("symbol", normalize_sniped_pair(symbol)))
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(params), parts.fragment)
    )


def trim_process_heap() -> None:
    """Release freed glibc heap pages back to the OS to keep steady-state RSS < 250 MB."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def read_proc_rss_mb() -> tuple[float, float]:
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                rss_kb = float(ln.split()[1])
            elif ln.startswith("VmHWM:"):
                hwm_kb = float(ln.split()[1])
    except Exception:
        pass
    return round(rss_kb / 1024.0, 2), round(hwm_kb / 1024.0, 2)


def assert_safe_player_path(path: Path) -> None:
    resolved = str(path.resolve())
    if resolved.startswith("/opt/sniped"):
        raise PermissionError(f"FORBIDDEN write touch on /opt/sniped: {resolved}")


# ---------------------------------------------------------------------------
# Secure .env Credential Loader (Never prints or exposes keys on CLI/logs)
# ---------------------------------------------------------------------------

def parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not dotenv_path.is_file():
        return out
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1].strip()
        if key:
            out[key] = val
    return out


def resolve_player_credentials(
    *,
    env_file: Path = DEFAULT_ENV_PATH,
    ws_url_override: str | None = None,
    dry_run: bool = False,
) -> tuple[str, str]:
    file_vars = parse_dotenv_file(env_file)
    api_key = (
        os.environ.get("SNIPED_API_KEY", "").strip()
        or file_vars.get("SNIPED_API_KEY", "").strip()
    )
    ws_url = (
        (ws_url_override or "").strip()
        or os.environ.get("SNIPED_WS_URL", "").strip()
        or file_vars.get("SNIPED_WS_URL", "").strip()
        or sdk.DEFAULT_WS_URL
    )
    if not api_key:
        if dry_run:
            return "DRY_RUN_PLACEHOLDER_KEY", ws_url
        raise SystemExit(
            f"Missing SNIPED_API_KEY in {env_file} (or environment). "
            "Provision an independent Agent API key into .env (chmod 600)."
        )
    return api_key, ws_url


# ---------------------------------------------------------------------------
# Causal 5m MesoFM v2 Step 4 Packet & Background Pure-NumPy Updater
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MesoLivePacket:
    symbol: str
    bar_close_ts_ms: int
    computed_at_ms: int
    infer_ms: float
    z_meso: np.ndarray
    z_regime: np.ndarray
    z_edge_h: np.ndarray
    mu_h: np.ndarray
    sigma_h: np.ndarray
    p_liq50_1h: np.ndarray
    p_liq50_3h: np.ndarray
    p_tox: np.ndarray
    atr15_bps: float

    def age_ms(self, now_ms: int) -> int:
        return int(now_ms) - int(self.bar_close_ts_ms)

    def is_fresh(self, now_ms: int, max_staleness_ms: int = MAX_MESO_STALENESS_MS) -> bool:
        age = self.age_ms(now_ms)
        return 0 <= age <= int(max_staleness_ms)


class MesoStateStore:
    """Thread-safe in-process cache of the latest causal 5m MesoFM packets for all 10 symbols."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._packets: dict[str, MesoLivePacket] = {}
        self.cycles_completed: int = 0
        self.last_cycle_utc: str | None = None
        self.last_cycle_ms: float = 0.0

    def get(self, base_sym: str) -> MesoLivePacket | None:
        with self._lock:
            return self._packets.get(base_sym)

    def set_packet(self, base_sym: str, pkt: MesoLivePacket) -> None:
        with self._lock:
            self._packets[base_sym] = pkt

    def update_many(self, pkts: dict[str, MesoLivePacket], cycle_ms: float = 0.0) -> None:
        with self._lock:
            self._packets.update(pkts)
            self.cycles_completed += 1
            self.last_cycle_utc = utc_now_iso()
            self.last_cycle_ms = float(cycle_ms)

    def snapshot_all(self) -> dict[str, MesoLivePacket]:
        with self._lock:
            return dict(self._packets)

    def fresh_count(self, now_ms: int, max_staleness_ms: int = MAX_MESO_STALENESS_MS) -> int:
        with self._lock:
            return sum(1 for p in self._packets.values() if p.is_fresh(now_ms, max_staleness_ms))


class PublicRateLimiter:
    def __init__(self, rate_per_sec: float = 3.5) -> None:
        self.interval = 1.0 / max(rate_per_sec, 0.1)
        self._lock = threading.Lock()
        self._next_t = time.monotonic()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_t:
                sleep_s = self._next_t - now
                self._next_t += self.interval
            else:
                sleep_s = 0.0
                self._next_t = now + self.interval
        if sleep_s > 0.0:
            time.sleep(sleep_s)


RAW_1M_KEYS: tuple[str, ...] = (
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_base_vol",
    "trade_count",
)


def _empty_raw_1m() -> dict[str, np.ndarray]:
    return {
        "open_time_ms": np.empty(0, dtype=np.int64),
        "open": np.empty(0, dtype=np.float64),
        "high": np.empty(0, dtype=np.float64),
        "low": np.empty(0, dtype=np.float64),
        "close": np.empty(0, dtype=np.float64),
        "volume": np.empty(0, dtype=np.float64),
        "quote_volume": np.empty(0, dtype=np.float64),
        "taker_buy_base_vol": np.empty(0, dtype=np.float64),
        "trade_count": np.empty(0, dtype=np.int64),
    }


def _open_public_get_json(url: str, timeout: float = 12.0) -> Any:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ("fapi.binance.com", "api.bitget.com"):
        raise PermissionError(f"Disallowed public kline URL: {url!r}")
    headers = {"User-Agent": "orion-mesomicro-v2-meso-updater/1.0"}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_public_binance_closed_1m_np(
    bn_symbol: str,
    start_open_ms: int,
    cutoff_close_ms: int,
    limiter: PublicRateLimiter,
) -> dict[str, np.ndarray]:
    max_open_ms = int(cutoff_close_ms) - ONE_MIN_MS
    if start_open_ms > max_open_ms:
        return _empty_raw_1m()

    ts_l: list[int] = []
    o_l: list[float] = []
    h_l: list[float] = []
    l_l: list[float] = []
    c_l: list[float] = []
    v_l: list[float] = []
    qv_l: list[float] = []
    tbv_l: list[float] = []
    tc_l: list[int] = []

    cur = int(start_open_ms)
    while cur <= max_open_ms:
        qs = urllib.parse.urlencode(
            {
                "symbol": bn_symbol,
                "interval": "1m",
                "startTime": cur,
                "endTime": max_open_ms + ONE_MIN_MS - 1,
                "limit": 1500,
            }
        )
        limiter.wait()
        payload = _open_public_get_json(f"{PUBLIC_BINANCE_KLINES_URL}?{qs}", timeout=12.0)
        if not payload:
            break
        for k in payload:
            open_ms = int(k[0])
            if open_ms + ONE_MIN_MS > cutoff_close_ms:
                continue
            ts_l.append(open_ms)
            o_l.append(float(k[1]))
            h_l.append(float(k[2]))
            l_l.append(float(k[3]))
            c_l.append(float(k[4]))
            v_l.append(float(k[5]))
            qv_l.append(float(k[7]))
            tc_l.append(int(k[8]))
            tbv_l.append(float(k[9]))
        last_open = int(payload[-1][0])
        if last_open < cur:
            break
        cur = last_open + ONE_MIN_MS
        if len(payload) < 1500:
            break

    if not ts_l:
        return _empty_raw_1m()
    return {
        "open_time_ms": np.asarray(ts_l, dtype=np.int64),
        "open": np.asarray(o_l, dtype=np.float64),
        "high": np.asarray(h_l, dtype=np.float64),
        "low": np.asarray(l_l, dtype=np.float64),
        "close": np.asarray(c_l, dtype=np.float64),
        "volume": np.asarray(v_l, dtype=np.float64),
        "quote_volume": np.asarray(qv_l, dtype=np.float64),
        "taker_buy_base_vol": np.asarray(tbv_l, dtype=np.float64),
        "trade_count": np.asarray(tc_l, dtype=np.int64),
    }


def fetch_public_bitget_closed_1m_fallback_np(
    bg_symbol: str,
    start_open_ms: int,
    cutoff_close_ms: int,
    limiter: PublicRateLimiter,
) -> dict[str, np.ndarray]:
    max_open_ms = int(cutoff_close_ms) - ONE_MIN_MS
    if start_open_ms > max_open_ms:
        return _empty_raw_1m()

    ts_l: list[int] = []
    o_l: list[float] = []
    h_l: list[float] = []
    l_l: list[float] = []
    c_l: list[float] = []
    v_l: list[float] = []
    qv_l: list[float] = []
    tbv_l: list[float] = []
    tc_l: list[int] = []

    cur_end = max_open_ms + ONE_MIN_MS - 1
    while cur_end >= start_open_ms:
        qs = urllib.parse.urlencode(
            {
                "symbol": bg_symbol,
                "productType": "USDT-FUTURES",
                "granularity": "1m",
                "endTime": cur_end,
                "limit": 1000,
            }
        )
        limiter.wait()
        body = _open_public_get_json(f"{PUBLIC_BITGET_CANDLES_URL}?{qs}", timeout=12.0)
        data = body.get("data", []) if isinstance(body, dict) else []
        if not data:
            break
        for k in data:
            open_ms = int(k[0])
            if open_ms < start_open_ms or (open_ms + ONE_MIN_MS) > cutoff_close_ms:
                continue
            o, h, l, c, v, qv = (
                float(k[1]),
                float(k[2]),
                float(k[3]),
                float(k[4]),
                float(k[5]),
                float(k[6]),
            )
            rng = max(h - l, 1e-12)
            buy_frac = min(1.0, max(0.0, 0.5 + 0.38 * ((c - o) / rng)))
            ts_l.append(open_ms)
            o_l.append(o)
            h_l.append(h)
            l_l.append(l)
            c_l.append(c)
            v_l.append(v)
            qv_l.append(qv)
            tbv_l.append(v * buy_frac)
            tc_l.append(0)
        oldest_ts = int(data[0][0])
        if oldest_ts >= cur_end or len(data) < 900:
            break
        cur_end = oldest_ts - 1

    if not ts_l:
        return _empty_raw_1m()
    return {
        "open_time_ms": np.asarray(ts_l, dtype=np.int64),
        "open": np.asarray(o_l, dtype=np.float64),
        "high": np.asarray(h_l, dtype=np.float64),
        "low": np.asarray(l_l, dtype=np.float64),
        "close": np.asarray(c_l, dtype=np.float64),
        "volume": np.asarray(v_l, dtype=np.float64),
        "quote_volume": np.asarray(qv_l, dtype=np.float64),
        "taker_buy_base_vol": np.asarray(tbv_l, dtype=np.float64),
        "trade_count": np.asarray(tc_l, dtype=np.int64),
    }


def merge_clean_1m_np(chunks: list[dict[str, np.ndarray]], cutoff_close_ms: int) -> dict[str, np.ndarray]:
    valid_chunks = [ch for ch in chunks if len(ch.get("open_time_ms", ())) > 0]
    if not valid_chunks:
        return _empty_raw_1m()
    merged = {k: np.concatenate([ch[k] for ch in valid_chunks]) for k in RAW_1M_KEYS}
    ts = merged["open_time_ms"]
    mask = (
        (ts >= TS_VAL_END_MS)
        & ((ts + ONE_MIN_MS) <= int(cutoff_close_ms))
        & (merged["open"] > 0.0)
        & (merged["high"] > 0.0)
        & (merged["low"] > 0.0)
        & (merged["close"] > 0.0)
        & (merged["high"] >= merged["low"])
        & (merged["volume"] >= 0.0)
    )
    if not np.any(mask):
        return _empty_raw_1m()
    for k in RAW_1M_KEYS:
        merged[k] = merged[k][mask]
    order = np.argsort(merged["open_time_ms"], kind="mergesort")
    ts_sorted = merged["open_time_ms"][order]
    keep = np.ones(len(ts_sorted), dtype=np.bool_)
    if len(ts_sorted) > 1:
        keep[:-1] = ts_sorted[:-1] != ts_sorted[1:]
    sel = order[keep]
    return {k: np.ascontiguousarray(merged[k][sel]) for k in RAW_1M_KEYS}


class CausalMeso5mUpdaterPlayer:
    """Pure-NumPy causal 5m MesoFM v2 Step 4 updater with aggressive heap trimming (< 250 MB RSS)."""

    def __init__(
        self,
        bundle: PureNumpyShadowBundle,
        seed_npz_path: Path = DEFAULT_SEED_1M_NPZ,
        tail_dir: Path = DEFAULT_TAIL_DIR,
        kernels_dir: Path | None = None,
    ) -> None:
        assert_safe_player_path(tail_dir)
        self.bundle = bundle
        self.seed_npz_path = seed_npz_path
        self.tail_dir = tail_dir
        self.tail_dir.mkdir(parents=True, exist_ok=True)
        self.kernels_dir = kernels_dir or (PLAYER_ROOT / "kernels")
        self.limiter = PublicRateLimiter(rate_per_sec=3.5)
        self.raw_by_sym: dict[str, dict[str, np.ndarray]] = {}
        self.seed_max_open_by_sym: dict[str, int] = {}

    def _save_tail_atomic(self, sym: str, cur: dict[str, np.ndarray]) -> None:
        base_max = self.seed_max_open_by_sym.get(sym, TS_VAL_END_MS)
        ts = cur["open_time_ms"]
        mask = ts > base_max
        if not np.any(mask):
            return
        tail = {k: cur[k][mask] for k in RAW_1M_KEYS}
        out_p = self.tail_dir / f"{sym}.npz"
        tmp_p = self.tail_dir / f"{sym}.tmp.{os.getpid()}.npz"
        with tmp_p.open("wb") as fh:
            np.savez_compressed(fh, **tail)
        os.replace(tmp_p, out_p)

    def _compute_latest_packet_sync(self, sym: str, cutoff_5m_close_ms: int) -> MesoLivePacket | None:
        cur = self.raw_by_sym.get(sym)
        if cur is None or len(cur["open_time_ms"]) == 0:
            return None
        ts = cur["open_time_ms"]
        n_valid = int(np.searchsorted(ts + ONE_MIN_MS, cutoff_5m_close_ms, side="right"))
        if n_valid < 2500:
            return None
        causal_slice = {k: cur[k][:n_valid] for k in RAW_1M_KEYS}
        last_bar_close_ms = int(causal_slice["open_time_ms"][-1]) + ONE_MIN_MS
        target_5m_ms = (min(last_bar_close_ms, cutoff_5m_close_ms) // FIVE_MIN_MS) * FIVE_MIN_MS
        min_dec_ms = target_5m_ms - 2 * FIVE_MIN_MS

        t0 = time.perf_counter_ns()
        try:
            pkts = compute_symbol_5m_packets_numpy(
                meso_model=self.bundle.meso_model,
                raw_1m=causal_slice,
                entry_meta=self.bundle.universe_meta_10[sym],
                min_t_dec_ms=min_dec_ms,
                max_t_dec_ms=cutoff_5m_close_ms,
                kernels_dir=self.kernels_dir,
            )
        except RuntimeError:
            return None
        infer_ms = (time.perf_counter_ns() - t0) / 1e6

        t_dec = pkts["t_dec_ms"]
        if len(t_dec) == 0:
            return None
        idx = len(t_dec) - 1
        bar_close_ms = int(t_dec[idx])
        if bar_close_ms > cutoff_5m_close_ms:
            raise AssertionError(f"Causal violation on {sym}: {bar_close_ms} > {cutoff_5m_close_ms}")
        return MesoLivePacket(
            symbol=sym,
            bar_close_ts_ms=bar_close_ms,
            computed_at_ms=int(time.time() * 1000),
            infer_ms=round(infer_ms, 3),
            z_meso=pkts["z_meso"][idx].copy(),
            z_regime=pkts["z_regime"][idx].copy(),
            z_edge_h=pkts["z_edge_h"][idx].copy(),
            mu_h=pkts["mu_h"][idx].copy(),
            sigma_h=pkts["sigma_h"][idx].copy(),
            p_liq50_1h=pkts["p_liq50_1h"][idx].copy(),
            p_liq50_3h=pkts["p_liq50_3h"][idx].copy(),
            p_tox=pkts["p_tox"][idx].copy(),
            atr15_bps=float(pkts["atr15_bps"][idx]),
        )

    def _fetch_delta_1m(self, sym: str, start_open_ms: int, cutoff_1m_close_ms: int) -> dict[str, np.ndarray]:
        meta = self.bundle.universe_meta_10[sym]
        bn_sym = meta["binance"]["symbol"]
        bg_sym = meta["bitget"]["symbol"]
        try:
            return fetch_public_binance_closed_1m_np(bn_sym, start_open_ms, cutoff_1m_close_ms, self.limiter)
        except Exception as exc:
            print(
                f"[MESOMICRO-V2 MESO][{sym}] Binance 1m warning ({type(exc).__name__}); Bitget fallback",
                flush=True,
            )
            try:
                return fetch_public_bitget_closed_1m_fallback_np(
                    bg_sym, start_open_ms, cutoff_1m_close_ms, self.limiter
                )
            except Exception as exc2:
                print(f"[MESOMICRO-V2 MESO][{sym}] Bitget 1m fallback warning: {exc2}", flush=True)
                return _empty_raw_1m()

    def warmup_all_sync(
        self,
        target_base_syms: tuple[str, ...] = SNIPED_10,
        now_ms: int | None = None,
        fetch_network: bool = True,
    ) -> dict[str, MesoLivePacket]:
        cur_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        cutoff_1m_close_ms = (cur_ms // ONE_MIN_MS) * ONE_MIN_MS
        cutoff_5m_close_ms = (cur_ms // FIVE_MIN_MS) * FIVE_MIN_MS

        seed_z = np.load(self.seed_npz_path, allow_pickle=False) if self.seed_npz_path.exists() else None
        out: dict[str, MesoLivePacket] = {}

        for sym in target_base_syms:
            chunks: list[dict[str, np.ndarray]] = []
            if seed_z is not None and f"{sym}__open_time_ms" in seed_z.files:
                seed_sym = {k: seed_z[f"{sym}__{k}"] for k in RAW_1M_KEYS}
                chunks.append(seed_sym)
                self.seed_max_open_by_sym[sym] = (
                    int(seed_sym["open_time_ms"][-1]) if len(seed_sym["open_time_ms"]) > 0 else TS_VAL_END_MS
                )
            else:
                self.seed_max_open_by_sym[sym] = TS_VAL_END_MS

            tail_p = self.tail_dir / f"{sym}.npz"
            if tail_p.exists():
                try:
                    tz = np.load(tail_p, allow_pickle=False)
                    chunks.append({k: tz[k] for k in RAW_1M_KEYS})
                    tz.close()
                except Exception:
                    pass

            merged = merge_clean_1m_np(chunks, cutoff_1m_close_ms)
            del chunks
            if fetch_network:
                last_open = int(merged["open_time_ms"][-1]) if len(merged["open_time_ms"]) > 0 else TS_VAL_END_MS
                delta = self._fetch_delta_1m(sym, last_open + ONE_MIN_MS, cutoff_1m_close_ms)
                if len(delta["open_time_ms"]) > 0:
                    merged = merge_clean_1m_np([merged, delta], cutoff_1m_close_ms)
                    self._save_tail_atomic(sym, merged)
                del delta

            self.raw_by_sym[sym] = merged
            pkt = self._compute_latest_packet_sync(sym, cutoff_5m_close_ms)
            if pkt is not None:
                out[sym] = pkt

        if seed_z is not None:
            seed_z.close()
        trim_process_heap()
        return out

    def refresh_5m_sync(
        self,
        target_base_syms: tuple[str, ...] = SNIPED_10,
        now_ms: int | None = None,
    ) -> dict[str, MesoLivePacket]:
        cur_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        cutoff_1m_close_ms = (cur_ms // ONE_MIN_MS) * ONE_MIN_MS
        cutoff_5m_close_ms = (cur_ms // FIVE_MIN_MS) * FIVE_MIN_MS

        out: dict[str, MesoLivePacket] = {}
        for sym in target_base_syms:
            cur = self.raw_by_sym.get(sym)
            if cur is None or len(cur["open_time_ms"]) == 0:
                continue
            last_open = int(cur["open_time_ms"][-1])
            delta = self._fetch_delta_1m(sym, last_open + ONE_MIN_MS, cutoff_1m_close_ms)
            if len(delta["open_time_ms"]) > 0:
                cur = merge_clean_1m_np([cur, delta], cutoff_1m_close_ms)
                self.raw_by_sym[sym] = cur
                self._save_tail_atomic(sym, cur)
            del delta
            pkt = self._compute_latest_packet_sync(sym, cutoff_5m_close_ms)
            if pkt is not None:
                out[sym] = pkt
        trim_process_heap()
        return out


# ---------------------------------------------------------------------------
# Group A (BTC, ETH, SOL) Cross-Symbol max_concurrent = 1 Coordinator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GroupACandidate:
    base_sym: str
    aligned_z: float
    micro_edge: float


class GroupAConcurrencyCoordinator:
    """Enforces Group A (`BTC, ETH, SOL`) `max_concurrent = 1` across independent WS sessions.

    Guarantees:
      1. At most 1 Group A symbol may hold or reserve an open position at any instant.
      2. Exact close-second boundary guard: `bar_sec <= busy_until_sec` blocks same-second re-entry.
      3. Simultaneous same-second candidates sort deterministically by `(-aligned_z, -micro_edge, base_sym)`.
    """

    PENDING_TTL_SEC: float = 3.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_holders: set[str] = set()
        self.pending_holder: tuple[str, float] | None = None  # (base_sym, reserved_mono)
        self.busy_until_sec: int = -1
        self.peak_concurrent: int = 0
        self._same_sec_intents: dict[str, tuple[int, float, float]] = {}

    def _prune_expired_pending_locked(self, now_mono: float) -> None:
        if self.pending_holder is not None:
            sym, ts_m = self.pending_holder
            if sym in self.active_holders or (now_mono - ts_m) > self.PENDING_TTL_SEC:
                self.pending_holder = None

    def current_open_count(self, now_mono: float | None = None) -> int:
        with self._lock:
            if now_mono is not None:
                self._prune_expired_pending_locked(now_mono)
            occupied = set(self.active_holders)
            if self.pending_holder is not None:
                occupied.add(self.pending_holder[0])
            return len(occupied)

    def active_symbol(self, now_mono: float | None = None) -> str | None:
        with self._lock:
            if now_mono is not None:
                self._prune_expired_pending_locked(now_mono)
            if self.active_holders:
                return sorted(self.active_holders)[0]
            if self.pending_holder is not None:
                return self.pending_holder[0]
            return None

    def register_candidate_intent(
        self,
        base_sym: str,
        bar_sec: int,
        aligned_z: float,
        micro_edge: float,
    ) -> None:
        if base_sym not in GROUP_A_SYMS:
            return
        with self._lock:
            self._same_sec_intents[base_sym] = (int(bar_sec), float(aligned_z), float(micro_edge))

    def clear_candidate_intent(self, base_sym: str) -> None:
        if base_sym not in GROUP_A_SYMS:
            return
        with self._lock:
            self._same_sec_intents.pop(base_sym, None)

    @staticmethod
    def rank_key(aligned_z: float, micro_edge: float, base_sym: str) -> tuple[float, float, str]:
        return (-float(aligned_z), -float(micro_edge), str(base_sym))

    def select_simultaneous_winner(
        self,
        candidates: list[GroupACandidate],
        bar_sec: int,
        now_mono: float = 0.0,
    ) -> tuple[str | None, dict[str, str]]:
        """Deterministic batch tie-breaker for simultaneous Group A triggers at `bar_sec`."""
        decisions: dict[str, str] = {}
        grp_a = [c for c in candidates if c.base_sym in GROUP_A_SYMS]
        if not grp_a:
            return None, decisions
        ordered = sorted(grp_a, key=lambda c: self.rank_key(c.aligned_z, c.micro_edge, c.base_sym))
        with self._lock:
            self._prune_expired_pending_locked(now_mono)
            occupied = set(self.active_holders)
            if self.pending_holder is not None:
                occupied.add(self.pending_holder[0])
            if occupied or int(bar_sec) <= self.busy_until_sec:
                for c in ordered:
                    decisions[c.base_sym] = "SKIP:GROUP_A_MAX1_BUSY"
                return None, decisions
            winner = ordered[0]
            self.pending_holder = (winner.base_sym, float(now_mono))
            cur_n = len(self.active_holders | {winner.base_sym})
            self.peak_concurrent = max(self.peak_concurrent, cur_n)
            decisions[winner.base_sym] = "PASS:GROUP_A_SLOT_ACQUIRED"
            for loser in ordered[1:]:
                decisions[loser.base_sym] = "SKIP:GROUP_A_MAX1_BUSY"
            return winner.base_sym, decisions

    def try_acquire(
        self,
        base_sym: str,
        *,
        bar_sec: int,
        aligned_z: float,
        micro_edge: float,
        now_mono: float,
    ) -> tuple[bool, str]:
        if base_sym not in GROUP_A_SYMS:
            return True, "PASS:NON_GROUP_A"
        with self._lock:
            self._prune_expired_pending_locked(now_mono)
            occupied = set(self.active_holders)
            if self.pending_holder is not None:
                occupied.add(self.pending_holder[0])
            if base_sym in occupied:
                return True, "PASS:GROUP_A_ALREADY_HOLDER"
            if occupied:
                holder = sorted(occupied)[0]
                return False, f"SKIP:GROUP_A_MAX1_BUSY(holder={holder})"
            if int(bar_sec) <= self.busy_until_sec:
                return False, f"SKIP:GROUP_A_MAX1_BUSY(boundary_sec={self.busy_until_sec})"

            # Check if another Group A symbol already registered a superior candidate at this exact bar_sec
            my_key = self.rank_key(aligned_z, micro_edge, base_sym)
            for other_sym, (o_sec, o_z, o_m) in self._same_sec_intents.items():
                if other_sym != base_sym and o_sec == int(bar_sec):
                    if self.rank_key(o_z, o_m, other_sym) < my_key:
                        return False, f"SKIP:GROUP_A_MAX1_TIEBREAK_YIELD(to={other_sym})"

            self.pending_holder = (base_sym, float(now_mono))
            cur_n = len(self.active_holders | {base_sym})
            self.peak_concurrent = max(self.peak_concurrent, cur_n)
            return True, "PASS:GROUP_A_SLOT_ACQUIRED"

    def sync_observation(
        self,
        base_sym: str,
        *,
        is_open: bool,
        bar_sec: int,
        now_mono: float,
    ) -> None:
        if base_sym not in GROUP_A_SYMS:
            return
        with self._lock:
            self._prune_expired_pending_locked(now_mono)
            if is_open:
                self.active_holders.add(base_sym)
                if self.pending_holder is not None and self.pending_holder[0] == base_sym:
                    self.pending_holder = None
                self.peak_concurrent = max(self.peak_concurrent, len(self.active_holders))
            else:
                if base_sym in self.active_holders:
                    self.active_holders.discard(base_sym)
                    self.busy_until_sec = max(self.busy_until_sec, int(bar_sec))

    def release_on_exit(self, base_sym: str, exit_sec: int) -> None:
        if base_sym not in GROUP_A_SYMS:
            return
        with self._lock:
            was_held = base_sym in self.active_holders or (
                self.pending_holder is not None and self.pending_holder[0] == base_sym
            )
            self.active_holders.discard(base_sym)
            if self.pending_holder is not None and self.pending_holder[0] == base_sym:
                self.pending_holder = None
            if was_held:
                self.busy_until_sec = max(self.busy_until_sec, int(exit_sec))
            self._same_sec_intents.pop(base_sym, None)

    def rollback_rejected_open(self, base_sym: str) -> None:
        if base_sym not in GROUP_A_SYMS:
            return
        with self._lock:
            if self.pending_holder is not None and self.pending_holder[0] == base_sym:
                self.pending_holder = None
            self._same_sec_intents.pop(base_sym, None)


# ---------------------------------------------------------------------------
# Dual-Track Entry Gate Evaluator (Exact Frozen Arm 5 & Arm 2 Rules)
# ---------------------------------------------------------------------------

def evaluate_dual_track_entry_gate(
    track: str,
    *,
    side0: int,
    bid0: float,
    ask0: float,
    probs0: np.ndarray,
    h2_0: np.ndarray,
    fee_bp: float,
    meso_pkt: MesoLivePacket | None,
    now_ms: int,
    bundle: PureNumpyShadowBundle,
    max_staleness_ms: int = MAX_MESO_STALENESS_MS,
) -> tuple[bool, str, float, dict[str, float | None]]:
    """Evaluate frozen Arm 5 (Crypto) or Arm 2 (RWA) entry permission."""
    diag: dict[str, float | None] = {
        "meso_age_sec": None,
        "z_edge_60m": None,
        "z_edge_180m": None,
        "z_edge_blend": None,
        "sigma_60m_bps": None,
        "sigma_180m_bps": None,
        "p_liq50_1h_dir": None,
        "p_tox_dir": None,
        "atr15_bps": None,
        "ridge_v_usdt": None,
    }
    if meso_pkt is None:
        return False, "BLOCK:MESO_MISSING", -1e9, diag

    age_ms = meso_pkt.age_ms(now_ms)
    diag["meso_age_sec"] = round(age_ms / 1000.0, 3)
    if age_ms < 0:
        return False, "BLOCK:MESO_FUTURE_CAUSAL_GUARD", -1e9, diag

    ze = meso_pkt.z_edge_h
    sg = meso_pkt.sigma_h
    p_liq_dir, p_tox_dir = directional_risk_from_packets(meso_pkt.p_liq50_1h, meso_pkt.p_tox, side0)
    z_blend = compute_meso_z_edge_scalar(ze, "60m_180m_blend")
    aligned_z = float(side0) * float(z_blend)

    mid0 = 0.5 * (bid0 + ask0)
    sp0 = (ask0 - bid0) / max(mid0, 1e-9) * 1e4 if (bid0 > 0.0 and ask0 >= bid0) else 0.0
    meso8_0 = build_meso8_summary_vector(ze, sg, meso_pkt.p_liq50_1h, meso_pkt.p_tox, float(side0))
    ridge_v = bundle.ridge_scorer.predict_one(h2_0, side0, probs0, fee_bp, sp0, meso8_0)

    diag.update(
        {
            "z_edge_60m": float(ze[2]),
            "z_edge_180m": float(ze[3]),
            "z_edge_blend": float(z_blend),
            "sigma_60m_bps": float(sg[2]),
            "sigma_180m_bps": float(sg[3]),
            "p_liq50_1h_dir": float(p_liq_dir),
            "p_tox_dir": float(p_tox_dir),
            "atr15_bps": float(meso_pkt.atr15_bps),
            "ridge_v_usdt": float(ridge_v),
        }
    )

    if age_ms > int(max_staleness_ms):
        return False, f"BLOCK:MESO_STALE_GT_10M({age_ms / 1000.0:.0f}s)", aligned_z, diag

    if track == TRACK_ARM5_HIGH_RR:
        c5 = bundle.high_rr_cfg
        if p_liq_dir > c5.tau_liq:
            return False, f"BLOCK:LIQ50({p_liq_dir:.3f}>{c5.tau_liq:.2f})", aligned_z, diag
        if p_tox_dir > c5.tau_tox:
            return False, f"BLOCK:TOX({p_tox_dir:.3f}>{c5.tau_tox:.2f})", aligned_z, diag
        if aligned_z < c5.z_min:
            return False, f"BLOCK:ALIGN({aligned_z:+.4f}<{c5.z_min:+.3f})", aligned_z, diag
        if c5.ridge_tau is not None and ridge_v < float(c5.ridge_tau):
            return False, f"BLOCK:RIDGE({ridge_v:+.4f}<{float(c5.ridge_tau):+.2f})", aligned_z, diag
        return True, f"PASS:ARM5_HIGH_RR(align={aligned_z:+.4f},v={ridge_v:+.3f})", aligned_z, diag

    if track == TRACK_ARM2_HARD_MODE2:
        g2 = bundle.arm2_gate_cfg
        if p_liq_dir > g2.tau_liq:
            return False, f"BLOCK:LIQ50({p_liq_dir:.3f}>{g2.tau_liq:.2f})", aligned_z, diag
        if p_tox_dir > g2.tau_tox:
            return False, f"BLOCK:TOX({p_tox_dir:.3f}>{g2.tau_tox:.2f})", aligned_z, diag
        if aligned_z < g2.tau_align:
            return False, f"BLOCK:ALIGN({aligned_z:+.4f}<{g2.tau_align:+.3f})", aligned_z, diag
        if ridge_v < bundle.ridge_scorer.tau_v_usdt:
            return False, f"BLOCK:RIDGE({ridge_v:+.4f}<{bundle.ridge_scorer.tau_v_usdt:+.2f})", aligned_z, diag
        return True, f"PASS:ARM2_HARD_MODE2(align={aligned_z:+.4f},v={ridge_v:+.3f})", aligned_z, diag

    raise ValueError(f"Unknown track={track!r}")


# ---------------------------------------------------------------------------
# SDK Bar -> Pure-NumPy 13-Col Matrix Conversion
# ---------------------------------------------------------------------------

_ISO_EPOCH_CACHE: dict[str, float] = {}


def _iso_to_epoch(raw: Any) -> float | None:
    if not raw:
        return None
    text = str(raw).strip()
    cached = _ISO_EPOCH_CACHE.get(text)
    if cached is not None:
        return cached
    try:
        norm = (text[:-1] + "+00:00") if text.endswith("Z") else text
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ep = dt.timestamp()
        if len(_ISO_EPOCH_CACHE) > 2048:
            _ISO_EPOCH_CACHE.clear()
        _ISO_EPOCH_CACHE[text] = ep
        return ep
    except Exception:
        return None


def sdk_bars_to_matrix(
    bars: list[sdk.Bar],
    subsec_extremes: dict[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    m = len(bars)
    mat = np.empty((m, BAR_NUM_COLS), dtype=np.float64)
    for i, b in enumerate(bars):
        ts_ep = _iso_to_epoch(b.timestamp)
        sec = float(int(ts_ep)) if ts_ep is not None else float(i)
        bid = float(b.bid) if (b.bid is not None and b.bid > 0.0) else 0.0
        ask = float(b.ask) if (b.ask is not None and b.ask >= bid > 0.0) else 0.0
        bsz = float(b.bid_qty) if (b.bid_qty is not None and b.bid_qty >= 0.0) else 0.0
        asz = float(b.ask_qty) if (b.ask_qty is not None and b.ask_qty >= 0.0) else 0.0
        min_bid = bid
        max_ask = ask
        if subsec_extremes and b.timestamp in subsec_extremes:
            eb, ea = subsec_extremes[b.timestamp]
            if eb > 0.0:
                min_bid = min(min_bid, eb) if min_bid > 0.0 else eb
            if ea > 0.0:
                max_ask = max(max_ask, ea) if max_ask > 0.0 else ea
        mat[i, 0] = sec
        mat[i, 1] = float(b.open)
        mat[i, 2] = float(b.high)
        mat[i, 3] = float(b.low)
        mat[i, 4] = float(b.close)
        mat[i, 5] = float(b.volume)
        mat[i, 6] = float(b.flow)
        mat[i, 7] = bid
        mat[i, 8] = ask
        mat[i, 9] = bsz
        mat[i, 10] = asz
        mat[i, 11] = min_bid
        mat[i, 12] = max_ask
    return mat


# ---------------------------------------------------------------------------
# Dual-Track Per-Symbol Strategy State Machine (MESOMICRO-V2-<SYM>)
# ---------------------------------------------------------------------------

@dataclass
class DualTrackPositionState:
    track: str
    side: str
    side_int: int
    round_id: str
    entry_mono: float
    entry_wall_sec: int
    entry_spread_bps: float
    entry_atr15_bps: float
    entry_z_meso: float | None
    entry_ridge_v: float | None
    entry_diag: dict[str, float | None]
    stacks: int = 1
    max_stacks: int = 1
    hold_elapsed_sec: float = 0.0
    # Arm 5 thresholds & watermarks (in bps of active position notional)
    sl_bps: float = 22.0
    act_bps: float = 50.0
    trail_dist_bps: float = 22.0
    be_floor_bp: float = 2.0
    stall_sec: int = 120
    stall_loss_bp: float = 6.0
    stall_mfe_cap_bp: float = 5.0
    max_hold_sec: int = 1800
    trail_armed: bool = False
    stop_floor_bp: float = -22.0
    hwm_pos_net_bp: float = 0.0
    raw_peak_net_bp: float = 0.0
    mae_pos_net_bp: float = 0.0
    last_pos_net_bp: float = 0.0
    # Arm 2 180s lifecycle watermarks (100x-equivalent ROE % scale for LC16)
    hard_sl_roe_100x_pct: float | None = None
    mfe_roe_100x: float = 0.0
    mae_roe_100x: float = 0.0
    last_q_eval_bar_ts: str = ""
    last_q_values: list[float] = field(default_factory=list)
    last_renew_mono: float = 0.0


def build_live_arm2_lc16(
    *,
    side_int: int,
    u_roe_100x_pct: float,
    mfe_roe_100x_pct: float,
    mae_roe_100x_pct: float,
    remaining_sec: float,
    hold_elapsed_sec: float,
    stacks: int,
    fee_bp: float,
    fee_group: str = "C",
    curr_spread_bp: float,
    entry_spread_bp: float,
    t_max_sec: float = float(T_MAX_V2_SEC),
) -> np.ndarray:
    """Build exact 16-dim lifecycle state vector matching LifecycleQSocketV2 training distribution.

    Preserves true fee-group one-hot (`lc16[10:13] = [is_a, is_b, is_c]`) and computes `rem_frac`
    from the live SNIPED Arena 60s countdown `remaining_sec / 180.0 <= 0.333` for 1x positions.
    """
    side_val = 1.0 if side_int >= 0 else -1.0
    u_roe = min(max(u_roe_100x_pct / 100.0, -1.2), 2.0)
    mfe_roe = min(max(max(0.0, mfe_roe_100x_pct, u_roe_100x_pct) / 100.0, 0.0), 2.0)
    mae_roe = min(max(min(0.0, mae_roe_100x_pct, u_roe_100x_pct) / 100.0, -1.2), 0.0)
    mfe_dd = min(max(max(0.0, mfe_roe - u_roe), 0.0), 2.0)
    rem_frac = min(max(float(remaining_sec) / max(float(t_max_sec), 1.0), 0.0), 1.0)
    stk_norm = min(max(float(max(1, stacks)) / 5.0, 0.2), 1.0)
    rt_fee_norm = min(max((2.0 * float(fee_bp)) / 4.0, 0.0), 2.5)
    curr_sp_norm = min(max(float(curr_spread_bp) / 5.0, 0.0), 2.5)
    entry_sp_norm = min(max(float(entry_spread_bp) / 5.0, 0.0), 2.5)
    grp = str(fee_group).strip().upper()
    is_a = 1.0 if grp == "A" else 0.0
    is_b = 1.0 if grp == "B" else 0.0
    is_c = 1.0 if grp == "C" else 0.0
    elapsed_frac = min(max(float(hold_elapsed_sec) / max(float(t_max_sec), 1.0), 0.0), 2.0)
    post_120s_decay = min(max(max(0.0, float(hold_elapsed_sec) - 110.0) / 70.0, 0.0), 1.5)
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


class MesoMicroV2Strategy(sdk.SnipedStrategy):
    """Dual-track pure-NumPy SNIPED Arena strategy (`MESOMICRO-V2-<SYM>`)."""

    actor_name = ACTOR_PREFIX

    def __init__(
        self,
        symbol: str,
        *,
        bundle: PureNumpyShadowBundle,
        meso_store: MesoStateStore,
        group_a_coord: GroupAConcurrencyCoordinator,
        clock_mono: Callable[[], float] = time.monotonic,
        clock_wall: Callable[[], float] = time.time,
        min_warmup_bars: int = 65,
    ) -> None:
        super().__init__()
        self.symbol = normalize_sniped_pair(symbol)
        self.base_sym = base_sym_from_pair(self.symbol)
        self.actor_name = f"{ACTOR_PREFIX}-{self.base_sym}"
        self.track = resolve_symbol_track(self.symbol)
        self.track_hud_code = TRACK_HUD_CODE[self.track]
        self.fee_group, self.fee_bp = resolve_fee_group_and_bp(self.base_sym)
        self.rt_fee_bp = 2.0 * self.fee_bp

        self.bundle = bundle
        self.meso_store = meso_store
        self.group_a_coord = group_a_coord
        self._clock_mono = clock_mono
        self._clock_wall = clock_wall
        self.min_warmup_bars = max(65, int(min_warmup_bars))

        self.p_th = float(bundle.micro_model.p_th_base)
        self.margin = float(bundle.micro_model.margin_base)
        self.directional_bias = "BOTH"
        self.max_vol_bps = MAX_VOL_15S_BPS
        self.auto_next_round = True
        self.policy_version = CLIENT_POLICY_VERSION

        self._tick_n = 0
        self.subsec_extremes: dict[str, tuple[float, float]] = {}
        self._cached_eval_key: tuple[Any, ...] | None = None
        self._cached_micro_ev: dict[str, Any] | None = None

        self.last_p_hold: float = 0.0
        self.last_p_long: float = 0.0
        self.last_p_short: float = 0.0
        self.last_probs: list[float] = [0.0, 0.0, 0.0]
        self.last_logits: list[float] = [0.0, 0.0, 0.0]
        self.last_bbo_live: bool = False
        self.last_spread_bps: float = 0.0
        self.last_z_meso: float | None = None
        self.last_ridge_v: float | None = None
        self.last_meso_fresh: bool = False
        self.last_meso_age_sec: float | None = None
        self.last_infer_ms: float = 0.0
        self.last_gate_reason: str = "INIT"

        self.position_state: DualTrackPositionState | None = None
        self.cooldown_until_wall: float = 0.0
        self.same_dir_cooldown_until_wall: dict[str, float] = {"LONG": 0.0, "SHORT": 0.0}
        self._pending_open_side: str | None = None

        self.last_exit_tag: str | None = None
        self.last_exit_reason: str = ""
        self.last_exit_action: str = ""
        self.last_exit_side: str = ""
        self.last_exit_round_id: str = ""
        self.last_exit_mono: float = 0.0

        # Push z_meso, ridge_v, and track mode to SNIPED Arena HUD (overlay=False)
        self.register_indicator(
            "z_meso",
            self._ind_z_meso,
            color="#38bdf8",
            overlay=False,
        )
        self.register_indicator(
            "ridge_v",
            self._ind_ridge_v,
            color="#a78bfa",
            overlay=False,
        )
        self.register_indicator(
            "track",
            self._ind_track,
            color="#22c55e",
            overlay=False,
        )

    def _now_mono(self) -> float:
        return float(self._clock_mono())

    def _now_wall(self) -> float:
        return float(self._clock_wall())

    # ------------------------------------------------------------------
    # HUD Indicator Hooks (`overlay=False`)
    # ------------------------------------------------------------------

    def _refresh_signal_cache(self, bars: list[sdk.Bar]) -> dict[str, Any] | None:
        now_wall = self._now_wall()
        now_ms = int(now_wall * 1000)
        mpkt = self.meso_store.get(self.base_sym)
        if mpkt is not None:
            age_ms = mpkt.age_ms(now_ms)
            self.last_meso_age_sec = round(age_ms / 1000.0, 2)
            self.last_meso_fresh = mpkt.is_fresh(now_ms, MAX_MESO_STALENESS_MS)
            self.last_z_meso = compute_meso_z_edge_scalar(mpkt.z_edge_h, "60m_180m_blend")
        else:
            self.last_meso_age_sec = None
            self.last_meso_fresh = False
            self.last_z_meso = None

        if len(bars) < 65:
            self._cached_micro_ev = None
            self.last_probs = [0.0, 0.0, 0.0]
            self.last_logits = [0.0, 0.0, 0.0]
            self.last_p_hold = self.last_p_long = self.last_p_short = 0.0
            self.last_ridge_v = None
            return None

        last = bars[-1]
        key = (len(bars), last.timestamp, last.close, last.high, last.low, last.volume, last.bid, last.ask)
        if key == self._cached_eval_key and self._cached_micro_ev is not None:
            ev = self._cached_micro_ev
        else:
            t0 = time.perf_counter_ns()
            mat = sdk_bars_to_matrix(bars, self.subsec_extremes)
            ev = infer_micro_1hz_numpy(self.bundle.micro_model, mat)
            self.last_infer_ms = round((time.perf_counter_ns() - t0) / 1e6, 4)
            self._cached_eval_key = key
            self._cached_micro_ev = ev

        if ev is None:
            self.last_ridge_v = None
            return None

        probs = ev["probs"]
        logits = ev["logits"]
        h2_t = ev["h2_penult"]
        self.last_p_hold = float(probs[0])
        self.last_p_long = float(probs[1])
        self.last_p_short = float(probs[2])
        self.last_probs = [self.last_p_hold, self.last_p_long, self.last_p_short]
        self.last_logits = [float(logits[0]), float(logits[1]), float(logits[2])]
        bid_t = float(ev["bid"])
        ask_t = float(ev["ask"])
        self.last_bbo_live = bool(bid_t > 0.0 and ask_t >= bid_t)
        self.last_spread_bps = float(ev["spread_bps"])

        if mpkt is not None:
            if self.position_state is not None:
                ref_side = self.position_state.side_int
            else:
                ref_side = 1 if self.last_p_long >= self.last_p_short else -1
            meso8 = build_meso8_summary_vector(
                mpkt.z_edge_h, mpkt.sigma_h, mpkt.p_liq50_1h, mpkt.p_tox, float(ref_side)
            )
            self.last_ridge_v = float(
                self.bundle.ridge_scorer.predict_one(
                    h2_t, ref_side, probs, self.fee_bp, self.last_spread_bps, meso8
                )
            )
        else:
            self.last_ridge_v = None
        return ev

    def _ind_z_meso(self, bars: list[sdk.Bar]) -> float | None:
        self._refresh_signal_cache(bars)
        if self.last_z_meso is None or not math.isfinite(self.last_z_meso):
            return None
        return round(float(self.last_z_meso), 5)

    def _ind_ridge_v(self, bars: list[sdk.Bar]) -> float | None:
        self._refresh_signal_cache(bars)
        if self.last_ridge_v is None or not math.isfinite(self.last_ridge_v):
            return None
        return round(float(self.last_ridge_v), 4)

    def _ind_track(self, _bars: list[sdk.Bar]) -> float:
        return float(self.track_hud_code)

    # ------------------------------------------------------------------
    # Policy & Action ACK Hooks
    # ------------------------------------------------------------------

    def on_policy(self, policy: dict[str, Any]) -> None:
        if not policy:
            return
        self.policy_version = max(CLIENT_POLICY_VERSION, int(policy.get("policy_version") or 0))
        self.directional_bias = str(policy.get("directional_bias", "BOTH")).upper()
        self.auto_next_round = bool(policy.get("auto_next_round", True))
        # Keep frozen entry thresholds (`p_th_base`, `margin_base`, Arm 5 / Arm 2 gates) locked!
        print(
            f"[{self.actor_name}] POLICY SYNC v{self.policy_version} track={self.track} "
            f"bias={self.directional_bias} auto_next_round={self.auto_next_round} "
            f"(frozen dual-track model gates locked)",
            flush=True,
        )

    def on_act_result(self, msg: dict[str, Any]) -> None:
        ok = bool(msg.get("ok"))
        act = str(msg.get("action") or "").upper()
        if not ok:
            if act == "EXTEND" and self.position_state is not None:
                self.position_state.last_renew_mono = 0.0
            elif act in ("LONG", "SHORT"):
                if self._pending_open_side is not None:
                    self._pending_open_side = None
                    self.position_state = None
                    self.group_a_coord.rollback_rejected_open(self.base_sym)
                elif self.position_state is not None:
                    self.position_state.last_renew_mono = 0.0
            return
        if self._pending_open_side is not None and act in ("LONG", "SHORT"):
            self._pending_open_side = None

    # ------------------------------------------------------------------
    # Telemetry Snapshots for SQLite WAL Recorder & Heartbeat
    # ------------------------------------------------------------------

    def position_state_snapshot(self) -> dict[str, Any] | None:
        st = self.position_state
        if st is None:
            return None
        return {
            "track": st.track,
            "side": st.side,
            "round_id": st.round_id,
            "stacks": st.stacks,
            "max_stacks": st.max_stacks,
            "hold_elapsed_sec": round(st.hold_elapsed_sec, 3),
            "pos_net_bp": round(st.last_pos_net_bp, 3),
            "hwm_pos_net_bp": round(st.hwm_pos_net_bp, 3),
            "raw_peak_net_bp": round(st.raw_peak_net_bp, 3),
            "mae_pos_net_bp": round(st.mae_pos_net_bp, 3),
            "trail_armed": st.trail_armed,
            "stop_floor_bp": round(st.stop_floor_bp, 3),
            "sl_bps": round(st.sl_bps, 3),
            "hard_sl_roe_100x_pct": st.hard_sl_roe_100x_pct,
            "last_q_values": [round(float(x), 5) for x in st.last_q_values],
            "entry_diag": st.entry_diag,
        }

    def feature_snapshot(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "track_hud_code": self.track_hud_code,
            "p_hold": round(self.last_p_hold, 6),
            "p_long": round(self.last_p_long, 6),
            "p_short": round(self.last_p_short, 6),
            "p_th": round(self.p_th, 6),
            "margin": round(self.margin, 6),
            "bbo_live": self.last_bbo_live,
            "spread_bps": round(self.last_spread_bps, 3),
            "z_meso": round(self.last_z_meso, 6) if self.last_z_meso is not None else None,
            "ridge_v": round(self.last_ridge_v, 6) if self.last_ridge_v is not None else None,
            "meso_fresh": self.last_meso_fresh,
            "meso_age_sec": self.last_meso_age_sec,
            "gate_reason": self.last_gate_reason,
            "policy_version": self.policy_version,
            "position_state": self.position_state_snapshot(),
        }

    def logits_snapshot(self) -> dict[str, Any]:
        return {
            "logits": [round(float(x), 6) for x in self.last_logits],
            "probs": [round(float(x), 6) for x in self.last_probs],
            "p_th": round(self.p_th, 6),
            "z_meso": round(self.last_z_meso, 6) if self.last_z_meso is not None else None,
            "ridge_v": round(self.last_ridge_v, 6) if self.last_ridge_v is not None else None,
            "track": self.track,
        }

    # ------------------------------------------------------------------
    # Position Lifecycle Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _remaining_seconds(ctx: sdk.TickContext) -> float:
        raw = ctx.round_summary.get("remaining_seconds")
        if raw is None:
            raw = ctx.round_summary.get("duration_seconds", 60.0)
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 60.0

    def _begin_position_state(
        self,
        *,
        ctx: sdk.TickContext,
        side: str,
        side_int: int,
        spread_bps: float,
        atr15_bps: float,
        diag: dict[str, float | None],
        init_pos_net_bp: float,
        now_mono: float,
        now_wall_sec: int,
    ) -> DualTrackPositionState:
        rid = str(ctx.round_summary.get("round_id") or "")
        _eff_atr, sl_bps, act_bps, trail_dist_bps = resolve_trade_exit_thresholds_bps(
            atr15_bps, self.rt_fee_bp, self.bundle.high_rr_cfg
        )
        c5 = self.bundle.high_rr_cfg
        hard_sl_arm2 = compute_physical_sl_roe_cap_pct(
            atr15_bps, self.bundle.arm2_gate_cfg.sl_cap_mode
        )
        u_roe0 = init_pos_net_bp + self.fee_bp
        st = DualTrackPositionState(
            track=self.track,
            side=side,
            side_int=side_int,
            round_id=rid,
            entry_mono=now_mono,
            entry_wall_sec=int(now_wall_sec),
            entry_spread_bps=float(spread_bps),
            entry_atr15_bps=float(atr15_bps),
            entry_z_meso=diag.get("z_edge_blend"),
            entry_ridge_v=diag.get("ridge_v_usdt"),
            entry_diag=dict(diag),
            stacks=max(1, int(ctx.stacks or 1)),
            max_stacks=max(1, int(ctx.stacks or 1)),
            hold_elapsed_sec=0.0,
            sl_bps=sl_bps,
            act_bps=act_bps,
            trail_dist_bps=trail_dist_bps,
            be_floor_bp=float(c5.be_floor_bp),
            stall_sec=int(c5.stall_sec),
            stall_loss_bp=float(c5.stall_loss_bp),
            stall_mfe_cap_bp=float(c5.stall_mfe_cap_bp),
            max_hold_sec=int(c5.max_hold_sec),
            trail_armed=False,
            stop_floor_bp=-sl_bps,
            hwm_pos_net_bp=max(0.0, float(init_pos_net_bp)),
            raw_peak_net_bp=max(0.0, float(init_pos_net_bp)),
            mae_pos_net_bp=min(0.0, float(init_pos_net_bp)),
            last_pos_net_bp=float(init_pos_net_bp),
            hard_sl_roe_100x_pct=hard_sl_arm2,
            mfe_roe_100x=max(0.0, u_roe0),
            mae_roe_100x=min(0.0, u_roe0),
        )
        self.position_state = st
        return st

    def _arm_same_dir_loss_cooldown(self, side: str, exit_wall: float) -> None:
        s_up = str(side).strip().upper()
        if s_up not in ("LONG", "SHORT"):
            return
        next_1m_wall = float(((int(exit_wall) // 60) + 1) * 60)
        unblock_wall = max(float(exit_wall) + LOSS_SAME_DIR_COOLDOWN_SEC, next_1m_wall)
        self.same_dir_cooldown_until_wall[s_up] = max(
            self.same_dir_cooldown_until_wall.get(s_up, 0.0),
            unblock_wall,
        )

    def _close_and_cleanup_local_state(
        self,
        exit_wall_sec: int,
        *,
        exit_wall: float | None = None,
        ctx: sdk.TickContext | None = None,
    ) -> None:
        eff_wall = float(exit_wall_sec) if exit_wall is None else float(exit_wall)
        if (
            ctx is not None
            and ctx.status == "RUNNING"
            and 0.0 < float(ctx.seconds_since_last_close) < 3600.0
        ):
            eff_wall = eff_wall - float(ctx.seconds_since_last_close)
        st = self.position_state
        if st is not None:
            is_loss = st.last_pos_net_bp < 0.0
            if ctx is not None:
                raw_net = ctx.round_summary.get("net_pnl")
                if ctx.status == "LOSS" or (raw_net is not None and float(raw_net) < 0.0):
                    is_loss = True
            if is_loss:
                self._arm_same_dir_loss_cooldown(st.side, eff_wall)
        if st is not None or self._pending_open_side is not None:
            self.position_state = None
            self._pending_open_side = None
            self.cooldown_until_wall = eff_wall + COOLDOWN_AFTER_EXIT_SEC
            self.group_a_coord.release_on_exit(self.base_sym, int(eff_wall))

    def _emit_exit(
        self,
        ctx: sdk.TickContext,
        action: str,
        confidence: float,
        tag: str,
        detail: str,
        *,
        pos_net_bp: float | None = None,
    ) -> sdk.ActionDecision:
        reason = f"{tag} {detail}".strip()
        now_m = self._now_mono()
        now_w = self._now_wall()
        if str(action).upper() == "CLOSE":
            eff_net_bp = (
                pos_net_bp
                if pos_net_bp is not None
                else (self.position_state.last_pos_net_bp if self.position_state is not None else 0.0)
            )
            if eff_net_bp < 0.0:
                self._arm_same_dir_loss_cooldown(str(ctx.side), now_w)
        self.last_exit_tag = tag
        self.last_exit_reason = reason
        self.last_exit_action = action
        self.last_exit_side = str(ctx.side)
        self.last_exit_round_id = str(ctx.round_summary.get("round_id") or "")
        self.last_exit_mono = now_m
        print(f"[{self.actor_name}] EXIT {tag} action={action} {detail}", flush=True)
        return sdk.ActionDecision(action, confidence=min(0.99, max(0.50, confidence)), reason=reason[:110])

    def consume_exit_tag(
        self,
        round_id: str,
        side: str,
        max_age: float = 30.0,
    ) -> tuple[str | None, str, str]:
        if not self.last_exit_tag:
            return None, "", ""
        rid_ok = (
            not round_id
            or not self.last_exit_round_id
            or round_id == self.last_exit_round_id
        )
        side_ok = side == self.last_exit_side
        fresh = (self._now_mono() - self.last_exit_mono) <= max_age
        if not (rid_ok and side_ok and fresh):
            return None, "", ""
        tag = self.last_exit_tag
        act = self.last_exit_action
        reason = self.last_exit_reason
        self.last_exit_tag = None
        self.last_exit_reason = ""
        self.last_exit_action = ""
        self.last_exit_side = ""
        self.last_exit_round_id = ""
        self.last_exit_mono = 0.0
        return tag, act, reason

    # ------------------------------------------------------------------
    # Main Tick Handler: Settled Flow -> Active Lifecycle -> Entry Gate
    # ------------------------------------------------------------------

    def on_tick(self, ctx: sdk.TickContext) -> sdk.ActionDecision | None:
        self._tick_n += 1
        now_mono = self._now_mono()
        now_wall = self._now_wall()
        now_sec = int(now_wall)
        now_ms = int(now_wall * 1000)

        # 1. Settled round -> release slot, enforce cooldown, auto-advance NEXT_ROUND
        if ctx.status in ("WIN", "LOSS"):
            self._close_and_cleanup_local_state(now_sec, exit_wall=now_wall, ctx=ctx)
            if self.auto_next_round:
                return sdk.ActionDecision(
                    "NEXT_ROUND",
                    confidence=1.0,
                    reason="auto-advance settled round",
                )
            return None

        is_open = ctx.side in ("LONG", "SHORT")
        self.group_a_coord.sync_observation(
            self.base_sym,
            is_open=is_open,
            bar_sec=now_sec,
            now_mono=now_mono,
        )
        if not is_open and self.position_state is not None and self._pending_open_side is None:
            self._close_and_cleanup_local_state(now_sec, exit_wall=now_wall, ctx=ctx)

        ev = self._refresh_signal_cache(ctx.bars)
        mpkt = self.meso_store.get(self.base_sym)
        meso_fresh = bool(mpkt is not None and mpkt.is_fresh(now_ms, MAX_MESO_STALENESS_MS))
        z_blend = (
            compute_meso_z_edge_scalar(mpkt.z_edge_h, "60m_180m_blend")
            if mpkt is not None
            else 0.0
        )

        # 2. Open Position Management (Arm 5 Crypto vs Arm 2 RWA)
        if is_open:
            self._pending_open_side = None
            self.group_a_coord.clear_candidate_intent(self.base_sym)
            return self._manage_open_position(
                ctx=ctx,
                ev=ev,
                mpkt=mpkt,
                meso_fresh=meso_fresh,
                z_blend=z_blend,
                now_mono=now_mono,
                now_sec=now_sec,
            )

        # 3. Flat State: Cooldown + Warmup + Microstructure + Dual-Track Gate + Group-A De-Dup
        if ctx.seconds_since_last_close < COOLDOWN_AFTER_EXIT_SEC or now_wall < self.cooldown_until_wall:
            return None
        if ev is None or len(ctx.bars) < self.min_warmup_bars:
            return None

        bid_t = float(ev["bid"])
        ask_t = float(ev["ask"])
        sp_t = float(ev["spread_bps"])
        v15_t = max(float(ev["arena_vol15"]), float(ctx.vol_15s_bps or 0.0))
        r60_t = float(ev["arena_range60"])
        pos60_t = float(ev["arena_pos60"])

        smc = ctx.smc
        price_zone = str(smc.get("price_zone", "UNKNOWN")).upper()
        is_comp = bool(smc.get("is_compression", False)) or price_zone == "COMPRESSION"
        min_span_bps = max(4.0, (self.fee_bp * 1e-4) * 20000.0 * 2.5)
        if (
            bid_t <= 0.0
            or ask_t < bid_t
            or sp_t < 0.0
            or sp_t > MAX_SPREAD_BPS
            or v15_t > self.max_vol_bps
            or r60_t < min_span_bps
            or is_comp
        ):
            self.group_a_coord.clear_candidate_intent(self.base_sym)
            return None

        p_l = self.last_p_long
        p_s = self.last_p_short
        diff = p_l - p_s
        side0 = 0
        can_long = self.directional_bias in ("BOTH", "LONG_ONLY")
        can_short = self.directional_bias in ("BOTH", "SHORT_ONLY")
        if can_long and pos60_t < 0.65 and p_l >= self.p_th and diff >= self.margin:
            side0 = 1
        elif can_short and pos60_t > 0.35 and p_s >= self.p_th and (-diff) >= self.margin:
            side0 = -1
        if side0 == 0:
            self.group_a_coord.clear_candidate_intent(self.base_sym)
            return None

        cand_side = "LONG" if side0 == 1 else "SHORT"
        same_dir_cd_until = self.same_dir_cooldown_until_wall.get(cand_side, 0.0)
        if now_wall < same_dir_cd_until:
            self.last_gate_reason = (
                f"BLOCK:SAME_DIR_LOSS_COOLDOWN({cand_side},rem={same_dir_cd_until - now_wall:.1f}s)"
            )
            self.group_a_coord.clear_candidate_intent(self.base_sym)
            return None

        probs_np = ev["probs"]
        h2_np = ev["h2_penult"]
        permitted, gate_reason, aligned_z, diag = evaluate_dual_track_entry_gate(
            self.track,
            side0=side0,
            bid0=bid_t,
            ask0=ask_t,
            probs0=probs_np,
            h2_0=h2_np,
            fee_bp=self.fee_bp,
            meso_pkt=mpkt,
            now_ms=now_ms,
            bundle=self.bundle,
        )
        self.last_gate_reason = gate_reason
        if not permitted or mpkt is None:
            self.group_a_coord.clear_candidate_intent(self.base_sym)
            return None

        micro_edge = float(side0) * (p_l - p_s)
        if self.base_sym in GROUP_A_SYMS:
            self.group_a_coord.register_candidate_intent(
                self.base_sym, now_sec, aligned_z, micro_edge
            )
            got_slot, slot_reason = self.group_a_coord.try_acquire(
                self.base_sym,
                bar_sec=now_sec,
                aligned_z=aligned_z,
                micro_edge=micro_edge,
                now_mono=now_mono,
            )
            if not got_slot:
                self.last_gate_reason = f"{slot_reason}({gate_reason})"
                return None

        action = "LONG" if side0 == 1 else "SHORT"
        p_dir = p_l if side0 == 1 else p_s
        self._pending_open_side = action
        self._begin_position_state(
            ctx=ctx,
            side=action,
            side_int=side0,
            spread_bps=sp_t,
            atr15_bps=float(mpkt.atr15_bps),
            diag=diag,
            init_pos_net_bp=-self.rt_fee_bp,
            now_mono=now_mono,
            now_wall_sec=now_sec,
        )
        reason = (
            f"{self.track} {action} z={aligned_z:+.3f} v={float(diag['ridge_v_usdt'] or 0.0):+.3f} "
            f"p={p_dir:.3f} sp={sp_t:.2f}bp"
        )
        print(f"[{self.actor_name}] ENTRY {reason} ({gate_reason})", flush=True)
        return sdk.ActionDecision(
            action,
            confidence=min(0.99, max(0.55, p_dir * 2.5)),
            reason=reason[:110],
        )

    def _manage_open_position(
        self,
        *,
        ctx: sdk.TickContext,
        ev: dict[str, Any] | None,
        mpkt: MesoLivePacket | None,
        meso_fresh: bool,
        z_blend: float,
        now_mono: float,
        now_sec: int,
    ) -> sdk.ActionDecision | None:
        side = str(ctx.side).upper()
        side_int = 1 if side == "LONG" else -1
        rid = str(ctx.round_summary.get("round_id") or "")
        eff_lev = max(1, int(ctx.effective_leverage))
        lev_scale = eff_lev / 100.0
        net_roe_pct = float(ctx.roe_pct) - float(ctx.close_fee_roe_pct)
        pos_net_bp = net_roe_pct / lev_scale
        u_roe_100x_pct = pos_net_bp + self.fee_bp
        remaining = self._remaining_seconds(ctx)
        cur_stacks = max(1, int(ctx.stacks or 1))
        curr_sp_bp = float(ev["spread_bps"]) if ev is not None else self.last_spread_bps

        st = self.position_state
        if (
            st is None
            or st.side != side
            or (st.round_id and rid and st.round_id != rid)
        ):
            atr0 = float(mpkt.atr15_bps) if mpkt is not None else 25.0
            st = self._begin_position_state(
                ctx=ctx,
                side=side,
                side_int=side_int,
                spread_bps=curr_sp_bp,
                atr15_bps=atr0,
                diag={
                    "z_edge_blend": z_blend if mpkt is not None else None,
                    "ridge_v_usdt": self.last_ridge_v,
                    "atr15_bps": atr0,
                },
                init_pos_net_bp=pos_net_bp,
                now_mono=now_mono,
                now_wall_sec=now_sec,
            )

        # If a COMBO x(k+1) renewal added stacks, scale hwm_pos_net_bp by exact stack blend dilution
        if cur_stacks > st.stacks:
            prev_k = float(st.stacks)
            new_k = float(cur_stacks)
            diluted_hwm = (prev_k * st.hwm_pos_net_bp - (new_k - prev_k) * self.rt_fee_bp) / new_k
            st.hwm_pos_net_bp = max(pos_net_bp, diluted_hwm)
            st.stacks = cur_stacks
            st.max_stacks = max(st.max_stacks, cur_stacks)
        else:
            st.stacks = cur_stacks
            st.max_stacks = max(st.max_stacks, cur_stacks)

        st.hold_elapsed_sec = max(0.0, now_mono - st.entry_mono)
        st.last_pos_net_bp = pos_net_bp
        st.hwm_pos_net_bp = max(st.hwm_pos_net_bp, pos_net_bp)
        st.raw_peak_net_bp = max(st.raw_peak_net_bp, pos_net_bp)
        st.mae_pos_net_bp = min(st.mae_pos_net_bp, pos_net_bp)
        st.mfe_roe_100x = max(st.mfe_roe_100x, u_roe_100x_pct)
        st.mae_roe_100x = min(st.mae_roe_100x, u_roe_100x_pct)

        p_dir = self.last_p_long if side_int == 1 else self.last_p_short
        p_opp = self.last_p_short if side_int == 1 else self.last_p_long

        if self.track == TRACK_ARM5_HIGH_RR:
            return self._step_arm5_high_rr(
                ctx=ctx,
                st=st,
                pos_net_bp=pos_net_bp,
                remaining=remaining,
                meso_fresh=meso_fresh,
                z_blend=z_blend,
                p_dir=p_dir,
                p_opp=p_opp,
                now_mono=now_mono,
            )

        return self._step_arm2_hard_mode2(
            ctx=ctx,
            st=st,
            ev=ev,
            mpkt=mpkt,
            meso_fresh=meso_fresh,
            z_blend=z_blend,
            pos_net_bp=pos_net_bp,
            u_roe_100x_pct=u_roe_100x_pct,
            curr_sp_bp=curr_sp_bp,
            remaining=remaining,
            p_dir=p_dir,
            now_mono=now_mono,
        )

    def _step_arm5_high_rr(
        self,
        *,
        ctx: sdk.TickContext,
        st: DualTrackPositionState,
        pos_net_bp: float,
        remaining: float,
        meso_fresh: bool,
        z_blend: float,
        p_dir: float,
        p_opp: float,
        now_mono: float,
    ) -> sdk.ActionDecision | None:
        # 1. Hard Stop-Loss (-22.0 bp clamped <= min(2*ATR, 145bp))
        if pos_net_bp <= -st.sl_bps:
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.95,
                "ARM5_FAST_SL",
                f"net_bp={pos_net_bp:+.2f} <= -{st.sl_bps:.1f}bp hold={st.hold_elapsed_sec:.1f}s stacks={st.stacks}",
            )

        # 2. +50.0 bp Breakeven-Armed 22.0 bp Trailing Stop (+2.0 bp breakeven floor)
        if (not st.trail_armed) and (st.hwm_pos_net_bp >= st.act_bps):
            st.trail_armed = True
        if st.trail_armed:
            st.stop_floor_bp = max(st.be_floor_bp, st.hwm_pos_net_bp - st.trail_dist_bps)
            if pos_net_bp <= st.stop_floor_bp:
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.94,
                    "ARM5_TRAIL_STOP",
                    f"net_bp={pos_net_bp:+.2f} <= floor={st.stop_floor_bp:+.2f}bp "
                    f"(hwm={st.hwm_pos_net_bp:+.2f}bp) hold={st.hold_elapsed_sec:.1f}s",
                )

        # 3. 120s Stall Cut (unarmed, hold >= 120s, MFE < 5.0 bp, net_bp <= -6.0 bp)
        if (
            (not st.trail_armed)
            and st.stall_sec > 0
            and st.hold_elapsed_sec >= float(st.stall_sec)
            and st.raw_peak_net_bp < st.stall_mfe_cap_bp
            and pos_net_bp <= -st.stall_loss_bp
        ):
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.90,
                "ARM5_STALL_CUT",
                f"hold={st.hold_elapsed_sec:.1f}s>={st.stall_sec}s net_bp={pos_net_bp:+.2f}<=-{st.stall_loss_bp:.1f}bp "
                f"mfe={st.raw_peak_net_bp:+.2f}<{st.stall_mfe_cap_bp:.1f}bp",
            )

        # 4. 1800s Max Hold Horizon
        if st.hold_elapsed_sec >= float(st.max_hold_sec):
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.92,
                "ARM5_MAX_HOLD_1800S",
                f"hold={st.hold_elapsed_sec:.1f}s>={st.max_hold_sec}s net_bp={pos_net_bp:+.2f}bp",
                pos_net_bp=pos_net_bp,
            )

        # 5. Pure 1x Zero-Fee Zero-Add 60s Hold Timer Renewal via Native EXTEND
        can_send_extend = (now_mono - st.last_renew_mono) >= RENEW_MIN_INTERVAL_SEC
        if (
            EXTEND_FALLBACK_GUARD_SEC < remaining <= EXTEND_WINDOW_SEC
            and (st.hold_elapsed_sec + 2.0) < float(st.max_hold_sec)
            and can_send_extend
        ):
            st.last_renew_mono = now_mono
            reason = (
                f"ARM5_EXTEND_60S 1x net_bp={pos_net_bp:+.2f} "
                f"hold={st.hold_elapsed_sec:.0f}s rem={remaining:.1f}s"
            )[:110]
            print(f"[{self.actor_name}] EXTEND {reason}", flush=True)
            return sdk.ActionDecision("EXTEND", confidence=0.92, reason=reason)

        # Fallback guard ONLY if EXTEND abnormally failed to reset countdown (remaining <= 1.5s)
        if 0.0 <= remaining <= EXTEND_FALLBACK_GUARD_SEC:
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.88,
                "ARM5_EXPIRY_FALLBACK_GUARD",
                f"rem={remaining:.1f}s<={EXTEND_FALLBACK_GUARD_SEC}s net_bp={pos_net_bp:+.2f}bp hold={st.hold_elapsed_sec:.1f}s",
                pos_net_bp=pos_net_bp,
            )
        return None

    def _step_arm2_hard_mode2(
        self,
        *,
        ctx: sdk.TickContext,
        st: DualTrackPositionState,
        ev: dict[str, Any] | None,
        mpkt: MesoLivePacket | None,
        meso_fresh: bool,
        z_blend: float,
        pos_net_bp: float,
        u_roe_100x_pct: float,
        curr_sp_bp: float,
        remaining: float,
        p_dir: float,
        now_mono: float,
    ) -> sdk.ActionDecision | None:
        _ = (meso_fresh, z_blend, p_dir)
        # 1. Physical 2*ATR15 Hard Stop (`phys_2atr_cap`) — active from t = 0.0s
        if st.hard_sl_roe_100x_pct is not None and u_roe_100x_pct <= st.hard_sl_roe_100x_pct:
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.95,
                "ARM2_PHYS_2ATR_SL",
                f"u_roe100={u_roe_100x_pct:+.2f}% <= {st.hard_sl_roe_100x_pct:+.1f}% "
                f"net_bp={pos_net_bp:+.2f} hold={st.hold_elapsed_sec:.1f}s",
                pos_net_bp=pos_net_bp,
            )

        # 2. 180s Hard Exit (`T_MAX_V2_SEC = 180`)
        if st.hold_elapsed_sec >= float(T_MAX_V2_SEC):
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.93,
                "ARM2_MAX_HOLD_180S",
                f"hold={st.hold_elapsed_sec:.1f}s>={T_MAX_V2_SEC}s net_bp={pos_net_bp:+.2f}bp",
                pos_net_bp=pos_net_bp,
            )

        if mpkt is None:
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.88,
                "ARM2_MESO_MISSING_CLOSE",
                f"meso packet unavailable hold={st.hold_elapsed_sec:.1f}s net_bp={pos_net_bp:+.2f}bp",
                pos_net_bp=pos_net_bp,
            )

        # 3. True-lc16 LifecycleQSocketV2 (Group C one-hot + Arena rem_frac <= 0.333) gated at >= 30s min-hold
        last_bar_ts = ctx.bars[-1].timestamp if ctx.bars else ""
        rem_to_180 = float(T_MAX_V2_SEC) - st.hold_elapsed_sec
        should_eval_q = (
            ev is not None
            and st.hold_elapsed_sec >= ARM2_MIN_HOLD_QSOCKET_SEC
            and last_bar_ts != st.last_q_eval_bar_ts
        )
        if should_eval_q and ev is not None:
            st.last_q_eval_bar_ts = last_bar_ts
            lc16 = build_live_arm2_lc16(
                side_int=st.side_int,
                u_roe_100x_pct=u_roe_100x_pct,
                mfe_roe_100x_pct=st.mfe_roe_100x,
                mae_roe_100x_pct=st.mae_roe_100x,
                remaining_sec=remaining,
                hold_elapsed_sec=st.hold_elapsed_sec,
                stacks=1,
                fee_bp=self.fee_bp,
                fee_group=self.fee_group,
                curr_spread_bp=curr_sp_bp,
                entry_spread_bp=st.entry_spread_bps,
            )
            qv = self.bundle.micro_q_socket_v2.predict_one_from_h2(ev["h2_penult"], lc16)
            st.last_q_values = [float(x) for x in qv]

            upnl_roe_100x = u_roe_100x_pct + self.fee_bp
            lock_armed = bool(ctx.round_summary.get("trailing_lock_armed"))
            can_hold = (remaining > EXTEND_FALLBACK_GUARD_SEC) and (rem_to_180 > 0.0)
            can_close = True
            can_lock = (
                ctx.skill_ready("LOCK")
                and (not lock_armed)
                and (pos_net_bp > 0.0)
                and ((0.75 * upnl_roe_100x) >= (self.rt_fee_bp + LOCK_BUFFER_V2_ROE_PCT))
                and (remaining > 3.0)
            )
            vmask = (can_hold, can_close, False, can_lock, False)
            best_act = ACTION_HOLD
            best_q = -1e30
            for a_idx in range(5):
                if vmask[a_idx] and float(qv[a_idx]) > best_q:
                    best_q = float(qv[a_idx])
                    best_act = a_idx

            if best_act == ACTION_CLOSE and can_hold:
                return self._emit_exit(
                    ctx,
                    "CLOSE",
                    0.90,
                    "ARM2_QSOCKET_CLOSE",
                    f"q_close={float(qv[ACTION_CLOSE]):+.3f}>q_hold={float(qv[ACTION_HOLD]):+.3f} "
                    f"net_bp={pos_net_bp:+.2f} hold={st.hold_elapsed_sec:.1f}s",
                    pos_net_bp=pos_net_bp,
                )
            if best_act == ACTION_LOCK:
                return self._emit_exit(
                    ctx,
                    "LOCK",
                    0.90,
                    "ARM2_QSOCKET_LOCK",
                    f"q_lock={float(qv[ACTION_LOCK]):+.3f} net_bp={pos_net_bp:+.2f} hold={st.hold_elapsed_sec:.1f}s",
                    pos_net_bp=pos_net_bp,
                )

        # 4. Pure 1x Zero-Fee Zero-Add 60s Hold Timer Bridge to 180s via Native EXTEND
        can_send_extend = (now_mono - st.last_renew_mono) >= RENEW_MIN_INTERVAL_SEC
        if (
            EXTEND_FALLBACK_GUARD_SEC < remaining <= EXTEND_WINDOW_SEC
            and (st.hold_elapsed_sec + 2.0) < float(T_MAX_V2_SEC)
            and can_send_extend
        ):
            st.last_renew_mono = now_mono
            reason = (
                f"ARM2_EXTEND_60S 1x net_bp={pos_net_bp:+.2f} "
                f"hold={st.hold_elapsed_sec:.0f}s rem={remaining:.1f}s"
            )[:110]
            print(f"[{self.actor_name}] EXTEND {reason}", flush=True)
            return sdk.ActionDecision("EXTEND", confidence=0.92, reason=reason)

        if 0.0 <= remaining <= EXTEND_FALLBACK_GUARD_SEC:
            return self._emit_exit(
                ctx,
                "CLOSE",
                0.88,
                "ARM2_EXPIRY_FALLBACK_GUARD",
                f"rem={remaining:.1f}s<={EXTEND_FALLBACK_GUARD_SEC}s net_bp={pos_net_bp:+.2f}bp hold={st.hold_elapsed_sec:.1f}s",
                pos_net_bp=pos_net_bp,
            )
        return None


# ---------------------------------------------------------------------------
# WAL SQLite Live Trade Persistence (`live_trades.sqlite`)
# ---------------------------------------------------------------------------

LIVE_TRADES_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL DEFAULT 'sniped_arena_mesomicro_v2',
    actor TEXT NOT NULL,
    track TEXT NOT NULL,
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
    trail_armed INTEGER DEFAULT 0,
    stacks INTEGER DEFAULT 1,
    max_stacks INTEGER DEFAULT 1,
    initial_margin REAL,
    base_leverage INTEGER,
    effective_leverage INTEGER,
    taker_fee_rate REAL,
    mae_roe_pct REAL,
    peak_roe_pct REAL,
    z_meso_blend REAL,
    z_edge_60m REAL,
    z_edge_180m REAL,
    p_liq50_1h_dir REAL,
    p_tox_dir REAL,
    atr15_bps REAL,
    ridge_v_usdt REAL,
    policy_version INTEGER,
    features_json TEXT,
    logits_json TEXT,
    exit_features_json TEXT,
    events_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v2_trades_symbol_entry_ts ON trades(symbol, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_track_entry_ts ON trades(track, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_entry_ts ON trades(entry_ts);
"""


class LiveTradeDB:
    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        assert_safe_player_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(LIVE_TRADES_SCHEMA)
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

    def summary_by_track(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for trk in (TRACK_ARM5_HIGH_RR, TRACK_ARM2_HARD_MODE2):
                rows = self.conn.execute(
                    "SELECT net_pnl_usdt, fee_usdt, hold_seconds FROM trades WHERE track = ?",
                    (trk,),
                ).fetchall()
                n = len(rows)
                nets = [float(r[0]) for r in rows]
                fees = [float(r[1] or 0.0) for r in rows]
                wins = sum(1 for x in nets if x > 0.0)
                out[trk] = {
                    "trades": n,
                    "wins": wins,
                    "win_rate_pct": round(wins / n * 100.0, 2) if n > 0 else 0.0,
                    "net_pnl_usdt": round(sum(nets), 4),
                    "fees_usdt": round(sum(fees), 4),
                }
        return out

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass


_RE_PRICE = re.compile(r"@\s*\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_RE_FEE = re.compile(r"FEE\s*-\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_RE_LOCKED = re.compile(r"LOCKED\s*([+-])\$([0-9][0-9,]*(?:\.[0-9]+)?)")


def _parse_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except (TypeError, ValueError):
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


def _classify_close_event(message: str) -> str | None:
    up = message.upper()
    if "TRAIL LOCK" in up or "RATCHET LOCK" in up:
        return "LOCK"
    if "TARGET HIT" in up:
        return "TARGET_HIT"
    if "MAX HOLD 60S" in up or "MAX HOLD 3600S" in up:
        return "TIME_UP"
    if "REVERSE" in up or "FLIP CLOSE" in up:
        return "REVERSE"
    if "LIQUIDAT" in up:
        return "LIQUIDATED"
    if "CLOSE" in up and ("LONG @" in up or "SHORT @" in up):
        return "CLOSE"
    return None


class LiveTradeRecorderV2:
    """Observes SNIPED Arena round transitions per symbol and persists closed trades to WAL SQLite."""

    def __init__(self, symbol: str, db: LiveTradeDB, strategy: MesoMicroV2Strategy) -> None:
        self.symbol = symbol
        self.db = db
        self.strategy = strategy
        self.position: dict[str, Any] | None = None
        self._last_cum_pnl: float | None = None

    @staticmethod
    def _bbo(client: Any) -> tuple[float | None, float | None, float | None]:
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

    def on_message(self, msg: dict[str, Any], client: Any) -> None:
        mtype = str(msg.get("type") or "").lower()
        if mtype == "policy_updated" or (mtype == "act_result" and not msg.get("ok")):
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
        round_number = rnd.get("round_number")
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
                and round_number == pos.get("round_number")
                and side == pos.get("side")
                and status == "RUNNING"
            )
            if not same_open_round:
                close_events = [
                    ev
                    for ev in events
                    if isinstance(ev, dict) and str(ev.get("id")) not in (pos.get("seen_event_ids") or set())
                ]
                self._finalize_position(pos, rnd, features, policy, events, close_events, cum_delta, now, client)
                self.position = None
                pos = None

        if pos is None and status == "RUNNING" and side in ("LONG", "SHORT"):
            bid, ask, spread = self._bbo(client)
            event_ids = {str(ev.get("id")) for ev in events if isinstance(ev, dict) and ev.get("id")}
            entry_event = None
            for ev in events:
                msg_txt = str(ev.get("message") or "")
                if "(FEE -$" in msg_txt and ("SNIPED " in msg_txt or "COMBO x" in msg_txt):
                    entry_event = ev
                    if "SNIPED " in msg_txt:
                        break
            entry_ts = (_iso_to_epoch(entry_event.get("timestamp")) if entry_event else None) or now
            entry_price = float(rnd.get("entry_price") or rnd.get("mark_price") or 0.0)
            fee_group, default_fee_rate = SYMBOL_FEE_RATES.get(symbol, ("A", 0.00015))
            taker_fee_rate = float(rnd.get("taker_fee_rate") or default_fee_rate)
            roe_now = float(features.get("unrealized_roe_pct", 0.0) or 0.0)
            st_pos = self.strategy.position_state
            entry_diag = dict(st_pos.entry_diag) if st_pos is not None else {}
            self.position = {
                "symbol": symbol,
                "round_id": round_id,
                "round_number": round_number,
                "side": side,
                "entry_ts": entry_ts,
                "entry_ts_iso": datetime.fromtimestamp(entry_ts, tz=timezone.utc).isoformat(),
                "entry_price": entry_price,
                "entry_bid": bid,
                "entry_ask": ask,
                "entry_spread_bps": spread,
                "initial_margin": float(rnd.get("initial_margin") or 10.0),
                "base_leverage": int(rnd.get("base_leverage") or 100),
                "effective_leverage": int(rnd.get("effective_leverage") or rnd.get("base_leverage") or 100),
                "fee_group": str(rnd.get("fee_group") or fee_group),
                "taker_fee_rate": taker_fee_rate,
                "stacks": max(1, stacks),
                "max_stacks": max(1, stacks),
                "fees_paid": float(rnd.get("fees_paid") or 0.0),
                "trail_armed": int(bool(st_pos.trail_armed)) if st_pos is not None else 0,
                "entry_diag": entry_diag,
                "entry_snapshot": self.strategy.feature_snapshot(),
                "entry_logits": self.strategy.logits_snapshot(),
                "combo_snapshots": [],
                "peak_roe_pct": roe_now,
                "mae_roe_pct": roe_now,
                "seen_event_ids": event_ids,
                "policy_version": max(
                    CLIENT_POLICY_VERSION,
                    int(self.strategy.policy_version or 0),
                    int((policy.get("policy_version") if isinstance(policy, dict) else 0) or 0),
                ),
            }
            print(
                f"[{self.strategy.actor_name} DB] OPEN round={round_id[:8] if round_id else '-'} "
                f"#{round_number} track={self.strategy.track} side={side} entry={entry_price:.6g}",
                flush=True,
            )
        elif pos is not None:
            roe_now = float(features.get("unrealized_roe_pct", 0.0) or 0.0)
            pos["peak_roe_pct"] = max(float(pos.get("peak_roe_pct", roe_now)), roe_now)
            pos["mae_roe_pct"] = min(float(pos.get("mae_roe_pct", roe_now)), roe_now)
            if self.strategy.position_state is not None and self.strategy.position_state.trail_armed:
                pos["trail_armed"] = 1
            seen = pos.get("seen_event_ids") or set()
            for ev in reversed(events):
                if isinstance(ev, dict) and str(ev.get("id")) not in seen:
                    msg_txt = str(ev.get("message") or "")
                    if "COMBO x" in msg_txt or "EXTEND · HOLD TIMER RESET" in msg_txt:
                        pos["combo_snapshots"].append(
                            {
                                "ts": _iso_to_epoch(ev.get("timestamp")) or now,
                                "message": msg_txt,
                                "stacks": stacks,
                                "entry_price": rnd.get("entry_price"),
                            }
                        )
            pos["seen_event_ids"].update(
                str(ev.get("id")) for ev in events if isinstance(ev, dict) and ev.get("id")
            )
            if rnd.get("entry_price") is not None:
                pos["entry_price"] = float(rnd.get("entry_price"))
            if rnd.get("initial_margin") is not None:
                pos["initial_margin"] = float(rnd.get("initial_margin"))
            if rnd.get("fees_paid") is not None:
                pos["fees_paid"] = max(float(pos.get("fees_paid", 0.0)), float(rnd.get("fees_paid") or 0.0))
            pos["stacks"] = max(int(pos.get("stacks", 1)), stacks)
            pos["max_stacks"] = max(int(pos.get("max_stacks", 1)), stacks)

        if cum_now is not None:
            self._last_cum_pnl = cum_now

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
        initial_margin = float(pos.get("initial_margin") or rnd.get("initial_margin") or 10.0)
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
            else:
                close_reason = "ARENA_CLOSED"

        if exit_price is None or exit_price <= 0:
            exit_price = float(rnd.get("mark_price") or entry_price or 0.0)

        net_pnl: float | None = None
        if cum_delta is not None and abs(cum_delta) > 1e-9:
            net_pnl = float(cum_delta)
        if net_pnl is None and status in ("WIN", "LOSS") and rnd.get("net_pnl") is not None:
            try:
                net_pnl = float(rnd.get("net_pnl"))
            except (TypeError, ValueError):
                pass
        if net_pnl is None and locked_net is not None:
            net_pnl = float(locked_net) - entry_fee_total
        if net_pnl is None:
            net_pnl = 0.0

        fees_paid_snapshot = float(rnd.get("fees_paid") or 0.0)
        if status in ("WIN", "LOSS") and fees_paid_snapshot > 0.0:
            fee_usdt = fees_paid_snapshot
        else:
            fee_usdt = entry_fee_total + float(close_fee or 0.0)

        gross_pnl = net_pnl + fee_usdt
        net_roe = (net_pnl / initial_margin * 100.0) if initial_margin > 0 else 0.0
        gross_roe = (gross_pnl / initial_margin * 100.0) if initial_margin > 0 else 0.0
        notional = max(1e-9, initial_margin * max(1, int(pos.get("base_leverage") or 100)))
        fee_bps = fee_usdt / notional * 1e4
        hold_seconds = max(0.0, now - float(pos.get("entry_ts") or now))
        strategy_tag, strategy_act, strategy_reason = self.strategy.consume_exit_tag(
            str(pos.get("round_id") or ""), side, max_age=30.0
        )
        exit_reason = strategy_tag if strategy_tag else close_reason
        exit_bid, exit_ask, exit_spread = self._bbo(client)
        d = pos.get("entry_diag") or {}

        row = {
            "source": "sniped_arena_mesomicro_v2",
            "actor": self.strategy.actor_name,
            "track": self.strategy.track,
            "symbol": symbol,
            "round_id": str(pos.get("round_id") or ""),
            "round_number": pos.get("round_number"),
            "fee_group": pos.get("fee_group"),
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
            "trail_armed": int(pos.get("trail_armed") or 0),
            "stacks": int(pos.get("stacks") or 1),
            "max_stacks": int(pos.get("max_stacks") or 1),
            "initial_margin": initial_margin,
            "base_leverage": int(pos.get("base_leverage") or 100),
            "effective_leverage": int(pos.get("effective_leverage") or 100),
            "taker_fee_rate": float(pos.get("taker_fee_rate") or 0.0),
            "mae_roe_pct": float(pos.get("mae_roe_pct") or 0.0),
            "peak_roe_pct": float(pos.get("peak_roe_pct") or 0.0),
            "z_meso_blend": d.get("z_edge_blend"),
            "z_edge_60m": d.get("z_edge_60m"),
            "z_edge_180m": d.get("z_edge_180m"),
            "p_liq50_1h_dir": d.get("p_liq50_1h_dir"),
            "p_tox_dir": d.get("p_tox_dir"),
            "atr15_bps": d.get("atr15_bps"),
            "ridge_v_usdt": d.get("ridge_v_usdt"),
            "policy_version": max(CLIENT_POLICY_VERSION, int(pos.get("policy_version") or 0)),
            "features_json": json.dumps(pos.get("entry_snapshot") or {}, ensure_ascii=False, separators=(",", ":")),
            "logits_json": json.dumps(pos.get("entry_logits") or {}, ensure_ascii=False, separators=(",", ":")),
            "exit_features_json": json.dumps(
                self.strategy.feature_snapshot(), ensure_ascii=False, separators=(",", ":")
            ),
            "events_json": json.dumps(
                {
                    "close_events": close_events[:8],
                    "combo_snapshots": pos.get("combo_snapshots") or [],
                    "strategy_exit": {"tag": strategy_tag, "action": strategy_act, "reason": strategy_reason},
                    "round_events": [
                        {"ts": ev.get("timestamp"), "message": ev.get("message")}
                        for ev in all_events[:12]
                        if isinstance(ev, dict)
                    ],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "created_at": utc_now_iso(),
        }
        try:
            row_id = self.db.insert_trade(row)
            print(
                f"[{self.strategy.actor_name} DB] SETTLED id={row_id} track={self.strategy.track} "
                f"side={side} reason={exit_reason} net={net_pnl:+.4f}U ({net_roe:+.2f}%) "
                f"fee={fee_usdt:.4f}U hold={hold_seconds:.1f}s stacks={row['max_stacks']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[{self.strategy.actor_name} DB] insert error: {type(exc).__name__}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Per-Symbol Isolated SNIPED Arena WebSocket Client
# ---------------------------------------------------------------------------

class SymbolArenaClientV2(sdk.SnipedAgentClient):
    """Isolated per-symbol SNIPED Arena WS client with monotonic bar merging & telemetry."""

    def __init__(
        self,
        *,
        strategy: MesoMicroV2Strategy,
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
        self.strategy: MesoMicroV2Strategy = strategy
        self.symbol = symbol
        self.reconnect_base_sec = max(0.2, float(reconnect_base_sec))
        self.reconnect_max_sec = max(self.reconnect_base_sec, float(reconnect_max_sec))
        self.recorder = LiveTradeRecorderV2(symbol=symbol, db=db, strategy=strategy)

        self.connected: bool = False
        self.reconnect_count: int = 0
        self.msg_count: int = 0
        self.last_msg_mono: float = 0.0
        self.last_round_summary: dict[str, Any] = {}

    def _track_subsec_bbo(self, bars: list[sdk.Bar]) -> None:
        ext = self.strategy.subsec_extremes
        for b in bars:
            if b.bid is not None and b.ask is not None and b.bid > 0.0 and b.ask >= b.bid:
                prev = ext.get(b.timestamp)
                if prev is None:
                    ext[b.timestamp] = (float(b.bid), float(b.ask))
                else:
                    ext[b.timestamp] = (min(prev[0], float(b.bid)), max(prev[1], float(b.ask)))
        if len(ext) > BAR_BUFFER_CAP + 32:
            keep_keys = {b.timestamp for b in self._bars[-(BAR_BUFFER_CAP):]}
            for k in list(ext.keys()):
                if k not in keep_keys:
                    ext.pop(k, None)

    def _merge_recent_bars(self, recent: list[sdk.Bar]) -> None:
        """Strictly monotonic timestamp merge fixing duplicate 3-bar tail appends on 250ms ticks."""
        if not recent:
            return
        self._track_subsec_bbo(recent)
        if not self._bars:
            self._bars = list(recent[-BAR_BUFFER_CAP:])
            return
        for b in recent:
            matched_idx = -1
            search_start = max(0, len(self._bars) - 12)
            for idx in range(len(self._bars) - 1, search_start - 1, -1):
                if self._bars[idx].timestamp == b.timestamp:
                    matched_idx = idx
                    break
            if matched_idx >= 0:
                self._bars[matched_idx] = b
            elif b.timestamp > self._bars[-1].timestamp:
                self._bars.append(b)
        if len(self._bars) > BAR_BUFFER_CAP:
            self._bars = self._bars[-BAR_BUFFER_CAP:]

    async def _handle_message(self, ws: Any, msg: dict[str, Any]) -> None:
        self.msg_count += 1
        self.last_msg_mono = time.monotonic()
        mtype = str(msg.get("type") or "").lower()

        if mtype == "init" and isinstance(msg.get("round"), dict):
            self.last_round_summary = msg["round"]
        elif mtype == "tick" and isinstance(msg.get("round_summary"), dict):
            self.last_round_summary = msg["round_summary"]
        elif mtype == "act_result":
            self.strategy.on_act_result(msg)
            if msg.get("ok"):
                if isinstance(msg.get("round"), dict):
                    self.last_round_summary = msg["round"]
                    hist = self._parse_bars(msg["round"].get("history") or [])
                    if hist:
                        self._bars = hist[-BAR_BUFFER_CAP:]
                        self._track_subsec_bbo(self._bars)
                elif isinstance(msg.get("round_summary"), dict):
                    self.last_round_summary = msg["round_summary"]

        # Always keep Group A observation synced even when operator sets policy to MANUAL / paused
        if self.last_round_summary:
            r_side = str(self.last_round_summary.get("position_side") or "FLAT").upper()
            r_stat = str(self.last_round_summary.get("status") or "RUNNING").upper()
            self.strategy.group_a_coord.sync_observation(
                self.strategy.base_sym,
                is_open=(r_stat == "RUNNING" and r_side in ("LONG", "SHORT")),
                bar_sec=int(time.time()),
                now_mono=self.last_msg_mono,
            )

        await super()._handle_message(ws, msg)
        if mtype == "init" and self._bars:
            self._track_subsec_bbo(self._bars)
        try:
            self.recorder.on_message(msg, self)
        except Exception as exc:
            print(
                f"[{self.strategy.actor_name}] recorder warning: {type(exc).__name__}: {exc}",
                flush=True,
            )

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = self.reconnect_base_sec
        while stop_event is None or not stop_event.is_set():
            try:
                print(f"[{self.strategy.actor_name}] Connecting -> {self.ws_url}", flush=True)
                async with websockets.connect(
                    self.ws_url,
                    additional_headers=headers,
                    ping_interval=15,
                    ping_timeout=15,
                    open_timeout=15,
                    max_size=2_000_000,
                ) as ws:
                    self.connected = True
                    delay = self.reconnect_base_sec
                    print(f"[{self.strategy.actor_name}] Connected.", flush=True)
                    async for raw in ws:
                        if stop_event is not None and stop_event.is_set():
                            break
                        msg = json.loads(raw)
                        await self._handle_message(ws, msg)
                self.connected = False
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception as exc:
                self.connected = False
                self.reconnect_count += 1
                if stop_event is not None and stop_event.is_set():
                    break
                print(
                    f"[{self.strategy.actor_name}] disconnected ({type(exc).__name__}: {exc}); "
                    f"reconnect in {delay:.1f}s",
                    flush=True,
                )
            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                    break
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(delay)
            delay = min(delay * 2.0, self.reconnect_max_sec)


# ---------------------------------------------------------------------------
# Runtime Orchestrator (10 WS Sessions + 5m MesoFM Coroutine + Heartbeat)
# ---------------------------------------------------------------------------

class MesoMicroV2PlayerRuntime:
    def __init__(
        self,
        *,
        bundle: PureNumpyShadowBundle,
        meso_store: MesoStateStore,
        meso_updater: CausalMeso5mUpdaterPlayer,
        group_a_coord: GroupAConcurrencyCoordinator,
        db: LiveTradeDB,
        clients: list[SymbolArenaClientV2],
        heartbeat_path: Path = DEFAULT_HEARTBEAT_PATH,
        heartbeat_interval_sec: float = 15.0,
        max_runtime_sec: float | None = None,
    ) -> None:
        assert_safe_player_path(heartbeat_path)
        self.bundle = bundle
        self.meso_store = meso_store
        self.meso_updater = meso_updater
        self.group_a_coord = group_a_coord
        self.db = db
        self.clients = clients
        self.target_base_syms = tuple(c.strategy.base_sym for c in clients)
        self.heartbeat_path = heartbeat_path
        self.heartbeat_interval_sec = max(5.0, float(heartbeat_interval_sec))
        self.max_runtime_sec = max_runtime_sec

        self.started_utc = utc_now_iso()
        self.started_mono = time.monotonic()
        self.stop_event = asyncio.Event()

    def build_heartbeat(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        now_ms = int(time.time() * 1000)
        rss_mb, peak_rss_mb = read_proc_rss_mb()
        symbols_out: dict[str, Any] = {}
        connected_n = 0
        bbo_live_n = 0
        meso_fresh_n = 0

        for cl in self.clients:
            st = cl.strategy
            mpkt = self.meso_store.get(st.base_sym)
            m_fresh = bool(mpkt is not None and mpkt.is_fresh(now_ms, MAX_MESO_STALENESS_MS))
            m_age = round(mpkt.age_ms(now_ms) / 1000.0, 2) if mpkt is not None else None
            z_m = (
                round(compute_meso_z_edge_scalar(mpkt.z_edge_h, "60m_180m_blend"), 5)
                if mpkt is not None
                else None
            )
            if cl.connected:
                connected_n += 1
            if st.last_bbo_live:
                bbo_live_n += 1
            if m_fresh:
                meso_fresh_n += 1
            rs = cl.last_round_summary
            symbols_out[cl.symbol] = {
                "actor": st.actor_name,
                "track": st.track,
                "track_hud_code": st.track_hud_code,
                "fee_group": st.fee_group,
                "connected": cl.connected,
                "ws_url": cl.ws_url,
                "ws_msgs": cl.msg_count,
                "reconnects": cl.reconnect_count,
                "feed_lag_sec": round(now_mono - cl.last_msg_mono, 3) if cl.last_msg_mono > 0 else None,
                "bars_1s": len(cl._bars),
                "bbo_live": st.last_bbo_live,
                "spread_bps": round(st.last_spread_bps, 3),
                "round_number": rs.get("round_number"),
                "status": rs.get("status"),
                "side": rs.get("position_side"),
                "stacks": rs.get("position_stacks"),
                "remaining_seconds": rs.get("remaining_seconds"),
                "meso_bar_close_utc": ms_to_utc_iso(mpkt.bar_close_ts_ms) if mpkt is not None else None,
                "meso_age_sec": m_age,
                "meso_fresh": m_fresh,
                "z_meso": z_m,
                "ridge_v": round(st.last_ridge_v, 4) if st.last_ridge_v is not None else None,
                "p_long": round(st.last_p_long, 4),
                "p_short": round(st.last_p_short, 4),
                "infer_last_ms": st.last_infer_ms,
                "gate_reason": st.last_gate_reason,
                "position_state": st.position_state_snapshot(),
            }

        return {
            "player": ACTOR_PREFIX,
            "policy_version": CLIENT_POLICY_VERSION,
            "runtime_engine": "pure_numpy_c99_zero_torch",
            "torch_loaded": "torch" in sys.modules,
            "pid": os.getpid(),
            "started_at_utc": self.started_utc,
            "updated_at_utc": utc_now_iso(),
            "uptime_sec": round(now_mono - self.started_mono, 1),
            "bundle_sha256": self.bundle.models_npz_sha256,
            "health": {
                "rss_mb": rss_mb,
                "peak_rss_mb": peak_rss_mb,
                "ws_connected": connected_n,
                "ws_total": len(self.clients),
                "bbo_live": bbo_live_n,
                "fresh_meso": meso_fresh_n,
                "meso_cycles_completed": self.meso_store.cycles_completed,
                "meso_last_cycle_utc": self.meso_store.last_cycle_utc,
                "meso_last_cycle_ms": round(self.meso_store.last_cycle_ms, 2),
                "group_a_open": self.group_a_coord.current_open_count(now_mono),
                "group_a_holder": self.group_a_coord.active_symbol(now_mono),
                "group_a_peak_concurrent": self.group_a_coord.peak_concurrent,
            },
            "db": {
                "path": str(self.db.path),
                "total_settled_trades": self.db.count_trades(),
                "by_track": self.db.summary_by_track(),
            },
            "symbols": symbols_out,
        }

    def write_heartbeat_atomic(self) -> dict[str, Any]:
        snap = self.build_heartbeat()
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.heartbeat_path.with_name(f"{self.heartbeat_path.name}.tmp.{os.getpid()}")
        payload = json.dumps(snap, indent=2, ensure_ascii=False) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.heartbeat_path)
        return snap

    async def meso_5m_loop(self) -> None:
        last_target_5m_ms = (int(time.time() * 1000) // FIVE_MIN_MS) * FIVE_MIN_MS
        while not self.stop_event.is_set():
            now_ms = int(time.time() * 1000)
            cur_5m_boundary = (now_ms // FIVE_MIN_MS) * FIVE_MIN_MS
            next_wake_ms = cur_5m_boundary + FIVE_MIN_MS + 2_500

            needs_refresh = (now_ms >= cur_5m_boundary + 2_500) and (
                cur_5m_boundary > last_target_5m_ms
                or any(
                    (self.meso_store.get(s) is None)
                    or (self.meso_store.get(s).bar_close_ts_ms < cur_5m_boundary)  # type: ignore[union-attr]
                    for s in self.target_base_syms
                )
            )
            if not needs_refresh:
                sleep_s = max(1.0, min(15.0, (next_wake_ms - now_ms) / 1000.0))
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
                continue

            t0 = time.perf_counter()
            updated = await asyncio.to_thread(self.meso_updater.refresh_5m_sync, self.target_base_syms)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.meso_store.update_many(updated, cycle_ms=elapsed_ms)
            last_target_5m_ms = cur_5m_boundary
            rss_mb, _ = read_proc_rss_mb()
            caught_n = sum(
                1
                for s in self.target_base_syms
                if (pkt := self.meso_store.get(s)) is not None and pkt.bar_close_ts_ms >= cur_5m_boundary
            )
            print(
                f"[MESOMICRO-V2 MESO] Refreshed {len(updated)}/{len(self.target_base_syms)} packets "
                f"({caught_n} @ {ms_to_utc_iso(cur_5m_boundary)}) in {elapsed_ms:.1f}ms (RSS={rss_mb:.1f}MB)",
                flush=True,
            )
            if caught_n < len(self.target_base_syms):
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=12.0)
                except asyncio.TimeoutError:
                    pass

    async def heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            snap = self.write_heartbeat_atomic()
            h = snap["health"]
            print(
                f"[MESOMICRO-V2 HB] up={snap['uptime_sec']:.0f}s rss={h['rss_mb']:.1f}MB "
                f"(peak={h['peak_rss_mb']:.1f}MB) ws={h['ws_connected']}/{h['ws_total']} "
                f"bbo={h['bbo_live']}/{h['ws_total']} meso={h['fresh_meso']}/{h['ws_total']} "
                f"grpA={h['group_a_open']}/1 trades={snap['db']['total_settled_trades']}",
                flush=True,
            )
            if self.max_runtime_sec is not None and (time.monotonic() - self.started_mono) >= self.max_runtime_sec:
                print(f"[MESOMICRO-V2] Reached max_runtime_sec={self.max_runtime_sec}s; stopping.", flush=True)
                self.stop_event.set()
                break
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=self.heartbeat_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass

        # Perform initial causal 5m MesoFM warmup BEFORE opening Arena WS trading sessions!
        t0 = time.perf_counter()
        pkts = await asyncio.to_thread(self.meso_updater.warmup_all_sync, self.target_base_syms)
        warmup_ms = (time.perf_counter() - t0) * 1000.0
        self.meso_store.update_many(pkts, cycle_ms=warmup_ms)
        rss_mb, _ = read_proc_rss_mb()
        latest_bar = ms_to_utc_iso(next(iter(pkts.values())).bar_close_ts_ms) if pkts else "none"
        print(
            f"[MESOMICRO-V2 MESO] Initial warmup ready: {len(pkts)}/{len(self.target_base_syms)} symbols "
            f"in {warmup_ms:.1f}ms (latest={latest_bar}, RSS={rss_mb:.1f}MB)",
            flush=True,
        )
        self.write_heartbeat_atomic()

        tasks = [
            asyncio.create_task(self.meso_5m_loop(), name="mesomicro-v2-meso-5m"),
            asyncio.create_task(self.heartbeat_loop(), name="mesomicro-v2-heartbeat"),
        ]
        for cl in self.clients:
            tasks.append(
                asyncio.create_task(
                    cl.run_forever(self.stop_event),
                    name=f"mesomicro-v2-ws-{cl.symbol}",
                )
            )

        try:
            await self.stop_event.wait()
        finally:
            self.stop_event.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.write_heartbeat_atomic()
            self.db.close()


# ---------------------------------------------------------------------------
# CLI & Builder
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MESOMICRO-V2 10-symbol pure-NumPy dual-track SNIPED Arena live player"
    )
    parser.add_argument("--symbols", default="ALL", help="ALL (default: 10 symbols) or comma-separated list")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Path to chmod-600 .env file")
    parser.add_argument("--ws-url", default=None, help="Override SNIPED Arena Agent WS URL")
    parser.add_argument("--models-npz", type=Path, default=DEFAULT_MODELS_NPZ, help="Frozen pure-NumPy bundle .npz")
    parser.add_argument("--manifest-json", type=Path, default=DEFAULT_MANIFEST_JSON, help="Bundle SHA256 manifest")
    parser.add_argument("--seed-1m-npz", type=Path, default=DEFAULT_SEED_1M_NPZ, help="Post-Oct-2026 1m seed .npz")
    parser.add_argument("--tail-dir", type=Path, default=DEFAULT_TAIL_DIR, help="Incremental 1m tail cache dir")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="WAL SQLite live trades path")
    parser.add_argument("--heartbeat-path", type=Path, default=DEFAULT_HEARTBEAT_PATH, help="Heartbeat JSON path")
    parser.add_argument("--heartbeat-interval-sec", type=float, default=15.0)
    parser.add_argument("--min-warmup-bars", type=int, default=65)
    parser.add_argument("--reconnect-base-sec", type=float, default=1.5)
    parser.add_argument("--reconnect-max-sec", type=float, default=30.0)
    parser.add_argument("--action-cooldown-sec", type=float, default=0.25)
    parser.add_argument("--max-runtime-sec", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify frozen bundle SHA256, pure-NumPy Meso/Micro/Q-Socket load, SQLite WAL, and 10 sessions, then exit",
    )
    parser.add_argument(
        "--dry-run-meso-offline",
        action="store_true",
        help="During --dry-run, also run offline seed MesoFM 5m warmup and print RSS",
    )
    return parser.parse_args(argv)


def build_player_runtime(args: argparse.Namespace) -> MesoMicroV2PlayerRuntime:
    symbols = parse_symbols_arg(args.symbols)
    api_key, base_ws_url = resolve_player_credentials(
        env_file=args.env_file,
        ws_url_override=args.ws_url,
        dry_run=bool(args.dry_run),
    )
    bundle = load_pure_numpy_shadow_bundle(
        models_npz_path=args.models_npz,
        manifest_path=args.manifest_json,
    )
    meso_store = MesoStateStore()
    meso_updater = CausalMeso5mUpdaterPlayer(
        bundle=bundle,
        seed_npz_path=args.seed_1m_npz,
        tail_dir=args.tail_dir,
        kernels_dir=args.models_npz.resolve().parent / "kernels",
    )
    group_a_coord = GroupAConcurrencyCoordinator()
    db = LiveTradeDB(args.db_path)

    clients: list[SymbolArenaClientV2] = []
    for sym in symbols:
        strategy = MesoMicroV2Strategy(
            sym,
            bundle=bundle,
            meso_store=meso_store,
            group_a_coord=group_a_coord,
            min_warmup_bars=args.min_warmup_bars,
        )
        sym_ws_url = build_symbol_ws_url(base_ws_url, sym)
        clients.append(
            SymbolArenaClientV2(
                strategy=strategy,
                symbol=sym,
                api_key=api_key,
                ws_url=sym_ws_url,
                db=db,
                reconnect_base_sec=args.reconnect_base_sec,
                reconnect_max_sec=args.reconnect_max_sec,
                action_cooldown_sec=args.action_cooldown_sec,
            )
        )

    return MesoMicroV2PlayerRuntime(
        bundle=bundle,
        meso_store=meso_store,
        meso_updater=meso_updater,
        group_a_coord=group_a_coord,
        db=db,
        clients=clients,
        heartbeat_path=args.heartbeat_path,
        heartbeat_interval_sec=args.heartbeat_interval_sec,
        max_runtime_sec=args.max_runtime_sec,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runtime = build_player_runtime(args)
    rss_mb, peak_mb = read_proc_rss_mb()
    auth_mode = "dry_run_placeholder" if args.dry_run else "env_configured"
    print(
        f"[MESOMICRO-V2 BOOT] engine=pure_numpy_c99 torch_loaded={'torch' in sys.modules} "
        f"bundle_sha={runtime.bundle.models_npz_sha256[:16]}... symbols={len(runtime.clients)} "
        f"db={args.db_path} db_rows={runtime.db.count_trades()} rss={rss_mb:.2f}MB auth={auth_mode}",
        flush=True,
    )
    for cl in runtime.clients:
        print(
            f"[MESOMICRO-V2 SESSION] symbol={cl.symbol} actor={cl.strategy.actor_name} "
            f"track={cl.strategy.track} hud_track={cl.strategy.track_hud_code:.1f} ws={cl.ws_url}",
            flush=True,
        )
    if args.dry_run:
        if args.dry_run_meso_offline:
            pkts = runtime.meso_updater.warmup_all_sync(
                runtime.target_base_syms,
                fetch_network=False,
            )
            runtime.meso_store.update_many(pkts)
            rss_mb, peak_mb = read_proc_rss_mb()
            print(
                f"[DRY-RUN MESO] offline seed packets={len(pkts)}/{len(runtime.target_base_syms)} "
                f"rss={rss_mb:.2f}MB peak_rss={peak_mb:.2f}MB",
                flush=True,
            )
        print(
            f"[DRY-RUN] OK: {len(runtime.clients)} isolated sessions prepared; "
            f"SQLite WAL ready; zero network connections opened; rss={rss_mb:.2f}MB.",
            flush=True,
        )
        runtime.db.close()
        return 0

    try:
        asyncio.run(runtime.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
