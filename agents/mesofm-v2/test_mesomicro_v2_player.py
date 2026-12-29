#!/usr/bin/env python3
"""Comprehensive pytest unit test suite for MESOMICRO-V2 SNIPED Arena live player.

Covers:
  1. Zero-PyTorch / Zero-secret AST & runtime guard + SDK loopback URL (`127.0.0.1:8000`) + 10 actor names
  2. Dual-track routing (Crypto Group A/B -> Arm 5, RWA Group C -> Arm 2) & HUD indicators (`overlay=False`)
  3. Frozen Arm 5 & Arm 2 entry gates (z_meso blend, tau_liq=0.20, tau_tox=0.35, ridge_tau=0.08, 10m freshness)
  4. Group A (`BTC, ETH, SOL`) `max_concurrent = 1` cross-symbol de-dup, `(-aligned_z, -micro_edge, sym)`
     tie-break, exact close-second boundary guard, and rejected-order slot rollback
  5. Arm 5 High-R:R exits: 22bp Fast SL, 120s Stall Cut (-6bp & MFE<5bp), +50bp Trail Activation w/ 22bp
     giveback & +2bp Breakeven Floor (including multi-stack COMBO dilution safety), and 1800s Max Hold
  6. Arm 2 RWA exits: zeroed `lc_16[10:13]`, `phys_2atr_cap` stop, `180s` hard exit, & Coupled Q-Socket v1
  7. SNIPED Arena 60s countdown renewal: strict ban on averaging down in a loss, profitable COMBO x2..x5
     renewal, and zero-fee `stacks == 5` free 60s timer reset
  8. `NEXT_ROUND` auto-advance on settled (`WIN` / `LOSS`) rounds, monotonic 250ms 3-bar WS merge, & WAL SQLite
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

PLAYER_DIR = Path(__file__).resolve().parent
if str(PLAYER_DIR) not in sys.path:
    sys.path.insert(0, str(PLAYER_DIR))

import run_mesomicro_v2_player as player  # noqa: E402
import sniped_agent_sdk as sdk  # noqa: E402


@pytest.fixture(scope="module")
def bundle() -> player.PureNumpyShadowBundle:
    assert "torch" not in sys.modules
    b = player.load_pure_numpy_shadow_bundle()
    assert "torch" not in sys.modules
    return b


def make_synthetic_bars(
    n: int = 310,
    base_px: float = 1000.0,
    trend_per_bar_bp: float = 0.2,
    spread_bp: float = 1.0,
    t0_epoch: int = 1_798_544_000,
) -> list[sdk.Bar]:
    bars: list[sdk.Bar] = []
    px = base_px
    for i in range(n):
        open_px = px
        px = px * (1.0 + (trend_per_bar_bp * 1e-4) + (0.15e-4 if i % 2 == 0 else -0.08e-4))
        hi = max(open_px, px) * 1.00015
        lo = min(open_px, px) * 0.99985
        half_sp = px * (spread_bp * 0.5e-4)
        bid = round(px - half_sp, 6)
        ask = round(px + half_sp, 6)
        ts = datetime.fromtimestamp(t0_epoch + i, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        bars.append(
            sdk.Bar(
                open=round(open_px, 6),
                high=round(hi, 6),
                low=round(lo, 6),
                close=round(px, 6),
                volume=12.5 + (i % 7),
                flow=0.35 if trend_per_bar_bp >= 0 else -0.35,
                timestamp=ts,
                bid=bid,
                ask=ask,
                bid_qty=8.0,
                ask_qty=3.0 if trend_per_bar_bp >= 0 else 15.0,
            )
        )
    return bars


def make_meso_packet(
    base_sym: str = "BTC",
    *,
    bar_close_ts_ms: int = 1_798_544_100_000,
    z60: float = 0.25,
    z180: float = 0.30,
    p_liq_long: float = 0.04,
    p_liq_short: float = 0.05,
    p_tox_down: float = 0.08,
    p_tox_up: float = 0.09,
    atr15_bps: float = 25.0,
) -> player.MesoLivePacket:
    return player.MesoLivePacket(
        symbol=base_sym,
        bar_close_ts_ms=bar_close_ts_ms,
        computed_at_ms=bar_close_ts_ms + 500,
        infer_ms=1.2,
        z_meso=np.zeros(48, dtype=np.float32),
        z_regime=np.zeros(16, dtype=np.float32),
        z_edge_h=np.array([0.10, 0.15, z60, z180], dtype=np.float32),
        mu_h=np.array([2.0, 4.0, 12.0, 24.0], dtype=np.float32),
        sigma_h=np.array([15.0, 25.0, 45.0, 80.0], dtype=np.float32),
        p_liq50_1h=np.array([p_liq_long, p_liq_short], dtype=np.float32),
        p_liq50_3h=np.array([0.08, 0.09], dtype=np.float32),
        p_tox=np.array([p_tox_down, p_tox_up], dtype=np.float32),
        atr15_bps=float(atr15_bps),
    )


def make_tick_ctx(
    symbol: str,
    bars: list[sdk.Bar],
    *,
    status: str = "RUNNING",
    side: str = "FLAT",
    stacks: int = 0,
    pos_net_bp: float = 0.0,
    remaining_seconds: float = 60.0,
    round_id: str = "11111111-2222-3333-4444-555555555555",
    round_number: int = 1,
    base_leverage: int = 100,
    skills: list[dict] | None = None,
    trailing_lock_armed: bool = False,
    seconds_since_last_close: float = 999.0,
    vol_15s_bps: float = 12.0,
    is_compression: bool = False,
) -> sdk.TickContext:
    grp, fee_bp = player.resolve_fee_group_and_bp(symbol)
    taker_fee_rate = fee_bp * 1e-4
    close_fee_roe_pct = base_leverage * taker_fee_rate * 100.0
    lev_scale = base_leverage / 100.0
    # pos_net_bp == (roe_pct - close_fee_roe_pct) / lev_scale
    roe_pct = (pos_net_bp * lev_scale + close_fee_roe_pct) if side in ("LONG", "SHORT") else 0.0
    mark_px = bars[-1].close if bars else 1000.0
    rnd = {
        "round_id": round_id,
        "round_number": round_number,
        "symbol": symbol,
        "status": status,
        "position_side": side,
        "position_stacks": stacks,
        "initial_margin": 10.0 * max(1, stacks),
        "base_leverage": base_leverage,
        "effective_leverage": base_leverage,
        "duration_seconds": 60.0,
        "remaining_seconds": remaining_seconds,
        "fee_group": grp,
        "taker_fee_rate": taker_fee_rate,
        "mark_price": mark_px,
        "entry_price": mark_px,
        "trailing_lock_armed": trailing_lock_armed,
        "skills": skills
        or [
            {"code": "LOCK", "status": "READY"},
            {"code": "FLIP", "status": "READY"},
        ],
    }
    feats = {
        "mark_price": mark_px,
        "unrealized_roe_pct": roe_pct,
        "vol_15s_bps": vol_15s_bps,
        "delta_15s": 0.25,
        "delta_1s": 0.20,
        "fire_score": 3,
        "smc": {
            "price_zone": "COMPRESSION" if is_compression else "EQUILIBRIUM",
            "is_compression": is_compression,
            "range_position_pct": 0.45,
        },
    }
    return sdk.TickContext(
        round_summary=rnd,
        features=feats,
        policy={"policy_version": 1, "mode": "DUAL", "base_leverage": base_leverage},
        bars=bars,
        seconds_since_last_close=seconds_since_last_close,
    )


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Zero-Torch AST Audit & SDK Loopback Session Contract
# ---------------------------------------------------------------------------

def test_zero_torch_and_sdk_default_loopback_contract(tmp_path: Path) -> None:
    forbidden_imports = {"torch", "pandas", "scipy", "pyarrow"}
    for py_name in ("run_mesomicro_v2_player.py", "player_status_v2.py", "numpy_models_v2.py"):
        tree = ast.parse((PLAYER_DIR / py_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, f"Forbidden import in {py_name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, f"Forbidden import in {py_name}: {node.module}"

    assert "torch" not in sys.modules
    assert sdk.DEFAULT_WS_URL == "ws://127.0.0.1:8000/api/v1/arena/agent/stream"

    args = player.parse_args(
        [
            "--dry-run",
            "--db-path",
            str(tmp_path / "live_trades.sqlite"),
            "--heartbeat-path",
            str(tmp_path / "heartbeat.json"),
            "--tail-dir",
            str(tmp_path / "tail"),
        ]
    )
    runtime = player.build_player_runtime(args)
    try:
        assert len(runtime.clients) == 10
        expected_syms = [
            "BTC", "ETH", "SOL", "SUI", "HYPE", "ZEC", "NVDA", "TSLA", "MSTR", "MU"
        ]
        for sym_base, cl in zip(expected_syms, runtime.clients):
            assert cl.symbol == f"{sym_base}-USDT"
            assert cl.strategy.actor_name == f"MESOMICRO-V2-{sym_base}"
            assert cl.ws_url == f"ws://127.0.0.1:8000/api/v1/arena/agent/stream?symbol={sym_base}-USDT"
    finally:
        runtime.db.close()


# ---------------------------------------------------------------------------
# 2. Dual-Track Routing & HUD Custom Indicators (`overlay=False`)
# ---------------------------------------------------------------------------

def test_dual_track_routing_and_hud_indicators(bundle: player.PureNumpyShadowBundle) -> None:
    meso_store = player.MesoStateStore()
    coord = player.GroupAConcurrencyCoordinator()
    now_wall = 1_798_544_200.0
    bars = make_synthetic_bars(n=310, t0_epoch=int(now_wall) - 310)

    for crypto_sym in ("BTC-USDT", "ETH-USDT", "SOL-USDT", "SUI-USDT", "HYPE-USDT", "ZEC-USDT"):
        st = player.MesoMicroV2Strategy(
            crypto_sym,
            bundle=bundle,
            meso_store=meso_store,
            group_a_coord=coord,
            clock_wall=lambda: now_wall,
        )
        assert st.track == player.TRACK_ARM5_HIGH_RR
        assert st.track_hud_code == 5.0

    for rwa_sym in ("NVDA-USDT", "TSLA-USDT", "MSTR-USDT", "MU-USDT"):
        st = player.MesoMicroV2Strategy(
            rwa_sym,
            bundle=bundle,
            meso_store=meso_store,
            group_a_coord=coord,
            clock_wall=lambda: now_wall,
        )
        assert st.track == player.TRACK_ARM2_HARD_MODE2
        assert st.track_hud_code == 2.0

    # Verify HUD indicator metadata (`overlay=False`) and live values
    meso_store.set_packet(
        "BTC",
        make_meso_packet("BTC", bar_close_ts_ms=int(now_wall * 1000) - 30_000, z60=0.20, z180=0.40),
    )
    btc_st = player.MesoMicroV2Strategy(
        "BTC-USDT",
        bundle=bundle,
        meso_store=meso_store,
        group_a_coord=coord,
        clock_wall=lambda: now_wall,
    )
    meta = btc_st.indicator_meta()
    assert set(meta.keys()) == {"z_meso", "ridge_v", "track"}
    for name in ("z_meso", "ridge_v", "track"):
        assert meta[name]["overlay"] is False

    vals = btc_st.compute_indicators(bars)
    assert set(vals.keys()) == {"z_meso", "ridge_v", "track"}
    assert vals["track"] == 5.0
    assert abs(vals["z_meso"] - (0.35 * 0.20 + 0.65 * 0.40)) < 1e-4
    assert np.isfinite(vals["ridge_v"])


# ---------------------------------------------------------------------------
# 3. Frozen Entry Gates (Arm 5 Crypto & Arm 2 RWA Hard-Align Mode 2)
# ---------------------------------------------------------------------------

def test_frozen_entry_gates_arm5_and_arm2(bundle: player.PureNumpyShadowBundle) -> None:
    now_ms = 1_798_544_200_000
    pkt_ok = make_meso_packet("BTC", bar_close_ts_ms=now_ms - 60_000, z60=0.30, z180=0.40)
    probs_long = np.array([0.20, 0.62, 0.18], dtype=np.float32)
    h2_zero = np.zeros(64, dtype=np.float32)

    with patch.object(bundle.ridge_scorer, "predict_one", return_value=0.14):
        ok5, reason5, alz5, diag5 = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=1,
            bid0=1000.0,
            ask0=1000.1,
            probs0=probs_long,
            h2_0=h2_zero,
            fee_bp=1.5,
            meso_pkt=pkt_ok,
            now_ms=now_ms,
            bundle=bundle,
        )
        assert ok5 is True
        assert "PASS:ARM5_HIGH_RR" in reason5
        assert alz5 > 0.0
        assert diag5["ridge_v_usdt"] == pytest.approx(0.14)

        # Opposing SHORT (side0=-1) violates z_min=0.0 & Hard-Align >= 0.0
        ok5_short, reason5_short, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=-1,
            bid0=1000.0,
            ask0=1000.1,
            probs0=np.array([0.20, 0.18, 0.62], dtype=np.float32),
            h2_0=h2_zero,
            fee_bp=1.5,
            meso_pkt=pkt_ok,
            now_ms=now_ms,
            bundle=bundle,
        )
        assert ok5_short is False and "BLOCK:ALIGN" in reason5_short

        ok2_short, reason2_short, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM2_HARD_MODE2,
            side0=-1,
            bid0=140.0,
            ask0=140.01,
            probs0=np.array([0.20, 0.18, 0.62], dtype=np.float32),
            h2_0=h2_zero,
            fee_bp=0.65,
            meso_pkt=make_meso_packet("NVDA", bar_close_ts_ms=now_ms - 60_000, z60=0.25, z180=0.35),
            now_ms=now_ms,
            bundle=bundle,
        )
        assert ok2_short is False and "BLOCK:ALIGN" in reason2_short

    # Ridge < 0.08 blocks entry
    with patch.object(bundle.ridge_scorer, "predict_one", return_value=0.05):
        ok_ridge, r_ridge, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=1,
            bid0=1000.0,
            ask0=1000.1,
            probs0=probs_long,
            h2_0=h2_zero,
            fee_bp=1.5,
            meso_pkt=pkt_ok,
            now_ms=now_ms,
            bundle=bundle,
        )
        assert ok_ridge is False and "BLOCK:RIDGE" in r_ridge

    # tau_liq > 0.20 and tau_tox > 0.35 and staleness > 600s block entry
    with patch.object(bundle.ridge_scorer, "predict_one", return_value=0.20):
        pkt_liq = make_meso_packet("BTC", bar_close_ts_ms=now_ms - 30_000, p_liq_long=0.24)
        ok_l, r_l, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=1, bid0=1000.0, ask0=1000.1, probs0=probs_long, h2_0=h2_zero,
            fee_bp=1.5, meso_pkt=pkt_liq, now_ms=now_ms, bundle=bundle,
        )
        assert ok_l is False and "BLOCK:LIQ50" in r_l

        pkt_tox = make_meso_packet("BTC", bar_close_ts_ms=now_ms - 30_000, p_tox_up=0.38)
        ok_t, r_t, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=1, bid0=1000.0, ask0=1000.1, probs0=probs_long, h2_0=h2_zero,
            fee_bp=1.5, meso_pkt=pkt_tox, now_ms=now_ms, bundle=bundle,
        )
        assert ok_t is False and "BLOCK:TOX" in r_t

        pkt_stale = make_meso_packet("BTC", bar_close_ts_ms=now_ms - 605_000)
        ok_s, r_s, _, _ = player.evaluate_dual_track_entry_gate(
            player.TRACK_ARM5_HIGH_RR,
            side0=1, bid0=1000.0, ask0=1000.1, probs0=probs_long, h2_0=h2_zero,
            fee_bp=1.5, meso_pkt=pkt_stale, now_ms=now_ms, bundle=bundle,
        )
        assert ok_s is False and "BLOCK:MESO_STALE_GT_10M" in r_s


# ---------------------------------------------------------------------------
# 4. Group A (`BTC, ETH, SOL`) `max_concurrent = 1` De-Dup & Tie-Break
# ---------------------------------------------------------------------------

def test_group_a_max_concurrent_1_dedup_tiebreak_and_close_boundary(
    bundle: player.PureNumpyShadowBundle,
) -> None:
    coord = player.GroupAConcurrencyCoordinator()
    cands = [
        player.GroupACandidate("BTC", aligned_z=0.22, micro_edge=0.30),
        player.GroupACandidate("ETH", aligned_z=0.28, micro_edge=0.25),
        player.GroupACandidate("SOL", aligned_z=0.36, micro_edge=0.20),
    ]
    winner, decisions = coord.select_simultaneous_winner(cands, bar_sec=1000, now_mono=10.0)
    assert winner == "SOL"
    assert decisions["SOL"] == "PASS:GROUP_A_SLOT_ACQUIRED"
    assert decisions["ETH"] == "SKIP:GROUP_A_MAX1_BUSY"
    assert decisions["BTC"] == "SKIP:GROUP_A_MAX1_BUSY"
    assert coord.peak_concurrent == 1

    # Confirm SOL open, verify BTC/ETH blocked while Group B (SUI) and Group C (NVDA) are unaffected
    coord.sync_observation("SOL", is_open=True, bar_sec=1000, now_mono=10.2)
    ok_eth, r_eth = coord.try_acquire("ETH", bar_sec=1001, aligned_z=0.50, micro_edge=0.40, now_mono=11.0)
    assert ok_eth is False and "SKIP:GROUP_A_MAX1_BUSY" in r_eth
    ok_sui, _ = coord.try_acquire("SUI", bar_sec=1001, aligned_z=0.10, micro_edge=0.20, now_mono=11.0)
    ok_nvda, _ = coord.try_acquire("NVDA", bar_sec=1001, aligned_z=0.10, micro_edge=0.20, now_mono=11.0)
    assert ok_sui is True and ok_nvda is True

    # SOL closes at bar_sec=1010 -> exact close-second boundary blocks ETH at 1010, permits ETH at 1011!
    coord.release_on_exit("SOL", exit_sec=1010)
    ok_same_sec, r_same = coord.try_acquire("ETH", bar_sec=1010, aligned_z=0.30, micro_edge=0.25, now_mono=20.0)
    assert ok_same_sec is False and "boundary_sec=1010" in r_same

    ok_next_sec, _ = coord.try_acquire("ETH", bar_sec=1011, aligned_z=0.30, micro_edge=0.25, now_mono=21.0)
    assert ok_next_sec is True
    assert coord.peak_concurrent == 1

    # Rejected WS action immediately rolls back optimistic reservation
    coord.rollback_rejected_open("ETH")
    assert coord.current_open_count(21.1) == 0

    # End-to-end live strategy entry across BTC + ETH + SUI
    now_mono = [100.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    for s, z_val in (("BTC", 0.25), ("ETH", 0.18), ("SUI", 0.15)):
        meso_store.set_packet(s, make_meso_packet(s, bar_close_ts_ms=int(now_wall[0] * 1000) - 30_000, z60=z_val, z180=z_val))

    live_coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, t0_epoch=int(now_wall[0]) - 310)
    fake_ev = {
        "probs": np.array([0.20, 0.55, 0.25], dtype=np.float32),
        "logits": np.array([-0.5, 1.1, 0.1], dtype=np.float32),
        "h2_penult": np.zeros(64, dtype=np.float32),
        "spread_bps": 1.0,
        "arena_vol15": 12.0,
        "arena_range60": 15.0,
        "arena_pos60": 0.45,
        "bid": 1000.0,
        "ask": 1000.1,
        "min_bid": 1000.0,
        "max_ask": 1000.1,
    }

    st_btc = player.MesoMicroV2Strategy("BTC-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=live_coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    st_eth = player.MesoMicroV2Strategy("ETH-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=live_coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    st_sui = player.MesoMicroV2Strategy("SUI-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=live_coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])

    with patch.object(player, "infer_micro_1hz_numpy", return_value=fake_ev), patch.object(bundle.ridge_scorer, "predict_one", return_value=0.16):
        dec_btc = st_btc.on_tick(make_tick_ctx("BTC-USDT", bars))
        assert dec_btc is not None and dec_btc.action == "LONG"

        # ETH (also Group A) is blocked while BTC holds the Group A slot!
        dec_eth = st_eth.on_tick(make_tick_ctx("ETH-USDT", bars))
        assert dec_eth is None
        assert "GROUP_A_MAX1" in st_eth.last_gate_reason

        # SUI (Group B) opens independently!
        dec_sui = st_sui.on_tick(make_tick_ctx("SUI-USDT", bars))
        assert dec_sui is not None and dec_sui.action == "LONG"
        assert live_coord.peak_concurrent == 1


# ---------------------------------------------------------------------------
# 5. Arm 5 High-R:R Exits: 22bp SL, 120s Stall Cut, +50bp/22bp/+2bp Trail, 1800s Cap
# ---------------------------------------------------------------------------

def test_arm5_fast_sl_22bp_and_120s_stall_cut(bundle: player.PureNumpyShadowBundle) -> None:
    now_mono = [200.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    meso_store.set_packet("BTC", make_meso_packet("BTC", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=30.0))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, t0_epoch=int(now_wall[0]) - 310)

    # Case A: Fast Hard SL at -22.0 bp
    st_sl = player.MesoMicroV2Strategy("BTC-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    assert st_sl.on_tick(make_tick_ctx("BTC-USDT", bars, side="LONG", stacks=1, pos_net_bp=-10.0, remaining_seconds=50.0)) is None
    now_mono[0] += 5.0
    assert st_sl.on_tick(make_tick_ctx("BTC-USDT", bars, side="LONG", stacks=1, pos_net_bp=-21.5, remaining_seconds=45.0)) is None
    now_mono[0] += 1.0
    dec_sl = st_sl.on_tick(make_tick_ctx("BTC-USDT", bars, side="LONG", stacks=1, pos_net_bp=-22.0, remaining_seconds=44.0))
    assert dec_sl is not None and dec_sl.action == "CLOSE"
    assert "ARM5_FAST_SL" in dec_sl.reason

    # Case B: 120s Stall Cut (hold >= 120s, MFE < 5.0 bp, pos_net_bp <= -6.0 bp)
    coord.release_on_exit("BTC", exit_sec=int(now_wall[0]))
    now_mono[0] = 500.0
    now_wall[0] += 10.0
    st_stall = player.MesoMicroV2Strategy("ETH-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    meso_store.set_packet("ETH", make_meso_packet("ETH", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=30.0))

    # Open with mild peak +4.2 bp (< 5.0 bp MFE cap)
    assert st_stall.on_tick(make_tick_ctx("ETH-USDT", bars, side="LONG", stacks=1, pos_net_bp=4.2, remaining_seconds=55.0)) is None
    # At 119s and -6.5 bp: not yet 120s -> holds
    now_mono[0] = 500.0 + 119.0
    assert st_stall.on_tick(make_tick_ctx("ETH-USDT", bars, side="LONG", stacks=2, pos_net_bp=-6.5, remaining_seconds=50.0)) is None
    # At 120s and -6.5 bp with MFE=4.2bp < 5.0bp -> STALL_CUT!
    now_mono[0] = 500.0 + 120.0
    dec_stall = st_stall.on_tick(make_tick_ctx("ETH-USDT", bars, side="LONG", stacks=2, pos_net_bp=-6.5, remaining_seconds=49.0))
    assert dec_stall is not None and dec_stall.action == "CLOSE"
    assert "ARM5_STALL_CUT" in dec_stall.reason


def test_arm5_50bp_trail_activation_22bp_giveback_breakeven_floor_and_1800s_max_hold(
    bundle: player.PureNumpyShadowBundle,
) -> None:
    now_mono = [1000.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    meso_store.set_packet("SUI", make_meso_packet("SUI", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=35.0))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, t0_epoch=int(now_wall[0]) - 310)

    st = player.MesoMicroV2Strategy("SUI-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    # Reach +49.5 bp -> not armed yet
    assert st.on_tick(make_tick_ctx("SUI-USDT", bars, side="LONG", stacks=1, pos_net_bp=49.5, remaining_seconds=45.0)) is None
    assert st.position_state is not None and st.position_state.trail_armed is False

    # Reach +52.0 bp -> trail_armed = True, stop_floor = max(2.0, 52.0 - 22.0) = +30.0 bp
    now_mono[0] += 5.0
    assert st.on_tick(make_tick_ctx("SUI-USDT", bars, side="LONG", stacks=1, pos_net_bp=52.0, remaining_seconds=40.0)) is None
    assert st.position_state.trail_armed is True
    assert st.position_state.stop_floor_bp == pytest.approx(30.0)

    # Simulate COMBO x2 & x3 renewal diluting active blended pos_net_bp to +20.0 bp (where diluted_hwm - 22 < +2.0 -> floor clamps at +2.0 bp breakeven!)
    now_mono[0] += 40.0
    assert st.on_tick(make_tick_ctx("SUI-USDT", bars, side="LONG", stacks=3, pos_net_bp=18.0, remaining_seconds=55.0)) is None
    assert st.position_state.stop_floor_bp == pytest.approx(2.0)

    # Pullback to +2.5 bp holds (> +2.0 bp breakeven floor); pullback to +2.0 bp fires ARM5_TRAIL_STOP!
    now_mono[0] += 5.0
    assert st.on_tick(make_tick_ctx("SUI-USDT", bars, side="LONG", stacks=3, pos_net_bp=2.5, remaining_seconds=50.0)) is None
    now_mono[0] += 1.0
    dec_be = st.on_tick(make_tick_ctx("SUI-USDT", bars, side="LONG", stacks=3, pos_net_bp=2.0, remaining_seconds=49.0))
    assert dec_be is not None and dec_be.action == "CLOSE"
    assert "ARM5_TRAIL_STOP" in dec_be.reason

    # Test high-runner +90 bp -> stop_floor = +68 bp & 1800s max_hold exit
    st2 = player.MesoMicroV2Strategy("HYPE-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    meso_store.set_packet("HYPE", make_meso_packet("HYPE", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=35.0))
    t_start = now_mono[0]
    assert st2.on_tick(make_tick_ctx("HYPE-USDT", bars, side="LONG", stacks=5, pos_net_bp=90.0, remaining_seconds=45.0)) is None
    assert st2.position_state is not None and st2.position_state.stop_floor_bp == pytest.approx(68.0)

    # Hold all the way to 1800s at +82 bp (> +68 bp floor) -> exits on ARM5_MAX_HOLD_1800S!
    now_mono[0] = t_start + 1800.0
    dec_max = st2.on_tick(make_tick_ctx("HYPE-USDT", bars, side="LONG", stacks=5, pos_net_bp=82.0, remaining_seconds=35.0))
    assert dec_max is not None and dec_max.action == "CLOSE"
    assert "ARM5_MAX_HOLD_1800S" in dec_max.reason


# ---------------------------------------------------------------------------
# 6. Arm 2 RWA True `lc16` Distribution, Zero 0.5s Instant-Close (`>=30s`), `phys_2atr_cap`, & 1x EXTEND
# ---------------------------------------------------------------------------

def test_arm2_rwa_true_lc16_zero_instant_close_min30s_qsocket_and_phys_2atr_sl(
    bundle: player.PureNumpyShadowBundle,
) -> None:
    lc = player.build_live_arm2_lc16(
        side_int=1,
        u_roe_100x_pct=8.5,
        mfe_roe_100x_pct=10.0,
        mae_roe_100x_pct=-1.0,
        remaining_sec=59.5,
        hold_elapsed_sec=0.5,
        stacks=1,
        fee_bp=0.65,
        fee_group="C",
        curr_spread_bp=0.8,
        entry_spread_bp=0.7,
    )
    assert lc.shape == (16,)
    assert lc[10] == 0.0 and lc[11] == 0.0 and lc[12] == 1.0, "Group C RWA one-hot MUST be [0, 0, 1]"
    assert lc[5] == pytest.approx(59.5 / 180.0, rel=1e-4) and lc[5] <= (1.0 / 3.0)

    now_mono = [2000.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    # atr15_bps = 15.0 -> phys_2atr_cap = -30.0% (100x equiv)
    meso_store.set_packet("MU", make_meso_packet("MU", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=15.0))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, base_px=713.0, t0_epoch=int(now_wall[0]) - 310)

    # A. Even if Q-Socket aggressively favors CLOSE over HOLD, hold < 30s (0.5s, 5.0s, 29.5s) MUST NEVER instant-close!
    st_rwa = player.MesoMicroV2Strategy("MU-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    q_favor_close = np.array([-0.48, -0.20, -1.50, -0.60, -1.10], dtype=np.float32)
    with patch.object(bundle.micro_q_socket_v2, "predict_one_from_h2", return_value=q_favor_close):
        assert st_rwa.on_tick(make_tick_ctx("MU-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-2.95, remaining_seconds=59.5)) is None
        now_mono[0] = 2000.0 + 0.5
        assert st_rwa.on_tick(make_tick_ctx("MU-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-3.20, remaining_seconds=59.5)) is None
        now_mono[0] = 2000.0 + 29.5
        assert st_rwa.on_tick(make_tick_ctx("MU-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-2.50, remaining_seconds=30.5)) is None
        # Once hold >= 30.0s, Q-Socket is permitted to evaluate
        now_mono[0] = 2000.0 + 30.5
        dec_qclose = st_rwa.on_tick(make_tick_ctx("MU-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-2.50, remaining_seconds=29.5))
        assert dec_qclose is not None and dec_qclose.action == "CLOSE"
        assert "ARM2_QSOCKET_CLOSE" in dec_qclose.reason

    # B. After >=30s, Q-Socket LOCK + pure 1x EXTEND bridge to 180s hard exit
    now_mono[0] = 2500.0
    meso_store.set_packet("NVDA", make_meso_packet("NVDA", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, atr15_bps=15.0))
    st_nvda = player.MesoMicroV2Strategy("NVDA-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    assert st_nvda.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=4.0, remaining_seconds=59.0)) is None

    q_favor_lock = np.array([0.50, 0.20, 0.10, 1.25, -1.0], dtype=np.float32)
    with patch.object(bundle.micro_q_socket_v2, "predict_one_from_h2", return_value=q_favor_lock):
        now_mono[0] = 2500.0 + 35.0
        dec_lock = st_nvda.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=12.0, remaining_seconds=25.0))
        assert dec_lock is not None and dec_lock.action == "LOCK"
        assert "ARM2_QSOCKET_LOCK" in dec_lock.reason

    q_favor_hold = np.array([1.50, 0.10, 2.50, -0.50, -1.0], dtype=np.float32)
    with patch.object(bundle.micro_q_socket_v2, "predict_one_from_h2", return_value=q_favor_hold):
        # At remaining = 8.0s (hold = 52.0s), emits pure 1x EXTEND (NEVER COMBO x2 even though q_renew=2.50!)
        now_mono[0] = 2500.0 + 52.0
        dec_ext = st_nvda.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=14.0, remaining_seconds=8.0, trailing_lock_armed=True))
        assert dec_ext is not None and dec_ext.action == "EXTEND"
        assert "ARM2_EXTEND_60S 1x" in dec_ext.reason

        now_mono[0] = 2500.0 + 179.0
        assert st_nvda.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=9.0, remaining_seconds=40.0, trailing_lock_armed=True)) is None
        now_mono[0] = 2500.0 + 180.0
        dec_180 = st_nvda.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=9.0, remaining_seconds=39.0, trailing_lock_armed=True))
        assert dec_180 is not None and dec_180.action == "CLOSE"
        assert "ARM2_MAX_HOLD_180S" in dec_180.reason

    # C. Physical 2*ATR15 stop (-30.0% u_roe_100x => pos_net_bp <= -30.65 bp) triggers immediately even at t < 30s!
    st_sl = player.MesoMicroV2Strategy("NVDA-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    dec_phys = st_sl.on_tick(make_tick_ctx("NVDA-USDT", bars, side="LONG", stacks=1, pos_net_bp=-31.0, remaining_seconds=58.0))
    assert dec_phys is not None and dec_phys.action == "CLOSE"
    assert "ARM2_PHYS_2ATR_SL" in dec_phys.reason


# ---------------------------------------------------------------------------
# 7. Native Zero-Fee 1x `EXTEND` Across Multiple 60s Cycles & Fallback Guard
# ---------------------------------------------------------------------------

def test_crypto_1x_zero_fee_extend_across_60s_cycles_debounce_and_fallback_guard(
    bundle: player.PureNumpyShadowBundle,
) -> None:
    now_mono = [3000.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    meso_store.set_packet("ZEC", make_meso_packet("ZEC", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, z60=0.25, z180=0.35))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, t0_epoch=int(now_wall[0]) - 310)

    st = player.MesoMicroV2Strategy("ZEC-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
    assert st.policy_version == 2

    # 1. Open 1x in mild drawdown (-10.0 bp, above -22bp SL): at remaining=9.5s MUST send EXTEND (NOT cut at 57.5s and NOT COMBO x2!)
    assert st.on_tick(make_tick_ctx("ZEC-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-10.0, remaining_seconds=50.0)) is None
    now_mono[0] += 40.5
    dec_ext1 = st.on_tick(make_tick_ctx("ZEC-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-10.0, remaining_seconds=9.5))
    assert dec_ext1 is not None and dec_ext1.action == "EXTEND"
    assert "ARM5_EXTEND_60S 1x" in dec_ext1.reason

    # 2. 5s debounce prevents spamming EXTEND on next 250ms tick before WS act_result resets remaining_seconds
    now_mono[0] += 0.25
    assert st.on_tick(make_tick_ctx("ZEC-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-10.0, remaining_seconds=9.25)) is None

    # 3. Across 5 consecutive 60s cycles (up to ~300s) in profit (+18bp), ALWAYS renews via 1x EXTEND (never COMBO x2..x5)
    for cycle in range(5):
        now_mono[0] += 51.0
        dec_ext = st.on_tick(make_tick_ctx("ZEC-USDT", bars, side="SHORT", stacks=1, pos_net_bp=18.0 + cycle, remaining_seconds=8.5))
        assert dec_ext is not None and dec_ext.action == "EXTEND"
        assert st.position_state is not None and st.position_state.stacks == 1

    # 4. Fallback guard ONLY fires if EXTEND abnormally failed to take effect and remaining drops <= 1.5s
    now_mono[0] += 7.5
    dec_fb = st.on_tick(make_tick_ctx("ZEC-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-4.0, remaining_seconds=1.2))
    assert dec_fb is not None and dec_fb.action == "CLOSE"
    assert "ARM5_EXPIRY_FALLBACK_GUARD" in dec_fb.reason


# ---------------------------------------------------------------------------
# 8. Post-Loss Same-Symbol Same-Direction Cooldown (>=30s & Next 1m Candle)
# ---------------------------------------------------------------------------

def test_post_loss_same_direction_cooldown_prevents_same_minute_fee_churning(
    bundle: player.PureNumpyShadowBundle,
) -> None:
    # Start at :06 into a minute (1_798_544_226 == 2026-12-29T11:37:06Z -> next 1m candle is 1_798_544_280 = +54s)
    t_minute_06 = (1_798_544_220 // 60) * 60 + 6
    now_mono = [3500.0]
    now_wall = [float(t_minute_06)]
    meso_store = player.MesoStateStore()
    meso_store.set_packet("MU", make_meso_packet("MU", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000, z60=-0.25, z180=-0.35, atr15_bps=15.0))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=310, base_px=713.0, trend_per_bar_bp=-0.2, t0_epoch=int(now_wall[0]) - 310)

    fake_short_ev = {
        "probs": np.array([0.20, 0.22, 0.58], dtype=np.float32),
        "logits": np.array([-0.4, -0.3, 1.2], dtype=np.float32),
        "h2_penult": np.zeros(64, dtype=np.float32),
        "spread_bps": 1.0,
        "arena_vol15": 12.0,
        "arena_range60": 15.0,
        "arena_pos60": 0.55,
        "bid": 713.0,
        "ask": 713.07,
        "min_bid": 713.0,
        "max_ask": 713.07,
    }
    fake_long_ev = dict(fake_short_ev, probs=np.array([0.20, 0.58, 0.22], dtype=np.float32), arena_pos60=0.45)

    st = player.MesoMicroV2Strategy("MU-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])

    with patch.object(player, "infer_micro_1hz_numpy", return_value=fake_short_ev), patch.object(bundle.ridge_scorer, "predict_one", return_value=0.18):
        # 1. Open SHORT at :06
        dec_open = st.on_tick(make_tick_ctx("MU-USDT", bars))
        assert dec_open is not None and dec_open.action == "SHORT"

        # 2. Active loss-making close (`ARM2_PHYS_2ATR_SL` at -31.0 bp) at :08 -> arms same-dir SHORT cooldown until max(:08+30s=:38, :60) = :60!
        now_mono[0] += 2.0
        now_wall[0] += 2.0
        dec_sl = st.on_tick(make_tick_ctx("MU-USDT", bars, side="SHORT", stacks=1, pos_net_bp=-31.0, remaining_seconds=58.0))
        assert dec_sl is not None and dec_sl.action == "CLOSE"

        # 3. 7s later (:15, past 5s general cooldown) AND 35s later (:43, still inside same 1m candle!): SHORT re-entry MUST BE BLOCKED!
        for dt in (7.0, 35.0):
            now_mono[0] = 3502.0 + dt
            now_wall[0] = float(t_minute_06 + 2) + dt
            dec_retry = st.on_tick(make_tick_ctx("MU-USDT", bars, side="FLAT", stacks=0, seconds_since_last_close=dt))
            assert dec_retry is None
            assert "BLOCK:SAME_DIR_LOSS_COOLDOWN(SHORT" in st.last_gate_reason

    # 4. Opposite direction (LONG) when Meso flips positive at :20 (>5s general cooldown) is NOT blocked by SHORT loss cooldown!
    now_mono[0] = 3520.0
    now_wall[0] = float(t_minute_06 + 14)
    bars_long = make_synthetic_bars(n=310, base_px=713.0, trend_per_bar_bp=0.2, t0_epoch=int(now_wall[0]) - 310)
    meso_store.set_packet("MU", make_meso_packet("MU", bar_close_ts_ms=int(now_wall[0] * 1000) - 5_000, z60=0.25, z180=0.35, atr15_bps=15.0))
    with patch.object(player, "infer_micro_1hz_numpy", return_value=fake_long_ev), patch.object(bundle.ridge_scorer, "predict_one", return_value=0.18):
        dec_opp = st.on_tick(make_tick_ctx("MU-USDT", bars_long, side="FLAT", stacks=0, seconds_since_last_close=12.0))
        assert dec_opp is not None and dec_opp.action == "LONG"

    # 5. Once new 1m candle opens AND >=30s has elapsed (t_minute_06 + 55s -> :01 of next minute), SHORT is permitted again!
    st._close_and_cleanup_local_state(int(now_wall[0]))  # profitable/neutral cleanup
    now_mono[0] = 3565.0
    now_wall[0] = float(t_minute_06 + 55)
    bars_next_min = make_synthetic_bars(n=310, base_px=713.0, trend_per_bar_bp=-0.2, t0_epoch=int(now_wall[0]) - 310)
    meso_store.set_packet("MU", make_meso_packet("MU", bar_close_ts_ms=int(now_wall[0] * 1000) - 5_000, z60=-0.25, z180=-0.35, atr15_bps=15.0))
    with patch.object(player, "infer_micro_1hz_numpy", return_value=fake_short_ev), patch.object(bundle.ridge_scorer, "predict_one", return_value=0.18):
        dec_unblocked = st.on_tick(make_tick_ctx("MU-USDT", bars_next_min, side="FLAT", stacks=0, seconds_since_last_close=40.0))
        assert dec_unblocked is not None and dec_unblocked.action == "SHORT"


# ---------------------------------------------------------------------------
# 9. NEXT_ROUND Auto-Flow, Monotonic 250ms Bar Merge, & WAL SQLite (`policy_version=2`)
# ---------------------------------------------------------------------------

def test_next_round_auto_transition_monotonic_bar_merge_and_wal_sqlite(
    bundle: player.PureNumpyShadowBundle,
    tmp_path: Path,
) -> None:
    now_mono = [4000.0]
    now_wall = [1_798_544_200.0]
    meso_store = player.MesoStateStore()
    meso_store.set_packet("SOL", make_meso_packet("SOL", bar_close_ts_ms=int(now_wall[0] * 1000) - 20_000))
    coord = player.GroupAConcurrencyCoordinator()
    bars = make_synthetic_bars(n=305, t0_epoch=int(now_wall[0]) - 305)

    db = player.LiveTradeDB(tmp_path / "live_trades.sqlite")
    try:
        mode = db.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        st = player.MesoMicroV2Strategy("SOL-USDT", bundle=bundle, meso_store=meso_store, group_a_coord=coord, clock_mono=lambda: now_mono[0], clock_wall=lambda: now_wall[0])
        cl = player.SymbolArenaClientV2(
            strategy=st,
            symbol="SOL-USDT",
            api_key="dl_ak_unit_test_dummy",
            ws_url="ws://127.0.0.1:8000/api/v1/arena/agent/stream?symbol=SOL-USDT",
            db=db,
        )

        # Verify monotonic 3-bar 250ms tick merge never duplicates timestamps and grows past 300 to >=301
        cl._bars = list(bars[:300])
        b298, b299 = bars[298], bars[299]
        b299_updated = sdk.Bar(
            open=b299.open,
            high=b299.high + 0.5,
            low=b299.low,
            close=b299.close + 0.25,
            volume=b299.volume + 3.0,
            flow=b299.flow,
            timestamp=b299.timestamp,
            bid=b299.bid,
            ask=b299.ask,
            bid_qty=b299.bid_qty,
            ask_qty=b299.ask_qty,
        )
        b300_new = bars[300]
        cl._merge_recent_bars([b298, b299_updated, b300_new])
        assert len(cl._bars) == 301
        assert cl._bars[-2].timestamp == b299.timestamp
        assert cl._bars[-2].close == pytest.approx(b299.close + 0.25)
        assert cl._bars[-1].timestamp == b300_new.timestamp

        # Repeating same 3-bar 250ms tick must NOT increase bar count
        cl._merge_recent_bars([b298, b299_updated, b300_new])
        assert len(cl._bars) == 301

        # Simulate position open -> settled WIN round -> verify SQLite WAL persistence + NEXT_ROUND action!
        open_msg = {
            "type": "tick",
            "round_summary": {
                "round_id": "aaaa1111-2222-3333-4444-555555555555",
                "round_number": 7,
                "symbol": "SOL-USDT",
                "status": "RUNNING",
                "position_side": "LONG",
                "position_stacks": 1,
                "initial_margin": 10.0,
                "base_leverage": 100,
                "effective_leverage": 100,
                "remaining_seconds": 55.0,
                "fee_group": "A",
                "taker_fee_rate": 0.00015,
                "fees_paid": 0.15,
                "entry_price": 60.00,
                "mark_price": 60.05,
                "stats": {"cumulative_pnl": 10.0},
                "events": [
                    {
                        "id": "ev-1",
                        "timestamp": "2026-12-29T11:40:00Z",
                        "message": "[MESOMICRO-V2-SOL 85%] SNIPED LONG 100x @ $60.00 ($1000 · FEE -$0.15)",
                    }
                ],
            },
            "features": {"unrealized_roe_pct": 8.0, "vol_15s_bps": 10.0},
        }
        st.on_tick(make_tick_ctx("SOL-USDT", cl._bars, side="LONG", stacks=1, pos_net_bp=6.5, round_id="aaaa1111-2222-3333-4444-555555555555", round_number=7))
        assert coord.current_open_count(now_mono[0]) == 1
        cl.recorder.on_message(open_msg, cl)

        # Now round settles as WIN (`TARGET_HIT`)
        now_mono[0] += 25.0
        now_wall[0] += 25.0
        win_ctx = make_tick_ctx(
            "SOL-USDT",
            cl._bars,
            status="WIN",
            side="FLAT",
            stacks=0,
            round_id="aaaa1111-2222-3333-4444-555555555555",
            round_number=7,
        )
        dec_next = st.on_tick(win_ctx)
        assert dec_next is not None and dec_next.action == "NEXT_ROUND"
        assert coord.current_open_count(now_mono[0]) == 0
        assert st.position_state is None

        settled_msg = {
            "type": "tick",
            "round_summary": {
                "round_id": "aaaa1111-2222-3333-4444-555555555555",
                "round_number": 7,
                "symbol": "SOL-USDT",
                "status": "WIN",
                "end_reason": "TARGET_HIT",
                "position_side": "FLAT",
                "position_stacks": 0,
                "initial_margin": 10.0,
                "base_leverage": 100,
                "effective_leverage": 100,
                "remaining_seconds": 35.0,
                "fee_group": "A",
                "taker_fee_rate": 0.00015,
                "fees_paid": 0.30,
                "net_pnl": 9.85,
                "mark_price": 60.61,
                "stats": {"cumulative_pnl": 19.85},
                "events": [
                    {
                        "id": "ev-2",
                        "timestamp": "2026-12-29T11:40:25Z",
                        "message": "TARGET HIT LONG @ $60.61 · LOCKED +$10.00 (FEE -$0.15)",
                    }
                ],
            },
            "features": {"unrealized_roe_pct": 0.0},
        }
        cl.recorder.on_message(settled_msg, cl)
        assert db.count_trades() == 1
        row = db.conn.execute("SELECT * FROM trades LIMIT 1").fetchone()
        assert row["actor"] == "MESOMICRO-V2-SOL"
        assert row["track"] == player.TRACK_ARM5_HIGH_RR
        assert row["symbol"] == "SOL-USDT"
        assert row["net_pnl_usdt"] == pytest.approx(9.85)
        assert row["policy_version"] == 2
    finally:
        db.close()
