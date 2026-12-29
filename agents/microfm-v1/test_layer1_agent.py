#!/usr/bin/env python3
"""Unit tests for Layer 1 MicroFM probability-stream adaptive exit engine."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_microfm_agent as agent
import sniped_agent_sdk as sdk


def make_bundle(p_th: float = 0.20):
    return SimpleNamespace(
        model=None,
        f_med=np.zeros(1, dtype=np.float32),
        f_iqr=np.ones(1, dtype=np.float32),
        s_med=np.zeros(1, dtype=np.float32),
        s_iqr=np.ones(1, dtype=np.float32),
        seq_len=32,
        base_p_th=p_th,
    )


def make_strategy(p_th: float = 0.20, margin: float = 0.05):
    strat = agent.MicroFMSnipedV4R2Strategy(
        symbol="BTC-USDT",
        bundle=make_bundle(p_th),
        p_th=p_th,
        margin=margin,
    )
    clock = {"t": 100.0}
    strat._now = lambda: clock["t"]
    return strat, clock


def set_probs(strat, p_hold: float, p_l: float, p_s: float):
    def fake_infer(_bars):
        strat.last_probs = [p_hold, p_l, p_s]
        strat.last_logits = [0.0, 0.0, 0.0]
        return p_l, p_s

    strat._infer = fake_infer


def make_ctx(
    side: str = "LONG",
    roe: float = 0.0,
    vol: float = 10.0,
    remaining: float = 50.0,
    stacks: int = 1,
    skills: tuple[str, ...] = (),
    round_id: str = "round-1",
    status: str = "RUNNING",
    delta_1s: float = 0.0,
    leverage: int = 10,
    fee_rate: float = 0.00015,
    bars: list[sdk.Bar] | None = None,
    smc: dict | None = None,
) -> sdk.TickContext:
    round_summary = {
        "symbol": "BTC-USDT",
        "round_id": round_id,
        "round_number": 1,
        "status": status,
        "position_side": side,
        "position_stacks": stacks,
        "remaining_seconds": remaining,
        "duration_seconds": 60.0,
        "effective_leverage": leverage,
        "base_leverage": leverage,
        "taker_fee_rate": fee_rate,
        "mark_price": 100.0,
        "skills": [{"code": code, "status": "READY"} for code in skills],
    }
    features = {
        "unrealized_roe_pct": roe,
        "vol_15s_bps": vol,
        "delta_1s": delta_1s,
        "smc": smc
        if smc is not None
        else {
            "price_zone": "DISCOUNT",
            "is_compression": False,
            "trailing_high": 100.10,
            "trailing_low": 99.90,
            "range_position_pct": 0.50,
        },
    }
    if bars is None:
        bars = [
            sdk.Bar(
                open=100.0,
                high=100.05,
                low=99.95,
                close=100.0,
                volume=1.0,
                flow=0.0,
                timestamp="2026-01-01T00:00:00Z",
                bid=99.99,
                ask=100.01,
                bid_qty=10.0,
                ask_qty=10.0,
            )
        ]
    return sdk.TickContext(
        round_summary=round_summary,
        features=features,
        policy={},
        bars=bars,
        seconds_since_last_close=99.0,
    )


class Layer1ExitEngineTests(unittest.TestCase):
    def test_position_lifecycle_tracking_and_250ms_samples(self):
        strat, clock = make_strategy()
        set_probs(strat, 0.40, 0.30, 0.05)
        dec = strat.on_tick(make_ctx(side="FLAT", roe=0.0, vol=12.0, remaining=50.0))
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "LONG")
        st = strat.position_state
        self.assertIsNotNone(st)
        self.assertEqual(st.side, "LONG")
        self.assertAlmostEqual(st.entry_edge, 0.25, places=6)
        self.assertEqual(st.peak_p_dir, 0.30)
        self.assertEqual(len(st.prob_stream), 1)

        # 0.1s later: update peaks but do not append another 250ms sample yet.
        clock["t"] = 100.1
        set_probs(strat, 0.42, 0.34, 0.06)
        self.assertIsNone(
            strat.on_tick(make_ctx(roe=1.0, vol=12.0, remaining=48.0))
        )
        st = strat.position_state
        self.assertAlmostEqual(st.hold_elapsed_sec, 0.1, places=6)
        self.assertAlmostEqual(st.peak_net_roe, 0.85, places=6)
        self.assertAlmostEqual(st.peak_p_dir, 0.34, places=6)
        self.assertEqual(len(st.prob_stream), 1)

        # 0.35s later: append 250ms probability/vol sample.
        clock["t"] = 100.35
        set_probs(strat, 0.45, 0.35, 0.04)
        self.assertIsNone(
            strat.on_tick(make_ctx(roe=3.0, vol=14.0, remaining=46.0))
        )
        st = strat.position_state
        self.assertAlmostEqual(st.hold_elapsed_sec, 0.35, places=6)
        self.assertEqual(len(st.prob_stream), 2)
        sample = st.prob_stream[-1]
        self.assertAlmostEqual(sample["p_hold"], 0.45)
        self.assertAlmostEqual(sample["p_long"], 0.35)
        self.assertAlmostEqual(sample["p_short"], 0.04)
        self.assertAlmostEqual(sample["vol_15s_bps"], 14.0)

    def test_model_reversal_flip_and_close(self):
        strat, _ = make_strategy()
        set_probs(strat, 0.60, 0.10, 0.30)
        dec = strat.on_tick(
            make_ctx(side="LONG", roe=-5.0, vol=10.0, remaining=40.0, skills=("FLIP",))
        )
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "FLIP")
        self.assertTrue(dec.reason.startswith("MODEL_REVERSAL/FLIP"))
        self.assertEqual(strat.last_exit_tag, "MODEL_REVERSAL/FLIP")

        strat2, _ = make_strategy()
        set_probs(strat2, 0.60, 0.10, 0.30)
        dec2 = strat2.on_tick(make_ctx(side="LONG", roe=-5.0, vol=10.0, remaining=40.0))
        self.assertIsNotNone(dec2)
        self.assertEqual(dec2.action, "CLOSE")
        self.assertTrue(dec2.reason.startswith("MODEL_REVERSAL/CLOSE"))

    def test_alpha_decay_harvest_dynamic_lock_and_close(self):
        # net_roe = 7.85%, vol=10 -> dynamic_lock = 6.0% -> LOCK ready => DYNAMIC_LOCK
        strat, _ = make_strategy()
        set_probs(strat, 0.80, 0.06, 0.10)
        dec = strat.on_tick(
            make_ctx(side="LONG", roe=8.0, vol=10.0, remaining=40.0, skills=("LOCK",))
        )
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "LOCK")
        self.assertTrue(dec.reason.startswith("ALPHA_DECAY_HARVEST/DYNAMIC_LOCK"))

        # Same noise state but net profit below dynamic lock => direct CLOSE bank
        strat2, _ = make_strategy()
        set_probs(strat2, 0.80, 0.06, 0.10)
        dec2 = strat2.on_tick(
            make_ctx(side="LONG", roe=5.0, vol=10.0, remaining=40.0, skills=("LOCK",))
        )
        self.assertIsNotNone(dec2)
        self.assertEqual(dec2.action, "CLOSE")
        self.assertTrue(dec2.reason.startswith("ALPHA_DECAY_HARVEST/CLOSE"))

    def test_vol_env_tp_and_strong_trend_combo(self):
        # vol=10 -> vol_tp=14%; net_roe=14.85% and p_dir below 1.15*p_th => VOL_ENV_TP
        strat, _ = make_strategy()
        set_probs(strat, 0.20, 0.20, 0.10)
        dec = strat.on_tick(make_ctx(side="LONG", roe=15.0, vol=10.0, remaining=40.0))
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "CLOSE")
        self.assertTrue(dec.reason.startswith("VOL_ENV_TP"))

        # Strong trend p_dir >= p_th*1.15: let profit run (no TP close)
        strat2, _ = make_strategy()
        set_probs(strat2, 0.30, 0.30, 0.05)
        self.assertIsNone(
            strat2.on_tick(make_ctx(side="LONG", roe=15.0, vol=10.0, remaining=40.0))
        )

        # At remaining <= 15s strong trend renews combo (max 5 shots)
        dec_combo = strat2.on_tick(
            make_ctx(side="LONG", roe=15.0, vol=10.0, remaining=14.0, stacks=1)
        )
        self.assertIsNotNone(dec_combo)
        self.assertEqual(dec_combo.action, "LONG")
        self.assertIn("COMBO x2", dec_combo.reason)

        dec_max = strat2.on_tick(
            make_ctx(side="LONG", roe=15.0, vol=10.0, remaining=14.0, stacks=5)
        )
        self.assertIsNotNone(dec_max)
        self.assertIn("MAX COMBO x5", dec_max.reason)

    def test_model_stale_cut_after_20s_dead_position(self):
        strat, clock = make_strategy()
        # Entry tick: model no longer strongly supports direction, tiny loss, no MFE.
        set_probs(strat, 0.20, 0.10, 0.08)
        self.assertIsNone(
            strat.on_tick(make_ctx(side="LONG", roe=0.0, vol=10.0, remaining=45.0))
        )
        self.assertAlmostEqual(strat.position_state.hold_elapsed_sec, 0.0)
        clock["t"] = 121.0
        set_probs(strat, 0.20, 0.10, 0.08)
        dec = strat.on_tick(make_ctx(side="LONG", roe=-2.0, vol=10.0, remaining=25.0))
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "CLOSE")
        self.assertTrue(dec.reason.startswith("MODEL_STALE_CUT"))

    def test_hard_sl_remains_flash_crash_backstop(self):
        strat, _ = make_strategy()
        set_probs(strat, 0.20, 0.30, 0.05)
        dec = strat.on_tick(make_ctx(side="LONG", roe=-19.0, vol=10.0, remaining=40.0))
        self.assertIsNotNone(dec)
        self.assertEqual(dec.action, "CLOSE")
        self.assertTrue(dec.reason.startswith("HARD_SL"))

    def test_sqlite_exit_reason_migration_and_recorder_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "trades.sqlite"
            # Simulate a legacy DB created before Layer 1 (full old schema, no exit_reason).
            legacy_schema = agent.LIVE_TRADES_SCHEMA.replace("    exit_reason TEXT,\n", "")
            self.assertNotIn("exit_reason", legacy_schema)
            conn = sqlite3.connect(db_path)
            conn.executescript(legacy_schema)
            conn.commit()
            conn.close()

            db = agent.LiveTradeDB(db_path)
            cols = {row[1] for row in db.conn.execute("PRAGMA table_info(trades)")}
            self.assertIn("exit_reason", cols)

            strat, _ = make_strategy()
            ctx = make_ctx(side="LONG", roe=15.0, vol=10.0, remaining=40.0, round_id="r-rec")
            set_probs(strat, 0.20, 0.20, 0.10)
            dec = strat.on_tick(ctx)
            self.assertEqual(dec.action, "CLOSE")
            self.assertEqual(strat.last_exit_tag, "VOL_ENV_TP")

            recorder = agent.LiveTradeRecorder("BTC-USDT", db, strat)
            client = SimpleNamespace(_bars=[])
            pos = {
                "symbol": "BTC-USDT",
                "round_id": "r-rec",
                "round_number": 1,
                "side": "LONG",
                "entry_ts": 90.0,
                "entry_ts_iso": "2026-01-01T00:01:30+00:00",
                "entry_price": 100.0,
                "entry_bid": 99.99,
                "entry_ask": 100.01,
                "entry_spread_bps": 2.0,
                "initial_margin": 10.0,
                "base_leverage": 10,
                "effective_leverage": 10,
                "fee_group": "A",
                "taker_fee_rate": 0.00015,
                "stacks": 1,
                "max_stacks": 1,
                "fees_paid": 0.01,
                "entry_snapshot": {},
                "entry_logits": {},
                "combo_snapshots": [],
                "peak_roe_pct": 15.0,
                "mae_roe_pct": 0.0,
                "seen_event_ids": set(),
                "policy_version": 0,
            }
            rnd = {
                "symbol": "BTC-USDT",
                "round_id": "r-rec",
                "round_number": 1,
                "status": "LOSS",
                "end_reason": "TIME_UP",
                "mark_price": 101.0,
                "fees_paid": 0.02,
                "initial_margin": 10.0,
                "base_leverage": 10,
                "effective_leverage": 10,
                "fee_group": "A",
            }
            recorder._finalize_position(
                pos=pos,
                rnd=rnd,
                features={},
                policy={},
                all_events=[],
                close_events=[],
                cum_delta=1.5,
                now=100.5,
                client=client,
            )
            row = db.conn.execute(
                "SELECT close_reason, exit_reason FROM trades ORDER BY id DESC LIMIT 1"
            ).fetchone()
            self.assertEqual(row["close_reason"], "TIME_UP")
            self.assertEqual(row["exit_reason"], "VOL_ENV_TP")
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
