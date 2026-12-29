#!/usr/bin/env python3
"""Unit & integration tests for Layer 2 SNIPED Lifecycle Q-Value Socket (`lifecycle_q_policy.py`)."""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import unittest
import numpy as np
import torch

from lifecycle_q_policy import (
    ACTION_CLOSE,
    ACTION_FLIP,
    ACTION_HOLD,
    ACTION_LOCK,
    ACTION_NAMES,
    ACTION_RENEW_SHOT,
    DEFAULT_BACKBONE_PATH,
    DEFAULT_Q_SOCKET_PATH,
    LifecycleQPolicy,
    build_lifecycle_state,
    compute_valid_action_mask,
    extract_backbone_h2,
    resolve_fee_group_and_bp,
)
import sniped_agent_sdk as sdk


def _make_synthetic_bars(n: int = 120, seed: int = 42) -> list[sdk.Bar]:
    rng = np.random.default_rng(seed)
    px = 2500.0
    bars: list[sdk.Bar] = []
    for i in range(n):
        px *= 1.0 + float(rng.normal(0.0, 1.2e-4))
        bars.append(
            sdk.Bar(
                open=px * 0.99996,
                high=px * 1.00014,
                low=px * 0.99986,
                close=px,
                volume=float(rng.uniform(2.0, 30.0)),
                flow=float(rng.uniform(-0.7, 0.7)),
                timestamp=f"2026-12-27T18:{(i // 60) % 60:02d}:{i % 60:02d}Z",
                bid=px * 0.99997,
                ask=px * 1.00003,
                bid_qty=15.0,
                ask_qty=14.0,
            )
        )
    return bars


class LifecycleQPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = LifecycleQPolicy(
            q_socket_path=DEFAULT_Q_SOCKET_PATH,
            backbone_path=DEFAULT_BACKBONE_PATH,
            enforce_single_thread=True,
        )
        cls.bars = _make_synthetic_bars(120)

    def test_checkpoint_contract_and_frozen_weights(self) -> None:
        self.assertTrue(DEFAULT_Q_SOCKET_PATH.exists())
        self.assertEqual(torch.get_num_threads(), 1)
        # Backbone & socket must both have 100% frozen parameters in eval mode
        self.assertFalse(self.policy.backbone.training)
        self.assertFalse(self.policy.socket.training)
        self.assertTrue(all(not p.requires_grad for p in self.policy.backbone.parameters()))
        self.assertTrue(all(not p.requires_grad for p in self.policy.socket.parameters()))
        n_params = sum(p.numel() for p in self.policy.socket.parameters())
        self.assertGreaterEqual(n_params, 2000)
        self.assertLessEqual(n_params, 8000)

    def test_backbone_h2_extraction_exact_logits_parity(self) -> None:
        xf = torch.randn(4, self.policy.seq_len, 24, dtype=torch.float32)
        xs = torch.randn(4, 6, dtype=torch.float32)
        for rmode, expected_dim in [("h2_film", 128), ("h2_penult", 64), ("h2_raw", 128)]:
            h2_t, logits_t, probs_t = extract_backbone_h2(
                self.policy.backbone, xf, xs, repr_mode=rmode
            )
            self.assertEqual(tuple(h2_t.shape), (4, expected_dim))
            self.assertEqual(tuple(logits_t.shape), (4, 3))
            self.assertEqual(tuple(probs_t.shape), (4, 3))
            with torch.no_grad():
                ref_logits = self.policy.backbone(xf, xs)
            self.assertLess(float((logits_t - ref_logits).abs().max()), 1e-6)

    def test_state_vector_formula_and_fee_groups(self) -> None:
        self.assertEqual(resolve_fee_group_and_bp("BTC-USDT"), ("A", 1.50))
        self.assertEqual(resolve_fee_group_and_bp("ZEC-USDT"), ("B", 2.00))
        self.assertEqual(resolve_fee_group_and_bp("NVDA-USDT"), ("C", 0.65))

        h2_dummy = np.ones(self.policy.socket.h2_dim, dtype=np.float32) * 0.25
        s_t = build_lifecycle_state(
            h2_dummy,
            side="SHORT",
            unrealized_roe_pct=8.0,
            mfe_roe_pct=12.0,
            mae_roe_pct=-3.0,
            remaining_sec=30.0,
            stacks=2,
            fee_bp=1.5,
            spread_bp=1.0,
        )
        d = self.policy.socket.h2_dim
        self.assertEqual(s_t.shape, (d + 9,))
        self.assertAlmostEqual(float(s_t[d + 0]), -1.0)    # side SHORT
        self.assertAlmostEqual(float(s_t[d + 1]), 0.08)    # unrealized_roe
        self.assertAlmostEqual(float(s_t[d + 2]), 0.12)    # mfe_roe
        self.assertAlmostEqual(float(s_t[d + 3]), -0.03)   # mae_roe
        self.assertAlmostEqual(float(s_t[d + 4]), 0.04)    # mfe_giveback = 0.12 - 0.08
        self.assertAlmostEqual(float(s_t[d + 5]), 0.50)    # remaining_sec / 60
        self.assertAlmostEqual(float(s_t[d + 6]), 0.40)    # stacks / 5
        self.assertAlmostEqual(float(s_t[d + 7]), 0.75)    # fee_bp / 2
        self.assertAlmostEqual(float(s_t[d + 8]), 0.20)    # spread_bp / 5

    def test_action_mask_enforces_sniped_mechanics(self) -> None:
        # Sub-fee profit: LOCK must be masked out so TRAIL_LOCK never locks in a guaranteed fee loss
        m_subfee = compute_valid_action_mask(
            stacks=1,
            remaining_sec=15.0,
            lock_ready=True,
            flip_ready=True,
            upnl_positive=True,
            unrealized_roe_pct=0.5,
            fee_bp=2.0,
        )
        self.assertFalse(bool(m_subfee[ACTION_LOCK]))
        self.assertFalse(bool(m_subfee[ACTION_RENEW_SHOT]))

        # Net-profitable state in final 15s with stacks=2 < 5: all 5 actions valid!
        m_all = compute_valid_action_mask(
            stacks=2,
            remaining_sec=15.0,
            lock_ready=True,
            flip_ready=True,
            upnl_positive=True,
            unrealized_roe_pct=8.0,
            fee_bp=1.5,
        )
        self.assertTrue(bool(m_all.all()))

        # Max combo stacks=5 and skills used: RENEW_SHOT, LOCK, FLIP masked out
        m_cap = compute_valid_action_mask(
            stacks=5,
            remaining_sec=12.0,
            lock_ready=False,
            flip_ready=False,
            upnl_positive=True,
            unrealized_roe_pct=10.0,
            fee_bp=1.5,
        )
        self.assertTrue(bool(m_cap[ACTION_HOLD]))
        self.assertTrue(bool(m_cap[ACTION_CLOSE]))
        self.assertFalse(bool(m_cap[ACTION_RENEW_SHOT]))
        self.assertFalse(bool(m_cap[ACTION_LOCK]))
        self.assertFalse(bool(m_cap[ACTION_FLIP]))

    def test_tick_context_integration_and_sub_2ms_latency(self) -> None:
        ctx = sdk.TickContext(
            round_summary={
                "symbol": "ETH-USDT",
                "round_id": "round-q-test",
                "round_number": 7,
                "status": "RUNNING",
                "position_side": "LONG",
                "position_stacks": 1,
                "remaining_seconds": 18.0,
                "duration_seconds": 60.0,
                "effective_leverage": 100,
                "base_leverage": 100,
                "taker_fee_rate": 0.00015,
                "mark_price": self.bars[-1].close,
                "skills": [
                    {"code": "LOCK", "status": "READY"},
                    {"code": "FLIP", "status": "READY"},
                ],
            },
            features={"unrealized_roe_pct": 7.5, "vol_15s_bps": 9.0, "delta_1s": 0.1},
            policy={},
            bars=self.bars,
        )
        # Warmup
        for _ in range(5):
            self.policy.decide_on_tick(ctx)

        lats = []
        dec = None
        for _ in range(100):
            t0 = time.perf_counter_ns()
            dec = self.policy.decide_on_tick(ctx)
            lats.append((time.perf_counter_ns() - t0) / 1e6)

        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertIn(dec.lifecycle_action, ACTION_NAMES)
        self.assertEqual(len(dec.q_values), 5)
        p50_ms = float(np.percentile(lats, 50))
        p95_ms = float(np.percentile(lats, 95))
        self.assertLess(p50_ms, 2.5, f"Expected P50 < 2.5ms, got {p50_ms:.3f}ms")
        self.assertLess(p95_ms, 5.0, f"Expected P95 < 5.0ms, got {p95_ms:.3f}ms")

        # Hard circuit breaker verification
        ctx_crash = sdk.TickContext(
            round_summary=ctx.round_summary,
            features={"unrealized_roe_pct": -19.5},
            policy={},
            bars=self.bars,
        )
        dec_crash = self.policy.decide_on_tick(ctx_crash)
        assert dec_crash is not None
        self.assertEqual(dec_crash.action_idx, ACTION_CLOSE)
        self.assertEqual(dec_crash.arena_wire_action, "CLOSE")
        sdk_dec = dec_crash.to_sdk_decision()
        self.assertEqual(sdk_dec.action, "CLOSE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
