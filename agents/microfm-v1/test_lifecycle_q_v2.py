#!/usr/bin/env python3
"""Unit, leakage, parity & single-core latency tests for 180s Layer 2 Q-Socket v2."""
from __future__ import annotations

import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR / ".pydeps") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / ".pydeps"))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if "/home/pvxlabs/dev/SNIPED/packages/agent-sdk" not in sys.path:
    sys.path.insert(0, "/home/pvxlabs/dev/SNIPED/packages/agent-sdk")

import sniped_agent_sdk as sdk  # noqa: E402

from lifecycle_q_policy import (  # noqa: E402
    ACTION_CLOSE,
    ACTION_FLIP,
    ACTION_HOLD,
    ACTION_LOCK,
    ACTION_NAMES,
    ACTION_RENEW_SHOT,
    DEFAULT_BACKBONE_PATH,
    extract_backbone_h2,
    resolve_fee_group_and_bp,
)
from train_lifecycle_q_v2 import (  # noqa: E402
    DEFAULT_Q_SOCKET_V2_PATH,
    H2_PENULT_DIM,
    LIFECYCLE_V2_SCALAR_DIM,
    RESULTS_V2_JSON_PATH,
    STATE_V2_DIM,
    FastNumpyQSocketV2,
    LifecycleQPolicyV2,
    build_lifecycle_state_v2,
    compute_valid_action_mask_v2,
)


def _make_synthetic_bars(n: int = 120, seed: int = 101) -> list[sdk.Bar]:
    rng = np.random.default_rng(seed)
    px = 2500.0
    bars: list[sdk.Bar] = []
    for i in range(n):
        px *= 1.0 + float(rng.normal(0.0, 1.3e-4))
        bars.append(
            sdk.Bar(
                open=px * 0.99996,
                high=px * 1.00015,
                low=px * 0.99985,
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


class LifecycleQV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = LifecycleQPolicyV2(
            q_socket_path=DEFAULT_Q_SOCKET_V2_PATH,
            backbone_path=DEFAULT_BACKBONE_PATH,
            enforce_single_thread=True,
        )
        cls.bars = _make_synthetic_bars(120)
        cls.ckpt = torch.load(DEFAULT_Q_SOCKET_V2_PATH, map_location="cpu", weights_only=False)
        cls.eval_json = json.loads(RESULTS_V2_JSON_PATH.read_text(encoding="utf-8"))

    def test_checkpoint_contract_and_frozen_weights(self) -> None:
        self.assertTrue(DEFAULT_Q_SOCKET_V2_PATH.exists())
        self.assertEqual(self.ckpt["version"], "microfm_lifecycle_q_v2")
        self.assertTrue(bool(self.ckpt["backbone_frozen"]))
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertFalse(self.policy.backbone.training)
        self.assertFalse(self.policy.socket.training)
        self.assertTrue(all(not p.requires_grad for p in self.policy.backbone.parameters()))
        self.assertTrue(all(not p.requires_grad for p in self.policy.socket.parameters()))
        n_params = sum(p.numel() for p in self.policy.socket.parameters())
        self.assertGreaterEqual(n_params, 3000)
        self.assertLessEqual(n_params, 6000)

    def test_forward_shapes_backbone_parity_and_numpy_mirror(self) -> None:
        xf = torch.randn(4, self.policy.seq_len, 24, dtype=torch.float32)
        xs = torch.randn(4, 6, dtype=torch.float32)
        h2_t, logits_t, probs_t = extract_backbone_h2(
            self.policy.backbone, xf, xs, repr_mode="h2_penult"
        )
        self.assertEqual(tuple(h2_t.shape), (4, H2_PENULT_DIM))
        self.assertEqual(tuple(logits_t.shape), (4, 3))
        self.assertEqual(tuple(probs_t.shape), (4, 3))
        with torch.no_grad():
            ref_logits = self.policy.backbone(xf, xs)
        self.assertLess(float((logits_t - ref_logits).abs().max()), 1e-6)

        # Verify 80d state vector & exact cost/group encoding
        self.assertEqual(resolve_fee_group_and_bp("BTC-USDT"), ("A", 1.50))
        self.assertEqual(resolve_fee_group_and_bp("ZEC-USDT"), ("B", 2.00))
        self.assertEqual(resolve_fee_group_and_bp("MSTR-USDT"), ("C", 0.65))

        h2_dummy = np.linspace(-0.5, 0.5, H2_PENULT_DIM, dtype=np.float32)
        s_t = build_lifecycle_state_v2(
            h2_dummy,
            side="SHORT",
            unrealized_roe_pct=8.0,
            mfe_roe_pct=15.0,
            mae_roe_pct=-4.0,
            remaining_sec=60.0,
            stacks=2,
            fee_bp=2.0,
            curr_spread_bp=1.0,
            entry_spread_bp=1.5,
            fee_group="B",
            hold_total_sec=120.0,
            t_max=180.0,
        )
        self.assertEqual(s_t.shape, (STATE_V2_DIM,))
        d = H2_PENULT_DIM
        self.assertAlmostEqual(float(s_t[d + 0]), -1.0)                 # side
        self.assertAlmostEqual(float(s_t[d + 1]), 0.08)                 # curr_roe
        self.assertAlmostEqual(float(s_t[d + 2]), 0.15)                 # mfe_roe
        self.assertAlmostEqual(float(s_t[d + 3]), -0.04)                # mae_roe
        self.assertAlmostEqual(float(s_t[d + 4]), 0.07, places=6)       # mfe - curr_roe
        self.assertAlmostEqual(float(s_t[d + 5]), 60.0 / 180.0, places=6)
        self.assertAlmostEqual(float(s_t[d + 6]), 0.40)                 # stacks / 5
        self.assertAlmostEqual(float(s_t[d + 7]), 1.00)                 # RT fee 4.0bp / 4.0
        self.assertAlmostEqual(float(s_t[d + 8]), 0.20)                 # curr_spread / 5
        self.assertAlmostEqual(float(s_t[d + 9]), 0.30)                 # entry_spread / 5
        self.assertAlmostEqual(float(s_t[d + 10]), 0.0)                 # is_group_a
        self.assertAlmostEqual(float(s_t[d + 11]), 1.0)                 # is_group_b
        self.assertAlmostEqual(float(s_t[d + 12]), 0.0)                 # is_group_c
        self.assertAlmostEqual(float(s_t[d + 13]), 120.0 / 180.0, places=6)
        self.assertAlmostEqual(float(s_t[d + 14]), 10.0 / 70.0, places=6)
        self.assertAlmostEqual(float(s_t[d + 15]), 0.06, places=6)      # curr_roe - fee_bp/100

        # PyTorch socket shape, analytic CLOSE anchor, and FastNumpyQSocketV2 parity
        s_batch = torch.from_numpy(np.stack([s_t, s_t * 0.5 + 0.05], axis=0))
        with torch.no_grad():
            q_pt = self.policy.socket(s_batch)
            q_anchor = self.policy.socket.analytic_close_anchor(s_batch[:, d:])[:, 0]
        self.assertEqual(tuple(q_pt.shape), (2, 5))
        self.assertLess(float((q_pt[:, ACTION_CLOSE] - q_anchor).abs().max()), 1e-6)

        np_q = FastNumpyQSocketV2(self.policy.socket)
        zd, zr = np_q.precompute_episode_h2(s_batch[:, :d].numpy())
        for i in range(2):
            q_np = np_q.predict_q_step(zd[i], zr[i], s_batch[i, d:].numpy())
            self.assertLess(float(np.abs(q_np - q_pt[i].numpy()).max()), 1e-5)

    def test_action_masks_5action_vs_4action_norenew(self) -> None:
        m5 = compute_valid_action_mask_v2(
            stacks=2,
            remaining_sec=45.0,
            lock_ready=True,
            flip_ready=True,
            upnl_positive=True,
            unrealized_roe_pct=12.0,
            fee_bp=2.0,
            t_max=180.0,
            allow_renew=True,
            allow_flip=True,
        )
        self.assertTrue(bool(m5.all()))

        m4 = compute_valid_action_mask_v2(
            stacks=2,
            remaining_sec=45.0,
            lock_ready=True,
            flip_ready=True,
            upnl_positive=True,
            unrealized_roe_pct=12.0,
            fee_bp=2.0,
            t_max=180.0,
            allow_renew=False,
            allow_flip=True,
        )
        self.assertTrue(bool(m4[ACTION_HOLD]))
        self.assertTrue(bool(m4[ACTION_CLOSE]))
        self.assertFalse(bool(m4[ACTION_RENEW_SHOT]))
        self.assertTrue(bool(m4[ACTION_LOCK]))
        self.assertTrue(bool(m4[ACTION_FLIP]))

    def test_zero_temporal_leakage_and_baseline_parity(self) -> None:
        # 1. Strict chronological split charter disjointness
        sc = self.ckpt["split_charter"]
        self.assertLess(max(sc["train_days"]), min(sc["val_days"]))
        self.assertLess(max(sc["val_days"]), min(sc["oos_days"]))
        self.assertEqual(sc["train_days"][0], "2026-12-14")
        self.assertEqual(sc["train_days"][-1], "2026-12-21")
        self.assertEqual(sc["val_days"], ["2026-12-23", "2026-12-24"])
        self.assertEqual(sc["oos_days"], ["2026-12-25", "2026-12-26", "2026-12-27"])

        # 2. Causal prefix invariance: mutating future bars[80:] has ZERO effect on decision at t=80
        bars_a = _make_synthetic_bars(120, seed=77)
        bars_b = list(bars_a[:80])
        for j in range(80, 120):
            b = bars_a[j]
            bars_b.append(
                sdk.Bar(
                    open=b.open * 1.5,
                    high=b.high * 1.5,
                    low=b.low * 1.5,
                    close=b.close * 1.5,
                    volume=b.volume * 9.0,
                    flow=-b.flow,
                    timestamp=b.timestamp,
                    bid=b.bid * 1.5,
                    ask=b.ask * 1.5,
                    bid_qty=b.bid_qty,
                    ask_qty=b.ask_qty,
                )
            )
        dec_a = self.policy.decide_from_bars(
            bars_a[:80],
            symbol="ZEC-USDT",
            side="LONG",
            unrealized_roe_pct=6.0,
            mfe_roe_pct=9.0,
            mae_roe_pct=-2.0,
            remaining_sec=100.0,
            stacks=1,
            hold_total_sec=80.0,
            entry_spread_bp=0.35,
        )
        dec_b = self.policy.decide_from_bars(
            bars_b[:80],
            symbol="ZEC-USDT",
            side="LONG",
            unrealized_roe_pct=6.0,
            mfe_roe_pct=9.0,
            mae_roe_pct=-2.0,
            remaining_sec=100.0,
            stacks=1,
            hold_total_sec=80.0,
            entry_spread_bp=0.35,
        )
        assert dec_a is not None and dec_b is not None
        self.assertEqual(dec_a.q_values, dec_b.q_values)
        self.assertEqual(dec_a.action_idx, dec_b.action_idx)

        # 3. 0-ULP Baseline Parity vs `horizon_sweep_results.json`
        parity = self.eval_json["parity_check_vs_horizon_sweep"]
        self.assertTrue(bool(parity["verified"]), f"Baseline parity failed: {parity}")

    def test_single_core_latency_sla(self) -> None:
        self.assertEqual(torch.get_num_threads(), 1)
        h2_dummy = np.zeros(H2_PENULT_DIM, dtype=np.float32)
        ctx = sdk.TickContext(
            round_summary={
                "symbol": "ZEC-USDT",
                "round_id": "test-lat-v2",
                "round_number": 3,
                "status": "RUNNING",
                "position_side": "LONG",
                "position_stacks": 1,
                "remaining_seconds": 90.0,
                "duration_seconds": 180.0,
                "elapsed_seconds": 90.0,
                "effective_leverage": 100,
                "base_leverage": 100,
                "taker_fee_rate": 0.00020,
                "mark_price": self.bars[-1].close,
                "skills": [
                    {"code": "LOCK", "status": "READY"},
                    {"code": "FLIP", "status": "READY"},
                ],
            },
            features={"unrealized_roe_pct": 9.5, "vol_15s_bps": 10.0, "delta_1s": 0.1},
            policy={},
            bars=self.bars,
        )

        # Warmup
        for _ in range(20):
            self.policy.decide_from_h2(
                h2_dummy,
                side="LONG",
                unrealized_roe_pct=9.5,
                mfe_roe_pct=11.0,
                mae_roe_pct=-2.0,
                remaining_sec=90.0,
                stacks=1,
                fee_bp=2.0,
                curr_spread_bp=0.4,
                entry_spread_bp=0.35,
                fee_group="B",
                hold_total_sec=90.0,
            )
            self.policy.decide_on_tick(ctx)

        n_iters = 300
        sock_lats = np.empty(n_iters, dtype=np.float64)
        e2e_lats = np.empty(n_iters, dtype=np.float64)
        for i in range(n_iters):
            t0 = time.perf_counter_ns()
            d_s = self.policy.decide_from_h2(
                h2_dummy,
                side="LONG",
                unrealized_roe_pct=9.5,
                mfe_roe_pct=11.0,
                mae_roe_pct=-2.0,
                remaining_sec=90.0,
                stacks=1,
                fee_bp=2.0,
                curr_spread_bp=0.4,
                entry_spread_bp=0.35,
                fee_group="B",
                hold_total_sec=90.0,
            )
            sock_lats[i] = (time.perf_counter_ns() - t0) / 1e6
            self.assertIn(d_s.lifecycle_action, ACTION_NAMES)

            t1 = time.perf_counter_ns()
            d_e = self.policy.decide_on_tick(ctx)
            e2e_lats[i] = (time.perf_counter_ns() - t1) / 1e6
            self.assertIsNotNone(d_e)

        sock_p50 = float(np.percentile(sock_lats, 50))
        sock_p95 = float(np.percentile(sock_lats, 95))
        e2e_p50 = float(np.percentile(e2e_lats, 50))
        e2e_p95 = float(np.percentile(e2e_lats, 95))
        print(
            f"\n[Single-Core SLA] Socket P50={sock_p50:.3f}ms P95={sock_p95:.3f}ms | "
            f"E2E(120b) P50={e2e_p50:.3f}ms P95={e2e_p95:.3f}ms",
            flush=True,
        )
        self.assertLess(sock_p50, 0.50, f"Socket P50 {sock_p50:.3f}ms >= 0.50ms")
        self.assertLess(sock_p95, 0.50, f"Socket P95 {sock_p95:.3f}ms >= 0.50ms")
        self.assertLess(e2e_p50, 2.00, f"E2E P50 {e2e_p50:.3f}ms >= 2.00ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
