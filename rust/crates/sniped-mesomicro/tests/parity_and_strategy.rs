use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::json;

use sniped_mesomicro::kernels::micro1hz::{
    extract_micro_1hz_scaled, BarRow13, MICRO_FAST_DIM, MICRO_SEQ_LEN, MICRO_SLOW_DIM,
};
use sniped_mesomicro::kernels::regime::{
    compute_clock_features, compute_regime_features_v2_step3, prepare_1m_arrays, resample_from_1m,
    Raw1mCandles, N_REGIME_FEAT_STEP3, ONE_MIN_MS,
};
use sniped_mesomicro::kernels::smc::{compute_tf_features_v2_step2, N_TF_FEAT_STEP2};
use sniped_mesomicro::ledger::{LiveTradeDB, LiveTradeRecorderV2, TradeRowInsert};
use sniped_mesomicro::meso_updater::CausalMeso5mUpdater;
use sniped_mesomicro::models::{
    compute_symbol_5m_packets, load_shadow_bundle, ShadowBundle, H2_PENULT_DIM, LC16_DIM,
};
use sniped_mesomicro::npz::NpzArchive;
use sniped_mesomicro::runtime::SymbolArenaSession;
use sniped_mesomicro::strategy::{
    bars_to_matrix, build_live_arm2_lc16, build_meso8_summary_vector,
    evaluate_dual_track_entry_gate, evaluate_group_c_liquidity_filter, GroupACandidate,
    GroupAConcurrencyCoordinator, LiveBar1s, MesoLivePacket, MesoMicroV2Strategy, MesoStateStore,
    TickInput, MAX_MESO_STALENESS_MS, T_MAX_V2_SEC,
};
use sniped_mesomicro::universe::{
    is_group_a, is_group_b, is_group_c, parse_symbols_arg, partition_symbol_shards,
    resolve_fee_group_and_bp, resolve_symbol_track, StrategyTrack, CLIENT_POLICY_VERSION,
    GROUP_A_MAX_CONCURRENT, GROUP_A_SYMS, GROUP_B_SYMS, GROUP_C_SYMS, RUNTIME_ENGINE_NAME,
    SNIPED_72,
};

const REF_PLAYER_DIR: &str = "/work/dev/orion-mesofm/sniped_v2_player";
const REF_PYTHON_BIN: &str = "/work/dev/orion-mesofm/.venv/bin/python";
const MAX_PARITY_ABS_ERR: f64 = 1e-5;

fn load_real_bundle() -> Arc<ShadowBundle> {
    let dir = Path::new(REF_PLAYER_DIR);
    let models_npz = dir.join("shadow_v2_models_frozen.npz");
    let manifest_json = dir.join("shadow_v2_bundle_manifest.json");
    let universe_json = dir.join("meso_universe_omd72.json");
    let bundle = load_shadow_bundle(&models_npz, Some(&manifest_json), Some(&universe_json))
        .expect("load_shadow_bundle must succeed on frozen OMD-72 bundle");
    Arc::new(bundle)
}

fn load_seed_symbol_raw1m(seed_npz: &NpzArchive, sym: &str) -> Raw1mCandles {
    let g_i64 = |f: &str| seed_npz.get_i64(&format!("{sym}__{f}")).unwrap().1.to_vec();
    let g_f64 = |f: &str| seed_npz.get_f64(&format!("{sym}__{f}")).unwrap().1.to_vec();
    Raw1mCandles {
        open_time_ms: g_i64("open_time_ms"),
        open: g_f64("open"),
        high: g_f64("high"),
        low: g_f64("low"),
        close: g_f64("close"),
        volume: g_f64("volume"),
        quote_volume: Some(g_f64("quote_volume")),
        taker_buy_base_vol: Some(g_f64("taker_buy_base_vol")),
        trade_count: Some(g_i64("trade_count")),
    }
}

fn max_abs_diff_f32_vs_f64(a: &[f32], b: &[f64]) -> (f64, usize) {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    let mut max_err = 0.0f64;
    let mut max_idx = 0usize;
    for (i, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
        assert!(av.is_finite() && bv.is_finite(), "non-finite at idx {i}: {av} vs {bv}");
        let err = (f64::from(av) - bv).abs();
        if err > max_err {
            max_err = err;
            max_idx = i;
        }
    }
    (max_err, max_idx)
}

fn make_synthetic_1hz_bars(case_id: usize, n: usize, base_price: f64, spread_bps: f64) -> Vec<LiveBar1s> {
    let mut bars = Vec::with_capacity(n);
    let base_sec = 1_798_500_000i64 + (case_id as i64) * 10_000;
    let mut price = base_price;
    let mut rng_state =
        0x9E37_79B9_7F4A_7C15u64 ^ ((case_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut next_u = || -> f64 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let v = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64)
    };

    for i in 0..n {
        let u1 = next_u() - 0.5;
        let u2 = next_u();
        let u3 = next_u();
        let drift_bps = match case_id % 4 {
            0 => {
                if i + 25 >= n {
                    1.6 // strong late bullish impulse
                } else {
                    0.08 * ((i as f64) * 0.11).sin()
                }
            }
            1 => {
                if i + 25 >= n {
                    -1.7 // strong late bearish breakdown
                } else {
                    -0.06 * ((i as f64) * 0.09).cos()
                }
            }
            2 => 0.35 * ((i as f64) * 0.23).sin(),
            _ => 0.15 * u1,
        };
        let step_ret = (drift_bps + 1.1 * u1) * 1e-4;
        let open = price;
        let close = (open * (1.0 + step_ret)).max(0.5);
        let wig = open * (0.4 + 1.2 * u2) * 1e-4;
        let high = open.max(close) + wig;
        let low = (open.min(close) - wig * (0.5 + 0.5 * u3)).max(0.25);

        let sp = close * (spread_bps * (0.85 + 0.3 * u2)) * 1e-4;
        let skew = 0.15 * sp * drift_bps.clamp(-2.0, 2.0);
        let bid = (close - 0.5 * sp + skew).max(0.1);
        let ask = (bid + sp.max(1e-6)).max(bid);
        let bid_qty = 4.0 + 18.0 * u2 + if drift_bps > 0.5 { 22.0 } else { 0.0 };
        let ask_qty = 4.0 + 18.0 * u3 + if drift_bps < -0.5 { 22.0 } else { 0.0 };
        let volume = if case_id == 5 && i % 4 == 0 {
            0.0
        } else {
            (1.5 + 25.0 * u2 * u3) * (1.0 + drift_bps.abs())
        };
        let flow = volume * (0.65 * drift_bps.clamp(-1.5, 1.5) + 0.4 * u1);
        let epoch_sec = base_sec + (i as i64);
        let dt = chrono::DateTime::<chrono::Utc>::from_timestamp(epoch_sec, 0).unwrap();
        bars.push(LiveBar1s {
            open,
            high,
            low,
            close,
            volume,
            flow,
            timestamp: dt.format("%Y-%m-%dT%H:%M:%SZ").to_string(),
            epoch_sec,
            bid: Some(bid),
            ask: Some(ask),
            bid_qty: Some(bid_qty),
            ask_qty: Some(ask_qty),
        });
        price = close;
    }
    bars
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sniped_mesomicro_test_{tag}_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

// ============================================================================
// 1. Automated Python (`numpy_models_v2.py`) vs Pure-Rust `< 1e-5` Parity Gate
// ============================================================================

#[derive(Debug, Deserialize)]
struct PyClockTruth {
    ts_ms: Vec<i64>,
    fee_rt_bps: f64,
    clock_feats: Vec<[f64; 8]>,
}

#[derive(Debug, Deserialize)]
struct PyMesoSymbolTruth {
    symbol: String,
    fee_rt_bps: f64,
    smc_1m_last: Vec<f64>,
    atr_1m_last: f64,
    smc_15m_last: Vec<f64>,
    atr_15m_last: f64,
    regime_last: Vec<f64>,
    packets: Vec<PyMesoPacketTruth>,
}

#[derive(Debug, Deserialize)]
struct PyMesoPacketTruth {
    t_dec_ms: i64,
    atr15_bps: f64,
    z_regime: Vec<f64>,
    z_meso: Vec<f64>,
    mu_ret_bps: [f64; 4],
    sigma_ret_bps: [f64; 4],
    z_edge_h: [f64; 4],
    up_q50_bps: [f64; 4],
    up_q80_bps: [f64; 4],
    dn_q50_bps: [f64; 4],
    dn_q80_bps: [f64; 4],
    p_liq50_1h: [f64; 2],
    p_liq50_3h: [f64; 2],
    p_liq100_1h: [f64; 2],
    p_tox: [f64; 2],
}

#[derive(Debug, Deserialize)]
struct PyMicroCaseTruth {
    xf_flat: Vec<f64>,
    xs: [f64; 6],
    telem: [f64; 8],
    h2_c99: Vec<f64>,
    logits_c99: [f64; 3],
    probs_c99: [f64; 3],
    h2_np: Vec<f64>,
    logits_np: [f64; 3],
    probs_np: [f64; 3],
}

#[derive(Debug, Deserialize)]
struct PySocketRidgeTruth {
    h2: Vec<f64>,
    lc16: [f64; 16],
    meso8: [f64; 8],
    q_v1: [f64; 5],
    q_v2: [f64; 5],
    ridge_v: f64,
    gate_track: String,
    gate_side: i32,
    gate_fee_bp: f64,
    gate_bid: f64,
    gate_ask: f64,
    gate_probs: [f64; 3],
    gate_now_ms: i64,
    gate_permitted: bool,
    gate_reason_prefix: String,
    gate_aligned_z: f64,
}

#[derive(Debug, Deserialize)]
struct PyParityDump {
    clock: PyClockTruth,
    meso_symbols: Vec<PyMesoSymbolTruth>,
    micro_cases: Vec<PyMicroCaseTruth>,
    socket_ridge_cases: Vec<PySocketRidgeTruth>,
}

#[test]
fn python_vs_rust_omd72_full_models_and_kernels_parity_under_1e5() {
    assert!(
        Path::new(REF_PYTHON_BIN).exists(),
        "Reference Python interpreter missing: {REF_PYTHON_BIN}"
    );
    let bundle = load_real_bundle();
    let seed_path = Path::new(REF_PLAYER_DIR).join("meso_1m_seed_omd72_500.npz");
    let seed_npz = NpzArchive::load(&seed_path).expect("load meso_1m_seed_omd72_500.npz");

    // Prepare 6 synthetic 360-bar 1Hz matrices (including sub-second BBO excursions)
    let mut micro_matrices: Vec<Vec<BarRow13>> = Vec::new();
    for cid in 0..6 {
        let base_px = match cid {
            0 => 98_500.0,
            1 => 3_250.0,
            2 => 185.0,
            3 => 0.245,
            4 => 142.50,
            _ => 2_910.0,
        };
        let sp = if cid >= 4 { 2.8 } else { 1.1 };
        let bars = make_synthetic_1hz_bars(cid, 360, base_px, sp);
        let mut ext = HashMap::new();
        if cid % 2 == 1 {
            let last = bars.last().unwrap();
            ext.insert(
                last.timestamp.clone(),
                (
                    last.bid.unwrap() * 0.99985,
                    last.ask.unwrap() * 1.00018,
                ),
            );
        }
        micro_matrices.push(bars_to_matrix(&bars, Some(&ext)));
    }

    let tmp_dir = temp_test_dir("parity");
    let input_json_path = tmp_dir.join("parity_inputs.json");
    let output_json_path = tmp_dir.join("parity_outputs.json");

    // Clock timestamps spanning 2024..2028 including exact US DST spring/fall transitions
    let mut clock_ts_ms: Vec<i64> = Vec::new();
    for &iso in &[
        "2024-03-10T06:55:00Z",
        "2024-03-10T07:00:00Z",
        "2024-03-10T07:05:00Z",
        "2024-11-03T05:55:00Z",
        "2024-11-03T06:00:00Z",
        "2024-11-03T06:05:00Z",
        "2025-03-09T06:59:00Z",
        "2025-03-09T07:00:00Z",
        "2025-11-02T05:59:00Z",
        "2025-11-02T06:00:00Z",
        "2026-03-08T06:55:00Z",
        "2026-03-08T07:00:00Z",
        "2026-07-15T13:30:00Z",
        "2026-11-01T05:55:00Z",
        "2026-11-01T06:00:00Z",
        "2026-12-23T14:30:00Z",
        "2026-12-26T00:00:00Z",
        "2027-03-14T06:59:00Z",
        "2027-03-14T07:00:00Z",
        "2027-11-07T05:59:00Z",
        "2027-11-07T06:00:00Z",
        "2028-02-29T20:00:00Z",
    ] {
        let ms = chrono::DateTime::parse_from_rfc3339(iso)
            .unwrap()
            .timestamp_millis();
        clock_ts_ms.push(ms);
    }

    let test_symbols = ["BTC", "SOL", "NEAR", "AVAX", "NVDA", "XAU"];
    let input_payload = json!({
        "ref_dir": REF_PLAYER_DIR,
        "clock_ts_ms": clock_ts_ms,
        "clock_fee_rt_bps": 3.0,
        "meso_symbols": test_symbols,
        "micro_matrices": micro_matrices,
    });
    fs::write(
        &input_json_path,
        serde_json::to_string(&input_payload).unwrap(),
    )
    .unwrap();

    let py_script = r#"
import ctypes, json, sys, types
from pathlib import Path
import numpy as np

try:
    import websockets  # noqa: F401
except ImportError:
    sys.modules["websockets"] = types.ModuleType("websockets")

inp_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
inp = json.loads(inp_path.read_text())
ref_dir = Path(inp["ref_dir"])
sys.path.insert(0, str(ref_dir))

import numpy_models_v2 as nm
import run_mesomicro_v2_player as rp

bundle = nm.load_pure_numpy_shadow_bundle(
    ref_dir / "shadow_v2_models_frozen.npz",
    ref_dir / "shadow_v2_bundle_manifest.json",
)
meso_model = bundle.meso_model
micro_model = bundle.micro_model
msock1 = bundle.meso_q_socket_v1
qsock2 = bundle.micro_q_socket_v2
ridge = bundle.ridge_scorer
lib_smc, lib_reg = nm.get_meso_c_kernels(ref_dir / "kernels")

def run_smc_c(b, tf):
    n = len(b["ts"])
    feat = np.empty((n, nm.N_TF_FEAT_STEP2), dtype=np.float32)
    atr = np.empty(n, dtype=np.float32)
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
        atr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return feat, atr

# 1. Clock features
clock_ts = np.asarray(inp["clock_ts_ms"], dtype=np.int64)
clock_fee = float(inp["clock_fee_rt_bps"])
clock_feats = nm.compute_clock_features_np(clock_ts, clock_fee)

# 2. MesoFM SMC + Regime + Step 4 across 6 OMD-72 symbols (Groups A, B, C)
seed_z = np.load(ref_dir / "meso_1m_seed_omd72_500.npz", allow_pickle=False)
meso_symbols_out = []
first_meso_live_pkt = None
for sym in inp["meso_symbols"]:
    raw = {
        k: seed_z[f"{sym}__{k}"]
        for k in (
            "open_time_ms", "open", "high", "low", "close",
            "volume", "quote_volume", "taker_buy_base_vol", "trade_count",
        )
    }
    entry_meta = bundle.universe_meta_72[sym]
    fee_rt = float(entry_meta["bitget_taker_fee_bps_roundtrip"])
    b1 = nm.prepare_1m_arrays_np(raw, max_ffill_gap_min=5)
    b5 = nm.resample_from_1m_np(b1, 5)
    b15 = nm.resample_from_1m_np(b1, 15)
    f1, a1 = run_smc_c(b1, 1)
    f15, a15 = run_smc_c(b15, 15)
    td_last = int(b5["close_ts"][-1])
    i1_last = int(np.searchsorted(b1["close_ts"], td_last, side="right") - 1)
    i5_last = int(np.searchsorted(b5["close_ts"], td_last, side="right") - 1)
    i15_last = int(np.searchsorted(b15["close_ts"], td_last, side="right") - 1)

    t_arr = np.ascontiguousarray([td_last], dtype=np.int64)
    i1_arr = np.ascontiguousarray([i1_last], dtype=np.int64)
    i5_arr = np.ascontiguousarray([i5_last], dtype=np.int64)
    i15_arr = np.ascontiguousarray([i15_last], dtype=np.int64)
    a15_arr = np.ascontiguousarray([a15[i15_last]], dtype=np.float32)
    ofi15_bar = np.ascontiguousarray(f15[:, 0], dtype=np.float32)
    xreg_out = np.empty((1, nm.N_REGIME_FEAT_STEP3), dtype=np.float32)
    lib_reg.compute_regime_features_v2_step3(
        len(b1["c"]),
        b1["h"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b1["l"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b1["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b1["v"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b1["qv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(b5["c"]),
        b5["o"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["h"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["l"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b5["qv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(b15["c"]),
        b15["c"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ofi15_bar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1,
        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i5_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        i15_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        a15_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_double(fee_rt),
        xreg_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    xreg_last = xreg_out[0]

    min_td = td_last - 4 * 5 * 60_000
    pkts = nm.compute_symbol_5m_packets_numpy(
        meso_model, raw, entry_meta, min_t_dec_ms=min_td, max_t_dec_ms=td_last, kernels_dir=ref_dir / "kernels"
    )
    m = len(pkts["t_dec_ms"])
    pkt_list = []
    for k in range(m):
        pkt_list.append({
            "t_dec_ms": int(pkts["t_dec_ms"][k]),
            "atr15_bps": float(pkts["atr15_bps"][k]),
            "z_regime": pkts["z_regime"][k].astype(np.float64).tolist(),
            "z_meso": pkts["z_meso"][k].astype(np.float64).tolist(),
            "mu_ret_bps": pkts["mu_h"][k].astype(np.float64).tolist(),
            "sigma_ret_bps": pkts["sigma_h"][k].astype(np.float64).tolist(),
            "z_edge_h": pkts["z_edge_h"][k].astype(np.float64).tolist(),
            "up_q50_bps": pkts["up_q50"][k].astype(np.float64).tolist(),
            "up_q80_bps": pkts["up_q80"][k].astype(np.float64).tolist(),
            "dn_q50_bps": pkts["dn_q50"][k].astype(np.float64).tolist(),
            "dn_q80_bps": pkts["dn_q80"][k].astype(np.float64).tolist(),
            "p_liq50_1h": pkts["p_liq50_1h"][k].astype(np.float64).tolist(),
            "p_liq50_3h": pkts["p_liq50_3h"][k].astype(np.float64).tolist(),
            "p_liq100_1h": pkts["p_liq100_1h"][k].astype(np.float64).tolist(),
            "p_tox": pkts["p_tox"][k].astype(np.float64).tolist(),
        })
    if first_meso_live_pkt is None:
        k = m - 1
        first_meso_live_pkt = rp.MesoLivePacket(
            symbol=sym,
            bar_close_ts_ms=int(pkts["t_dec_ms"][k]),
            computed_at_ms=int(pkts["t_dec_ms"][k]) + 1000,
            infer_ms=1.0,
            z_meso=pkts["z_meso"][k],
            z_regime=pkts["z_regime"][k],
            z_edge_h=pkts["z_edge_h"][k],
            mu_h=pkts["mu_h"][k],
            sigma_h=pkts["sigma_h"][k],
            p_liq50_1h=pkts["p_liq50_1h"][k],
            p_liq50_3h=pkts["p_liq50_3h"][k],
            p_tox=pkts["p_tox"][k],
            atr15_bps=float(pkts["atr15_bps"][k]),
        )
    meso_symbols_out.append({
        "symbol": sym,
        "fee_rt_bps": fee_rt,
        "smc_1m_last": f1[i1_last].astype(np.float64).tolist(),
        "atr_1m_last": float(a1[i1_last]),
        "smc_15m_last": f15[i15_last].astype(np.float64).tolist(),
        "atr_15m_last": float(a15[i15_last]),
        "regime_last": xreg_last.astype(np.float64).tolist(),
        "packets": pkt_list,
    })

# 3. MicroFM 1Hz kernel + CT-GatedSSM inference
micro_out = []
micro_h2_samples = []
for mat_list in inp["micro_matrices"]:
    mat = np.ascontiguousarray(mat_list, dtype=np.float64)
    feat_np = nm.extract_micro_1hz_window_from_matrix(mat, seq_len=32)
    xf = np.clip((feat_np["fast_win"] - micro_model.f_med) / micro_model.f_iqr, -8.0, 8.0).astype(np.float32)
    xs = np.clip((feat_np["slow"] - micro_model.s_med) / micro_model.s_iqr, -8.0, 8.0).astype(np.float32)
    ev_c99 = nm.infer_micro_1hz_numpy(micro_model, mat)
    h2_np, logits_np, probs_np = micro_model.forward_batch_pure_numpy(xf[None, :, :], xs[None, :])
    telem = [
        ev_c99["bid"],
        ev_c99["ask"],
        ev_c99["spread_bps"],
        ev_c99["arena_vol15"],
        ev_c99["arena_range60"],
        ev_c99["arena_pos60"],
        ev_c99["min_bid"],
        ev_c99["max_ask"],
    ]
    micro_h2_samples.append((ev_c99["h2_penult"], ev_c99["probs"], float(telem[0]), float(telem[1])))
    micro_out.append({
        "xf_flat": xf.reshape(-1).astype(np.float64).tolist(),
        "xs": xs.astype(np.float64).tolist(),
        "telem": telem,
        "h2_c99": ev_c99["h2_penult"].astype(np.float64).tolist(),
        "logits_c99": ev_c99["logits"].astype(np.float64).tolist(),
        "probs_c99": ev_c99["probs"].astype(np.float64).tolist(),
        "h2_np": h2_np[0].astype(np.float64).tolist(),
        "logits_np": logits_np[0].astype(np.float64).tolist(),
        "probs_np": probs_np[0].astype(np.float64).tolist(),
    })

# 4. MesoQSocketV1 + LifecycleQSocketV2 + RidgeScorer + Dual-Track Entry Gate
sr_cases = []
test_cfgs = [
    ("arm5_high_rr_trailing", 1, "A", 1.5, 18.0, 24.0, -4.0, 42.0, 35.0),
    ("arm5_high_rr_trailing", -1, "B", 2.0, -12.0, 5.0, -15.0, 15.0, 105.0),
    ("arm2_hard_mode2_180s", 1, "C", 0.65, 22.0, 31.0, -3.0, 52.0, 38.0),
    ("arm2_hard_mode2_180s", -1, "C", 0.65, -8.5, 4.0, -11.0, 25.0, 95.0),
    ("arm2_hard_mode2_180s", 1, "C", 0.65, 45.0, 48.0, -1.0, 8.0, 165.0),
    ("arm5_high_rr_trailing", 1, "A", 1.5, 64.0, 72.0, -2.0, 55.0, 240.0),
]
for idx, (trk, side_int, grp, fee_bp, u_roe, mfe, mae, rem_s, hold_s) in enumerate(test_cfgs):
    h2_0, probs_0, bid0, ask0 = micro_h2_samples[idx % len(micro_h2_samples)]
    sp_bp = (ask0 - bid0) / max(0.5 * (bid0 + ask0), 1e-9) * 1e4
    lc16 = rp.build_live_arm2_lc16(
        side_int=side_int,
        u_roe_100x_pct=u_roe,
        mfe_roe_100x_pct=mfe,
        mae_roe_100x_pct=mae,
        remaining_sec=rem_s,
        hold_elapsed_sec=hold_s,
        stacks=1,
        fee_bp=fee_bp,
        fee_group=grp,
        curr_spread_bp=sp_bp,
        entry_spread_bp=sp_bp * 0.9,
        t_max_sec=180.0,
    )
    meso8 = nm.build_meso8_summary_vector(
        first_meso_live_pkt.z_edge_h,
        first_meso_live_pkt.sigma_h,
        first_meso_live_pkt.p_liq50_1h,
        first_meso_live_pkt.p_tox,
        float(side_int),
    )
    qv1 = msock1.predict_one_from_h2(h2_0, lc16, meso8)
    qv2 = qsock2.predict_one_from_h2(h2_0, lc16)
    rv = ridge.predict_one(h2_0, side_int, probs_0, fee_bp, sp_bp, meso8)
    now_ms = int(first_meso_live_pkt.bar_close_ts_ms) + (650_000 if idx == 5 else 45_000)
    permitted, reason, aligned_z, _diag = rp.evaluate_dual_track_entry_gate(
        track=trk,
        side0=side_int,
        bid0=bid0,
        ask0=ask0,
        probs0=probs_0,
        h2_0=h2_0,
        fee_bp=fee_bp,
        meso_pkt=first_meso_live_pkt,
        now_ms=now_ms,
        bundle=bundle,
        max_staleness_ms=600_000,
    )
    sr_cases.append({
        "h2": h2_0.astype(np.float64).tolist(),
        "lc16": lc16.astype(np.float64).tolist(),
        "meso8": meso8.astype(np.float64).tolist(),
        "q_v1": qv1.astype(np.float64).tolist(),
        "q_v2": qv2.astype(np.float64).tolist(),
        "ridge_v": float(rv),
        "gate_track": trk,
        "gate_side": side_int,
        "gate_fee_bp": fee_bp,
        "gate_bid": bid0,
        "gate_ask": ask0,
        "gate_probs": probs_0.astype(np.float64).tolist(),
        "gate_now_ms": now_ms,
        "gate_permitted": bool(permitted),
        "gate_reason_prefix": reason.split("(")[0],
        "gate_aligned_z": float(aligned_z),
    })

out = {
    "clock": {
        "ts_ms": inp["clock_ts_ms"],
        "fee_rt_bps": clock_fee,
        "clock_feats": clock_feats.astype(np.float64).tolist(),
    },
    "meso_symbols": meso_symbols_out,
    "micro_cases": micro_out,
    "socket_ridge_cases": sr_cases,
}
out_path.write_text(json.dumps(out))
"#;

    let status = Command::new(REF_PYTHON_BIN)
        .arg("-c")
        .arg(py_script)
        .arg(&input_json_path)
        .arg(&output_json_path)
        .status()
        .expect("spawn reference Python parity generator");
    assert!(status.success(), "Python parity reference script failed");

    let truth: PyParityDump =
        serde_json::from_str(&fs::read_to_string(&output_json_path).unwrap()).unwrap();
    let _ = fs::remove_dir_all(&tmp_dir);

    // -----------------------------------------------------------------------
    // Assert 1: Clock & US Eastern DST features (`< 1e-6`)
    // -----------------------------------------------------------------------
    let rust_clock = compute_clock_features(&truth.clock.ts_ms, truth.clock.fee_rt_bps);
    assert_eq!(rust_clock.len(), truth.clock.clock_feats.len());
    let mut max_clock_err = 0.0f64;
    for (r_row, p_row) in rust_clock.iter().zip(truth.clock.clock_feats.iter()) {
        let (err, _) = max_abs_diff_f32_vs_f64(r_row, p_row);
        max_clock_err = max_clock_err.max(err);
    }
    assert!(
        max_clock_err < 1e-6,
        "Clock/DST feature parity exceeded 1e-6: {max_clock_err:.3e}"
    );

    // -----------------------------------------------------------------------
    // Assert 2: MesoFM v2 SMC (34 ch), Regime (20 ch), and Step 4 (170,589 params)
    // -----------------------------------------------------------------------
    let mut max_smc_err = 0.0f64;
    let mut max_regime_err = 0.0f64;
    let mut max_meso_core_abs_err = 0.0f64; // z_regime, z_meso, mu_ret_bps, z_edge_h, p_liq*, p_tox, atr15_bps
    let mut max_meso_quant_rel_err = 0.0f64; // sigma_ret_bps, up/dn_q50/80_bps (scaled 50..650 bps in f32 where 1 ULP = 6.1e-5)
    let mut max_meso_quant_abs_bps_err = 0.0f64;
    let mut first_rust_meso_pkt: Option<MesoLivePacket> = None;

    for sym_truth in &truth.meso_symbols {
        let sym = &sym_truth.symbol;
        let raw = load_seed_symbol_raw1m(&seed_npz, sym);
        let b1 = prepare_1m_arrays(&raw, 5);
        let b5 = resample_from_1m(&b1, 5);
        let b15 = resample_from_1m(&b1, 15);

        let mut f1 = vec![0.0f32; b1.ts.len() * N_TF_FEAT_STEP2];
        let mut a1 = vec![0.0f32; b1.ts.len()];
        compute_tf_features_v2_step2(
            &b1.o,
            &b1.h,
            &b1.l,
            &b1.c,
            &b1.v,
            &b1.qv,
            &b1.tbv,
            &b1.tcnt,
            b1.has_tcnt,
            1,
            &mut f1,
            &mut a1,
        );
        let mut f15 = vec![0.0f32; b15.ts.len() * N_TF_FEAT_STEP2];
        let mut a15 = vec![0.0f32; b15.ts.len()];
        compute_tf_features_v2_step2(
            &b15.o,
            &b15.h,
            &b15.l,
            &b15.c,
            &b15.v,
            &b15.qv,
            &b15.tbv,
            &b15.tcnt,
            b15.has_tcnt,
            15,
            &mut f15,
            &mut a15,
        );

        let td_last = *b5.close_ts.last().unwrap();
        let i1_last = b1.close_ts.partition_point(|&x| x <= td_last) - 1;
        let i5_last = b5.close_ts.partition_point(|&x| x <= td_last) - 1;
        let i15_last = b15.close_ts.partition_point(|&x| x <= td_last) - 1;

        let (e1, _) = max_abs_diff_f32_vs_f64(
            &f1[i1_last * N_TF_FEAT_STEP2..(i1_last + 1) * N_TF_FEAT_STEP2],
            &sym_truth.smc_1m_last,
        );
        let (e15, _) = max_abs_diff_f32_vs_f64(
            &f15[i15_last * N_TF_FEAT_STEP2..(i15_last + 1) * N_TF_FEAT_STEP2],
            &sym_truth.smc_15m_last,
        );
        let ea1 = (f64::from(a1[i1_last]) - sym_truth.atr_1m_last).abs();
        let ea15 = (f64::from(a15[i15_last]) - sym_truth.atr_15m_last).abs();
        max_smc_err = max_smc_err.max(e1).max(e15).max(ea1).max(ea15);

        let ofi15_bar: Vec<f32> = (0..b15.c.len())
            .map(|u| f15[u * N_TF_FEAT_STEP2])
            .collect();
        let mut xreg = [0.0f32; N_REGIME_FEAT_STEP3];
        compute_regime_features_v2_step3(
            &b1.h,
            &b1.l,
            &b1.c,
            &b1.v,
            &b1.qv,
            &b5.o,
            &b5.h,
            &b5.l,
            &b5.c,
            &b5.qv,
            &b15.c,
            &ofi15_bar,
            &[td_last],
            &[i1_last],
            &[i5_last],
            &[i15_last],
            &[a15[i15_last]],
            sym_truth.fee_rt_bps,
            &mut xreg,
        );
        let (ereg, _) = max_abs_diff_f32_vs_f64(&xreg, &sym_truth.regime_last);
        max_regime_err = max_regime_err.max(ereg);

        let min_td = td_last - 4 * 5 * ONE_MIN_MS;
        let rust_pkts = compute_symbol_5m_packets(
            &bundle.meso_model,
            &raw,
            sym,
            sym_truth.fee_rt_bps,
            Some(min_td),
            Some(td_last),
        )
        .expect("compute_symbol_5m_packets");
        assert_eq!(rust_pkts.len(), sym_truth.packets.len());

        for (rp, pp) in rust_pkts.iter().zip(sym_truth.packets.iter()) {
            assert_eq!(rp.t_dec_ms, pp.t_dec_ms);
            let core_fields: [(&str, f64); 9] = [
                ("atr15_bps", (f64::from(rp.atr15_bps) - pp.atr15_bps).abs()),
                ("z_regime", max_abs_diff_f32_vs_f64(&rp.out.z_regime, &pp.z_regime).0),
                ("z_meso", max_abs_diff_f32_vs_f64(&rp.out.z_meso, &pp.z_meso).0),
                ("mu_ret_bps", max_abs_diff_f32_vs_f64(&rp.out.mu_ret_bps, &pp.mu_ret_bps).0),
                ("z_edge_h", max_abs_diff_f32_vs_f64(&rp.out.z_edge_h, &pp.z_edge_h).0),
                ("p_liq50_1h", max_abs_diff_f32_vs_f64(&rp.out.p_liq50_1h, &pp.p_liq50_1h).0),
                ("p_liq50_3h", max_abs_diff_f32_vs_f64(&rp.out.p_liq50_3h, &pp.p_liq50_3h).0),
                ("p_liq100_1h", max_abs_diff_f32_vs_f64(&rp.out.p_liq100_1h, &pp.p_liq100_1h).0),
                ("p_tox", max_abs_diff_f32_vs_f64(&rp.out.p_tox, &pp.p_tox).0),
            ];
            for (_fname, ferr) in core_fields {
                max_meso_core_abs_err = max_meso_core_abs_err.max(ferr);
            }
            for (r_arr, p_arr) in [
                (&rp.out.sigma_ret_bps[..], &pp.sigma_ret_bps[..]),
                (&rp.out.up_q50_bps[..], &pp.up_q50_bps[..]),
                (&rp.out.up_q80_bps[..], &pp.up_q80_bps[..]),
                (&rp.out.dn_q50_bps[..], &pp.dn_q50_bps[..]),
                (&rp.out.dn_q80_bps[..], &pp.dn_q80_bps[..]),
            ] {
                for (&rv, &pv) in r_arr.iter().zip(p_arr.iter()) {
                    let abs_e = (f64::from(rv) - pv).abs();
                    let rel_e = abs_e / pv.abs().max(1.0);
                    max_meso_quant_abs_bps_err = max_meso_quant_abs_bps_err.max(abs_e);
                    max_meso_quant_rel_err = max_meso_quant_rel_err.max(rel_e);
                }
            }
        }

        if first_rust_meso_pkt.is_none() {
            let last = rust_pkts.last().unwrap();
            first_rust_meso_pkt = Some(MesoLivePacket {
                symbol: sym.clone(),
                bar_close_ts_ms: last.t_dec_ms,
                computed_at_ms: last.t_dec_ms + 1000,
                infer_ms: 1.0,
                z_meso: last.out.z_meso,
                z_regime: last.out.z_regime,
                z_edge_h: last.out.z_edge_h,
                mu_h: last.out.mu_ret_bps,
                sigma_h: last.out.sigma_ret_bps,
                p_liq50_1h: last.out.p_liq50_1h,
                p_liq50_3h: last.out.p_liq50_3h,
                p_tox: last.out.p_tox,
                atr15_bps: f64::from(last.atr15_bps),
            });
        }
    }
    assert!(
        max_smc_err < MAX_PARITY_ABS_ERR,
        "MesoFM SMC kernel max abs error {max_smc_err:.3e} >= 1e-5"
    );
    assert!(
        max_regime_err < MAX_PARITY_ABS_ERR,
        "MesoFM Regime kernel max abs error {max_regime_err:.3e} >= 1e-5"
    );
    assert!(
        max_meso_core_abs_err < MAX_PARITY_ABS_ERR,
        "MesoFM Step 4 core outputs max abs error {max_meso_core_abs_err:.3e} >= 1e-5"
    );
    assert!(
        max_meso_quant_rel_err < 1e-6,
        "MesoFM Step 4 bps-scale quantile/sigma max rel error {max_meso_quant_rel_err:.3e} >= 1e-6 (abs={max_meso_quant_abs_bps_err:.3e} bps)"
    );

    // -----------------------------------------------------------------------
    // Assert 3: MicroFM 1Hz kernel + CT-GatedSSM (`< 1e-5` vs both C99 & NumPy)
    // -----------------------------------------------------------------------
    let mut max_micro_feat_err = 0.0f64;
    let mut max_micro_c99_err = 0.0f64;
    let mut max_micro_np_err = 0.0f64;

    for (mat, mc) in micro_matrices.iter().zip(truth.micro_cases.iter()) {
        let mut xf = [0.0f32; MICRO_SEQ_LEN * MICRO_FAST_DIM];
        let mut xs = [0.0f32; MICRO_SLOW_DIM];
        let telem = extract_micro_1hz_scaled(
            mat,
            &bundle.micro_model.f_med,
            &bundle.micro_model.f_iqr,
            &bundle.micro_model.s_med,
            &bundle.micro_model.s_iqr,
            &mut xf,
            &mut xs,
        )
        .expect("extract_micro_1hz_scaled");

        max_micro_feat_err = max_micro_feat_err
            .max(max_abs_diff_f32_vs_f64(&xf, &mc.xf_flat).0)
            .max(max_abs_diff_f32_vs_f64(&xs, &mc.xs).0)
            .max((telem.bid - mc.telem[0]).abs())
            .max((telem.ask - mc.telem[1]).abs())
            .max((telem.spread_bps - mc.telem[2]).abs())
            .max((telem.arena_vol15 - mc.telem[3]).abs())
            .max((telem.arena_range60 - mc.telem[4]).abs())
            .max((telem.arena_pos60 - mc.telem[5]).abs());

        let ev = bundle.micro_model.infer_1hz(mat).expect("infer_1hz");
        max_micro_c99_err = max_micro_c99_err
            .max(max_abs_diff_f32_vs_f64(&ev.h2_penult, &mc.h2_c99).0)
            .max(max_abs_diff_f32_vs_f64(&ev.logits, &mc.logits_c99).0)
            .max(max_abs_diff_f32_vs_f64(&ev.probs, &mc.probs_c99).0);
        max_micro_np_err = max_micro_np_err
            .max(max_abs_diff_f32_vs_f64(&ev.h2_penult, &mc.h2_np).0)
            .max(max_abs_diff_f32_vs_f64(&ev.logits, &mc.logits_np).0)
            .max(max_abs_diff_f32_vs_f64(&ev.probs, &mc.probs_np).0);
    }
    assert!(
        max_micro_feat_err < MAX_PARITY_ABS_ERR,
        "MicroFM 1Hz feature kernel max abs err {max_micro_feat_err:.3e} >= 1e-5"
    );
    assert!(
        max_micro_c99_err < MAX_PARITY_ABS_ERR,
        "MicroFM v4-r2 vs C99 max abs err {max_micro_c99_err:.3e} >= 1e-5"
    );
    assert!(
        max_micro_np_err < MAX_PARITY_ABS_ERR,
        "MicroFM v4-r2 vs pure NumPy max abs err {max_micro_np_err:.3e} >= 1e-5"
    );

    // -----------------------------------------------------------------------
    // Assert 4: MesoQSocketV1, LifecycleQSocketV2, RidgeScorer & Dual-Track Gate
    // -----------------------------------------------------------------------
    let ref_meso_pkt = first_rust_meso_pkt.expect("first_rust_meso_pkt");
    let mut max_qv1_err = 0.0f64;
    let mut max_qv2_err = 0.0f64;
    let mut max_ridge_err = 0.0f64;
    let mut max_gate_z_err = 0.0f64;

    for sc in &truth.socket_ridge_cases {
        let mut h2 = [0.0f32; H2_PENULT_DIM];
        for (d, &s) in h2.iter_mut().zip(sc.h2.iter()) {
            *d = s as f32;
        }
        let mut lc16 = [0.0f32; LC16_DIM];
        for (d, &s) in lc16.iter_mut().zip(sc.lc16.iter()) {
            *d = s as f32;
        }
        let meso8 = build_meso8_summary_vector(
            &ref_meso_pkt.z_edge_h,
            &ref_meso_pkt.sigma_h,
            &ref_meso_pkt.p_liq50_1h,
            &ref_meso_pkt.p_tox,
            f64::from(sc.gate_side),
        );
        let (em8, _) = max_abs_diff_f32_vs_f64(&meso8, &sc.meso8);
        assert!(em8 < MAX_PARITY_ABS_ERR, "meso8 err {em8:.3e}");

        let q1 = bundle.meso_q_socket_v1.predict_one_from_h2(&h2, &lc16, &meso8);
        let q2 = bundle.micro_q_socket_v2.predict_one_from_h2(&h2, &lc16);
        max_qv1_err = max_qv1_err.max(max_abs_diff_f32_vs_f64(&q1, &sc.q_v1).0);
        max_qv2_err = max_qv2_err.max(max_abs_diff_f32_vs_f64(&q2, &sc.q_v2).0);

        let probs = [
            sc.gate_probs[0] as f32,
            sc.gate_probs[1] as f32,
            sc.gate_probs[2] as f32,
        ];
        let sp_bp =
            (sc.gate_ask - sc.gate_bid) / (0.5 * (sc.gate_bid + sc.gate_ask)).max(1e-9) * 1e4;
        let rv = bundle
            .ridge_scorer
            .predict_one(&h2, sc.gate_side, &probs, sc.gate_fee_bp, sp_bp, &meso8);
        max_ridge_err = max_ridge_err.max((rv - sc.ridge_v).abs());

        let trk = if sc.gate_track == "arm5_high_rr_trailing" {
            StrategyTrack::Arm5HighRr
        } else {
            StrategyTrack::Arm2HardMode2
        };
        let (permitted, reason, aligned_z, _diag) = evaluate_dual_track_entry_gate(
            trk,
            sc.gate_side,
            sc.gate_bid,
            sc.gate_ask,
            &probs,
            &h2,
            sc.gate_fee_bp,
            Some(&ref_meso_pkt),
            sc.gate_now_ms,
            &bundle,
            MAX_MESO_STALENESS_MS,
        );
        assert_eq!(
            permitted, sc.gate_permitted,
            "entry gate decision mismatch: rust={reason} vs py={}",
            sc.gate_reason_prefix
        );
        let rust_prefix = reason.split('(').next().unwrap_or(&reason);
        assert_eq!(rust_prefix, sc.gate_reason_prefix);
        max_gate_z_err = max_gate_z_err.max((aligned_z - sc.gate_aligned_z).abs());
    }

    assert!(
        max_qv1_err < MAX_PARITY_ABS_ERR,
        "MesoQSocketV1 max abs err {max_qv1_err:.3e} >= 1e-5"
    );
    assert!(
        max_qv2_err < MAX_PARITY_ABS_ERR,
        "LifecycleQSocketV2 max abs err {max_qv2_err:.3e} >= 1e-5"
    );
    assert!(
        max_ridge_err < MAX_PARITY_ABS_ERR,
        "RidgeScorer max abs err {max_ridge_err:.3e} >= 1e-5"
    );
    assert!(
        max_gate_z_err < MAX_PARITY_ABS_ERR,
        "Dual-track aligned_z max abs err {max_gate_z_err:.3e} >= 1e-5"
    );

    println!(
        "[PARITY GATE PASS] max_err: clock={max_clock_err:.2e}, smc={max_smc_err:.2e}, regime={max_regime_err:.2e}, meso_step4_core_abs={max_meso_core_abs_err:.2e}, meso_step4_bps_rel={max_meso_quant_rel_err:.2e} (abs={max_meso_quant_abs_bps_err:.2e}bps, <=2 f32 ULP), micro_feat={max_micro_feat_err:.2e}, micro_c99={max_micro_c99_err:.2e}, micro_np={max_micro_np_err:.2e}, qsock_v1={max_qv1_err:.2e}, qsock_v2={max_qv2_err:.2e}, ridge={max_ridge_err:.2e}, gate_z={max_gate_z_err:.2e}"
    );
}

// ============================================================================
// 2. OMD-72 Dual-Track Universe, Fee Groups, Shards & Group-A Concurrency
// ============================================================================

#[test]
fn omd72_universe_dual_track_routing_and_group_a_max_concurrent_3() {
    let all_pairs = parse_symbols_arg("ALL").unwrap();
    assert_eq!(SNIPED_72.len(), 72);
    assert_eq!(all_pairs.len(), 72);
    assert_eq!(GROUP_A_SYMS.len(), 12);
    assert_eq!(GROUP_B_SYMS.len(), 12);
    assert_eq!(GROUP_C_SYMS.len(), 48);
    assert_eq!(CLIENT_POLICY_VERSION, 4);
    assert_eq!(RUNTIME_ENGINE_NAME, "pure_rust_native");

    for &sym in GROUP_A_SYMS.iter().chain(GROUP_B_SYMS.iter()) {
        assert_eq!(resolve_symbol_track(sym).unwrap(), StrategyTrack::Arm5HighRr);
        assert_eq!(
            resolve_symbol_track(&format!("{sym}-USDT")).unwrap().hud_code(),
            5.0
        );
        let (grp, bp) = resolve_fee_group_and_bp(sym);
        if is_group_a(sym) {
            assert_eq!((grp, bp), ("A", 1.5));
        } else {
            assert!(is_group_b(sym));
            assert_eq!((grp, bp), ("B", 2.0));
        }
    }
    for &sym in &GROUP_C_SYMS {
        assert!(is_group_c(sym));
        assert_eq!(
            resolve_symbol_track(sym).unwrap(),
            StrategyTrack::Arm2HardMode2
        );
        assert_eq!(resolve_symbol_track(sym).unwrap().hud_code(), 2.0);
        assert_eq!(resolve_fee_group_and_bp(sym), ("C", 0.65));
    }

    let shards = partition_symbol_shards(&all_pairs, 12);
    assert_eq!(shards.len(), 6);
    assert!(shards.iter().all(|s| s.len() == 12));

    // Group A max_concurrent = 3 coordinator tie-break, boundary guard, and rollback
    let coord = GroupAConcurrencyCoordinator::default();
    assert_eq!(coord.max_concurrent, GROUP_A_MAX_CONCURRENT);
    assert_eq!(coord.max_concurrent, 3);

    let cands = vec![
        GroupACandidate {
            base_sym: "XRP".to_string(),
            aligned_z: 0.25,
            micro_edge: 0.12,
        },
        GroupACandidate {
            base_sym: "BTC".to_string(),
            aligned_z: 0.42,
            micro_edge: 0.15,
        },
        GroupACandidate {
            base_sym: "SOL".to_string(),
            aligned_z: 0.42,
            micro_edge: 0.19,
        },
        GroupACandidate {
            base_sym: "ETH".to_string(),
            aligned_z: 0.31,
            micro_edge: 0.10,
        },
    ];
    let (top, decs) = coord.select_simultaneous_winner(&cands, 1000, 10.0);
    assert_eq!(top.as_deref(), Some("SOL")); // same aligned_z 0.42 as BTC, higher micro_edge 0.19
    assert_eq!(decs["SOL"], "PASS:GROUP_A_SLOT_ACQUIRED");
    assert_eq!(decs["BTC"], "PASS:GROUP_A_SLOT_ACQUIRED");
    assert_eq!(decs["ETH"], "PASS:GROUP_A_SLOT_ACQUIRED");
    assert!(decs["XRP"].starts_with("SKIP:GROUP_A_MAX3_BUSY"));
    assert_eq!(coord.current_open_count(Some(10.0)), 3);

    // 4th Group A attempt (SUI) blocked while Group B (NEAR) & Group C (NVDA) pass unimpeded
    assert!(!coord.try_acquire("SUI", 1001, 0.90, 0.40, 11.0).0);
    assert!(coord.try_acquire("NEAR", 1001, 0.10, 0.05, 11.0).0);
    assert!(coord.try_acquire("NVDA", 1001, 0.10, 0.05, 11.0).0);

    // Rejected open rolls back ETH's pending slot immediately
    coord.rollback_rejected_open("ETH");
    assert_eq!(coord.current_open_count(Some(11.0)), 2);
    assert!(coord.try_acquire("SUI", 1001, 0.50, 0.20, 11.0).0);
    assert_eq!(coord.current_open_count(Some(11.0)), 3);

    // Release on exit enforces same-second boundary guard (`bar_sec <= busy_until_sec`)
    coord.release_on_exit("SOL", 1005);
    assert_eq!(coord.current_open_count(Some(12.0)), 2);
    assert!(!coord.try_acquire("ADA", 1005, 0.80, 0.30, 12.0).0);
    assert!(coord.try_acquire("ADA", 1006, 0.80, 0.30, 13.0).0);
    assert_eq!(coord.peak_concurrent(), 3);
}

// ============================================================================
// 3. Arm 5 Crypto Exits (No 60s EXTEND) and Post-Loss Same-Dir Cooldown
// ============================================================================

fn make_fresh_meso_pkt(sym: &str, now_ms: i64, z60: f32, z180: f32, atr15_bps: f64) -> MesoLivePacket {
    MesoLivePacket {
        symbol: sym.to_string(),
        bar_close_ts_ms: now_ms - 30_000,
        computed_at_ms: now_ms - 29_000,
        infer_ms: 1.2,
        z_meso: [0.1; 64],
        z_regime: [0.05; 16],
        z_edge_h: [z60, z60, z60, z180],
        mu_h: [10.0, 15.0, 25.0, 40.0],
        sigma_h: [25.0, 35.0, 50.0, 85.0],
        p_liq50_1h: [0.04, 0.04],
        p_liq50_3h: [0.08, 0.08],
        p_tox: [0.06, 0.06],
        atr15_bps,
    }
}

#[test]
fn arm5_crypto_exits_no_extend_and_post_loss_cooldown_contract() {
    let bundle = load_real_bundle();
    let meso_store = MesoStateStore::new();
    let coord = GroupAConcurrencyCoordinator::default();
    let bars = make_synthetic_1hz_bars(0, 120, 95_000.0, 0.8);
    let now_wall = 1_798_500_135.0; // 22s into minute -> next 1m boundary is +38s
    let now_ms = (now_wall * 1000.0) as i64;
    meso_store.set_packet("BTC", make_fresh_meso_pkt("BTC", now_ms, 0.35, 0.45, 28.0));

    let mut strat =
        MesoMicroV2Strategy::new("BTC-USDT", bundle.clone(), meso_store.clone(), coord, 65)
            .unwrap();
    assert_eq!(strat.track, StrategyTrack::Arm5HighRr);
    assert_eq!(strat.fee_group, "A");
    assert_eq!(strat.fee_bp, 1.5);

    let mk_tick = |side: &'static str,
                   status: &'static str,
                   roe_pct: f64,
                   rem_s: f64,
                   entry_ep: Option<f64>| TickInput {
        round_id: "rnd-arm5-1",
        round_number: 7,
        symbol: "BTC-USDT",
        status,
        side,
        stacks: 1,
        mark_price: 95_000.0,
        effective_leverage: 100,
        taker_fee_rate: 0.00015, // 1.5 bp close fee -> 1.5% ROE at 100x
        remaining_seconds: rem_s,
        trailing_lock_armed: false,
        lock_skill_ready: true,
        net_pnl: None,
        roe_pct,
        vol_15s_bps: 8.0,
        is_compression_override: Some(false),
        seconds_since_last_close: 999.0,
        entry_event_epoch: entry_ep,
        entry_price: None,
        bars: &bars,
    };

    // 1. Open position at t=100.0 mono, small +10bp net (roe_pct = 11.5% - 1.5% close fee = +10.0bp)
    let dec = strat.on_tick(&mk_tick("LONG", "RUNNING", 11.5, 3595.0, None), 100.0, now_wall);
    assert!(dec.is_none());

    // 2. Across 52s and 65s hold (and even with low remaining_seconds), Arm 5 must NOT emit EXTEND or 60s expiry close.
    assert!(strat
        .on_tick(&mk_tick("LONG", "RUNNING", 11.5, 3548.0, None), 152.0, now_wall + 52.0)
        .is_none());
    assert!(strat
        .on_tick(&mk_tick("LONG", "RUNNING", 11.5, 8.2, None), 155.0, now_wall + 55.0)
        .is_none());
    assert!(strat
        .on_tick(&mk_tick("LONG", "RUNNING", 11.5, 1.0, None), 165.0, now_wall + 65.0)
        .is_none());

    // 3. Stall Cut at >= 120s when MFE < +5bp and net_bp <= -6bp
    let mut strat_stall = MesoMicroV2Strategy::new(
        "ETH-USDT",
        bundle.clone(),
        meso_store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    meso_store.set_packet("ETH", make_fresh_meso_pkt("ETH", now_ms, 0.30, 0.40, 25.0));
    assert!(strat_stall
        .on_tick(&mk_tick("LONG", "RUNNING", 4.5, 55.0, None), 10.0, now_wall) // +3.0bp (< 5bp MFE cap)
        .is_none());
    let dec_stall = strat_stall
        .on_tick(&mk_tick("LONG", "RUNNING", -5.0, 40.0, None), 131.0, now_wall + 121.0) // -6.5bp at 121s
        .expect("must trigger ARM5_STALL_CUT");
    assert_eq!(dec_stall.action, "CLOSE");
    assert!(dec_stall.reason.starts_with("ARM5_STALL_CUT"));

    // 4. +50bp Trailing Activation -> peaks at +60bp -> pulls back to +37bp (<= 60 - 22 = +38bp floor) -> ARM5_TRAIL_STOP
    assert!(strat
        .on_tick(&mk_tick("LONG", "RUNNING", 61.5, 3530.0, None), 170.0, now_wall + 70.0) // +60.0bp net -> trail_armed=true
        .is_none());
    assert!(strat.position_state.as_ref().unwrap().trail_armed);
    let dec_trail = strat
        .on_tick(&mk_tick("LONG", "RUNNING", 39.0, 3526.0, None), 174.0, now_wall + 74.0) // +37.5bp <= +38.0bp
        .expect("must trigger ARM5_TRAIL_STOP");
    assert_eq!(dec_trail.action, "CLOSE");
    assert!(dec_trail.reason.starts_with("ARM5_TRAIL_STOP"));

    // 4b. 1800s Max Hold Horizon still triggers ARM5_MAX_HOLD_1800S cleanly without EXTEND
    let mut strat_max_hold = MesoMicroV2Strategy::new(
        "BTC-USDT",
        bundle.clone(),
        meso_store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    assert!(strat_max_hold
        .on_tick(&mk_tick("LONG", "RUNNING", 11.5, 3595.0, None), 100.0, now_wall)
        .is_none());
    let dec_max = strat_max_hold
        .on_tick(
            &mk_tick("LONG", "RUNNING", 11.5, 1795.0, None),
            1905.0,
            now_wall + 1805.0,
        )
        .expect("must trigger ARM5_MAX_HOLD_1800S at >=1800s");
    assert_eq!(dec_max.action, "CLOSE");
    assert!(dec_max.reason.starts_with("ARM5_MAX_HOLD_1800S"));

    // 5. Hard Fast Stop-Loss (-22bp) -> arms same-direction loss cooldown (>= 30s AND next 1m candle)
    let mut strat_sl = MesoMicroV2Strategy::new(
        "SOL-USDT",
        bundle,
        meso_store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    meso_store.set_packet("SOL", make_fresh_meso_pkt("SOL", now_ms, 0.3, 0.4, 30.0));
    // Exit at 1_798_500_125.0 (:05s into minute -> next 1m is +55s at 1_798_500_180.0 > +30s!)
    let loss_wall = 1_798_500_125.0;
    let dec_sl = strat_sl
        .on_tick(&mk_tick("SHORT", "RUNNING", -21.0, 50.0, None), 200.0, loss_wall) // -22.5bp <= -22.0bp
        .expect("must trigger ARM5_FAST_SL");
    assert_eq!(dec_sl.action, "CLOSE");
    assert!(dec_sl.reason.starts_with("ARM5_FAST_SL"));
    let cd_short = strat_sl.same_dir_cooldown_until_wall["SHORT"];
    assert!(
        (cd_short - 1_798_500_180.0).abs() < 1e-6,
        "expected next-1m boundary 1798500180, got {cd_short}"
    );
    assert_eq!(strat_sl.same_dir_cooldown_until_wall["LONG"], 0.0);

    // Settled round emits NEXT_ROUND
    let dec_next = strat_sl
        .on_tick(&mk_tick("FLAT", "LOSS", -22.5, 0.0, None), 201.0, loss_wall + 1.0)
        .expect("must auto-advance settled round");
    assert_eq!(dec_next.action, "NEXT_ROUND");
}

// ============================================================================
// 4. Arm 2 RWA 2c Fix: Liquidity Filter, True lc16, >=30s Min-Hold, 2*ATR SL, & Takeover
// ============================================================================

#[test]
fn arm2_rwa_2c_liquidity_filter_min_hold_30s_2atr_sl_and_takeover() {
    let bundle = load_real_bundle();
    let meso_store = MesoStateStore::new();
    let coord = GroupAConcurrencyCoordinator::default();

    // 1. Group C Liquidity Filter checks
    let liquid_bars = make_synthetic_1hz_bars(2, 120, 140.0, 2.5);
    let (ok_liq, reason_liq, _) = evaluate_group_c_liquidity_filter(&liquid_bars);
    assert!(ok_liq, "expected liquid RWA bars to pass, got {reason_liq}");

    let mut wide_bars = liquid_bars.clone();
    {
        let last = wide_bars.last_mut().unwrap();
        last.bid = Some(100.0);
        last.ask = Some(100.12); // ~12 bp > 8.0 bp
    }
    let (ok_wide, reason_wide, _) = evaluate_group_c_liquidity_filter(&wide_bars);
    assert!(!ok_wide && reason_wide.starts_with("BLOCK:RWA_WIDE_SPREAD"));

    let mut frozen_bars = liquid_bars.clone();
    for b in &mut frozen_bars {
        b.volume = 0.0;
        b.bid = Some(140.0);
        b.ask = Some(140.02);
    }
    let (ok_inact, reason_inact, _) = evaluate_group_c_liquidity_filter(&frozen_bars);
    assert!(!ok_inact && reason_inact.starts_with("BLOCK:RWA_INACTIVE_MARKET"));

    let mut stale_bbo_bars = liquid_bars.clone();
    let n = stale_bbo_bars.len();
    for b in &mut stale_bbo_bars[n - 20..] {
        b.volume = 0.0;
        b.bid = Some(140.00);
        b.ask = Some(140.02);
    }
    let (ok_stale, reason_stale, _) = evaluate_group_c_liquidity_filter(&stale_bbo_bars);
    assert!(!ok_stale && reason_stale.starts_with("BLOCK:RWA_STALE_BBO"));

    // 2. True Arm 2 `lc16`: Group C one-hot `[0, 0, 1]` and `rem_frac = remaining / 180.0 <= 0.3334`
    let lc16 = build_live_arm2_lc16(
        1,
        12.0,
        18.0,
        -3.0,
        59.0,
        1.0,
        1,
        0.65,
        "C",
        2.0,
        2.0,
        T_MAX_V2_SEC,
    );
    assert_eq!([lc16[10], lc16[11], lc16[12]], [0.0, 0.0, 1.0]);
    assert!(lc16[5] <= 60.0 / 180.0 + 1e-6, "rem_frac must scale by 180s");

    // 3. >= 30s min-hold gate prevents premature Q-Socket exit while 2*ATR15 hard SL protects from t=0s
    let now_wall = 1_798_500_200.0;
    let now_ms = (now_wall * 1000.0) as i64;
    // atr15_bps = 15.0 -> 2*ATR15 = -30.0% u_roe_100x cap
    meso_store.set_packet("NVDA", make_fresh_meso_pkt("NVDA", now_ms, 0.35, 0.45, 15.0));
    let mut strat = MesoMicroV2Strategy::new(
        "NVDA-USDT",
        bundle.clone(),
        meso_store.clone(),
        coord.clone(),
        65,
    )
    .unwrap();
    assert_eq!(strat.track, StrategyTrack::Arm2HardMode2);
    assert_eq!(strat.fee_group, "C");
    assert_eq!(strat.fee_bp, 0.65);

    let mk_rwa_tick = |roe_pct: f64, rem_s: f64, entry_ep: Option<f64>| TickInput {
        round_id: "rnd-rwa-1",
        round_number: 3,
        symbol: "NVDA-USDT",
        status: "RUNNING",
        side: "LONG",
        stacks: 1,
        mark_price: 140.0,
        effective_leverage: 100,
        taker_fee_rate: 0.000065, // 0.65 bp
        remaining_seconds: rem_s,
        trailing_lock_armed: false,
        lock_skill_ready: true,
        net_pnl: None,
        roe_pct,
        vol_15s_bps: 6.0,
        is_compression_override: Some(false),
        seconds_since_last_close: 999.0,
        entry_event_epoch: entry_ep,
        entry_price: None,
        bars: &liquid_bars,
    };

    // At hold = 5s (< 30s min-hold), Q-Socket MUST NOT evaluate or close, and even low remaining must not emit EXTEND
    let d_early = strat.on_tick(&mk_rwa_tick(-5.0, 3595.0, None), 50.0, now_wall);
    assert!(d_early.is_none());
    assert!(
        strat
            .position_state
            .as_ref()
            .unwrap()
            .last_q_values
            .is_empty(),
        "Q-Socket must not fire before 30s min-hold"
    );

    // At hold = 25s with remaining = 8.0s, Arm 2 must NOT emit EXTEND (60s renewal removed)
    let d_no_ext = strat.on_tick(&mk_rwa_tick(2.0, 8.0, None), 70.0, now_wall + 20.0);
    assert!(d_no_ext.is_none());

    // Physical 2*ATR15 (-30.0%) DOES fire immediately even before 30s!
    let d_2atr = strat
        .on_tick(&mk_rwa_tick(-31.0, 3570.0, None), 75.0, now_wall + 25.0)
        .expect("2*ATR15 hard stop must protect from t=0s");
    assert_eq!(d_2atr.action, "CLOSE");
    assert!(d_2atr.reason.starts_with("ARM2_PHYS_2ATR_SL"));

    // 4. Seamless in-flight open-position takeover: restores elapsed hold time from entry event epoch!
    let mut strat_takeover =
        MesoMicroV2Strategy::new("XAU-USDT", bundle, meso_store.clone(), coord, 65).unwrap();
    meso_store.set_packet("XAU", make_fresh_meso_pkt("XAU", now_ms, 0.30, 0.40, 20.0));
    // Position opened 181s ago before process restart -> takeover immediately sees hold=181s >= 180s -> ARM2_MAX_HOLD_180S!
    let prior_entry_epoch = now_wall - 181.0;
    let mut takeover_tick = mk_rwa_tick(6.0, 42.0, Some(prior_entry_epoch));
    takeover_tick.symbol = "XAU-USDT";
    let d_takeover = strat_takeover
        .on_tick(&takeover_tick, 10.0, now_wall)
        .expect("seamless takeover at 181s elapsed must enforce 180s max hold");
    assert_eq!(d_takeover.action, "CLOSE");
    assert!(d_takeover.reason.starts_with("ARM2_MAX_HOLD_180S"));
}

// ============================================================================
// 5. WAL SQLite Legacy `policy_version=3` Preservation + `policy_version=4` + 72-Sym Benchmark
// ============================================================================

#[tokio::test]
async fn sqlite_wal_preserves_policy_v3_and_offline_72_symbol_meso_micro_benchmark() {
    let tmp_dir = temp_test_dir("sqlite_and_bench");
    let db_path = tmp_dir.join("live_trades.sqlite");
    let tail_dir = tmp_dir.join("tail_omd72");

    let db = LiveTradeDB::open(&db_path).expect("open WAL LiveTradeDB");

    // Insert a legacy policy_version = 3 row matching Tokyo sniped-prod's existing ledger
    let legacy_row = TradeRowInsert {
        source: "sniped_arena_mesomicro_v2".to_string(),
        actor: "MESOMICRO-V2-BTC".to_string(),
        track: "arm5_high_rr_trailing".to_string(),
        symbol: "BTC-USDT".to_string(),
        round_id: "legacy-round-v3".to_string(),
        round_number: Some(12),
        fee_group: "A".to_string(),
        side: "LONG".to_string(),
        entry_ts: 1_798_000_000.0,
        entry_ts_iso: "2026-12-23T04:26:40Z".to_string(),
        exit_ts: 1_798_000_095.0,
        exit_ts_iso: "2026-12-23T04:28:15Z".to_string(),
        entry_price: 96_000.0,
        exit_price: 96_368.0,
        entry_bid: Some(95_999.5),
        entry_ask: Some(96_000.5),
        exit_bid: Some(96_367.5),
        exit_ask: Some(96_368.5),
        bbo_spread_bps: Some(0.10),
        exit_spread_bps: Some(0.10),
        fee_bps: 3.0,
        fee_usdt: 0.30,
        gross_pnl_usdt: 3.83,
        gross_roe_pct: 38.3,
        net_pnl_usdt: 3.53,
        net_roe_pct: 35.3,
        hold_seconds: 95.0,
        close_reason: "CLOSE".to_string(),
        exit_reason: "ARM5_TRAIL_STOP".to_string(),
        trail_armed: 1,
        stacks: 1,
        max_stacks: 1,
        initial_margin: 10.0,
        base_leverage: 100,
        effective_leverage: 100,
        taker_fee_rate: 0.00015,
        mae_roe_pct: -2.1,
        peak_roe_pct: 61.0,
        z_meso_blend: Some(0.32),
        z_edge_60m: Some(0.28),
        z_edge_180m: Some(0.34),
        p_liq50_1h_dir: Some(0.05),
        p_tox_dir: Some(0.07),
        atr15_bps: Some(26.5),
        ridge_v_usdt: Some(0.42),
        policy_version: 3,
        features_json: "{}".to_string(),
        logits_json: "{}".to_string(),
        exit_features_json: "{}".to_string(),
        events_json: "{}".to_string(),
        created_at: "2026-12-23T04:28:15Z".to_string(),
        exec_entry_price: Some(96_000.5),
        exec_exit_price: Some(96_367.5),
    };
    db.insert_trade(&legacy_row).unwrap();
    assert_eq!(db.count_trades(), 1);

    // Re-open DB (simulating cutover startup) and settle a new live round via LiveTradeRecorderV2
    let db2 = LiveTradeDB::open(&db_path).expect("reopen WAL LiveTradeDB");
    assert_eq!(db2.count_trades(), 1);

    let bundle = load_real_bundle();
    let meso_store = MesoStateStore::new();
    let coord = GroupAConcurrencyCoordinator::default();
    let mut strat =
        MesoMicroV2Strategy::new("NVDA-USDT", bundle.clone(), meso_store.clone(), coord, 65)
            .unwrap();
    let mut recorder = LiveTradeRecorderV2::new("NVDA-USDT", db2.clone());
    let bars = make_synthetic_1hz_bars(2, 80, 140.0, 1.5);

    let open_rnd = json!({
        "symbol": "NVDA-USDT",
        "round_id": "new-rust-round-v4",
        "round_number": 13,
        "status": "RUNNING",
        "position_side": "LONG",
        "position_stacks": 1,
        "entry_price": 140.00,
        "mark_price": 140.05,
        "initial_margin": 10.0,
        "base_leverage": 100,
        "effective_leverage": 100,
        "fee_group": "C",
        "taker_fee_rate": 0.000065,
        "fees_paid": 0.065,
        "stats": { "cumulative_pnl": 3.53 },
        "events": [
            { "id": "ev-1", "timestamp": "2026-12-30T05:00:00Z", "message": "SNIPED LONG @ $140.00 · FEE -$0.065" }
        ]
    });
    recorder.observe_frame(
        "snapshot",
        None,
        &open_rnd,
        3.5,
        4,
        &bars,
        &mut strat,
        1_898_571_605.0,
        10.0,
    );

    // EXTEND event snapshot tracking
    let ext_rnd = json!({
        "symbol": "NVDA-USDT",
        "round_id": "new-rust-round-v4",
        "round_number": 13,
        "status": "RUNNING",
        "position_side": "LONG",
        "position_stacks": 1,
        "entry_price": 140.00,
        "mark_price": 140.35,
        "initial_margin": 10.0,
        "base_leverage": 100,
        "effective_leverage": 100,
        "fee_group": "C",
        "taker_fee_rate": 0.000065,
        "fees_paid": 0.065,
        "stats": { "cumulative_pnl": 3.53 },
        "events": [
            { "id": "ev-2", "timestamp": "2026-12-30T05:00:52Z", "message": "EXTEND · HOLD TIMER RESET 60s" },
            { "id": "ev-1", "timestamp": "2026-12-30T05:00:00Z", "message": "SNIPED LONG @ $140.00 · FEE -$0.065" }
        ]
    });
    recorder.observe_frame(
        "tick",
        None,
        &ext_rnd,
        24.0,
        4,
        &bars,
        &mut strat,
        1_898_571_652.0,
        57.0,
    );

    // Settlement frame
    let win_rnd = json!({
        "symbol": "NVDA-USDT",
        "round_id": "new-rust-round-v4",
        "round_number": 13,
        "status": "WIN",
        "position_side": "FLAT",
        "position_stacks": 0,
        "mark_price": 140.42,
        "initial_margin": 10.0,
        "fees_paid": 0.13,
        "net_pnl": 2.87,
        "stats": { "cumulative_pnl": 6.40 },
        "events": [
            { "id": "ev-3", "timestamp": "2026-12-30T05:01:15Z", "message": "CLOSED LONG @ $140.42 · LOCKED +$2.935 · FEE -$0.065" },
            { "id": "ev-2", "timestamp": "2026-12-30T05:00:52Z", "message": "EXTEND · HOLD TIMER RESET 60s" },
            { "id": "ev-1", "timestamp": "2026-12-30T05:00:00Z", "message": "SNIPED LONG @ $140.00 · FEE -$0.065" }
        ]
    });
    recorder.observe_frame(
        "tick",
        None,
        &win_rnd,
        0.0,
        4,
        &bars,
        &mut strat,
        1_898_571_675.0,
        80.0,
    );

    assert_eq!(db2.count_trades(), 2, "both v3 and v4 rows must exist");
    let summary = db2.summary_by_track();
    assert_eq!(summary["arm5_high_rr_trailing"]["trades"], 1);
    assert_eq!(summary["arm2_hard_mode2_180s"]["trades"], 1);

    // Verify 3-bar 250ms monotonic merge
    let mut merged_buf: Vec<LiveBar1s> = Vec::new();
    SymbolArenaSession::merge_recent_bars_vec(&mut merged_buf, &bars[..5]);
    assert_eq!(merged_buf.len(), 5);
    let mut updated_tail = bars[3..6].to_vec();
    updated_tail[1].high += 1.25; // same-second high update on bar[4]
    SymbolArenaSession::merge_recent_bars_vec(&mut merged_buf, &updated_tail);
    assert_eq!(merged_buf.len(), 6);
    assert!((merged_buf[4].high - updated_tail[1].high).abs() < 1e-9);

    // Offline 72-symbol Meso 5m cycle + 72-symbol 1Hz MicroFM benchmark
    let seed_path = Path::new(REF_PLAYER_DIR).join("meso_1m_seed_omd72_500.npz");
    let updater = Arc::new(
        CausalMeso5mUpdater::new(bundle.clone(), seed_path, tail_dir).expect("updater init"),
    );
    let all_base: Vec<String> = SNIPED_72.iter().map(|s| (*s).to_string()).collect();
    let (pkts, total_meso_ms, compute_meso_ms) = updater.warmup_all(&all_base, None, false).await;
    assert_eq!(
        pkts.len(),
        72,
        "all 72 OMD-72 symbols must produce causal 5m MesoFM packets"
    );

    let mat72 = bars_to_matrix(&make_synthetic_1hz_bars(0, 360, 95_000.0, 1.0), None);
    let t_micro = Instant::now();
    for _ in 0..72 {
        let ev = bundle.micro_model.infer_1hz(&mat72).unwrap();
        assert!(ev.probs[0].is_finite());
    }
    let micro_72_ms = t_micro.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[72-SYM BENCHMARK] Meso 72-sym warmup: total={total_meso_ms:.2}ms (compute_only={compute_meso_ms:.2}ms) | MicroFM 72-sym 1Hz sweep: {micro_72_ms:.3}ms ({:.1}us/sym)",
        (micro_72_ms * 1000.0) / 72.0
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
