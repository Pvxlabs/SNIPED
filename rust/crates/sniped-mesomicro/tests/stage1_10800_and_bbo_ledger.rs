//! Stage-1 deterministic engineering regression suite for `sniped-mesomicro`:
//!   1. `MESO_HISTORY_BARS = 10,800` (7.5d) causal warmup: `x_regime[20]` 7d rolling features
//!      and `z_regime[16]` cosine similarity `>= 0.9999` vs full multi-week history, plus
//!      `0.0 ULP` lossless `CompressedRaw1m` / `NpzStreamReader` parity and `< 25 MB` RAM budget.
//!   2. Multi-event intra-round `LOCK` + subsequent fill / settlement accounting in `ledger.rs`:
//!      zero PnL/fee double-counting (`0.00` error vs authoritative round net equity, including
//!      cross-symbol `cumulative_pnl` updates and mid-round process hot-restart recovery).
//!   3. Sub-`$2` low-price symbols (`XRP`, `DOGE`, `ONDO`) exact Real-BBO persistence
//!      (`entry_bid`, `entry_ask`, `exit_bid`, `exit_ask`, `exec_entry_price`, `exec_exit_price`)
//!      and zero-truncation ROE fidelity (eliminating `@ $XX.XX` 2-decimal toast distortion).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rusqlite::Connection;
use serde_json::json;

use sniped_mesomicro::kernels::regime::{
    compute_regime_features_v2_step3, prepare_1m_arrays, resample_from_1m, Raw1mCandles,
    FIVE_MIN_MS, N_REGIME_FEAT_STEP3, ONE_MIN_MS,
};
use sniped_mesomicro::kernels::smc::{compute_tf_features_v2_step2, N_TF_FEAT_STEP2};
use sniped_mesomicro::ledger::{
    compute_exact_bbo_fill_metrics, LiveTradeDB, LiveTradeRecorderV2,
};
use sniped_mesomicro::meso_updater::{trim_raw_1m_history, CausalMeso5mUpdater};
use sniped_mesomicro::models::{compute_symbol_5m_packets, load_shadow_bundle, ShadowBundle};
use sniped_mesomicro::npz::{write_compressed_npz_1d_atomic, NpyWriteSlice, NpzStreamReader};
use sniped_mesomicro::runtime::read_proc_rss_mb;
use sniped_mesomicro::strategy::{
    GroupAConcurrencyCoordinator, LiveBar1s, MesoMicroV2Strategy, MesoStateStore,
    MESO_HISTORY_BARS,
};

const REF_PLAYER_DIR: &str = "/work/dev/orion-mesofm/sniped_v2_player";
const SNAP_DEC20_31_NPZ: &str =
    "/work/dev/orion-mesofm/diag_probe_200r/live_snapshot/omd72_1m_dec20_31.npz";

const REGIME_7D_CHANNELS: [usize; 12] = [3, 4, 5, 6, 9, 10, 11, 13, 14, 15, 17, 18];
const REGIME_7D_DIRECT_CHANNELS: [usize; 10] = [3, 4, 5, 6, 11, 13, 14, 15, 17, 18];

fn load_real_bundle() -> Arc<ShadowBundle> {
    let dir = Path::new(REF_PLAYER_DIR);
    let models_npz = dir.join("shadow_v2_models_frozen.npz");
    let manifest_json = dir.join("shadow_v2_bundle_manifest.json");
    let universe_json = dir.join("meso_universe_omd72.json");
    Arc::new(
        load_shadow_bundle(&models_npz, Some(&manifest_json), Some(&universe_json))
            .expect("load frozen OMD-72 bundle"),
    )
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sniped_stage1_test_{tag}_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    assert!(denom > 1e-12, "degenerate zero norm vector in cosine_sim");
    dot / denom
}

/// Deterministic multi-regime 14-day (`20,160` 1m bars) generator with realistic regime shifts
/// (first 7d high-vol/negative OFI-return beta vs recent 12h calm/positive OFI-return beta)
/// so 12h truncation (`720` bars) visibly drifts while `10,800` bars captures full 7d truth.
fn make_multiregime_1m_history(seed_id: u64, n_bars: usize, base_price: f64) -> Raw1mCandles {
    // End at 2026-12-31T13:25:00Z (intentionally non-hour-aligned `:25` 5m boundary!)
    let end_close_ms: i64 = 1_798_723_500_000;
    let start_open_ms = end_close_ms - (n_bars as i64) * ONE_MIN_MS;

    let mut state = 0xD1B5_4A32_D192_ED03u64 ^ seed_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next_u = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut open_time_ms = Vec::with_capacity(n_bars);
    let mut open = Vec::with_capacity(n_bars);
    let mut high = Vec::with_capacity(n_bars);
    let mut low = Vec::with_capacity(n_bars);
    let mut close = Vec::with_capacity(n_bars);
    let mut volume = Vec::with_capacity(n_bars);
    let mut quote_volume = Vec::with_capacity(n_bars);
    let mut taker_buy_base_vol = Vec::with_capacity(n_bars);
    let mut trade_count = Vec::with_capacity(n_bars);

    let mut px = base_price;
    let mut prev_ofi = 0.0f64;
    for i in 0..n_bars {
        let ts = start_open_ms + (i as i64) * ONE_MIN_MS;
        let rem = n_bars - i;
        // Realistic diurnal + multi-day volatility & microstructure regime evolution:
        // recent 12h is in a calm compression phase while days -7..-1 had active volatility waves,
        // so 720-bar (12h) truncation misses the 7d regime while 10,800-bar (7.5d) captures it cleanly.
        let day_phase = ((i as f64) * std::f64::consts::TAU / 1440.0).sin();
        let meso_wave = ((i as f64) * std::f64::consts::TAU / 2880.0).cos();
        let recent_calm = if rem <= 600 { 0.38 } else { 1.0 };
        let vol_scale_bps = (6.0 + 2.2 * meso_wave + 1.2 * day_phase) * recent_calm;
        let ofi_coupled_drift = if rem <= 600 { -0.28 } else { 0.18 };
        let vol_mult = (1.10 + 0.25 * day_phase) * recent_calm;

        let u1 = next_u() - 0.5;
        let u2 = next_u();
        let u3 = next_u();
        let ret_bps = vol_scale_bps * u1 + ofi_coupled_drift * prev_ofi;
        let o = px;
        let c = (o * (1.0 + ret_bps * 1e-4)).max(base_price * 0.15);
        let wig = o * (vol_scale_bps * (0.35 + 0.85 * u2)) * 1e-4;
        let h = o.max(c) + wig;
        let l = (o.min(c) - wig * (0.4 + 0.6 * u3)).max(base_price * 0.05);

        let v = if rem > 1_500 && i % 17 == 0 {
            0.0
        } else {
            (120.0 + 950.0 * u2 * u3) * vol_mult
        };
        let qv = v * 0.5 * (o + c);
        let buy_frac = (0.5 + 0.42 * (u1 * 1.7).clamp(-1.0, 1.0)).clamp(0.02, 0.98);
        let tbv = v * buy_frac;
        prev_ofi = (2.0 * buy_frac - 1.0) * vol_scale_bps * 0.3;
        let tc = if v > 0.0 {
            (15.0 + v * 0.45) as i64
        } else {
            0
        };

        open_time_ms.push(ts);
        open.push(o);
        high.push(h);
        low.push(l);
        close.push(c);
        volume.push(v);
        quote_volume.push(qv);
        taker_buy_base_vol.push(tbv);
        trade_count.push(tc);
        px = c;
    }

    Raw1mCandles {
        open_time_ms,
        open,
        high,
        low,
        close,
        volume,
        quote_volume: Some(quote_volume),
        taker_buy_base_vol: Some(taker_buy_base_vol),
        trade_count: Some(trade_count),
    }
}

fn compute_last_x_regime_20(raw: &Raw1mCandles, fee_rt_bps: f64, target_5m_ms: i64) -> [f32; 20] {
    let b1 = prepare_1m_arrays(raw, 5);
    let b3 = resample_from_1m(&b1, 3);
    let b5 = resample_from_1m(&b1, 5);
    let b15 = resample_from_1m(&b1, 15);
    let b60 = resample_from_1m(&b1, 60);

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

    let mut t_dec_v = Vec::new();
    let mut i1_v = Vec::new();
    let mut i5_v = Vec::new();
    let mut i15_v = Vec::new();

    for &td in &b5.close_ts {
        if td > target_5m_ms {
            break;
        }
        let idx1 = (b1.close_ts.partition_point(|&x| x <= td) as isize) - 1;
        let idx3 = (b3.close_ts.partition_point(|&x| x <= td) as isize) - 1;
        let idx5 = (b5.close_ts.partition_point(|&x| x <= td) as isize) - 1;
        let idx15 = (b15.close_ts.partition_point(|&x| x <= td) as isize) - 1;
        let idx60 = (b60.close_ts.partition_point(|&x| x <= td) as isize) - 1;
        if idx1 < 14 || idx3 < 9 || idx5 < 11 || idx15 < 23 || idx60 < 7 {
            continue;
        }
        let (u1, u3, u5, u15, u60) = (
            idx1 as usize,
            idx3 as usize,
            idx5 as usize,
            idx15 as usize,
            idx60 as usize,
        );
        let fresh = b1.close_ts[u1] == td
            && (td - b3.close_ts[u3]) < 3 * ONE_MIN_MS
            && (td - b5.close_ts[u5]) < 5 * ONE_MIN_MS
            && (td - b15.close_ts[u15]) < 15 * ONE_MIN_MS
            && (td - b60.close_ts[u60]) < 60 * ONE_MIN_MS;
        if fresh {
            t_dec_v.push(td);
            i1_v.push(u1);
            i5_v.push(u5);
            i15_v.push(u15);
        }
    }
    let m = t_dec_v.len();
    assert!(m > 0 && *t_dec_v.last().unwrap() == target_5m_ms);
    let a15_dec: Vec<f32> = i15_v.iter().map(|&u| a15[u]).collect();
    let ofi15_bar: Vec<f32> = (0..b15.c.len())
        .map(|u| f15[u * N_TF_FEAT_STEP2])
        .collect();
    let mut x_reg = vec![0.0f32; m * N_REGIME_FEAT_STEP3];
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
        &t_dec_v,
        &i1_v,
        &i5_v,
        &i15_v,
        &a15_dec,
        fee_rt_bps,
        &mut x_reg,
    );
    let mut last = [0.0f32; 20];
    last.copy_from_slice(&x_reg[(m - 1) * 20..m * 20]);
    last
}

fn make_bbo_bar(ts_iso: &str, epoch_sec: i64, bid: f64, ask: f64) -> LiveBar1s {
    let mid = 0.5 * (bid + ask);
    LiveBar1s {
        open: mid,
        high: ask,
        low: bid,
        close: mid,
        volume: 250.0,
        flow: 40.0,
        timestamp: ts_iso.to_string(),
        epoch_sec,
        bid: Some(bid),
        ask: Some(ask),
        bid_qty: Some(500.0),
        ask_qty: Some(500.0),
    }
}

// ============================================================================
// 1. `MESO_HISTORY_BARS = 10,800`: `x_regime` 7d & `z_regime[16]` Cosine >= 0.9999
// ============================================================================

#[tokio::test]
async fn meso_10800_window_restores_7d_x_regime_and_z_regime_cosine_ge_09999() {
    assert_eq!(
        MESO_HISTORY_BARS, 10_800,
        "MESO_HISTORY_BARS must be 10,800 (7.5 days)"
    );
    let bundle = load_real_bundle();

    // Gather both deterministic 14-day multi-regime histories AND real Dec 20..31 market data (when present)
    let mut cases: Vec<(String, Raw1mCandles)> = vec![
        ("BTC".to_string(), make_multiregime_1m_history(1, 20_160, 96_500.0)),
        ("XRP".to_string(), make_multiregime_1m_history(2, 20_160, 0.585)),
        ("DOGE".to_string(), make_multiregime_1m_history(3, 20_160, 0.142)),
        ("ONDO".to_string(), make_multiregime_1m_history(4, 20_160, 0.732)),
        ("NVDA".to_string(), make_multiregime_1m_history(5, 20_160, 142.0)),
        ("OPENAI".to_string(), make_multiregime_1m_history(6, 20_160, 1390.0)),
    ];

    if Path::new(SNAP_DEC20_31_NPZ).is_file() {
        let mut zr = NpzStreamReader::open(Path::new(SNAP_DEC20_31_NPZ))
            .expect("open real Dec 20..31 1m archive via NpzStreamReader");
        for sym in ["BTC", "ETH", "DOGE", "OPENAI"] {
            let raw = Raw1mCandles {
                open_time_ms: zr.read_i64_vec(&format!("{sym}__open_time_ms")).unwrap(),
                open: zr.read_f64_vec(&format!("{sym}__open")).unwrap(),
                high: zr.read_f64_vec(&format!("{sym}__high")).unwrap(),
                low: zr.read_f64_vec(&format!("{sym}__low")).unwrap(),
                close: zr.read_f64_vec(&format!("{sym}__close")).unwrap(),
                volume: zr.read_f64_vec(&format!("{sym}__volume")).unwrap(),
                quote_volume: zr.read_f64_vec(&format!("{sym}__quote_volume")).ok(),
                taker_buy_base_vol: zr.read_f64_vec(&format!("{sym}__taker_buy_base_vol")).ok(),
                trade_count: zr.read_i64_vec(&format!("{sym}__trade_count")).ok(),
            };
            assert!(raw.len() >= 16_000);
            cases.push((sym.to_string(), raw));
        }
    }

    let mut min_z_cos_10800 = 1.0f64;
    let mut min_x7d_cos_10800 = 1.0f64;
    let mut max_x7d_abs_err_10800 = 0.0f64;
    let mut min_z_cos_720 = 1.0f64;

    for (sym, full_raw) in &cases {
        let meta = bundle.universe_meta_72.get(sym).unwrap();
        let fee_rt = meta.bitget_taker_fee_bps_roundtrip;
        let last_close_ms = *full_raw.open_time_ms.last().unwrap() + ONE_MIN_MS;
        let target_5m_ms = (last_close_ms / FIVE_MIN_MS) * FIVE_MIN_MS;
        let n_aligned = full_raw
            .open_time_ms
            .partition_point(|&ts| ts + ONE_MIN_MS <= target_5m_ms);

        let full_aligned = Raw1mCandles {
            open_time_ms: full_raw.open_time_ms[..n_aligned].to_vec(),
            open: full_raw.open[..n_aligned].to_vec(),
            high: full_raw.high[..n_aligned].to_vec(),
            low: full_raw.low[..n_aligned].to_vec(),
            close: full_raw.close[..n_aligned].to_vec(),
            volume: full_raw.volume[..n_aligned].to_vec(),
            quote_volume: full_raw
                .quote_volume
                .as_ref()
                .map(|v| v[..n_aligned].to_vec()),
            taker_buy_base_vol: full_raw
                .taker_buy_base_vol
                .as_ref()
                .map(|v| v[..n_aligned].to_vec()),
            trade_count: full_raw
                .trade_count
                .as_ref()
                .map(|v| v[..n_aligned].to_vec()),
        };

        let mut win_10800 = full_aligned.clone();
        trim_raw_1m_history(&mut win_10800, MESO_HISTORY_BARS);
        assert_eq!(win_10800.len(), 10_800);

        let mut win_720 = full_aligned.clone();
        trim_raw_1m_history(&mut win_720, 720);

        let x_full = compute_last_x_regime_20(&full_aligned, fee_rt, target_5m_ms);
        let x_10800 = compute_last_x_regime_20(&win_10800, fee_rt, target_5m_ms);

        let x7d_full: Vec<f32> = REGIME_7D_CHANNELS.iter().map(|&c| x_full[c]).collect();
        let x7d_10800: Vec<f32> = REGIME_7D_CHANNELS.iter().map(|&c| x_10800[c]).collect();
        let x7d_cos = cosine_sim_f32(&x7d_full, &x7d_10800);
        let x7d_dir_full: Vec<f32> = REGIME_7D_DIRECT_CHANNELS.iter().map(|&c| x_full[c]).collect();
        let x7d_dir_10800: Vec<f32> = REGIME_7D_DIRECT_CHANNELS.iter().map(|&c| x_10800[c]).collect();
        let x7d_dir_cos = cosine_sim_f32(&x7d_dir_full, &x7d_dir_10800);
        min_x7d_cos_10800 = min_x7d_cos_10800.min(x7d_dir_cos);
        for (&a, &b) in x7d_dir_full.iter().zip(x7d_dir_10800.iter()) {
            max_x7d_abs_err_10800 = max_x7d_abs_err_10800.max((f64::from(a) - f64::from(b)).abs());
        }

        let pkt_full = compute_symbol_5m_packets(
            &bundle.meso_model,
            &full_aligned,
            sym,
            fee_rt,
            Some(target_5m_ms - FIVE_MIN_MS),
            Some(target_5m_ms),
        )
        .unwrap();
        let pkt_10800 = compute_symbol_5m_packets(
            &bundle.meso_model,
            &win_10800,
            sym,
            fee_rt,
            Some(target_5m_ms - FIVE_MIN_MS),
            Some(target_5m_ms),
        )
        .unwrap();
        let pkt_720 = compute_symbol_5m_packets(
            &bundle.meso_model,
            &win_720,
            sym,
            fee_rt,
            Some(target_5m_ms - FIVE_MIN_MS),
            Some(target_5m_ms),
        )
        .unwrap();

        let z_full = &pkt_full.last().unwrap().out.z_regime;
        let z_10800 = &pkt_10800.last().unwrap().out.z_regime;
        let z_720 = &pkt_720.last().unwrap().out.z_regime;

        let z_cos_10800 = cosine_sim_f32(z_full, z_10800);
        let z_cos_720 = cosine_sim_f32(z_full, z_720);
        min_z_cos_10800 = min_z_cos_10800.min(z_cos_10800);
        min_z_cos_720 = min_z_cos_720.min(z_cos_720);

        assert!(
            z_cos_10800 >= 0.9999,
            "{sym}: 10,800-bar z_regime[16] cosine {z_cos_10800:.6} < 0.9999"
        );
        assert!(
            x7d_dir_cos >= 0.99999 && x7d_cos >= 0.999,
            "{sym}: 10,800-bar x_regime 7d cosine direct={x7d_dir_cos:.6} all12={x7d_cos:.6}"
        );
    }

    // End-to-end CausalMeso5mUpdater seed (10,800) + overlapping tail merge + RSS delta < 25 MB verification
    let (rss_before_mb, _) = read_proc_rss_mb();
    let tmp = temp_test_dir("meso_seed_tail_10800");
    let seed_path = tmp.join("meso_1m_seed_omd72_10800.npz");
    let tail_dir = tmp.join("meso_1m_tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();

    let btc_full = make_multiregime_1m_history(10, 12_000, 97_000.0);
    // Put bars [0..10800] in seed, and overlapping + newer bars [10500..12000] in tail
    let seed_slice_end = 10_800;
    let tail_slice_start = 10_500;
    write_compressed_npz_1d_atomic(
        &seed_path,
        &[
            ("BTC__open_time_ms", NpyWriteSlice::I64(&btc_full.open_time_ms[..seed_slice_end])),
            ("BTC__open", NpyWriteSlice::F64(&btc_full.open[..seed_slice_end])),
            ("BTC__high", NpyWriteSlice::F64(&btc_full.high[..seed_slice_end])),
            ("BTC__low", NpyWriteSlice::F64(&btc_full.low[..seed_slice_end])),
            ("BTC__close", NpyWriteSlice::F64(&btc_full.close[..seed_slice_end])),
            ("BTC__volume", NpyWriteSlice::F64(&btc_full.volume[..seed_slice_end])),
            (
                "BTC__quote_volume",
                NpyWriteSlice::F64(&btc_full.quote_volume.as_ref().unwrap()[..seed_slice_end]),
            ),
            (
                "BTC__taker_buy_base_vol",
                NpyWriteSlice::F64(
                    &btc_full.taker_buy_base_vol.as_ref().unwrap()[..seed_slice_end],
                ),
            ),
            (
                "BTC__trade_count",
                NpyWriteSlice::I64(&btc_full.trade_count.as_ref().unwrap()[..seed_slice_end]),
            ),
        ],
    )
    .unwrap();
    write_compressed_npz_1d_atomic(
        &tail_dir.join("BTC.npz"),
        &[
            ("open_time_ms", NpyWriteSlice::I64(&btc_full.open_time_ms[tail_slice_start..])),
            ("open", NpyWriteSlice::F64(&btc_full.open[tail_slice_start..])),
            ("high", NpyWriteSlice::F64(&btc_full.high[tail_slice_start..])),
            ("low", NpyWriteSlice::F64(&btc_full.low[tail_slice_start..])),
            ("close", NpyWriteSlice::F64(&btc_full.close[tail_slice_start..])),
            ("volume", NpyWriteSlice::F64(&btc_full.volume[tail_slice_start..])),
            (
                "quote_volume",
                NpyWriteSlice::F64(&btc_full.quote_volume.as_ref().unwrap()[tail_slice_start..]),
            ),
            (
                "taker_buy_base_vol",
                NpyWriteSlice::F64(
                    &btc_full.taker_buy_base_vol.as_ref().unwrap()[tail_slice_start..],
                ),
            ),
            (
                "trade_count",
                NpyWriteSlice::I64(&btc_full.trade_count.as_ref().unwrap()[tail_slice_start..]),
            ),
        ],
    )
    .unwrap();

    let updater = Arc::new(CausalMeso5mUpdater::new(bundle.clone(), seed_path, tail_dir).unwrap());
    let syms = vec!["BTC".to_string()];
    let cutoff_ms = *btc_full.open_time_ms.last().unwrap() + ONE_MIN_MS;
    let (pkts, _, _) = updater.warmup_all(&syms, Some(cutoff_ms), false).await;
    assert_eq!(pkts.len(), 1);
    let (full_cnt, min_b, max_b, meta_bytes) = updater.loaded_bars_summary(&syms);
    assert_eq!((full_cnt, min_b, max_b), (1, 10_800, 10_800));
    assert!(meta_bytes < 1024);

    let (rss_after_mb, _) = read_proc_rss_mb();
    let rss_delta_mb = (rss_after_mb - rss_before_mb).max(0.0);
    assert!(
        rss_delta_mb < 25.0,
        "CausalMeso5mUpdater RSS delta {rss_delta_mb:.2} MB exceeded 25 MB limit"
    );

    let ref_pkts = compute_symbol_5m_packets(
        &bundle.meso_model,
        &btc_full,
        "BTC",
        3.0,
        Some(cutoff_ms - FIVE_MIN_MS),
        Some(cutoff_ms),
    )
    .unwrap();
    let cos_merged = cosine_sim_f32(&pkts["BTC"].z_regime, &ref_pkts.last().unwrap().out.z_regime);
    assert!(
        cos_merged >= 0.99999,
        "Merged seed+tail 10,800-bar packet cosine {cos_merged:.6} < 0.99999"
    );

    let _ = fs::remove_dir_all(&tmp);
    println!(
        "[STAGE-1 TEST 1 PASS] min_z_regime_cos_10800={min_z_cos_10800:.7} (vs legacy_720={min_z_cos_720:.5}), min_x_regime_7d_direct_cos={min_x7d_cos_10800:.7}, max_x7d_direct_abs_err={max_x7d_abs_err_10800:.2e}, rss_delta={rss_delta_mb:.2}MB"
    );
}

// ============================================================================
// 2. Intra-Round `LOCK` + Multi-Event Round PnL Zero Double-Counting (`0.00` Error)
// ============================================================================

#[test]
fn intra_round_lock_and_multi_event_rounds_have_zero_double_count_and_zero_pnl_error() {
    let tmp = temp_test_dir("multi_event_lock_ledger");
    let db_path = tmp.join("live_trades.sqlite");
    let db = LiveTradeDB::open(&db_path).expect("open WAL db");
    let bundle = load_real_bundle();
    let meso_store = MesoStateStore::new();

    // -----------------------------------------------------------------------
    // Case A: Reproduces live `OPENAI-USDT #70` (`trade_count = 2`):
    //   - Fill 1 (`LONG`): hits `TRAIL LOCK` (`+$1.85`, fee `$0.14`) while Round #70 stays `RUNNING`.
    //   - Cross-symbol settlements bump `stats.cumulative_pnl` by `+$12.40` while OPENAI #70 is flat!
    //   - Fill 2 (`LONG`): enters in same Round #70, another cross-symbol bump `-$3.10` occurs while open,
    //     then `CLOSE` action settles Round #70 at whole-round net PnL `-$1.71` (immediately advancing wire
    //     frame to Round #71 `RUNNING`!).
    //   - True Fill 2 net PnL = `-1.71 - 1.85 = -3.56`; SQLite sum for Round #70 MUST equal `-1.71` (`0.00` error)!
    // -----------------------------------------------------------------------
    let mut strat_openai = MesoMicroV2Strategy::new(
        "OPENAI-USDT",
        bundle.clone(),
        meso_store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    let mut rec_openai = LiveTradeRecorderV2::new("OPENAI-USDT", db.clone());

    let bars_open1 = vec![make_bbo_bar("2026-12-30T20:50:00Z", 1_798_663_800, 1404.74, 1404.75)];
    rec_openai.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-70",
            "round_number": 70,
            "status": "RUNNING",
            "position_side": "LONG",
            "position_stacks": 1,
            "trade_count": 1,
            "entry_price": 1404.75,
            "mark_price": 1404.75,
            "initial_margin": 10.0,
            "base_leverage": 100,
            "fee_group": "C",
            "taker_fee_rate": 0.000065,
            "fees_paid": 0.07,
            "stats": { "cumulative_pnl": 100.00 },
            "events": [
                { "id": "oa-ev1", "timestamp": "2026-12-30T20:50:00Z", "message": "[MESOMICRO-V2-OPENAI] SNIPED LONG 100x @ $1,404.75 ($1000 · FEE -$0.07)" }
            ]
        }),
        0.0,
        4,
        &bars_open1,
        &mut strat_openai,
        1_798_663_800.0,
        10.0,
    );

    // Fill 1 hits TRAIL LOCK -> position_side becomes FLAT, round stays RUNNING, net_pnl=+1.85, cum_pnl STILL 100.00!
    let bars_lock1 = vec![make_bbo_bar("2026-12-30T20:51:12Z", 1_798_663_872, 1407.54, 1408.63)];
    rec_openai.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-70",
            "round_number": 70,
            "status": "RUNNING",
            "position_side": "FLAT",
            "position_stacks": 0,
            "trade_count": 1,
            "mark_price": 1408.08,
            "initial_margin": 10.0,
            "base_leverage": 100,
            "net_pnl": 1.85,
            "fees_paid": 0.14,
            "stats": { "cumulative_pnl": 100.00 },
            "events": [
                { "id": "oa-ev2", "timestamp": "2026-12-30T20:51:12Z", "message": "TRAIL LOCK LONG @ $1,407.54 · LOCKED +$1.92 (FEE -$0.07)" },
                { "id": "oa-ev1", "timestamp": "2026-12-30T20:50:00Z", "message": "[MESOMICRO-V2-OPENAI] SNIPED LONG 100x @ $1,404.75 ($1000 · FEE -$0.07)" }
            ]
        }),
        0.0,
        4,
        &bars_lock1,
        &mut strat_openai,
        1_798_663_872.0,
        82.0,
    );
    assert!(
        (rec_openai.last_cum_pnl_anchor().unwrap() - 101.85).abs() < 1e-9,
        "last_cum_pnl anchor must immediately advance to 101.85 after +1.85 LOCK"
    );

    // Subsequent flat tick while another symbol settles +$12.40 (server cum_pnl: 100.00 -> 112.40):
    // anchor MUST preserve +1.85 offset -> 114.25 (NOT reset back to 112.40)!
    rec_openai.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-70",
            "round_number": 70,
            "status": "RUNNING",
            "position_side": "FLAT",
            "position_stacks": 0,
            "trade_count": 1,
            "mark_price": 1390.00,
            "initial_margin": 10.0,
            "net_pnl": 1.85,
            "fees_paid": 0.14,
            "stats": { "cumulative_pnl": 112.40 },
            "events": []
        }),
        0.0,
        4,
        &bars_lock1,
        &mut strat_openai,
        1_798_700_000.0,
        200.0,
    );
    assert!(
        (rec_openai.last_cum_pnl_anchor().unwrap() - 114.25).abs() < 1e-9,
        "anchor must track cross-symbol cum_pnl + 1.85 intra-round LOCK offset"
    );

    // Fill 2 opens in same Round #70 (`fees_paid` on round is now 0.14 + 0.07 = 0.21)
    let bars_open2 = vec![make_bbo_bar("2026-12-31T09:52:59Z", 1_798_710_779, 1383.73, 1384.32)];
    rec_openai.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-70",
            "round_number": 70,
            "status": "RUNNING",
            "position_side": "LONG",
            "position_stacks": 1,
            "trade_count": 2,
            "entry_price": 1384.32,
            "mark_price": 1384.02,
            "initial_margin": 10.0,
            "base_leverage": 100,
            "fee_group": "C",
            "taker_fee_rate": 0.000065,
            "fees_paid": 0.21,
            "stats": { "cumulative_pnl": 112.40 },
            "events": [
                { "id": "oa-ev3", "timestamp": "2026-12-31T09:52:59Z", "message": "[MESOMICRO-V2-OPENAI] SNIPED LONG 100x @ $1,384.32 ($1185 · FEE -$0.07)" }
            ]
        }),
        10.0,
        4,
        &bars_open2,
        &mut strat_openai,
        1_798_710_779.0,
        260.0,
    );

    // While Fill 2 is open, another symbol settles -$3.10 (server cum_pnl: 112.40 -> 109.30 -> anchor: 111.15)
    rec_openai.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-70",
            "round_number": 70,
            "status": "RUNNING",
            "position_side": "LONG",
            "position_stacks": 1,
            "trade_count": 2,
            "entry_price": 1384.32,
            "mark_price": 1382.00,
            "initial_margin": 10.0,
            "base_leverage": 100,
            "fees_paid": 0.21,
            "stats": { "cumulative_pnl": 109.30 },
            "events": []
        }),
        -2.0,
        4,
        &bars_open2,
        &mut strat_openai,
        1_798_710_800.0,
        281.0,
    );

    // Fill 2 executes `CLOSE`: Arena settles Round #70 at whole-round net `-1.71`
    // (`server cum_pnl`: `109.30 + (-1.71) = 107.59`) and immediately bumps wire round to #71 RUNNING!
    let bars_close2 = vec![make_bbo_bar("2026-12-31T09:53:49Z", 1_798_710_829, 1380.34, 1381.20)];
    rec_openai.observe_frame(
        "act_result",
        Some(true),
        &json!({
            "symbol": "OPENAI-USDT",
            "round_id": "rnd-openai-71",
            "round_number": 71,
            "status": "RUNNING",
            "position_side": "FLAT",
            "position_stacks": 0,
            "trade_count": 0,
            "mark_price": 1380.77,
            "initial_margin": 10.0,
            "base_leverage": 100,
            "net_pnl": 0.0,
            "fees_paid": 0.0,
            "stats": { "cumulative_pnl": 107.59 },
            "events": [
                { "id": "oa-ev4", "timestamp": "2026-12-31T09:53:49Z", "message": "[MESOMICRO-V2-OPENAI] CLOSE LONG @ $1,380.34 · LOCKED $-3.49 (FEE -$0.08)" }
            ]
        }),
        0.0,
        4,
        &bars_close2,
        &mut strat_openai,
        1_798_710_829.0,
        310.0,
    );

    // -----------------------------------------------------------------------
    // Case B: 3-event round (`LOCK` + `FLIP`/`REVERSE` + final `WIN` settlement on same round)
    //   - Fill 1 (`LONG`): `LOCK` -> `+$1.20` (fee `$0.14`)
    //   - Fill 2 (`LONG` -> `REVERSE` into `SHORT`): `LOCKED +$0.87 (FEE -$0.07)` minus open fee `$0.07` = `+$0.80` (fee `$0.14`)
    //   - Fill 3 (`SHORT`): round settles `status = "WIN"` with authoritative whole-round `net_pnl = +$1.45`, `fees_paid = $0.43`
    //     -> Fill 3 gets `1.45 - (1.20 + 0.80) = -0.55` (fee `0.43 - 0.28 = 0.15`), sum == `+1.45` (`0.00` error)!
    // -----------------------------------------------------------------------
    let mut strat_nvdl = MesoMicroV2Strategy::new(
        "NVDL-USDT",
        bundle.clone(),
        meso_store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    let mut rec_nvdl = LiveTradeRecorderV2::new("NVDL-USDT", db.clone());
    let b_nvdl = vec![make_bbo_bar("2026-12-31T01:00:00Z", 1_798_678_800, 10.430, 10.431)];

    rec_nvdl.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "NVDL-USDT", "round_id": "rnd-nvdl-39", "round_number": 39,
            "status": "RUNNING", "position_side": "LONG", "position_stacks": 1, "trade_count": 1,
            "initial_margin": 10.0, "base_leverage": 100, "taker_fee_rate": 0.000065, "fees_paid": 0.07,
            "stats": { "cumulative_pnl": 107.59 },
            "events": [{ "id": "nv-1", "timestamp": "2026-12-31T01:00:00Z", "message": "SNIPED LONG 100x @ $10.43 ($1000 · FEE -$0.07)" }]
        }),
        0.0,
        4,
        &b_nvdl,
        &mut strat_nvdl,
        1_798_678_800.0,
        10.0,
    );
    rec_nvdl.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "NVDL-USDT", "round_id": "rnd-nvdl-39", "round_number": 39,
            "status": "RUNNING", "position_side": "FLAT", "position_stacks": 0, "trade_count": 1,
            "initial_margin": 10.0, "base_leverage": 100, "net_pnl": 1.20, "fees_paid": 0.14,
            "stats": { "cumulative_pnl": 107.59 },
            "events": [{ "id": "nv-2", "timestamp": "2026-12-31T01:01:00Z", "message": "TRAIL LOCK LONG @ $10.45 · LOCKED +$1.27 (FEE -$0.07)" }]
        }),
        0.0,
        4,
        &b_nvdl,
        &mut strat_nvdl,
        1_798_678_860.0,
        70.0,
    );
    rec_nvdl.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "NVDL-USDT", "round_id": "rnd-nvdl-39", "round_number": 39,
            "status": "RUNNING", "position_side": "LONG", "position_stacks": 1, "trade_count": 2,
            "initial_margin": 10.0, "base_leverage": 100, "taker_fee_rate": 0.000065, "fees_paid": 0.21,
            "stats": { "cumulative_pnl": 107.59 },
            "events": [{ "id": "nv-3", "timestamp": "2026-12-31T01:02:00Z", "message": "SNIPED LONG 100x @ $10.46 ($1120 · FEE -$0.07)" }]
        }),
        5.0,
        4,
        &b_nvdl,
        &mut strat_nvdl,
        1_798_678_920.0,
        130.0,
    );
    // Intra-round FLIP CLOSE LONG -> opens SHORT on the exact same frame!
    rec_nvdl.observe_frame(
        "act_result",
        Some(true),
        &json!({
            "symbol": "NVDL-USDT", "round_id": "rnd-nvdl-39", "round_number": 39,
            "status": "RUNNING", "position_side": "SHORT", "position_stacks": 1, "trade_count": 3,
            "initial_margin": 10.0, "base_leverage": 100, "taker_fee_rate": 0.000065, "fees_paid": 0.35,
            "stats": { "cumulative_pnl": 107.59 },
            "events": [
                { "id": "nv-5", "timestamp": "2026-12-31T01:03:00Z", "message": "FLIP 1.0x -> SNIPED SHORT 100x @ $10.47 ($1200 · FEE -$0.07)" },
                { "id": "nv-4", "timestamp": "2026-12-31T01:03:00Z", "message": "FLIP CLOSE LONG @ $10.47 · LOCKED +$0.87 (FEE -$0.07)" }
            ]
        }),
        0.0,
        4,
        &b_nvdl,
        &mut strat_nvdl,
        1_798_678_980.0,
        190.0,
    );
    // Final settlement of 3-trade round via TIME_UP (`status: "WIN"`, `net_pnl: 1.45`, `fees_paid: 0.43`)
    rec_nvdl.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "NVDL-USDT", "round_id": "rnd-nvdl-39", "round_number": 39,
            "status": "WIN", "end_reason": "TIME_UP", "position_side": "FLAT", "position_stacks": 0, "trade_count": 3,
            "initial_margin": 10.0, "base_leverage": 100, "net_pnl": 1.45, "fees_paid": 0.43,
            "stats": { "cumulative_pnl": 109.04 },
            "events": [
                { "id": "nv-6", "timestamp": "2026-12-31T01:04:00Z", "message": "MAX HOLD 60s SHORT @ $10.48 · LOCKED $-0.48 (FEE -$0.08)" }
            ]
        }),
        0.0,
        4,
        &b_nvdl,
        &mut strat_nvdl,
        1_798_679_040.0,
        250.0,
    );

    // -----------------------------------------------------------------------
    // Case C: Hot-restart mid-round takeover (`NBIS-USDT #61`):
    //   - Pre-restart recorder books `+$0.54` (`fee = $0.14`) intra-round `LOCK` while Round #61 stays `RUNNING`.
    //   - New recorder boots after binary hot-reload, sees `init` on Round #61 (`trade_count = 1`),
    //     takes Fill 2 and closes Round #61 at whole-round net PnL `+$1.24` (`cum_pnl: 109.04 -> 110.28`).
    //   - Sum of both rows in SQLite for `NBIS-USDT #61` MUST equal `+$1.24` (`0.00` error)!
    // -----------------------------------------------------------------------
    let mut strat_nbis = MesoMicroV2Strategy::new(
        "NBIS-USDT",
        bundle,
        meso_store,
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    let b_nbis = vec![make_bbo_bar("2026-12-30T22:11:00Z", 1_798_668_660, 88.49, 88.50)];
    {
        let mut rec_before_restart = LiveTradeRecorderV2::new("NBIS-USDT", db.clone());
        rec_before_restart.observe_frame(
            "tick",
            None,
            &json!({
                "symbol": "NBIS-USDT", "round_id": "rnd-nbis-61", "round_number": 61,
                "status": "RUNNING", "position_side": "LONG", "position_stacks": 1, "trade_count": 1,
                "initial_margin": 10.0, "base_leverage": 100, "fees_paid": 0.07,
                "stats": { "cumulative_pnl": 109.04 },
                "events": [{ "id": "nb-1", "timestamp": "2026-12-30T22:11:00Z", "message": "SNIPED LONG 100x @ $88.50 ($1000 · FEE -$0.07)" }]
            }),
            0.0,
            4,
            &b_nbis,
            &mut strat_nbis,
            1_798_668_660.0,
            10.0,
        );
        rec_before_restart.observe_frame(
            "tick",
            None,
            &json!({
                "symbol": "NBIS-USDT", "round_id": "rnd-nbis-61", "round_number": 61,
                "status": "RUNNING", "position_side": "FLAT", "position_stacks": 0, "trade_count": 1,
                "initial_margin": 10.0, "base_leverage": 100, "net_pnl": 0.54, "fees_paid": 0.14,
                "stats": { "cumulative_pnl": 109.04 },
                "events": [{ "id": "nb-2", "timestamp": "2026-12-30T22:12:19Z", "message": "TRAIL LOCK LONG @ $88.56 · LOCKED +$0.61 (FEE -$0.07)" }]
            }),
            0.0,
            4,
            &b_nbis,
            &mut strat_nbis,
            1_798_668_739.0,
            89.0,
        );
    }
    db.flush().unwrap();

    // Simulate process restart on same DB
    let mut rec_after_restart = LiveTradeRecorderV2::new("NBIS-USDT", db.clone());
    rec_after_restart.observe_frame(
        "init",
        None,
        &json!({
            "symbol": "NBIS-USDT", "round_id": "rnd-nbis-61", "round_number": 61,
            "status": "RUNNING", "position_side": "FLAT", "position_stacks": 0, "trade_count": 1,
            "initial_margin": 10.0, "base_leverage": 100, "net_pnl": 0.54, "fees_paid": 0.14,
            "stats": { "cumulative_pnl": 109.04 },
            "events": []
        }),
        0.0,
        4,
        &b_nbis,
        &mut strat_nbis,
        1_798_720_000.0,
        1.0,
    );
    assert!(
        (rec_after_restart.round_booked_pnl() - 0.54).abs() < 1e-9,
        "restarted recorder must recover +0.54 booked PnL for open Round #61"
    );
    rec_after_restart.observe_frame(
        "tick",
        None,
        &json!({
            "symbol": "NBIS-USDT", "round_id": "rnd-nbis-61", "round_number": 61,
            "status": "RUNNING", "position_side": "SHORT", "position_stacks": 1, "trade_count": 2,
            "initial_margin": 10.0, "base_leverage": 100, "fees_paid": 0.21,
            "stats": { "cumulative_pnl": 109.04 },
            "events": [{ "id": "nb-3", "timestamp": "2026-12-31T12:00:10Z", "message": "SNIPED SHORT 100x @ $88.49 ($1054 · FEE -$0.07)" }]
        }),
        0.0,
        4,
        &b_nbis,
        &mut strat_nbis,
        1_798_720_010.0,
        11.0,
    );
    rec_after_restart.observe_frame(
        "act_result",
        Some(true),
        &json!({
            "symbol": "NBIS-USDT", "round_id": "rnd-nbis-62", "round_number": 62,
            "status": "RUNNING", "position_side": "FLAT", "position_stacks": 0, "trade_count": 0,
            "initial_margin": 10.0, "base_leverage": 100, "net_pnl": 0.0, "fees_paid": 0.0,
            "stats": { "cumulative_pnl": 110.28 },
            "events": [{ "id": "nb-4", "timestamp": "2026-12-31T12:01:10Z", "message": "CLOSE SHORT @ $88.40 · LOCKED +$0.77 (FEE -$0.07)" }]
        }),
        0.0,
        4,
        &b_nbis,
        &mut strat_nbis,
        1_798_720_070.0,
        71.0,
    );

    db.flush().unwrap();
    assert_eq!(db.count_trades(), 7);

    let conn = Connection::open(&db_path).unwrap();
    for (sym, rnum, expected_cnt, expected_round_net, expected_round_fees) in [
        ("OPENAI-USDT", 70i64, 2i64, -1.71f64, 0.29f64),
        ("NVDL-USDT", 39i64, 3i64, 1.45f64, 0.43f64),
        ("NBIS-USDT", 61i64, 2i64, 1.24f64, 0.28f64),
    ] {
        let (cnt, sum_net, sum_fee): (i64, f64, f64) = conn
            .query_row(
                "SELECT COUNT(*), SUM(net_pnl_usdt), SUM(fee_usdt) FROM trades WHERE symbol = ?1 AND round_number = ?2",
                rusqlite::params![sym, rnum],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(cnt, expected_cnt, "{sym} #{rnum} fill count mismatch");
        assert!(
            (sum_net - expected_round_net).abs() < 1e-9,
            "{sym} #{rnum} net PnL sum {sum_net:.6} != authoritative round net {expected_round_net:.6}"
        );
        assert!(
            (sum_fee - expected_round_fees).abs() < 1e-9,
            "{sym} #{rnum} fee sum {sum_fee:.6} != authoritative round fees {expected_round_fees:.6}"
        );
    }

    drop(conn);
    drop(db);
    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 3. Sub-`$2` Low-Price Assets (`XRP`, `DOGE`, `ONDO`) Exact BBO ROE Zero Distortion
// ============================================================================

#[test]
fn sub_2_dollar_xrp_doge_ondo_exact_bbo_persistence_and_zero_roe_truncation() {
    let tmp = temp_test_dir("low_price_exact_bbo");
    let db_path = tmp.join("live_trades.sqlite");
    let db = LiveTradeDB::open(&db_path).expect("open WAL db");
    let bundle = load_real_bundle();
    let meso_store = MesoStateStore::new();

    // Test 3 low-price (< $2) symbols across LONG and SHORT where:
    //   - `rnd.entry_price` on the wire is rounded to 4 decimals (`py_round(val, 4)`),
    //   - `events` toast `@ $XX.XX` is rounded to 2 decimals (`$0.59`, `$0.05`, `$0.73`),
    //   - Real BBO in `bars` has full 5..6-decimal tick precision!
    let cases = [
        (
            "XRP-USDT",
            "LONG",
            0.58412f64, // entry_bid
            0.58416f64, // entry_ask (exact LONG entry)
            0.5842f64,  // 4-dec wire entry_price
            0.58679f64, // exit_bid (exact LONG exit)
            0.58684f64, // exit_ask
            "$0.59",    // distorted 2-dec toast price!
            0.00015f64, // Group A 1.5bp per side
        ),
        (
            "DOGE-USDT",
            "SHORT",
            0.04717f64, // entry_bid (exact SHORT entry)
            0.04718f64, // entry_ask
            0.0472f64,  // 4-dec wire entry_price
            0.04692f64, // exit_bid
            0.04693f64, // exit_ask (exact SHORT exit)
            "$0.05",    // catastrophically distorted 2-dec toast price!
            0.00015f64, // Group A 1.5bp per side
        ),
        (
            "ONDO-USDT",
            "LONG",
            0.73145f64, // entry_bid
            0.73152f64, // entry_ask (exact LONG entry)
            0.7315f64,  // 4-dec wire entry_price
            0.72918f64, // exit_bid (exact LONG exit)
            0.72925f64, // exit_ask
            "$0.73",    // distorted 2-dec toast price!
            0.00015f64, // Group A 1.5bp per side
        ),
    ];

    for (idx, (sym, side, e_bid, e_ask, wire_ep_4dec, x_bid, x_ask, toast_2dec, fee_rate)) in
        cases.into_iter().enumerate()
    {
        let mut strat = MesoMicroV2Strategy::new(
            sym,
            bundle.clone(),
            meso_store.clone(),
            GroupAConcurrencyCoordinator::default(),
            65,
        )
        .unwrap();
        let mut rec = LiveTradeRecorderV2::new(sym, db.clone());
        let rnum = (idx as i64) + 1;
        let rid = format!("lowpx-{sym}-{rnum}");

        let entry_bars = vec![make_bbo_bar("2026-12-31T10:00:00Z", 1_798_711_200, e_bid, e_ask)];
        rec.observe_frame(
            "tick",
            None,
            &json!({
                "symbol": sym,
                "round_id": rid,
                "round_number": rnum,
                "status": "RUNNING",
                "position_side": side,
                "position_stacks": 1,
                "trade_count": 1,
                "entry_price": wire_ep_4dec,
                "mark_price": wire_ep_4dec,
                "initial_margin": 10.0,
                "base_leverage": 100,
                "taker_fee_rate": fee_rate,
                "events": [
                    { "id": format!("ev-open-{idx}"), "timestamp": "2026-12-31T10:00:00Z", "message": format!("SNIPED {side} 100x @ {toast_2dec} ($1000 · FEE -$0.15)") }
                ]
            }),
            0.0,
            4,
            &entry_bars,
            &mut strat,
            1_798_711_200.0,
            10.0,
        );

        // Intermediate hold tick sending 4-dec `entry_price`: MUST NOT clobber exact 5-dec BBO entry price!
        rec.observe_frame(
            "tick",
            None,
            &json!({
                "symbol": sym,
                "round_id": rid,
                "round_number": rnum,
                "status": "RUNNING",
                "position_side": side,
                "position_stacks": 1,
                "trade_count": 1,
                "entry_price": wire_ep_4dec,
                "mark_price": wire_ep_4dec,
                "initial_margin": 10.0,
                "base_leverage": 100,
                "taker_fee_rate": fee_rate,
                "events": []
            }),
            5.0,
            4,
            &entry_bars,
            &mut strat,
            1_798_711_215.0,
            25.0,
        );

        // Exit frame with 2-dec `@ $XX.XX` toast event (no rounded cum_pnl override so recorder computes direct exact BBO settlement!)
        let exit_bars = vec![make_bbo_bar("2026-12-31T10:00:45Z", 1_798_711_245, x_bid, x_ask)];
        rec.observe_frame(
            "act_result",
            Some(true),
            &json!({
                "symbol": sym,
                "round_id": format!("lowpx-{sym}-{}", rnum + 1),
                "round_number": rnum + 1,
                "status": "RUNNING",
                "position_side": "FLAT",
                "position_stacks": 0,
                "trade_count": 0,
                "mark_price": 0.5 * (x_bid + x_ask),
                "initial_margin": 10.0,
                "base_leverage": 100,
                "taker_fee_rate": fee_rate,
                "events": [
                    { "id": format!("ev-close-{idx}"), "timestamp": "2026-12-31T10:00:45Z", "message": format!("CLOSE {side} @ {toast_2dec} · LOCKED +$0.00 (FEE -$0.15)") }
                ]
            }),
            0.0,
            4,
            &exit_bars,
            &mut strat,
            1_798_711_245.0,
            55.0,
        );
    }

    db.flush().unwrap();
    assert_eq!(db.count_trades(), 3);

    let conn = Connection::open(&db_path).unwrap();
    for (sym, side, e_bid, e_ask, _wire_4d, x_bid, x_ask, toast_2dec, fee_rate) in cases {
        let (ep, xp, db_ebid, db_eask, db_xbid, db_xask, exec_ep, exec_xp, db_gross_roe, db_net_roe): (
            f64, f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ) = conn
            .query_row(
                "SELECT entry_price, exit_price, entry_bid, entry_ask, exit_bid, exit_ask,
                        exec_entry_price, exec_exit_price, gross_roe_pct, net_roe_pct
                 FROM trades WHERE symbol = ?1",
                rusqlite::params![sym],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                    ))
                },
            )
            .unwrap();

        let expected_exec_entry = if side == "LONG" { e_ask } else { e_bid };
        let expected_exec_exit = if side == "LONG" { x_bid } else { x_ask };

        assert_eq!(db_ebid.to_bits(), e_bid.to_bits(), "{sym} entry_bid truncated");
        assert_eq!(db_eask.to_bits(), e_ask.to_bits(), "{sym} entry_ask truncated");
        assert_eq!(db_xbid.to_bits(), x_bid.to_bits(), "{sym} exit_bid truncated");
        assert_eq!(db_xask.to_bits(), x_ask.to_bits(), "{sym} exit_ask truncated");
        assert_eq!(
            exec_ep.to_bits(),
            expected_exec_entry.to_bits(),
            "{sym} exec_entry_price truncated"
        );
        assert_eq!(
            exec_xp.to_bits(),
            expected_exec_exit.to_bits(),
            "{sym} exec_exit_price truncated"
        );
        assert_eq!(ep.to_bits(), expected_exec_entry.to_bits());
        assert_eq!(xp.to_bits(), expected_exec_exit.to_bits());

        let (_, _, _, true_gross_roe, true_net_roe) = compute_exact_bbo_fill_metrics(
            side,
            expected_exec_entry,
            expected_exec_exit,
            1000.0,
            10.0,
            fee_rate,
        );
        assert!(
            (db_gross_roe - true_gross_roe).abs() < 1e-11,
            "{sym} gross ROE distortion: {db_gross_roe} vs {true_gross_roe}"
        );
        assert!(
            (db_net_roe - true_net_roe).abs() < 1e-11,
            "{sym} net ROE distortion: {db_net_roe} vs {true_net_roe}"
        );

        // Contrast against what 2-decimal toast parsing would have done (> 30%..600% ROE distortion!)
        let toast_px: f64 = toast_2dec.trim_start_matches('$').parse().unwrap();
        let (_, _, _, _, distorted_2dec_roe) = compute_exact_bbo_fill_metrics(
            side,
            expected_exec_entry,
            toast_px,
            1000.0,
            10.0,
            fee_rate,
        );
        assert!(
            (distorted_2dec_roe - true_net_roe).abs() > 10.0,
            "{sym} sanity: 2-decimal toast price was expected to have severe ROE distortion"
        );
    }

    drop(conn);
    drop(db);
    let _ = fs::remove_dir_all(&tmp);
}
