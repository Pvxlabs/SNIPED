//! Causal 5-minute MesoFM v2 Step 4 updater (`10,800` 1m rolling window + `.npz` tail cache).
//!
//! Zero-bloat streaming memory architecture (`< 5 MB` RSS delta, well below `< 25 MB` cap):
//!   - Streams per-symbol `10,800`-bar 1m histories on demand from `seed_npz_path` (via
//!     `NpzStreamReader`, ~45 KB central-directory index) + `tail_dir/<SYM>.npz` inside
//!     `tokio::task::spawn_blocking`, processing strictly **one symbol at a time** (~0.78 MB
//!     transient buffer) and retaining only 24-byte `SymHistoryMeta` per symbol in RAM between
//!     5-minute refresh cycles.
//!   - Caps `tail_dir/<SYM>.npz` at `<= MESO_HISTORY_BARS` (`10,800`) bars via `trim_raw_1m_history`
//!     before atomic persistence so disk and RAM remain bounded indefinitely.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use reqwest::Client;
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::kernels::regime::{
    compute_clock_features, compute_regime_features_v2_step3, prepare_1m_arrays, resample_from_1m,
    PreparedTfBars, Raw1mCandles, FIVE_MIN_MS, N_REGIME_FEAT_STEP3, ONE_MIN_MS, TS_VAL_END_MS,
};
use crate::kernels::smc::{compute_tf_features_v2_step2, N_TF_FEAT_STEP2};
use crate::models::{compute_symbol_5m_packets, MesoFMV2Step4, ShadowBundle, N_CTX_FEAT_STEP2};
use crate::npz::{write_compressed_npz_1d_atomic, NpyWriteSlice, NpzArchive, NpzStreamReader};
use crate::strategy::{MesoLivePacket, MesoV25BarrierSnapshot, MESO_HISTORY_BARS};
use crate::v25::features::{
    compute_loo_cross_sectional_features_10, compute_rwa_session_gap_features_8,
    compute_symbol_xsec_causal_inputs, SymXsecCausalSeries,
};
use crate::v25::models::MesoFMV25;
use crate::v25::stepper::MesoV25Packet;
use crate::v25::{V25Bundle, N_REGIME_FEAT_V25};

pub const MIN_MESO_WARMUP_BARS: usize = 480;
/// Opus 5.5 Red Line #3: strict 15-second barrier fetch timeout per symbol.
/// Any symbol timing out (`>15s`) is marked `inactive` at `t_barrier_ms` (never substitutes stale bars).
pub const BARRIER_FETCH_TIMEOUT_SEC: u64 = 15;
/// Binance Futures public klines rate limit budget (`24.0 weight/s` = `1440 weight/min`, 60% of `2400 weight/min`).
pub const MESO_PUBLIC_RATE_LIMIT_PER_SEC: f64 = 24.0;
/// Equivalent limiter weight charged per Bitget `/api/v2/mix/market/candles` fallback call (`<= 12 req/s` < `20 req/s`).
pub const BITGET_CANDLES_FALLBACK_WEIGHT: f64 = 2.0;
/// Concurrent 1m delta fetch permits across 72-symbol 5m barrier refreshes (`~3s` barrier wall time).
pub const MESO_FETCH_CONCURRENCY: usize = 12;
const MAX_BACKFILL_PAGES: usize = 16;
const PER_SYMBOL_BACKFILL_TIMEOUT_SEC: u64 = 45;
const PUBLIC_BINANCE_KLINES_URL: &str = "https://fapi.binance.com/fapi/v1/klines";
const PUBLIC_BITGET_CANDLES_URL: &str = "https://api.bitget.com/api/v2/mix/market/candles";

pub fn assert_safe_player_path(path: &Path) -> Result<(), String> {
    let resolved = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy();
    if text.starts_with("/opt/sniped") {
        return Err(format!("FORBIDDEN write touch on /opt/sniped: {text}"));
    }
    Ok(())
}

pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct PublicRateLimiter {
    interval: Duration,
    next_t: Arc<Mutex<Instant>>,
}

impl PublicRateLimiter {
    pub fn new(rate_per_sec: f64) -> Self {
        let interval = Duration::from_secs_f64(1.0 / rate_per_sec.max(0.1));
        Self {
            interval,
            next_t: Arc::new(Mutex::new(Instant::now())),
        }
    }

    pub async fn wait(&self) {
        self.wait_weight(1.0).await;
    }

    pub async fn wait_weight(&self, weight: f64) {
        let eff_weight = if weight.is_finite() {
            weight.clamp(1.0, 1_000.0)
        } else {
            1.0
        };
        let step = self.interval.mul_f64(eff_weight);
        let sleep_dur = {
            let mut next_t = self.next_t.lock();
            let now = Instant::now();
            if now < *next_t {
                let d = *next_t - now;
                *next_t += step;
                Some(d)
            } else {
                *next_t = now + step;
                None
            }
        };
        if let Some(d) = sleep_dur {
            tokio::time::sleep(d).await;
        }
    }
}

pub fn merge_clean_1m(chunks: &[&Raw1mCandles], cutoff_close_ms: i64) -> Raw1mCandles {
    let total_cap: usize = chunks.iter().map(|c| c.len()).sum();
    if total_cap == 0 {
        return Raw1mCandles::default();
    }

    struct Row {
        ts: i64,
        o: f64,
        h: f64,
        l: f64,
        c: f64,
        v: f64,
        qv: f64,
        tbv: f64,
        tc: i64,
    }

    let mut rows = Vec::with_capacity(total_cap);
    for ch in chunks {
        let n = ch.open_time_ms.len();
        let qv_opt = ch.quote_volume.as_deref();
        let tbv_opt = ch.taker_buy_base_vol.as_deref();
        let tc_opt = ch.trade_count.as_deref();
        for i in 0..n {
            let ts = ch.open_time_ms[i];
            let o = ch.open[i];
            let h = ch.high[i];
            let l = ch.low[i];
            let c = ch.close[i];
            let v = ch.volume[i];
            if ts < TS_VAL_END_MS
                || (ts + ONE_MIN_MS) > cutoff_close_ms
                || !(o > 0.0 && h > 0.0 && l > 0.0 && c > 0.0 && h >= l && v >= 0.0)
            {
                continue;
            }
            let qv = qv_opt.and_then(|s| s.get(i).copied()).unwrap_or(v * c);
            let tbv = tbv_opt.and_then(|s| s.get(i).copied()).unwrap_or_else(|| {
                let rng = (h - l).max(1e-12);
                let buy_frac = (0.5 + 0.38 * ((c - o) / rng)).clamp(0.0, 1.0);
                v * buy_frac
            });
            let tc = tc_opt.and_then(|s| s.get(i).copied()).unwrap_or(0);
            rows.push(Row {
                ts,
                o,
                h,
                l,
                c,
                v,
                qv,
                tbv,
                tc,
            });
        }
    }
    if rows.is_empty() {
        return Raw1mCandles::default();
    }
    // Stable sort so newer chunk overwrites older chunk on duplicate open_time_ms
    rows.sort_by_key(|r| r.ts);
    let mut keep = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        if i + 1 < rows.len() && rows[i].ts == rows[i + 1].ts {
            continue;
        }
        keep.push(&rows[i]);
    }

    let m = keep.len();
    let mut open_time_ms = Vec::with_capacity(m);
    let mut open = Vec::with_capacity(m);
    let mut high = Vec::with_capacity(m);
    let mut low = Vec::with_capacity(m);
    let mut close = Vec::with_capacity(m);
    let mut volume = Vec::with_capacity(m);
    let mut quote_volume = Vec::with_capacity(m);
    let mut taker_buy_base_vol = Vec::with_capacity(m);
    let mut trade_count = Vec::with_capacity(m);

    for r in keep {
        open_time_ms.push(r.ts);
        open.push(r.o);
        high.push(r.h);
        low.push(r.l);
        close.push(r.c);
        volume.push(r.v);
        quote_volume.push(r.qv);
        taker_buy_base_vol.push(r.tbv);
        trade_count.push(r.tc);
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

pub fn trim_raw_1m_history(raw: &mut Raw1mCandles, max_bars: usize) {
    let n = raw.open_time_ms.len();
    if n <= max_bars {
        return;
    }
    let drop_n = n - max_bars;
    raw.open_time_ms.drain(0..drop_n);
    raw.open.drain(0..drop_n);
    raw.high.drain(0..drop_n);
    raw.low.drain(0..drop_n);
    raw.close.drain(0..drop_n);
    raw.volume.drain(0..drop_n);
    if let Some(qv) = &mut raw.quote_volume {
        qv.drain(0..drop_n);
    }
    if let Some(tbv) = &mut raw.taker_buy_base_vol {
        tbv.drain(0..drop_n);
    }
    if let Some(tc) = &mut raw.trade_count {
        tc.drain(0..drop_n);
    }
}

fn read_raw_1m_from_npz(z: &NpzArchive, prefix: Option<&str>) -> Option<Raw1mCandles> {
    let key = |field: &str| match prefix {
        Some(p) => format!("{p}__{field}"),
        None => field.to_string(),
    };
    let ts_key = key("open_time_ms");
    if !z.contains(&ts_key) {
        return None;
    }
    Some(Raw1mCandles {
        open_time_ms: z.get_i64(&ts_key).ok()?.1.to_vec(),
        open: z.get_f64(&key("open")).ok()?.1.to_vec(),
        high: z.get_f64(&key("high")).ok()?.1.to_vec(),
        low: z.get_f64(&key("low")).ok()?.1.to_vec(),
        close: z.get_f64(&key("close")).ok()?.1.to_vec(),
        volume: z.get_f64(&key("volume")).ok()?.1.to_vec(),
        quote_volume: z.get_f64(&key("quote_volume")).ok().map(|x| x.1.to_vec()),
        taker_buy_base_vol: z
            .get_f64(&key("taker_buy_base_vol"))
            .ok()
            .map(|x| x.1.to_vec()),
        trade_count: z.get_i64(&key("trade_count")).ok().map(|x| x.1.to_vec()),
    })
}

fn read_raw_1m_from_stream(
    reader: &mut NpzStreamReader,
    prefix: Option<&str>,
) -> Option<Raw1mCandles> {
    let key = |field: &str| match prefix {
        Some(p) => format!("{p}__{field}"),
        None => field.to_string(),
    };
    let ts_key = key("open_time_ms");
    if !reader.contains(&ts_key) {
        return None;
    }
    Some(Raw1mCandles {
        open_time_ms: reader.read_i64_vec(&ts_key).ok()?,
        open: reader.read_f64_vec(&key("open")).ok()?,
        high: reader.read_f64_vec(&key("high")).ok()?,
        low: reader.read_f64_vec(&key("low")).ok()?,
        close: reader.read_f64_vec(&key("close")).ok()?,
        volume: reader.read_f64_vec(&key("volume")).ok()?,
        quote_volume: reader.read_f64_vec(&key("quote_volume")).ok(),
        taker_buy_base_vol: reader.read_f64_vec(&key("taker_buy_base_vol")).ok(),
        trade_count: reader.read_i64_vec(&key("trade_count")).ok(),
    })
}

#[inline]
fn clamp_backfill_start_ms(raw_start_open_ms: i64, cutoff_1m_close_ms: i64) -> i64 {
    let window_floor = cutoff_1m_close_ms - (MESO_HISTORY_BARS as i64) * ONE_MIN_MS;
    raw_start_open_ms.max(window_floor).max(TS_VAL_END_MS)
}

/// Compact (~8.5 KB) per-symbol feature payload retained across the 72-symbol synchronized
/// `t_barrier_ms` barrier while the `10,800`-bar `Raw1mCandles` buffer is dropped immediately.
#[derive(Debug, Clone)]
pub struct PreparedV25BarrierSymbol {
    pub symbol: String,
    pub t_dec_ms: i64,
    pub atr15_bps: f32,
    pub x1: Vec<f32>,
    pub x3: Vec<f32>,
    pub x5: Vec<f32>,
    pub x15: Vec<f32>,
    pub x_ctx: [f32; N_CTX_FEAT_STEP2],
    pub x_regime_20: [f32; N_REGIME_FEAT_STEP3],
    pub rwa_gap8: [f32; 8],
}

fn searchsorted_right_ms(sorted: &[i64], target: i64) -> isize {
    let idx = sorted.partition_point(|&x| x <= target);
    (idx as isize) - 1
}

/// Extract shared multi-TF SMC+ClearAir + `x_ctx(32)` + `x_regime(20)` + `rwa_gap8(8)` +
/// single-epoch `SymXsecCausalSeries` for `symbol` strictly aligned to exact `t_barrier_ms`.
///
/// Returns `None` if `raw_1m` does not have a freshly closed aligned bar at exact `t_barrier_ms`
/// (never substitutes an older `t_barrier_ms - 5m` bar).
#[allow(clippy::too_many_arguments)]
pub fn extract_symbol_v25_barrier_features(
    raw_1m: &Raw1mCandles,
    symbol: &str,
    fee_rt_bps: f64,
    t_barrier_ms: i64,
    seq_len_1m: usize,
    seq_len_3m: usize,
    seq_len_5m: usize,
    seq_len_15m: usize,
) -> Option<(PreparedV25BarrierSymbol, SymXsecCausalSeries)> {
    let n_valid = raw_1m
        .open_time_ms
        .partition_point(|&ts| ts + ONE_MIN_MS <= t_barrier_ms);
    if n_valid < MIN_MESO_WARMUP_BARS {
        return None;
    }

    let owned_prefix;
    let slice_ref: &Raw1mCandles = if n_valid == raw_1m.open_time_ms.len() {
        raw_1m
    } else {
        owned_prefix = Raw1mCandles {
            open_time_ms: raw_1m.open_time_ms[..n_valid].to_vec(),
            open: raw_1m.open[..n_valid].to_vec(),
            high: raw_1m.high[..n_valid].to_vec(),
            low: raw_1m.low[..n_valid].to_vec(),
            close: raw_1m.close[..n_valid].to_vec(),
            volume: raw_1m.volume[..n_valid].to_vec(),
            quote_volume: raw_1m.quote_volume.as_ref().map(|v| v[..n_valid].to_vec()),
            taker_buy_base_vol: raw_1m
                .taker_buy_base_vol
                .as_ref()
                .map(|v| v[..n_valid].to_vec()),
            trade_count: raw_1m.trade_count.as_ref().map(|v| v[..n_valid].to_vec()),
        };
        &owned_prefix
    };

    let bars_1m = prepare_1m_arrays(slice_ref, 5);
    let bars_3m = resample_from_1m(&bars_1m, 3);
    let bars_5m = resample_from_1m(&bars_1m, 5);
    let bars_15m = resample_from_1m(&bars_1m, 15);
    let bars_60m = resample_from_1m(&bars_1m, 60);
    if bars_5m.close_ts.is_empty() {
        return None;
    }

    let run_smc = |b: &PreparedTfBars, tf_min: i32| -> (Vec<f32>, Vec<f32>) {
        let n = b.ts.len();
        let mut feat = vec![0.0f32; n * N_TF_FEAT_STEP2];
        let mut atr = vec![0.0f32; n];
        if n > 0 {
            compute_tf_features_v2_step2(
                &b.o,
                &b.h,
                &b.l,
                &b.c,
                &b.v,
                &b.qv,
                &b.tbv,
                &b.tcnt,
                b.has_tcnt,
                tf_min,
                &mut feat,
                &mut atr,
            );
        }
        (feat, atr)
    };

    let (feat1, atr1) = run_smc(&bars_1m, 1);
    let (feat3, atr3) = run_smc(&bars_3m, 3);
    let (feat5, atr5) = run_smc(&bars_5m, 5);
    let (feat15, atr15) = run_smc(&bars_15m, 15);
    let (feat60, atr60) = run_smc(&bars_60m, 60);

    let l1 = seq_len_1m as isize;
    let l3 = seq_len_3m as isize;
    let l5 = seq_len_5m as isize;
    let l15 = seq_len_15m as isize;

    let mut t_dec_v = Vec::new();
    let mut i1_v = Vec::new();
    let mut i3_v = Vec::new();
    let mut i5_v = Vec::new();
    let mut i15_v = Vec::new();
    let mut i60_v = Vec::new();

    for &td in &bars_5m.close_ts {
        if td > t_barrier_ms {
            break;
        }
        let idx1 = searchsorted_right_ms(&bars_1m.close_ts, td);
        let idx3 = searchsorted_right_ms(&bars_3m.close_ts, td);
        let idx5 = searchsorted_right_ms(&bars_5m.close_ts, td);
        let idx15 = searchsorted_right_ms(&bars_15m.close_ts, td);
        let idx60 = searchsorted_right_ms(&bars_60m.close_ts, td);

        if idx1 < l1 - 1 || idx3 < l3 - 1 || idx5 < l5 - 1 || idx15 < l15 - 1 || idx60 < 8 {
            continue;
        }
        let u1 = idx1 as usize;
        let u3 = idx3 as usize;
        let u5 = idx5 as usize;
        let u15 = idx15 as usize;
        let u60 = idx60 as usize;

        let fresh = bars_1m.close_ts[u1] == td
            && (td - bars_3m.close_ts[u3]) < 3 * ONE_MIN_MS
            && (td - bars_5m.close_ts[u5]) < 5 * ONE_MIN_MS
            && (td - bars_15m.close_ts[u15]) < 15 * ONE_MIN_MS
            && (td - bars_60m.close_ts[u60]) < 60 * ONE_MIN_MS;
        if fresh {
            t_dec_v.push(td);
            i1_v.push(u1);
            i3_v.push(u3);
            i5_v.push(u5);
            i15_v.push(u15);
            i60_v.push(u60);
        }
    }

    let m_all = t_dec_v.len();
    if m_all == 0 {
        return None;
    }
    let k_last = m_all - 1;
    // Strict barrier alignment: never substitute an older bar when `t_barrier_ms` is missing!
    if t_dec_v[k_last] != t_barrier_ms {
        return None;
    }

    let a15_all: Vec<f32> = i15_v.iter().map(|&u| atr15[u]).collect();
    let ofi15_bar: Vec<f32> = (0..bars_15m.c.len())
        .map(|u| feat15[u * N_TF_FEAT_STEP2])
        .collect();
    let mut x_regime_all = vec![0.0f32; m_all * N_REGIME_FEAT_STEP3];
    compute_regime_features_v2_step3(
        &bars_1m.h,
        &bars_1m.l,
        &bars_1m.c,
        &bars_1m.v,
        &bars_1m.qv,
        &bars_5m.o,
        &bars_5m.h,
        &bars_5m.l,
        &bars_5m.c,
        &bars_5m.qv,
        &bars_15m.c,
        &ofi15_bar,
        &t_dec_v,
        &i1_v,
        &i5_v,
        &i15_v,
        &a15_all,
        fee_rt_bps,
        &mut x_regime_all,
    );

    let u1 = i1_v[k_last];
    let u3 = i3_v[k_last];
    let u5 = i5_v[k_last];
    let u15 = i15_v[k_last];
    let u60 = i60_v[k_last];
    let a15 = a15_all[k_last];

    let rwa_gap8_vec =
        compute_rwa_session_gap_features_8(&[t_barrier_ms], &[u1], &bars_1m).ok()?;
    let xsec_series =
        compute_symbol_xsec_causal_inputs(&[t_barrier_ms], &[u1], &[a15], &bars_1m).ok()?;

    let clock_feats = compute_clock_features(&[t_barrier_ms], fee_rt_bps);
    let f1 = &feat1[u1 * N_TF_FEAT_STEP2..(u1 + 1) * N_TF_FEAT_STEP2];
    let f3 = &feat3[u3 * N_TF_FEAT_STEP2..(u3 + 1) * N_TF_FEAT_STEP2];
    let f5 = &feat5[u5 * N_TF_FEAT_STEP2..(u5 + 1) * N_TF_FEAT_STEP2];
    let f15 = &feat15[u15 * N_TF_FEAT_STEP2..(u15 + 1) * N_TF_FEAT_STEP2];
    let f60 = &feat60[u60 * N_TF_FEAT_STEP2..(u60 + 1) * N_TF_FEAT_STEP2];

    let a1 = atr1[u1];
    let a3 = atr3[u3];
    let a5 = atr5[u5];
    let a60 = atr60[u60];
    let denom15 = a15.max(0.5);
    let denom60 = a60.max(0.5);
    let sqrt15 = 15.0f64.sqrt() as f32;
    let sqrt5 = 5.0f64.sqrt() as f32;
    let sqrt3 = 3.0f64.sqrt() as f32;

    let mut x_ctx = [0.0f32; N_CTX_FEAT_STEP2];
    x_ctx[0] = f60[11];
    x_ctx[1] = f60[12];
    x_ctx[2] = f60[4];
    x_ctx[3] = f60[5];
    x_ctx[4] = f60[6];
    x_ctx[5] = f60[0];
    x_ctx[6] = f1[0] - f15[0];
    x_ctx[7] = f3[0] - f15[0];
    x_ctx[8] = f5[0] - f15[0];
    x_ctx[9] = f5[1] - f15[1];
    x_ctx[10] = f5[13] - f15[13];
    x_ctx[11] = f5[4] - f15[4];
    x_ctx[12] = ((a1 * sqrt15) / denom15 - 1.0).clamp(-0.9, 3.0);
    x_ctx[13] = ((a3 * sqrt5) / denom15 - 1.0).clamp(-0.9, 3.0);
    x_ctx[14] = ((a5 * sqrt3) / denom15 - 1.0).clamp(-0.9, 3.0);
    x_ctx[15] = ((a15 * 2.0) / denom60 - 1.0).clamp(-0.9, 3.0);
    x_ctx[16..24].copy_from_slice(&f60[26..34]);
    x_ctx[24..32].copy_from_slice(&clock_feats[0]);

    let mut x_regime_20 = [0.0f32; N_REGIME_FEAT_STEP3];
    x_regime_20.copy_from_slice(
        &x_regime_all[k_last * N_REGIME_FEAT_STEP3..(k_last + 1) * N_REGIME_FEAT_STEP3],
    );

    let x1 = feat1[(u1 + 1 - seq_len_1m) * N_TF_FEAT_STEP2..(u1 + 1) * N_TF_FEAT_STEP2].to_vec();
    let x3 = feat3[(u3 + 1 - seq_len_3m) * N_TF_FEAT_STEP2..(u3 + 1) * N_TF_FEAT_STEP2].to_vec();
    let x5 = feat5[(u5 + 1 - seq_len_5m) * N_TF_FEAT_STEP2..(u5 + 1) * N_TF_FEAT_STEP2].to_vec();
    let x15 =
        feat15[(u15 + 1 - seq_len_15m) * N_TF_FEAT_STEP2..(u15 + 1) * N_TF_FEAT_STEP2].to_vec();

    Some((
        PreparedV25BarrierSymbol {
            symbol: symbol.to_string(),
            t_dec_ms: t_barrier_ms,
            atr15_bps: a15,
            x1,
            x3,
            x5,
            x15,
            x_ctx,
            x_regime_20,
            rwa_gap8: rwa_gap8_vec[0],
        },
        xsec_series,
    ))
}

/// Complete the synchronized `t_barrier_ms` cross-sectional pass across all symbols:
/// computes LOO `xsec10` once over `xsec_by_sym` (with timed-out/missing symbols explicitly
/// marked `inactive`), then runs both `MesoFMV25` and companion `MesoFMV2Step4` forward passes
/// for all active symbols and packages an atomic `MesoV25BarrierSnapshot`.
pub fn finalize_v25_barrier_snapshot(
    v4_model: &MesoFMV2Step4,
    v25_model: &MesoFMV25,
    t_barrier_ms: i64,
    target_base_syms: &[String],
    prepared_active: &HashMap<String, PreparedV25BarrierSymbol>,
    xsec_by_sym: &HashMap<String, SymXsecCausalSeries>,
) -> Result<(HashMap<String, MesoLivePacket>, MesoV25BarrierSnapshot), String> {
    let mut sym_inputs = Vec::with_capacity(target_base_syms.len());
    for sym in target_base_syms {
        if let Some(s) = xsec_by_sym.get(sym) {
            sym_inputs.push(s.clone());
        } else {
            sym_inputs.push(SymXsecCausalSeries::inactive_at(t_barrier_ms));
        }
    }
    let xsec10_by_idx = compute_loo_cross_sectional_features_10(&[t_barrier_ms], &sym_inputs);

    let computed_at_ms = now_epoch_ms();
    let mut v2_packets = HashMap::with_capacity(prepared_active.len());
    let mut v25_packets = HashMap::with_capacity(prepared_active.len());

    for (sym_idx, sym) in target_base_syms.iter().enumerate() {
        let Some(prep) = prepared_active.get(sym) else {
            continue;
        };
        let xsec_row = xsec10_by_idx
            .get(sym_idx)
            .and_then(|rows| rows.first())
            .copied()
            .unwrap_or([0.0f32; 10]);

        let mut x_regime_28 = [0.0f32; N_REGIME_FEAT_V25];
        x_regime_28[0..N_REGIME_FEAT_STEP3].copy_from_slice(&prep.x_regime_20);
        x_regime_28[N_REGIME_FEAT_STEP3..N_REGIME_FEAT_V25].copy_from_slice(&prep.rwa_gap8);

        let t0 = Instant::now();
        let out_v25 = v25_model.forward_one(
            &prep.x1,
            &prep.x3,
            &prep.x5,
            &prep.x15,
            &prep.x_ctx,
            &x_regime_28,
            &xsec_row,
        );
        let out_v4 = v4_model.forward_one(
            &prep.x1,
            &prep.x3,
            &prep.x5,
            &prep.x15,
            &prep.x_ctx,
            &prep.x_regime_20,
        );
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let v25_pkt = MesoV25Packet {
            symbol: sym.clone(),
            bar_close_ts_ms: t_barrier_ms,
            computed_at_ms,
            infer_ms: (infer_ms * 1000.0).round() / 1000.0,
            atr15_bps: f64::from(prep.atr15_bps),
            z_meso: out_v25.z_meso,
            z_regime: out_v25.z_regime,
            mu_ret_bps: out_v25.mu_ret_bps,
            sigma_ret_bps: out_v25.sigma_ret_bps,
            z_edge_h: out_v25.z_edge_h,
            up_q50: out_v25.up_q50_bps,
            up_q80: out_v25.up_q80_bps,
            dn_q50: out_v25.dn_q50_bps,
            dn_q80: out_v25.dn_q80_bps,
            p_liq50_1h: out_v25.p_liq50_1h,
            p_tox: out_v25.p_tox,
            p_whipsaw: out_v25.p_whipsaw,
            xsec10: xsec_row,
            rwa_gap8: prep.rwa_gap8,
        };
        v25_packets.insert(sym.clone(), Arc::new(v25_pkt));

        v2_packets.insert(
            sym.clone(),
            MesoLivePacket {
                symbol: sym.clone(),
                bar_close_ts_ms: t_barrier_ms,
                computed_at_ms,
                infer_ms: (infer_ms * 1000.0).round() / 1000.0,
                z_meso: out_v4.z_meso,
                z_regime: out_v4.z_regime,
                z_edge_h: out_v4.z_edge_h,
                mu_h: out_v4.mu_ret_bps,
                sigma_h: out_v4.sigma_ret_bps,
                p_liq50_1h: out_v4.p_liq50_1h,
                p_liq50_3h: out_v4.p_liq50_3h,
                p_tox: out_v4.p_tox,
                atr15_bps: f64::from(prep.atr15_bps),
            },
        );
    }

    let active_symbols = v25_packets.len();
    let inactive_symbols = target_base_syms.len().saturating_sub(active_symbols);
    let snap = MesoV25BarrierSnapshot {
        t_barrier_ms,
        computed_at_ms,
        active_symbols,
        inactive_symbols,
        packets: v25_packets,
    };
    Ok((v2_packets, snap))
}

#[derive(Debug, Clone, Copy)]
struct SymHistoryMeta {
    loaded_bars: usize,
    last_open_ms: Option<i64>,
    seed_max_open_ms: i64,
}

pub struct CausalMeso5mUpdater {
    bundle: Arc<ShadowBundle>,
    v25_bundle: Option<Arc<V25Bundle>>,
    seed_npz_path: PathBuf,
    tail_dir: PathBuf,
    http: Client,
    http_direct: Client,
    limiter: PublicRateLimiter,
    meta_by_sym: Mutex<HashMap<String, SymHistoryMeta>>,
}

impl CausalMeso5mUpdater {
    pub fn new(
        bundle: Arc<ShadowBundle>,
        seed_npz_path: PathBuf,
        tail_dir: PathBuf,
    ) -> Result<Self, String> {
        Self::new_internal(bundle, None, seed_npz_path, tail_dir)
    }

    pub fn new_with_v25(
        bundle: Arc<ShadowBundle>,
        v25_bundle: Arc<V25Bundle>,
        seed_npz_path: PathBuf,
        tail_dir: PathBuf,
    ) -> Result<Self, String> {
        Self::new_internal(bundle, Some(v25_bundle), seed_npz_path, tail_dir)
    }

    fn new_internal(
        bundle: Arc<ShadowBundle>,
        v25_bundle: Option<Arc<V25Bundle>>,
        seed_npz_path: PathBuf,
        tail_dir: PathBuf,
    ) -> Result<Self, String> {
        assert_safe_player_path(&tail_dir)?;
        fs::create_dir_all(&tail_dir)
            .map_err(|e| format!("Failed to create tail dir {}: {e}", tail_dir.display()))?;
        let http = Client::builder()
            .user_agent("orion-mesomicro-v2-rust-updater/1.2")
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|e| format!("Failed to initialize HTTP client: {e}"))?;
        let http_direct = Client::builder()
            .user_agent("orion-mesomicro-v2-rust-updater/1.2")
            .no_proxy()
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|e| format!("Failed to initialize direct HTTP client: {e}"))?;
        Ok(Self {
            bundle,
            v25_bundle,
            seed_npz_path,
            tail_dir,
            http,
            http_direct,
            limiter: PublicRateLimiter::new(MESO_PUBLIC_RATE_LIMIT_PER_SEC),
            meta_by_sym: Mutex::new(HashMap::new()),
        })
    }

    pub fn has_v25(&self) -> bool {
        self.v25_bundle.is_some()
    }

    /// Returns `(symbols_at_full_cap, min_loaded_bars, max_loaded_bars, resident_meta_bytes)`.
    pub fn loaded_bars_summary(&self, target_base_syms: &[String]) -> (usize, usize, usize, usize) {
        let guard = self.meta_by_sym.lock();
        if target_base_syms.is_empty() || guard.is_empty() {
            return (0, 0, 0, 0);
        }
        let mut full_n = 0usize;
        let mut min_b = usize::MAX;
        let mut max_b = 0usize;
        for sym in target_base_syms {
            let n = guard.get(sym).map_or(0, |m| m.loaded_bars);
            if n >= MESO_HISTORY_BARS {
                full_n += 1;
            }
            min_b = min_b.min(n);
            max_b = max_b.max(n);
        }
        if min_b == usize::MAX {
            min_b = 0;
        }
        let meta_bytes = guard.len() * std::mem::size_of::<SymHistoryMeta>();
        (full_n, min_b, max_b, meta_bytes)
    }

    fn load_symbol_seed_and_tail(
        &self,
        sym: &str,
        seed_stream: &mut Option<NpzStreamReader>,
        cutoff_1m_close_ms: i64,
    ) -> (Raw1mCandles, i64) {
        let tail_path = self.tail_dir.join(format!("{sym}.npz"));
        let tail_chunk = if tail_path.is_file() {
            NpzArchive::load(&tail_path)
                .ok()
                .and_then(|tz| read_raw_1m_from_npz(&tz, None))
        } else {
            None
        };

        // Once `tail.npz` alone holds `>= MESO_HISTORY_BARS` valid bars up to `cutoff_1m_close_ms`,
        // we don't even need to inflate the older seed entry!
        let cached_seed_max = self
            .meta_by_sym
            .lock()
            .get(sym)
            .map(|m| m.seed_max_open_ms);
        if let (Some(tc), Some(s_max)) = (&tail_chunk, cached_seed_max) {
            let merged_tail_only = merge_clean_1m(&[tc], cutoff_1m_close_ms);
            if merged_tail_only.len() >= MESO_HISTORY_BARS {
                let mut trimmed = merged_tail_only;
                trim_raw_1m_history(&mut trimmed, MESO_HISTORY_BARS);
                return (trimmed, s_max);
            }
        }

        let seed_chunk = seed_stream
            .as_mut()
            .and_then(|zr| read_raw_1m_from_stream(zr, Some(sym)));
        let seed_max = seed_chunk
            .as_ref()
            .and_then(|c| c.open_time_ms.last().copied())
            .or(cached_seed_max)
            .unwrap_or(TS_VAL_END_MS);

        let mut refs = Vec::with_capacity(2);
        if let Some(sc) = &seed_chunk {
            refs.push(sc);
        }
        if let Some(tc) = &tail_chunk {
            refs.push(tc);
        }
        let mut merged = merge_clean_1m(&refs, cutoff_1m_close_ms);
        trim_raw_1m_history(&mut merged, MESO_HISTORY_BARS);
        (merged, seed_max)
    }

    fn save_tail_atomic(&self, sym: &str, cur: &Raw1mCandles, base_max: i64) {
        let start = cur.open_time_ms.partition_point(|&ts| ts <= base_max);
        if start >= cur.open_time_ms.len() {
            return;
        }
        let qv = cur.quote_volume.as_deref().unwrap_or(&[]);
        let tbv = cur.taker_buy_base_vol.as_deref().unwrap_or(&[]);
        let tc = cur.trade_count.as_deref().unwrap_or(&[]);
        if qv.len() != cur.open_time_ms.len()
            || tbv.len() != cur.open_time_ms.len()
            || tc.len() != cur.open_time_ms.len()
        {
            return;
        }
        let out_path = self.tail_dir.join(format!("{sym}.npz"));
        let items = [
            ("open_time_ms", NpyWriteSlice::I64(&cur.open_time_ms[start..])),
            ("open", NpyWriteSlice::F64(&cur.open[start..])),
            ("high", NpyWriteSlice::F64(&cur.high[start..])),
            ("low", NpyWriteSlice::F64(&cur.low[start..])),
            ("close", NpyWriteSlice::F64(&cur.close[start..])),
            ("volume", NpyWriteSlice::F64(&cur.volume[start..])),
            ("quote_volume", NpyWriteSlice::F64(&qv[start..])),
            ("taker_buy_base_vol", NpyWriteSlice::F64(&tbv[start..])),
            ("trade_count", NpyWriteSlice::I64(&tc[start..])),
        ];
        if let Err(err) = write_compressed_npz_1d_atomic(&out_path, &items) {
            tracing::warn!("[MESOMICRO-V2 MESO][{sym}] save tail warning: {err}");
        }
    }

    pub fn compute_latest_packet(
        &self,
        sym: &str,
        cur: &Raw1mCandles,
        cutoff_5m_close_ms: i64,
    ) -> Option<MesoLivePacket> {
        let meta = self.bundle.universe_meta_72.get(sym)?;
        let n_valid = cur
            .open_time_ms
            .partition_point(|&ts| ts + ONE_MIN_MS <= cutoff_5m_close_ms);
        if n_valid < MIN_MESO_WARMUP_BARS {
            return None;
        }

        let owned_prefix;
        let slice_ref: &Raw1mCandles = if n_valid == cur.open_time_ms.len() {
            cur
        } else {
            owned_prefix = Raw1mCandles {
                open_time_ms: cur.open_time_ms[..n_valid].to_vec(),
                open: cur.open[..n_valid].to_vec(),
                high: cur.high[..n_valid].to_vec(),
                low: cur.low[..n_valid].to_vec(),
                close: cur.close[..n_valid].to_vec(),
                volume: cur.volume[..n_valid].to_vec(),
                quote_volume: cur.quote_volume.as_ref().map(|v| v[..n_valid].to_vec()),
                taker_buy_base_vol: cur
                    .taker_buy_base_vol
                    .as_ref()
                    .map(|v| v[..n_valid].to_vec()),
                trade_count: cur.trade_count.as_ref().map(|v| v[..n_valid].to_vec()),
            };
            &owned_prefix
        };
        let last_bar_close_ms = slice_ref.open_time_ms[n_valid - 1] + ONE_MIN_MS;
        let target_5m_ms =
            last_bar_close_ms.min(cutoff_5m_close_ms).div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        let min_dec_ms = target_5m_ms - 2 * FIVE_MIN_MS;

        let t0 = Instant::now();
        let pkts = compute_symbol_5m_packets(
            &self.bundle.meso_model,
            slice_ref,
            sym,
            meta.bitget_taker_fee_bps_roundtrip,
            Some(min_dec_ms),
            Some(cutoff_5m_close_ms),
        )
        .ok()?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let last = pkts.last()?;
        if last.t_dec_ms > cutoff_5m_close_ms {
            return None;
        }
        Some(MesoLivePacket {
            symbol: sym.to_string(),
            bar_close_ts_ms: last.t_dec_ms,
            computed_at_ms: now_epoch_ms(),
            infer_ms: (infer_ms * 1000.0).round() / 1000.0,
            z_meso: last.out.z_meso,
            z_regime: last.out.z_regime,
            z_edge_h: last.out.z_edge_h,
            mu_h: last.out.mu_ret_bps,
            sigma_h: last.out.sigma_ret_bps,
            p_liq50_1h: last.out.p_liq50_1h,
            p_liq50_3h: last.out.p_liq50_3h,
            p_tox: last.out.p_tox,
            atr15_bps: f64::from(last.atr15_bps),
        })
    }

    async fn get_public_json(
        &self,
        url: &str,
        query: &[(&str, String)],
        weight: f64,
    ) -> Result<Value, String> {
        for attempt in 0..2u64 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(500 * attempt)).await;
            }
            self.limiter.wait_weight(weight).await;
            match self.http.get(url).query(query).send().await {
                Ok(resp) if resp.status().is_success() => {
                    return resp.json::<Value>().await.map_err(|e| e.to_string());
                }
                Ok(resp) => {
                    let code = resp.status();
                    if code.as_u16() == 429 || code.as_u16() == 418 || code.is_server_error() {
                        tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                        continue;
                    }
                    if code.is_client_error() {
                        return Err(format!("HTTP {code}"));
                    }
                }
                Err(_) => {}
            }

            self.limiter.wait_weight(weight).await;
            match self.http_direct.get(url).query(query).send().await {
                Ok(resp) if resp.status().is_success() => {
                    return resp.json::<Value>().await.map_err(|e| e.to_string());
                }
                Ok(resp) => {
                    let code = resp.status();
                    if code.as_u16() == 429 || code.as_u16() == 418 || code.is_server_error() {
                        tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                        continue;
                    }
                    return Err(format!("HTTP {code}"));
                }
                Err(e) if attempt == 1 => return Err(e.to_string()),
                Err(_) => {}
            }
        }
        Err("exhausted HTTP retries".to_string())
    }

    async fn fetch_binance_1m(
        &self,
        bn_symbol: &str,
        start_open_ms: i64,
        cutoff_close_ms: i64,
    ) -> Result<Raw1mCandles, String> {
        let max_open_ms = cutoff_close_ms - ONE_MIN_MS;
        if start_open_ms > max_open_ms {
            return Ok(Raw1mCandles::default());
        }
        let mut out = Raw1mCandles {
            quote_volume: Some(Vec::new()),
            taker_buy_base_vol: Some(Vec::new()),
            trade_count: Some(Vec::new()),
            ..Raw1mCandles::default()
        };
        let mut cur = start_open_ms;
        let mut pages = 0usize;
        while cur <= max_open_ms && pages < MAX_BACKFILL_PAGES {
            pages += 1;
            let limit = compute_binance_klines_limit(cur, max_open_ms);
            let req_weight = f64::from(binance_klines_request_weight(limit as usize));
            let payload = self
                .get_public_json(
                    PUBLIC_BINANCE_KLINES_URL,
                    &[
                        ("symbol", bn_symbol.to_string()),
                        ("interval", "1m".to_string()),
                        ("startTime", cur.to_string()),
                        ("endTime", (max_open_ms + ONE_MIN_MS - 1).to_string()),
                        ("limit", limit.to_string()),
                    ],
                    req_weight,
                )
                .await?;
            let Some(arr) = payload.as_array().filter(|a| !a.is_empty()) else {
                break;
            };
            let mut last_open = cur - 1;
            for item in arr {
                let Some(k) = item.as_array() else { continue };
                if k.len() < 10 {
                    continue;
                }
                let open_ms = parse_val_i64(&k[0]).unwrap_or(0);
                last_open = last_open.max(open_ms);
                if open_ms + ONE_MIN_MS > cutoff_close_ms {
                    continue;
                }
                let (Some(o), Some(h), Some(l), Some(c), Some(v), Some(qv), Some(tc), Some(tbv)) = (
                    parse_val_f64(&k[1]),
                    parse_val_f64(&k[2]),
                    parse_val_f64(&k[3]),
                    parse_val_f64(&k[4]),
                    parse_val_f64(&k[5]),
                    parse_val_f64(&k[7]),
                    parse_val_i64(&k[8]),
                    parse_val_f64(&k[9]),
                ) else {
                    continue;
                };
                out.open_time_ms.push(open_ms);
                out.open.push(o);
                out.high.push(h);
                out.low.push(l);
                out.close.push(c);
                out.volume.push(v);
                out.quote_volume.as_mut().unwrap().push(qv);
                out.taker_buy_base_vol.as_mut().unwrap().push(tbv);
                out.trade_count.as_mut().unwrap().push(tc);
            }
            if last_open < cur || arr.len() < (limit as usize) {
                break;
            }
            cur = last_open + ONE_MIN_MS;
        }
        Ok(out)
    }

    async fn fetch_bitget_1m_fallback(
        &self,
        bg_symbol: &str,
        contract_multiplier: f64,
        start_open_ms: i64,
        cutoff_close_ms: i64,
    ) -> Result<Raw1mCandles, String> {
        let max_open_ms = cutoff_close_ms - ONE_MIN_MS;
        if start_open_ms > max_open_ms {
            return Ok(Raw1mCandles::default());
        }
        let mut out = Raw1mCandles {
            quote_volume: Some(Vec::new()),
            taker_buy_base_vol: Some(Vec::new()),
            trade_count: Some(Vec::new()),
            ..Raw1mCandles::default()
        };
        let mut cur_end = max_open_ms + ONE_MIN_MS - 1;
        let mut pages = 0usize;
        while cur_end >= start_open_ms && pages < MAX_BACKFILL_PAGES {
            pages += 1;
            let body = self
                .get_public_json(
                    PUBLIC_BITGET_CANDLES_URL,
                    &[
                        ("symbol", bg_symbol.to_string()),
                        ("productType", "USDT-FUTURES".to_string()),
                        ("granularity", "1m".to_string()),
                        ("endTime", cur_end.to_string()),
                        ("limit", "1000".to_string()),
                    ],
                    BITGET_CANDLES_FALLBACK_WEIGHT,
                )
                .await?;
            let (oldest_ts, page_len) = append_bitget_1m_fallback_page(
                &body,
                start_open_ms,
                cutoff_close_ms,
                contract_multiplier,
                &mut out,
            )?;
            if page_len == 0 || oldest_ts <= start_open_ms || oldest_ts >= cur_end || page_len < 900
            {
                break;
            }
            cur_end = oldest_ts - 1;
        }
        Ok(out)
    }

    async fn fetch_delta_1m(
        &self,
        sym: &str,
        start_open_ms: i64,
        cutoff_1m_close_ms: i64,
    ) -> Raw1mCandles {
        let Some(meta) = self.bundle.universe_meta_72.get(sym) else {
            return Raw1mCandles::default();
        };
        let clamped_start = clamp_backfill_start_ms(start_open_ms, cutoff_1m_close_ms);
        if clamped_start > cutoff_1m_close_ms - ONE_MIN_MS {
            return Raw1mCandles::default();
        }
        let contract_mult =
            bitget_fallback_contract_multiplier(&meta.binance_symbol, &meta.bitget_symbol);
        let fut = async {
            match self
                .fetch_binance_1m(&meta.binance_symbol, clamped_start, cutoff_1m_close_ms)
                .await
            {
                Ok(c) => c,
                Err(err) => {
                    tracing::info!(
                        "[MESOMICRO-V2 MESO][{sym}] Binance 1m warning ({err}); Bitget fallback"
                    );
                    match self
                        .fetch_bitget_1m_fallback(
                            &meta.bitget_symbol,
                            contract_mult,
                            clamped_start,
                            cutoff_1m_close_ms,
                        )
                        .await
                    {
                        Ok(c) => c,
                        Err(err2) => {
                            tracing::warn!(
                                "[MESOMICRO-V2 MESO][{sym}] Bitget 1m fallback warning: {err2}"
                            );
                            Raw1mCandles::default()
                        }
                    }
                }
            }
        };
        match tokio::time::timeout(Duration::from_secs(PER_SYMBOL_BACKFILL_TIMEOUT_SEC), fut).await
        {
            Ok(candles) => candles,
            Err(_) => {
                tracing::warn!(
                    "[MESOMICRO-V2 MESO][{sym}] 1m backfill timed out after {PER_SYMBOL_BACKFILL_TIMEOUT_SEC}s"
                );
                Raw1mCandles::default()
            }
        }
    }

    /// Warm up all target symbols from seed `.npz` + tail `.npz` + optional live delta fetch.
    /// Returns `(packets, total_elapsed_ms, pure_rust_compute_ms)`.
    pub async fn warmup_all(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
        fetch_network: bool,
    ) -> (HashMap<String, MesoLivePacket>, f64, f64) {
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let cutoff_1m_close_ms = cur_ms.div_euclid(ONE_MIN_MS) * ONE_MIN_MS;
        let cutoff_5m_close_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        // Fast Path when `fetch_network == false`: stream 1 symbol at a time in a single pass!
        if !fetch_network {
            let updater = self.clone();
            let syms = target_base_syms.to_vec();
            let (out, compute_ms) = tokio::task::spawn_blocking(move || {
                let mut seed_stream = if updater.seed_npz_path.is_file() {
                    NpzStreamReader::open(&updater.seed_npz_path).ok()
                } else {
                    None
                };
                let mut out = HashMap::with_capacity(syms.len());
                let mut pure_compute_ms = 0.0f64;
                for sym in &syms {
                    if !updater.bundle.universe_meta_72.contains_key(sym) {
                        continue;
                    }
                    let (cur, seed_max) =
                        updater.load_symbol_seed_and_tail(sym, &mut seed_stream, cutoff_1m_close_ms);
                    let t_c = Instant::now();
                    let pkt_opt = updater.compute_latest_packet(sym, &cur, cutoff_5m_close_ms);
                    pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                    if let Some(pkt) = pkt_opt {
                        out.insert(sym.clone(), pkt);
                    }
                    updater.meta_by_sym.lock().insert(
                        sym.clone(),
                        SymHistoryMeta {
                            loaded_bars: cur.len(),
                            last_open_ms: cur.open_time_ms.last().copied(),
                            seed_max_open_ms: seed_max,
                        },
                    );
                }
                (out, pure_compute_ms)
            })
            .await
            .unwrap_or_default();
            return (out, t_total.elapsed().as_secs_f64() * 1000.0, compute_ms);
        }

        // Phase 1 (Discover per-symbol last_open_ms streamingly with < 1 MB transient memory)
        let updater_for_scan = self.clone();
        let syms_for_scan = target_base_syms.to_vec();
        let scan_meta: Vec<(String, Option<i64>, i64)> = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_scan.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_scan.seed_npz_path).ok()
            } else {
                None
            };
            let mut info = Vec::with_capacity(syms_for_scan.len());
            for sym in &syms_for_scan {
                if !updater_for_scan.bundle.universe_meta_72.contains_key(sym) {
                    continue;
                }
                let (cur, seed_max) = updater_for_scan.load_symbol_seed_and_tail(
                    sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let last_open = cur.open_time_ms.last().copied();
                updater_for_scan.meta_by_sym.lock().insert(
                    sym.clone(),
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: last_open,
                        seed_max_open_ms: seed_max,
                    },
                );
                info.push((sym.clone(), last_open, seed_max));
            }
            info
        })
        .await
        .unwrap_or_default();

        // Phase 2 (Rate-limited & timeout-protected delta backfill for any post-seed/tail gap)
        let sem = Arc::new(Semaphore::new(MESO_FETCH_CONCURRENCY));
        let mut handles = Vec::new();
        for (sym, last_open, _) in &scan_meta {
            let raw_start = last_open.map(|ts| ts + ONE_MIN_MS).unwrap_or(TS_VAL_END_MS);
            let start_open = clamp_backfill_start_ms(raw_start, cutoff_1m_close_ms);
            if start_open > cutoff_1m_close_ms - ONE_MIN_MS {
                continue;
            }
            let updater = self.clone();
            let sem_cl = sem.clone();
            let sym_cl = sym.clone();
            handles.push(tokio::spawn(async move {
                let _permit = sem_cl.acquire_owned().await.ok();
                let delta = updater
                    .fetch_delta_1m(&sym_cl, start_open, cutoff_1m_close_ms)
                    .await;
                (sym_cl, delta)
            }));
        }
        let mut deltas: HashMap<String, Raw1mCandles> = HashMap::new();
        for h in handles {
            if let Ok((sym, delta)) = h.await {
                if !delta.is_empty() {
                    deltas.insert(sym, delta);
                }
            }
        }

        // Phase 3 (Single-symbol streaming merge + trim(10,800) + atomic tail save + MesoFM compute)
        let updater_for_compute = self.clone();
        let (out, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_compute.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_compute.seed_npz_path).ok()
            } else {
                None
            };
            let mut out = HashMap::with_capacity(scan_meta.len());
            let mut pure_compute_ms = 0.0f64;
            for (sym, _, _) in scan_meta {
                let (mut cur, seed_max) = updater_for_compute.load_symbol_seed_and_tail(
                    &sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let prev_last_open = cur.open_time_ms.last().copied();
                let prev_len = cur.len();
                if let Some(delta) = deltas.remove(&sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                    if cur.open_time_ms.last().copied() != prev_last_open || cur.len() != prev_len {
                        updater_for_compute.save_tail_atomic(&sym, &cur, seed_max);
                    }
                }
                let t_c = Instant::now();
                let pkt_opt =
                    updater_for_compute.compute_latest_packet(&sym, &cur, cutoff_5m_close_ms);
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                if let Some(pkt) = pkt_opt {
                    out.insert(sym.clone(), pkt);
                }
                updater_for_compute.meta_by_sym.lock().insert(
                    sym,
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );
            }
            (out, pure_compute_ms)
        })
        .await
        .unwrap_or_default();

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        (out, total_ms, compute_ms)
    }

    /// Incremental 5-minute refresh across all 72 symbols.
    /// Returns `(packets, total_elapsed_ms, pure_rust_compute_ms)`.
    pub async fn refresh_5m(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
    ) -> (HashMap<String, MesoLivePacket>, f64, f64) {
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let cutoff_1m_close_ms = cur_ms.div_euclid(ONE_MIN_MS) * ONE_MIN_MS;
        let cutoff_5m_close_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        let ready: Vec<(String, i64)> = {
            let guard = self.meta_by_sym.lock();
            target_base_syms
                .iter()
                .filter_map(|sym| {
                    let meta = guard.get(sym)?;
                    let last_open = meta.last_open_ms?;
                    Some((sym.clone(), last_open))
                })
                .collect()
        };

        let sem = Arc::new(Semaphore::new(MESO_FETCH_CONCURRENCY));
        let mut handles = Vec::with_capacity(ready.len());
        for (sym, last_open) in &ready {
            let updater = self.clone();
            let sem_cl = sem.clone();
            let sym_cl = sym.clone();
            let start_open = clamp_backfill_start_ms(*last_open + ONE_MIN_MS, cutoff_1m_close_ms);
            handles.push(tokio::spawn(async move {
                let _permit = sem_cl.acquire_owned().await.ok();
                let delta = updater
                    .fetch_delta_1m(&sym_cl, start_open, cutoff_1m_close_ms)
                    .await;
                (sym_cl, delta)
            }));
        }

        let mut deltas = HashMap::with_capacity(ready.len());
        for h in handles {
            if let Ok((sym, delta)) = h.await {
                deltas.insert(sym, delta);
            }
        }

        let updater_for_compute = self.clone();
        let (out, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_compute.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_compute.seed_npz_path).ok()
            } else {
                None
            };
            let mut out = HashMap::with_capacity(ready.len());
            let mut pure_compute_ms = 0.0f64;
            for (sym, _) in ready {
                let (mut cur, seed_max) = updater_for_compute.load_symbol_seed_and_tail(
                    &sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let prev_last_open = cur.open_time_ms.last().copied();
                let prev_len = cur.len();
                if let Some(delta) = deltas.remove(&sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                    if cur.open_time_ms.last().copied() != prev_last_open || cur.len() != prev_len {
                        updater_for_compute.save_tail_atomic(&sym, &cur, seed_max);
                    }
                }
                let t_c = Instant::now();
                let pkt_opt =
                    updater_for_compute.compute_latest_packet(&sym, &cur, cutoff_5m_close_ms);
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                if let Some(pkt) = pkt_opt {
                    out.insert(sym.clone(), pkt);
                }
                updater_for_compute.meta_by_sym.lock().insert(
                    sym,
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );
            }
            (out, pure_compute_ms)
        })
        .await
        .unwrap_or_default();

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        (out, total_ms, compute_ms)
    }

    async fn fetch_delta_1m_barrier(
        &self,
        sym: &str,
        start_open_ms: i64,
        cutoff_1m_close_ms: i64,
        timeout_sec: u64,
    ) -> Result<Raw1mCandles, bool> {
        let Some(meta) = self.bundle.universe_meta_72.get(sym) else {
            return Ok(Raw1mCandles::default());
        };
        let clamped_start = clamp_backfill_start_ms(start_open_ms, cutoff_1m_close_ms);
        if clamped_start > cutoff_1m_close_ms - ONE_MIN_MS {
            return Ok(Raw1mCandles::default());
        }
        let contract_mult =
            bitget_fallback_contract_multiplier(&meta.binance_symbol, &meta.bitget_symbol);
        let fut = async {
            match self
                .fetch_binance_1m(&meta.binance_symbol, clamped_start, cutoff_1m_close_ms)
                .await
            {
                Ok(c) => c,
                Err(err) => {
                    tracing::info!(
                        "[MESOMICRO-V2.5 BARRIER][{sym}] Binance 1m warning ({err}); Bitget fallback"
                    );
                    match self
                        .fetch_bitget_1m_fallback(
                            &meta.bitget_symbol,
                            contract_mult,
                            clamped_start,
                            cutoff_1m_close_ms,
                        )
                        .await
                    {
                        Ok(c) => c,
                        Err(err2) => {
                            tracing::warn!(
                                "[MESOMICRO-V2.5 BARRIER][{sym}] Bitget 1m fallback warning: {err2}"
                            );
                            Raw1mCandles::default()
                        }
                    }
                }
            }
        };
        match tokio::time::timeout(Duration::from_secs(timeout_sec), fut).await {
            Ok(candles) => Ok(candles),
            Err(_) => {
                tracing::warn!(
                    "[MESOMICRO-V2.5 BARRIER][{sym}] fetch timed out after {timeout_sec}s -> marking inactive at barrier"
                );
                Err(true)
            }
        }
    }

    fn discover_offline_barrier_ms(&self, target_base_syms: &[String], cutoff_5m_ms: i64) -> i64 {
        let mut seed_stream = if self.seed_npz_path.is_file() {
            NpzStreamReader::open(&self.seed_npz_path).ok()
        } else {
            None
        };
        let mut max_5m_ms: Option<i64> = None;
        for sym in target_base_syms {
            let tail_path = self.tail_dir.join(format!("{sym}.npz"));
            let mut last_open: Option<i64> = None;
            if tail_path.is_file() {
                if let Ok(tz) = NpzArchive::load(&tail_path) {
                    if let Ok((_, ts)) = tz.get_i64("open_time_ms") {
                        last_open = ts
                            .iter()
                            .rev()
                            .copied()
                            .find(|&t| t + ONE_MIN_MS <= cutoff_5m_ms);
                    }
                }
            }
            if last_open.is_none() {
                if let Some(zr) = seed_stream.as_mut() {
                    if let Ok(ts) = zr.read_i64_vec(&format!("{sym}__open_time_ms")) {
                        last_open = ts
                            .iter()
                            .rev()
                            .copied()
                            .find(|&t| t + ONE_MIN_MS <= cutoff_5m_ms);
                    }
                }
            }
            if let Some(lo) = last_open {
                let b5 = ((lo + ONE_MIN_MS).min(cutoff_5m_ms)).div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
                max_5m_ms = Some(max_5m_ms.map_or(b5, |cur| cur.max(b5)));
            }
        }
        max_5m_ms.unwrap_or(cutoff_5m_ms)
    }

    /// Synchronized 72-symbol `MesoFM v2.5` warmup at a single unified `t_barrier_ms`:
    /// streams 1 symbol at a time (`~8.5 KB`/symbol retained across the barrier), computes LOO
    /// `xsec10` once across all 72 symbols (marking timed-out/missing symbols `inactive`), runs
    /// both `MesoFMV25` and companion `MesoFMV2Step4`, and returns an atomic snapshot.
    pub async fn warmup_all_v25_barrier(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
        fetch_network: bool,
    ) -> Result<(HashMap<String, MesoLivePacket>, MesoV25BarrierSnapshot, f64, f64), String> {
        let v25_bundle = self
            .v25_bundle
            .clone()
            .ok_or_else(|| "CausalMeso5mUpdater initialized without V25Bundle".to_string())?;
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let default_barrier_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        let t_barrier_ms = if !fetch_network && now_ms_override.is_none() {
            let updater = self.clone();
            let syms = target_base_syms.to_vec();
            tokio::task::spawn_blocking(move || {
                updater.discover_offline_barrier_ms(&syms, default_barrier_ms)
            })
            .await
            .unwrap_or(default_barrier_ms)
        } else {
            default_barrier_ms
        };
        let cutoff_1m_close_ms = t_barrier_ms;

        let mut deltas: HashMap<String, Raw1mCandles> = HashMap::new();
        let mut timed_out: HashSet<String> = HashSet::new();

        if fetch_network {
            // Phase 1: discover per-symbol `last_open_ms` streamingly
            let updater_scan = self.clone();
            let syms_scan = target_base_syms.to_vec();
            let scan_meta: Vec<(String, Option<i64>)> = tokio::task::spawn_blocking(move || {
                let mut seed_stream = if updater_scan.seed_npz_path.is_file() {
                    NpzStreamReader::open(&updater_scan.seed_npz_path).ok()
                } else {
                    None
                };
                let mut info = Vec::with_capacity(syms_scan.len());
                for sym in &syms_scan {
                    if !updater_scan.bundle.universe_meta_72.contains_key(sym) {
                        continue;
                    }
                    let (cur, seed_max) = updater_scan.load_symbol_seed_and_tail(
                        sym,
                        &mut seed_stream,
                        cutoff_1m_close_ms,
                    );
                    let last_open = cur.open_time_ms.last().copied();
                    updater_scan.meta_by_sym.lock().insert(
                        sym.clone(),
                        SymHistoryMeta {
                            loaded_bars: cur.len(),
                            last_open_ms: last_open,
                            seed_max_open_ms: seed_max,
                        },
                    );
                    info.push((sym.clone(), last_open));
                }
                info
            })
            .await
            .unwrap_or_default();

            // Phase 2: concurrent backfill with per-symbol timeout (warmup uses PER_SYMBOL_BACKFILL_TIMEOUT_SEC)
            let sem = Arc::new(Semaphore::new(MESO_FETCH_CONCURRENCY));
            let mut handles = Vec::new();
            for (sym, last_open) in &scan_meta {
                let raw_start = last_open.map(|ts| ts + ONE_MIN_MS).unwrap_or(TS_VAL_END_MS);
                let start_open = clamp_backfill_start_ms(raw_start, cutoff_1m_close_ms);
                if start_open > cutoff_1m_close_ms - ONE_MIN_MS {
                    continue;
                }
                let updater = self.clone();
                let sem_cl = sem.clone();
                let sym_cl = sym.clone();
                handles.push(tokio::spawn(async move {
                    let _permit = sem_cl.acquire_owned().await.ok();
                    let res = updater
                        .fetch_delta_1m_barrier(
                            &sym_cl,
                            start_open,
                            cutoff_1m_close_ms,
                            PER_SYMBOL_BACKFILL_TIMEOUT_SEC,
                        )
                        .await;
                    (sym_cl, res)
                }));
            }
            for h in handles {
                if let Ok((sym, res)) = h.await {
                    match res {
                        Ok(delta) if !delta.is_empty() => {
                            deltas.insert(sym, delta);
                        }
                        Ok(_) => {}
                        Err(_) => {
                            timed_out.insert(sym);
                        }
                    }
                }
            }
        }

        // Phase 3: single-symbol streaming feature extraction + unified 72-symbol LOO xsec10 barrier
        let updater_c = self.clone();
        let syms_c = target_base_syms.to_vec();
        let (v2_pkts, v25_snap, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_c.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_c.seed_npz_path).ok()
            } else {
                None
            };
            let seq_l1 = v25_bundle.meso_v25_model.enc_1m.seq_len;
            let seq_l3 = v25_bundle.meso_v25_model.enc_3m.seq_len;
            let seq_l5 = v25_bundle.meso_v25_model.enc_5m.seq_len;
            let seq_l15 = v25_bundle.meso_v25_model.enc_15m.seq_len;

            let mut prepared_active: HashMap<String, PreparedV25BarrierSymbol> =
                HashMap::with_capacity(syms_c.len());
            let mut xsec_by_sym: HashMap<String, SymXsecCausalSeries> =
                HashMap::with_capacity(syms_c.len());
            let mut pure_compute_ms = 0.0f64;

            for sym in &syms_c {
                let Some(meta) = updater_c.bundle.universe_meta_72.get(sym) else {
                    xsec_by_sym.insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    continue;
                };
                if timed_out.contains(sym) {
                    xsec_by_sym.insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    continue;
                }
                let (mut cur, seed_max) = updater_c.load_symbol_seed_and_tail(
                    sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let prev_last_open = cur.open_time_ms.last().copied();
                let prev_len = cur.len();
                if let Some(delta) = deltas.remove(sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                    if fetch_network
                        && (cur.open_time_ms.last().copied() != prev_last_open
                            || cur.len() != prev_len)
                    {
                        updater_c.save_tail_atomic(sym, &cur, seed_max);
                    }
                }
                updater_c.meta_by_sym.lock().insert(
                    sym.clone(),
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );

                let t_c = Instant::now();
                let extracted = extract_symbol_v25_barrier_features(
                    &cur,
                    sym,
                    meta.bitget_taker_fee_bps_roundtrip,
                    t_barrier_ms,
                    seq_l1,
                    seq_l3,
                    seq_l5,
                    seq_l15,
                );
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                match extracted {
                    Some((prep, xsec_s)) => {
                        prepared_active.insert(sym.clone(), prep);
                        xsec_by_sym.insert(sym.clone(), xsec_s);
                    }
                    None => {
                        xsec_by_sym
                            .insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    }
                }
            }

            let t_fin = Instant::now();
            let res = finalize_v25_barrier_snapshot(
                &updater_c.bundle.meso_model,
                &v25_bundle.meso_v25_model,
                t_barrier_ms,
                &syms_c,
                &prepared_active,
                &xsec_by_sym,
            );
            pure_compute_ms += t_fin.elapsed().as_secs_f64() * 1000.0;
            res.map(|(v2, v25)| (v2, v25, pure_compute_ms))
        })
        .await
        .map_err(|e| format!("v25 warmup barrier join error: {e}"))??;

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((v2_pkts, v25_snap, total_ms, compute_ms))
    }

    /// Synchronized 5-minute `MesoFM v2.5` barrier refresh (`t_barrier_ms`) with strict
    /// `BARRIER_FETCH_TIMEOUT_SEC = 15s` per-symbol timeout: timed-out symbols are marked
    /// `inactive` at `t_barrier_ms` (never substituting stale bars).
    pub async fn refresh_5m_v25_barrier(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
    ) -> Result<(HashMap<String, MesoLivePacket>, MesoV25BarrierSnapshot, f64, f64), String> {
        let v25_bundle = self
            .v25_bundle
            .clone()
            .ok_or_else(|| "CausalMeso5mUpdater initialized without V25Bundle".to_string())?;
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let t_barrier_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        let cutoff_1m_close_ms = t_barrier_ms;

        let last_opens: HashMap<String, i64> = {
            let guard = self.meta_by_sym.lock();
            target_base_syms
                .iter()
                .filter_map(|sym| guard.get(sym)?.last_open_ms.map(|lo| (sym.clone(), lo)))
                .collect()
        };

        // Phase 1: Concurrent 72-symbol barrier fetch with strict 15s timeout (Opus 5.5 Red Line #3)
        let sem = Arc::new(Semaphore::new(MESO_FETCH_CONCURRENCY));
        let mut handles = Vec::with_capacity(target_base_syms.len());
        for sym in target_base_syms {
            if !self.bundle.universe_meta_72.contains_key(sym) {
                continue;
            }
            let start_open = match last_opens.get(sym) {
                Some(&lo) => clamp_backfill_start_ms(lo + ONE_MIN_MS, cutoff_1m_close_ms),
                None => clamp_backfill_start_ms(TS_VAL_END_MS, cutoff_1m_close_ms),
            };
            if start_open > cutoff_1m_close_ms - ONE_MIN_MS {
                continue;
            }
            let updater = self.clone();
            let sem_cl = sem.clone();
            let sym_cl = sym.clone();
            handles.push(tokio::spawn(async move {
                let _permit = sem_cl.acquire_owned().await.ok();
                let res = updater
                    .fetch_delta_1m_barrier(
                        &sym_cl,
                        start_open,
                        cutoff_1m_close_ms,
                        BARRIER_FETCH_TIMEOUT_SEC,
                    )
                    .await;
                (sym_cl, res)
            }));
        }

        let mut deltas: HashMap<String, Raw1mCandles> = HashMap::with_capacity(target_base_syms.len());
        let mut timed_out: HashSet<String> = HashSet::new();
        for h in handles {
            if let Ok((sym, res)) = h.await {
                match res {
                    Ok(delta) => {
                        deltas.insert(sym, delta);
                    }
                    Err(_) => {
                        timed_out.insert(sym);
                    }
                }
            }
        }

        // Phase 2: Streaming 1-symbol-at-a-time extraction + unified LOO xsec10 + atomic snapshot
        let updater_c = self.clone();
        let syms_c = target_base_syms.to_vec();
        let (v2_pkts, v25_snap, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_c.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_c.seed_npz_path).ok()
            } else {
                None
            };
            let seq_l1 = v25_bundle.meso_v25_model.enc_1m.seq_len;
            let seq_l3 = v25_bundle.meso_v25_model.enc_3m.seq_len;
            let seq_l5 = v25_bundle.meso_v25_model.enc_5m.seq_len;
            let seq_l15 = v25_bundle.meso_v25_model.enc_15m.seq_len;

            let mut prepared_active: HashMap<String, PreparedV25BarrierSymbol> =
                HashMap::with_capacity(syms_c.len());
            let mut xsec_by_sym: HashMap<String, SymXsecCausalSeries> =
                HashMap::with_capacity(syms_c.len());
            let mut pure_compute_ms = 0.0f64;

            for sym in &syms_c {
                let Some(meta) = updater_c.bundle.universe_meta_72.get(sym) else {
                    xsec_by_sym.insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    continue;
                };
                if timed_out.contains(sym) {
                    xsec_by_sym.insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    continue;
                }
                let (mut cur, seed_max) = updater_c.load_symbol_seed_and_tail(
                    sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let prev_last_open = cur.open_time_ms.last().copied();
                let prev_len = cur.len();
                if let Some(delta) = deltas.remove(sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                    if cur.open_time_ms.last().copied() != prev_last_open || cur.len() != prev_len {
                        updater_c.save_tail_atomic(sym, &cur, seed_max);
                    }
                }
                updater_c.meta_by_sym.lock().insert(
                    sym.clone(),
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );

                let t_c = Instant::now();
                let extracted = extract_symbol_v25_barrier_features(
                    &cur,
                    sym,
                    meta.bitget_taker_fee_bps_roundtrip,
                    t_barrier_ms,
                    seq_l1,
                    seq_l3,
                    seq_l5,
                    seq_l15,
                );
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                match extracted {
                    Some((prep, xsec_s)) => {
                        prepared_active.insert(sym.clone(), prep);
                        xsec_by_sym.insert(sym.clone(), xsec_s);
                    }
                    None => {
                        xsec_by_sym
                            .insert(sym.clone(), SymXsecCausalSeries::inactive_at(t_barrier_ms));
                    }
                }
            }

            let t_fin = Instant::now();
            let res = finalize_v25_barrier_snapshot(
                &updater_c.bundle.meso_model,
                &v25_bundle.meso_v25_model,
                t_barrier_ms,
                &syms_c,
                &prepared_active,
                &xsec_by_sym,
            );
            pure_compute_ms += t_fin.elapsed().as_secs_f64() * 1000.0;
            res.map(|(v2, v25)| (v2, v25, pure_compute_ms))
        })
        .await
        .map_err(|e| format!("v25 refresh barrier join error: {e}"))??;

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((v2_pkts, v25_snap, total_ms, compute_ms))
    }
}

/// Dynamically computes Binance Futures `/fapi/v1/klines` `limit` parameter from the requested
/// `[cur_open_ms, max_open_ms]` span (`clamp(10, 1500)`), keeping routine 5m refreshes at
/// `limit = 10` (Binance request weight `1` instead of `10` at `limit = 1500`).
#[inline]
pub fn compute_binance_klines_limit(cur_open_ms: i64, max_open_ms: i64) -> i64 {
    (((max_open_ms - cur_open_ms).div_euclid(ONE_MIN_MS)) + 2).clamp(10, 1500)
}

/// Official Binance USD-M Futures `/fapi/v1/klines` request weight schedule:
/// `limit < 100 => 1`, `100..=499 => 2`, `500..=1000 => 5`, `> 1000 => 10`.
#[inline]
pub const fn binance_klines_request_weight(limit: usize) -> u32 {
    if limit < 100 {
        1
    } else if limit < 500 {
        2
    } else if limit <= 1000 {
        5
    } else {
        10
    }
}

/// Resolves the price/volume contract multiplier needed to align Bitget USDT-FUTURES fallback
/// candles with Binance Futures & `seed_npz` scale (e.g. `1000PEPEUSDT` -> `1000.0`,
/// `1000000MOGUSDT` / `1MBABYDOGEUSDT` -> `1_000_000.0`).
#[inline]
pub fn bitget_fallback_contract_multiplier(binance_symbol: &str, bitget_symbol: &str) -> f64 {
    let bn = binance_symbol.trim();
    let bg = bitget_symbol.trim();
    if bg.is_empty() {
        return 1.0;
    }
    if bn == format!("1000{bg}") {
        1000.0
    } else if bn == format!("1000000{bg}") || bn == format!("1M{bg}") {
        1_000_000.0
    } else {
        1.0
    }
}

/// Parses and appends a single Bitget `/api/v2/mix/market/candles` 1m response page into `out`,
/// applying `contract_multiplier` (`price * mult`, `volume / mult`, `taker_buy_base_vol / mult`,
/// while `quote_volume` USDT notional stays invariant) when backing a `1000`-prefixed contract.
pub fn append_bitget_1m_fallback_page(
    body: &Value,
    start_open_ms: i64,
    cutoff_close_ms: i64,
    contract_multiplier: f64,
    out: &mut Raw1mCandles,
) -> Result<(i64, usize), String> {
    if let Some(code) = body.get("code").and_then(Value::as_str) {
        if code != "00000" {
            let msg = body.get("msg").and_then(Value::as_str).unwrap_or("");
            return Err(format!("Bitget API code={code} msg={msg}"));
        }
    }
    let Some(data) = body
        .get("data")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    else {
        return Ok((i64::MAX, 0));
    };
    let mult = if contract_multiplier.is_finite() && contract_multiplier > 0.0 {
        contract_multiplier
    } else {
        1.0
    };
    if out.quote_volume.is_none() {
        out.quote_volume = Some(Vec::new());
    }
    if out.taker_buy_base_vol.is_none() {
        out.taker_buy_base_vol = Some(Vec::new());
    }
    if out.trade_count.is_none() {
        out.trade_count = Some(Vec::new());
    }

    let mut oldest_ts = i64::MAX;
    for item in data {
        let Some(k) = item.as_array() else { continue };
        if k.len() < 7 {
            continue;
        }
        let open_ms = parse_val_i64(&k[0]).unwrap_or(0);
        oldest_ts = oldest_ts.min(open_ms);
        if open_ms < start_open_ms || (open_ms + ONE_MIN_MS) > cutoff_close_ms {
            continue;
        }
        let (Some(raw_o), Some(raw_h), Some(raw_l), Some(raw_c), Some(raw_v), Some(qv)) = (
            parse_val_f64(&k[1]),
            parse_val_f64(&k[2]),
            parse_val_f64(&k[3]),
            parse_val_f64(&k[4]),
            parse_val_f64(&k[5]),
            parse_val_f64(&k[6]),
        ) else {
            continue;
        };
        let (o, h, l, c, v) = if (mult - 1.0).abs() > f64::EPSILON {
            (
                raw_o * mult,
                raw_h * mult,
                raw_l * mult,
                raw_c * mult,
                raw_v / mult,
            )
        } else {
            (raw_o, raw_h, raw_l, raw_c, raw_v)
        };
        let rng = (h - l).max(1e-12);
        let buy_frac = (0.5 + 0.38 * ((c - o) / rng)).clamp(0.0, 1.0);
        out.open_time_ms.push(open_ms);
        out.open.push(o);
        out.high.push(h);
        out.low.push(l);
        out.close.push(c);
        out.volume.push(v);
        out.quote_volume.as_mut().unwrap().push(qv);
        out.taker_buy_base_vol.as_mut().unwrap().push(v * buy_frac);
        out.trade_count.as_mut().unwrap().push(0);
    }
    Ok((oldest_ts, data.len()))
}

fn parse_val_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()))
}

fn parse_val_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
}
