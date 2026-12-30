//! Pure-safe-Rust port of `mesofm_v2_regime_kernel.c` (`compute_regime_features_v2_step3`),
//! plus `prepare_1m_arrays`, `resample_from_1m`, and US Eastern DST `compute_clock_features`.

use crate::math::clamp_d_finite;

pub const ONE_MIN_MS: i64 = 60_000;
pub const FIVE_MIN_MS: i64 = 5 * ONE_MIN_MS;
pub const TS_VAL_END_MS: i64 = 1_790_812_800_000; // 2026-10-01T00:00:00Z
pub const N_REGIME_FEAT_STEP3: usize = 20;

const BLK1: usize = 60;
const BLK5: usize = 24;
const BLK15: usize = 16;

#[derive(Debug, Clone, Default)]
pub struct Raw1mCandles {
    pub open_time_ms: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub quote_volume: Option<Vec<f64>>,
    pub taker_buy_base_vol: Option<Vec<f64>>,
    pub trade_count: Option<Vec<i64>>,
}

impl Raw1mCandles {
    pub fn len(&self) -> usize {
        self.open_time_ms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.open_time_ms.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct PreparedTfBars {
    pub ts: Vec<i64>,
    pub close_ts: Vec<i64>,
    pub o: Vec<f64>,
    pub h: Vec<f64>,
    pub l: Vec<f64>,
    pub c: Vec<f64>,
    pub v: Vec<f64>,
    pub qv: Vec<f64>,
    pub tbv: Vec<f64>,
    pub tcnt: Vec<i64>,
    pub has_exact_cvd: bool,
    pub has_tcnt: bool,
}

/// Pure-Rust `0.0 ULP` mirror of `prepare_1m_arrays_np` in `numpy_models_v2.py`.
pub fn prepare_1m_arrays(raw: &Raw1mCandles, max_ffill_gap_min: i64) -> PreparedTfBars {
    let n0 = raw.open_time_ms.len();
    let mut ts = raw.open_time_ms.clone();
    let mut o = raw.open.clone();
    let mut h = raw.high.clone();
    let mut l = raw.low.clone();
    let mut c = raw.close.clone();
    let mut v = raw.volume.clone();
    let mut qv = match &raw.quote_volume {
        Some(q) => q.clone(),
        None => v.iter().zip(c.iter()).map(|(vi, ci)| vi * ci).collect(),
    };
    let has_exact_cvd = raw.taker_buy_base_vol.is_some();
    let mut tbv = match &raw.taker_buy_base_vol {
        Some(t) => t.clone(),
        None => (0..n0)
            .map(|i| {
                let rng = (h[i] - l[i]).max(1e-8 * c[i].max(1e-8));
                let ratio = if h[i] > l[i] {
                    (0.5 + 0.36 * (c[i] - o[i]) / rng).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                v[i] * ratio
            })
            .collect(),
    };
    let has_tcnt = raw.trade_count.is_some();
    let mut tcnt = match &raw.trade_count {
        Some(tc) => tc.clone(),
        None => vec![0i64; n0],
    };

    if ts.len() > 1 {
        let max_gap_ms = (max_ffill_gap_min + 1) * ONE_MIN_MS;
        let mut total_add = 0usize;
        for i in 0..(ts.len() - 1) {
            let d = ts[i + 1] - ts[i];
            if d > ONE_MIN_MS && d <= max_gap_ms {
                total_add += ((d / ONE_MIN_MS) - 1) as usize;
            }
        }
        if total_add > 0 {
            let n_new = ts.len() + total_add;
            let mut n_ts = Vec::with_capacity(n_new);
            let mut n_o = Vec::with_capacity(n_new);
            let mut n_h = Vec::with_capacity(n_new);
            let mut n_l = Vec::with_capacity(n_new);
            let mut n_c = Vec::with_capacity(n_new);
            let mut n_v = Vec::with_capacity(n_new);
            let mut n_qv = Vec::with_capacity(n_new);
            let mut n_tbv = Vec::with_capacity(n_new);
            let mut n_tc = Vec::with_capacity(n_new);

            for i in 0..ts.len() {
                n_ts.push(ts[i]);
                n_o.push(o[i]);
                n_h.push(h[i]);
                n_l.push(l[i]);
                n_c.push(c[i]);
                n_v.push(v[i]);
                n_qv.push(qv[i]);
                n_tbv.push(tbv[i]);
                n_tc.push(tcnt[i]);

                if i + 1 < ts.len() {
                    let d = ts[i + 1] - ts[i];
                    if d > ONE_MIN_MS && d <= max_gap_ms {
                        let k_add = (d / ONE_MIN_MS) - 1;
                        let pc = c[i];
                        let t0 = ts[i];
                        for step in 1..=k_add {
                            n_ts.push(t0 + step * ONE_MIN_MS);
                            n_o.push(pc);
                            n_h.push(pc);
                            n_l.push(pc);
                            n_c.push(pc);
                            n_v.push(0.0);
                            n_qv.push(0.0);
                            n_tbv.push(0.0);
                            n_tc.push(0);
                        }
                    }
                }
            }
            ts = n_ts;
            o = n_o;
            h = n_h;
            l = n_l;
            c = n_c;
            v = n_v;
            qv = n_qv;
            tbv = n_tbv;
            tcnt = n_tc;
        }
    }

    let close_ts = ts.iter().map(|&t| t + ONE_MIN_MS).collect();
    PreparedTfBars {
        ts,
        close_ts,
        o,
        h,
        l,
        c,
        v,
        qv,
        tbv,
        tcnt,
        has_exact_cvd,
        has_tcnt,
    }
}

/// Pure-Rust mirror of `resample_from_1m_np`: keeps ONLY complete buckets of `tf_min` 1m bars.
pub fn resample_from_1m(bars_1m: &PreparedTfBars, tf_min: i64) -> PreparedTfBars {
    if tf_min == 1 {
        return bars_1m.clone();
    }
    let n = bars_1m.ts.len();
    if n == 0 {
        return bars_1m.clone();
    }
    let tf_ms = tf_min * ONE_MIN_MS;
    let mut r_ts = Vec::new();
    let mut r_close_ts = Vec::new();
    let mut r_o = Vec::new();
    let mut r_h = Vec::new();
    let mut r_l = Vec::new();
    let mut r_c = Vec::new();
    let mut r_v = Vec::new();
    let mut r_qv = Vec::new();
    let mut r_tbv = Vec::new();
    let mut r_tc = Vec::new();

    let mut start = 0usize;
    while start < n {
        let bkt = bars_1m.ts[start].div_euclid(tf_ms) * tf_ms;
        let mut end = start;
        while end + 1 < n && (bars_1m.ts[end + 1].div_euclid(tf_ms) * tf_ms) == bkt {
            end += 1;
        }
        if ((end - start) + 1) as i64 == tf_min {
            r_ts.push(bkt);
            r_close_ts.push(bkt + tf_ms);
            r_o.push(bars_1m.o[start]);
            r_c.push(bars_1m.c[end]);
            let mut mx_h = bars_1m.h[start];
            let mut mn_l = bars_1m.l[start];
            let mut sv = 0.0f64;
            let mut sqv = 0.0f64;
            let mut stbv = 0.0f64;
            let mut stc = 0i64;
            for idx in start..=end {
                if bars_1m.h[idx] > mx_h {
                    mx_h = bars_1m.h[idx];
                }
                if bars_1m.l[idx] < mn_l {
                    mn_l = bars_1m.l[idx];
                }
                sv += bars_1m.v[idx];
                sqv += bars_1m.qv[idx];
                stbv += bars_1m.tbv[idx];
                stc += bars_1m.tcnt[idx];
            }
            r_h.push(mx_h);
            r_l.push(mn_l);
            r_v.push(sv);
            r_qv.push(sqv);
            r_tbv.push(stbv);
            r_tc.push(stc);
        }
        start = end + 1;
    }

    PreparedTfBars {
        ts: r_ts,
        close_ts: r_close_ts,
        o: r_o,
        h: r_h,
        l: r_l,
        c: r_c,
        v: r_v,
        qv: r_qv,
        tbv: r_tbv,
        tcnt: r_tc,
        has_exact_cvd: bars_1m.has_exact_cvd,
        has_tcnt: bars_1m.has_tcnt,
    }
}

/// Exact `America/New_York` UTC offset in seconds (`-18000` EST or `-14400` EDT) for any
/// proleptic UTC epoch second >= 2007-01-01T00:00:00Z (US Energy Policy Act of 2005 DST rules).
///
/// DST starts 2nd Sunday of March at 02:00 EST (07:00 UTC) and ends 1st Sunday of November
/// at 02:00 EDT (06:00 UTC). Matches Python `ZoneInfo("America/New_York")` at every UTC hour.
pub fn america_new_york_utcoffset_sec(utc_epoch_sec: i64) -> i64 {
    // Clamp to [2024-01-01T00:00:00Z .. 2027-12-31T23:00:00Z] when inside the 2024..2028
    // table range of `_get_ny_offset_table()` in `numpy_models_v2.py`, while also supporting 2028+.
    let hour_epoch = utc_epoch_sec.div_euclid(3600) * 3600;
    let days = hour_epoch.div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        year += 1;
    }

    let march_1_days = days_from_civil(year, 3, 1);
    // Day of week with Sunday=0 .. Saturday=6: 1970-01-01 was Thursday (4).
    let march_1_dow = (march_1_days + 4).rem_euclid(7);
    let first_sun_march_day = 1 + (7 - march_1_dow).rem_euclid(7);
    let second_sun_march_day = first_sun_march_day + 7;
    let dst_start_utc = (march_1_days + (second_sun_march_day - 1)) * 86_400 + 7 * 3_600;

    let nov_1_days = days_from_civil(year, 11, 1);
    let nov_1_dow = (nov_1_days + 4).rem_euclid(7);
    let first_sun_nov_day = 1 + (7 - nov_1_dow).rem_euclid(7);
    let dst_end_utc = (nov_1_days + (first_sun_nov_day - 1)) * 86_400 + 6 * 3_600;

    if hour_epoch >= dst_start_utc && hour_epoch < dst_end_utc {
        -14_400 // EDT (UTC-4)
    } else {
        -18_000 // EST (UTC-5)
    }
}

#[inline]
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u32;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Exact mirror of `compute_clock_features_np` in `numpy_models_v2.py` (`[n, 8]` float32).
pub fn compute_clock_features(t_dec_ms: &[i64], fee_rt_bps: f64) -> Vec<[f32; 8]> {
    const BASE_HOUR_2024: i64 = 1_704_067_200 / 3600; // 2024-01-01T00:00:00Z
    const END_HOUR_2028: i64 = 1_830_297_600 / 3600; // 2028-01-01T00:00:00Z

    let mut out = Vec::with_capacity(t_dec_ms.len());
    let fee_norm = (fee_rt_bps / 4.0) as f32;
    let two_pi = 2.0 * std::f64::consts::PI;

    for &t_ms in t_dec_ms {
        let sec = t_ms.div_euclid(1000);
        let utc_min = sec.div_euclid(60).rem_euclid(1440) as f64;
        let utc_dow = (sec.div_euclid(86_400) + 3).rem_euclid(7) as f64;
        let ang_tod = two_pi * (utc_min / 1440.0);
        let ang_dow = two_pi * (utc_dow / 7.0);

        let clamped_hour = sec.div_euclid(3600).clamp(BASE_HOUR_2024, END_HOUR_2028 - 1);
        let ny_offset = america_new_york_utcoffset_sec(clamped_hour * 3600);
        let ny_sec = sec + ny_offset;
        let ny_dow = (ny_sec.div_euclid(86_400) + 3).rem_euclid(7);
        let ny_min = ny_sec.div_euclid(60).rem_euclid(1440);
        let is_weekday = ny_dow < 5;

        out.push([
            ang_tod.sin() as f32,
            ang_tod.cos() as f32,
            ang_dow.sin() as f32,
            ang_dow.cos() as f32,
            if ny_dow >= 5 { 1.0 } else { 0.0 },
            if is_weekday && ny_min > 570 && ny_min <= 960 {
                1.0
            } else {
                0.0
            },
            if is_weekday && ny_min > 570 && ny_min <= 630 {
                1.0
            } else {
                0.0
            },
            fee_norm,
        ]);
    }
    out
}

// ---------------------------------------------------------------------------
// Step 3 Causal 20-Dim Regime Kernel (`compute_regime_features_v2_step3`)
// ---------------------------------------------------------------------------

#[inline]
fn build_blocks_d(arr: &[f64], bsz: usize) -> Vec<f64> {
    let nb = (arr.len() / bsz) + 1;
    let mut blk = vec![0.0f64; nb];
    let full = arr.len() / bsz;
    for b in 0..full {
        let slice = &arr[b * bsz..(b + 1) * bsz];
        let mut s = 0.0f64;
        for &v in slice {
            s += v;
        }
        blk[b] = s;
    }
    blk
}

#[inline]
fn block_sum_d(arr: &[f64], blk: &[f64], s: usize, e: usize, bsz: usize) -> f64 {
    if s > e {
        return 0.0;
    }
    let b_start = s / bsz;
    let b_end = e / bsz;
    let mut total = 0.0f64;
    if b_start == b_end {
        for &v in &arr[s..=e] {
            total += v;
        }
        return total;
    }
    let first_end = (b_start + 1) * bsz - 1;
    for &v in &arr[s..=first_end] {
        total += v;
    }
    for &bv in &blk[(b_start + 1)..b_end] {
        total += bv;
    }
    let last_start = b_end * bsz;
    for &v in &arr[last_start..=e] {
        total += v;
    }
    total
}

#[inline]
fn window_var_d(
    x: &[f64],
    bx: &[f64],
    x2: &[f64],
    bx2: &[f64],
    s: usize,
    e: usize,
    bsz: usize,
) -> f64 {
    if s > e {
        return 0.0;
    }
    let cnt = e - s + 1;
    if cnt < 20 {
        return 0.0;
    }
    let sx = block_sum_d(x, bx, s, e, bsz);
    let sx2 = block_sum_d(x2, bx2, s, e, bsz);
    let inv = 1.0 / (cnt as f64);
    let mean = sx * inv;
    let var = sx2 * inv - mean * mean;
    if var > 0.0 { var } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn weighted_ols_beta_corr(
    wt: &[f64],
    b_wt: &[f64],
    wx: &[f64],
    b_wx: &[f64],
    wy: &[f64],
    b_wy: &[f64],
    wxx: &[f64],
    b_wxx: &[f64],
    wyy: &[f64],
    b_wyy: &[f64],
    wxy: &[f64],
    b_wxy: &[f64],
    s: usize,
    e: usize,
    bsz: usize,
) -> (f64, f64) {
    if s > e {
        return (0.0, 0.0);
    }
    let sw = block_sum_d(wt, b_wt, s, e, bsz);
    if sw < 8.0 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / sw;
    let mx = block_sum_d(wx, b_wx, s, e, bsz) * inv;
    let my = block_sum_d(wy, b_wy, s, e, bsz) * inv;
    let vx = block_sum_d(wxx, b_wxx, s, e, bsz) * inv - mx * mx;
    if vx < 1e-3 {
        return (0.0, 0.0);
    }
    let cov = block_sum_d(wxy, b_wxy, s, e, bsz) * inv - mx * my;
    let beta = clamp_d_finite(cov / vx, -2.5, 2.5);
    let vy = block_sum_d(wyy, b_wyy, s, e, bsz) * inv - my * my;
    let corr = if vy >= 1e-4 {
        clamp_d_finite(cov / (vx * vy).sqrt(), -0.85, 0.85)
    } else {
        0.0
    };
    (beta, corr)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_regime_features_v2_step3(
    h1: &[f64],
    l1: &[f64],
    c1: &[f64],
    v1: &[f64],
    qv1: &[f64],
    o5: &[f64],
    h5: &[f64],
    l5: &[f64],
    c5: &[f64],
    qv5: &[f64],
    c15: &[f64],
    ofi15_bar: &[f32],
    t_dec_ms: &[i64],
    idx_1: &[usize],
    idx_5: &[usize],
    idx_15: &[usize],
    atr15_dec: &[f32],
    fee_rt_bps: f64,
    regime_out: &mut [f32],
) {
    let n1 = c1.len();
    let n5 = c5.len();
    let n15 = c15.len();
    let m = t_dec_ms.len();
    if m == 0 || n1 == 0 || n5 == 0 || n15 == 0 {
        return;
    }
    assert_eq!(regime_out.len(), m * N_REGIME_FEAT_STEP3);

    let nb1 = (n1 / BLK1) + 1;
    let mut r1 = vec![0.0f64; n1];
    let mut r1_sq = vec![0.0f64; n1];
    let mut r5_1m = vec![0.0f64; n1];
    let mut r5_sq = vec![0.0f64; n1];
    let mut r15_1m = vec![0.0f64; n1];
    let mut r15_sq = vec![0.0f64; n1];
    let mut r60_1m = vec![0.0f64; n1];
    let mut r60_sq = vec![0.0f64; n1];
    let mut bpv1 = vec![0.0f64; n1];
    let mut inact1 = vec![0.0f64; n1];

    let mut b_r1 = vec![0.0f64; nb1];
    let b_qv1 = build_blocks_d(qv1, BLK1);

    let half_pi = 0.5 * std::f64::consts::PI;
    for u in 0..n1 {
        let mut ret = 0.0f64;
        if u >= 1 {
            let pc = c1[u - 1];
            let cc = c1[u];
            if pc > 1e-12 && cc > 1e-12 {
                ret = clamp_d_finite(10000.0 * (cc / pc).ln(), -300.0, 300.0);
            }
            bpv1[u] = half_pi * ret.abs() * r1[u - 1].abs();
        }
        r1[u] = ret;
        r1_sq[u] = ret * ret;

        if (u + 1) % BLK1 == 0 {
            let blk_idx = u / BLK1;
            let base = blk_idx * BLK1;
            let mut s = 0.0f64;
            for j in 0..BLK1 {
                s += r1[base + j];
            }
            b_r1[blk_idx] = s;
        }

        let j5 = u.saturating_sub(4);
        let mut s5 = 0.0f64;
        for &rv in &r1[j5..=u] {
            s5 += rv;
        }
        r5_1m[u] = s5;
        r5_sq[u] = s5 * s5;

        let j15 = u.saturating_sub(14);
        let mut s15 = 0.0f64;
        for &rv in &r1[j15..=u] {
            s15 += rv;
        }
        r15_1m[u] = s15;
        r15_sq[u] = s15 * s15;

        let j60 = u.saturating_sub(59);
        let s60 = block_sum_d(&r1, &b_r1, j60, u, BLK1);
        r60_1m[u] = s60;
        r60_sq[u] = s60 * s60;

        let q_st = u.saturating_sub(10079);
        let qv_mean7d = block_sum_d(qv1, &b_qv1, q_st, u, BLK1) / ((u - q_st + 1) as f64);
        let qv_thr = 0.02 * qv_mean7d.max(1e-12);
        inact1[u] = if v1[u] <= 0.0 || h1[u] <= l1[u] || qv1[u] <= qv_thr {
            1.0
        } else {
            0.0
        };
    }

    let b_r1_sq = build_blocks_d(&r1_sq, BLK1);
    let b_r5 = build_blocks_d(&r5_1m, BLK1);
    let b_r5_sq = build_blocks_d(&r5_sq, BLK1);
    let b_r15 = build_blocks_d(&r15_1m, BLK1);
    let b_r15_sq = build_blocks_d(&r15_sq, BLK1);
    let b_r60 = build_blocks_d(&r60_1m, BLK1);
    let b_r60_sq = build_blocks_d(&r60_sq, BLK1);
    let b_bpv1 = build_blocks_d(&bpv1, BLK1);
    let b_inact1 = build_blocks_d(&inact1, BLK1);

    // 5m bar arrays
    let b_qv5 = build_blocks_d(qv5, BLK5);
    let mut wb5 = vec![0.0f64; n5];
    for b in 0..n5 {
        let rng = h5[b] - l5[b];
        let safe_c = c5[b].max(1e-8);
        if rng > 1e-12 * safe_c {
            let body = (c5[b] - o5[b]).abs();
            let wick = (rng - body).max(0.0);
            wb5[b] = clamp_d_finite(wick / body.max(0.20 * rng), 0.0, 4.0);
        }
    }
    let b_wb5 = build_blocks_d(&wb5, BLK5);

    // 15m bar arrays (lag-1 autocorrelation)
    let mut ret15 = vec![0.0f64; n15];
    let mut r15_y = vec![0.0f64; n15];
    let mut r15_xx = vec![0.0f64; n15];
    let mut r15_yy = vec![0.0f64; n15];
    let mut r15_xy = vec![0.0f64; n15];

    for j in 1..n15 {
        let pc = c15[j - 1];
        let cc = c15[j];
        if pc > 1e-12 && cc > 1e-12 {
            ret15[j] = clamp_d_finite(10000.0 * (cc / pc).ln(), -300.0, 300.0);
        }
        if j >= 2 {
            let x = ret15[j];
            let y = ret15[j - 1];
            r15_y[j] = y;
            r15_xx[j] = x * x;
            r15_yy[j] = y * y;
            r15_xy[j] = x * y;
        }
    }
    let b_r15_x = build_blocks_d(&ret15, BLK15);
    let b_r15_y = build_blocks_d(&r15_y, BLK15);
    let b_r15_xx = build_blocks_d(&r15_xx, BLK15);
    let b_r15_yy = build_blocks_d(&r15_yy, BLK15);
    let b_r15_xy = build_blocks_d(&r15_xy, BLK15);

    // Decision-grid causal arrays
    let mut atr_d = vec![0.0f64; m];
    let mut ofi_s = vec![0.0f64; m];
    let mut w_s = vec![0.0f64; m];

    let mut wt15 = vec![0.0f64; m];
    let mut wx15 = vec![0.0f64; m];
    let mut wy15 = vec![0.0f64; m];
    let mut wxx15 = vec![0.0f64; m];
    let mut wyy15 = vec![0.0f64; m];
    let mut wxy15 = vec![0.0f64; m];

    let mut wt60 = vec![0.0f64; m];
    let mut wx60 = vec![0.0f64; m];
    let mut wy60 = vec![0.0f64; m];
    let mut wxx60 = vec![0.0f64; m];
    let mut wyy60 = vec![0.0f64; m];
    let mut wxy60 = vec![0.0f64; m];

    const H15_MS: i64 = 900_000;
    const H60_MS: i64 = 3_600_000;
    const W24H_MS: i64 = 86_400_000;
    const W7D_MS: i64 = 604_800_000;

    for k in 0..m {
        let a_raw = f64::from(atr15_dec[k]);
        atr_d[k] = if a_raw.is_finite() { a_raw.max(0.0) } else { 0.0 };
        let ofi_raw = f64::from(ofi15_bar[idx_15[k]]);
        ofi_s[k] = if ofi_raw.is_finite() { ofi_raw } else { 0.0 };

        let u5 = idx_5[k];
        let q5_st = u5.saturating_sub(2015);
        let qv5_m7d = block_sum_d(qv5, &b_qv5, q5_st, u5, BLK5) / ((u5 - q5_st + 1) as f64);
        w_s[k] = clamp_d_finite(qv5[u5] / qv5_m7d.max(1e-9), 0.0, 5.0);

        let t_now = t_dec_ms[k];
        let c_end = c1[idx_1[k]];

        let min_s15 = k.saturating_sub(3);
        for s_idx in (min_s15..k).rev() {
            if t_now - t_dec_ms[s_idx] == H15_MS {
                let c_st = c1[idx_1[s_idx]];
                if c_st > 1e-12 && c_end > 1e-12 {
                    let atr_norm = atr_d[s_idx].max(2.0);
                    let y = clamp_d_finite((10000.0 * (c_end / c_st).ln()) / atr_norm, -6.0, 6.0);
                    let x = ofi_s[s_idx];
                    let w = w_s[s_idx];
                    wt15[k] = w;
                    wx15[k] = w * x;
                    wy15[k] = w * y;
                    wxx15[k] = w * x * x;
                    wyy15[k] = w * y * y;
                    wxy15[k] = w * x * y;
                }
                break;
            }
        }

        let min_s60 = k.saturating_sub(12);
        for s_idx in (min_s60..k).rev() {
            if t_now - t_dec_ms[s_idx] == H60_MS {
                let c_st = c1[idx_1[s_idx]];
                if c_st > 1e-12 && c_end > 1e-12 {
                    let atr_norm = atr_d[s_idx].max(2.0);
                    let y = clamp_d_finite((10000.0 * (c_end / c_st).ln()) / atr_norm, -6.0, 6.0);
                    let x = ofi_s[s_idx];
                    let w = w_s[s_idx];
                    wt60[k] = w;
                    wx60[k] = w * x;
                    wy60[k] = w * y;
                    wxx60[k] = w * x * x;
                    wyy60[k] = w * y * y;
                    wxy60[k] = w * x * y;
                }
                break;
            }
        }
    }

    let b_atr_d = build_blocks_d(&atr_d, BLK5);
    let b_wt15 = build_blocks_d(&wt15, BLK5);
    let b_wx15 = build_blocks_d(&wx15, BLK5);
    let b_wy15 = build_blocks_d(&wy15, BLK5);
    let b_wxx15 = build_blocks_d(&wxx15, BLK5);
    let b_wyy15 = build_blocks_d(&wyy15, BLK5);
    let b_wxy15 = build_blocks_d(&wxy15, BLK5);

    let b_wt60 = build_blocks_d(&wt60, BLK5);
    let b_wx60 = build_blocks_d(&wx60, BLK5);
    let b_wy60 = build_blocks_d(&wy60, BLK5);
    let b_wxx60 = build_blocks_d(&wxx60, BLK5);
    let b_wyy60 = build_blocks_d(&wyy60, BLK5);
    let b_wxy60 = build_blocks_d(&wxy60, BLK5);

    let eff_fee = fee_rt_bps.max(0.5);
    let ln2 = std::f64::consts::LN_2;

    let mut p15_24h = 0usize;
    let mut p15_7d = 0usize;
    let mut p60_24h = 0usize;
    let mut p60_7d = 0usize;

    for k in 0..m {
        let t_now = t_dec_ms[k];
        let u1 = idx_1[k];
        let u5 = idx_5[k];
        let u15 = idx_15[k];

        let s24_base = u1.saturating_sub(1439);
        let s7d_base = u1.saturating_sub(10079);

        let v1_24 = window_var_d(&r1, &b_r1, &r1_sq, &b_r1_sq, s24_base.max(1), u1, BLK1);
        let v5_24 = window_var_d(&r5_1m, &b_r5, &r5_sq, &b_r5_sq, s24_base.max(5), u1, BLK1);
        let v15_24 = window_var_d(&r15_1m, &b_r15, &r15_sq, &b_r15_sq, s24_base.max(15), u1, BLK1);
        let v60_24 = window_var_d(&r60_1m, &b_r60, &r60_sq, &b_r60_sq, s24_base.max(60), u1, BLK1);

        let vr_5_1_24 = if v1_24 > 1e-4 && u1 >= 30 {
            clamp_d_finite((v5_24 / 5.0) / v1_24, 0.15, 3.50)
        } else {
            1.0
        };
        let vr_15_5_24 = if v5_24 > 5e-4 && u1 >= 60 {
            clamp_d_finite((v15_24 / 3.0) / v5_24, 0.15, 3.50)
        } else {
            1.0
        };
        let vr_60_15_24 = if v15_24 > 1.5e-3 && u1 >= 180 {
            clamp_d_finite((v60_24 / 4.0) / v15_24, 0.15, 3.50)
        } else {
            1.0
        };

        let v1_7d = window_var_d(&r1, &b_r1, &r1_sq, &b_r1_sq, s7d_base.max(1), u1, BLK1);
        let v5_7d = window_var_d(&r5_1m, &b_r5, &r5_sq, &b_r5_sq, s7d_base.max(5), u1, BLK1);
        let v15_7d = window_var_d(&r15_1m, &b_r15, &r15_sq, &b_r15_sq, s7d_base.max(15), u1, BLK1);
        let v60_7d = window_var_d(&r60_1m, &b_r60, &r60_sq, &b_r60_sq, s7d_base.max(60), u1, BLK1);

        let vr_5_1_7d = if v1_7d > 1e-4 && u1 >= 30 {
            clamp_d_finite((v5_7d / 5.0) / v1_7d, 0.15, 3.50)
        } else {
            1.0
        };
        let vr_15_5_7d = if v5_7d > 5e-4 && u1 >= 60 {
            clamp_d_finite((v15_7d / 3.0) / v5_7d, 0.15, 3.50)
        } else {
            1.0
        };
        let vr_60_15_7d = if v15_7d > 1.5e-3 && u1 >= 180 {
            clamp_d_finite((v60_7d / 4.0) / v15_7d, 0.15, 3.50)
        } else {
            1.0
        };

        let mut acf1_15m = 0.0f64;
        let a15_st = u15.saturating_sub(671).max(2);
        if u15 >= a15_st {
            let a15_cnt = u15 - a15_st + 1;
            if a15_cnt >= 24 {
                let inv = 1.0 / (a15_cnt as f64);
                let mx = block_sum_d(&ret15, &b_r15_x, a15_st, u15, BLK15) * inv;
                let my = block_sum_d(&r15_y, &b_r15_y, a15_st, u15, BLK15) * inv;
                let vx = block_sum_d(&r15_xx, &b_r15_xx, a15_st, u15, BLK15) * inv - mx * mx;
                let vy = block_sum_d(&r15_yy, &b_r15_yy, a15_st, u15, BLK15) * inv - my * my;
                if vx > 1e-4 && vy > 1e-4 {
                    let cov = block_sum_d(&r15_xy, &b_r15_xy, a15_st, u15, BLK15) * inv - mx * my;
                    acf1_15m = clamp_d_finite(cov / (vx * vy).sqrt(), -0.85, 0.85);
                }
            }
        }

        while p15_24h <= k && (t_dec_ms[p15_24h] - H15_MS) < (t_now - W24H_MS) {
            p15_24h += 1;
        }
        while p15_7d <= k && (t_dec_ms[p15_7d] - H15_MS) < (t_now - W7D_MS) {
            p15_7d += 1;
        }
        while p60_24h <= k && (t_dec_ms[p60_24h] - H60_MS) < (t_now - W24H_MS) {
            p60_24h += 1;
        }
        while p60_7d <= k && (t_dec_ms[p60_7d] - H60_MS) < (t_now - W7D_MS) {
            p60_7d += 1;
        }

        let (beta15_24, _) = weighted_ols_beta_corr(
            &wt15, &b_wt15, &wx15, &b_wx15, &wy15, &b_wy15, &wxx15, &b_wxx15, &wyy15, &b_wyy15,
            &wxy15, &b_wxy15, p15_24h, k, BLK5,
        );
        let (beta60_24, _) = weighted_ols_beta_corr(
            &wt60, &b_wt60, &wx60, &b_wx60, &wy60, &b_wy60, &wxx60, &b_wxx60, &wyy60, &b_wyy60,
            &wxy60, &b_wxy60, p60_24h, k, BLK5,
        );
        let (beta15_7d, corr15_7d) = weighted_ols_beta_corr(
            &wt15, &b_wt15, &wx15, &b_wx15, &wy15, &b_wy15, &wxx15, &b_wxx15, &wyy15, &b_wyy15,
            &wxy15, &b_wxy15, p15_7d, k, BLK5,
        );
        let (beta60_7d, corr60_7d) = weighted_ols_beta_corr(
            &wt60, &b_wt60, &wx60, &b_wx60, &wy60, &b_wy60, &wxx60, &b_wxx60, &wyy60, &b_wyy60,
            &wxy60, &b_wxy60, p60_7d, k, BLK5,
        );
        let corr_7d = 0.5 * (corr15_7d + corr60_7d);

        let zf_24h = block_sum_d(&inact1, &b_inact1, s24_base, u1, BLK1) / ((u1 - s24_base + 1) as f64);
        let zf_7d = block_sum_d(&inact1, &b_inact1, s7d_base, u1, BLK1) / ((u1 - s7d_base + 1) as f64);

        let j_st = s7d_base.max(1);
        let sum_rv = block_sum_d(&r1_sq, &b_r1_sq, j_st, u1, BLK1);
        let sum_bpv = block_sum_d(&bpv1, &b_bpv1, j_st, u1, BLK1);
        let jump_7d = if sum_rv > 1e-4 {
            clamp_d_finite((sum_rv - sum_bpv) / sum_rv, 0.0, 1.0)
        } else {
            0.0
        };

        let s2h_1m = u1.saturating_sub(119);
        let qv_2h = block_sum_d(qv1, &b_qv1, s2h_1m, u1, BLK1) / ((u1 - s2h_1m + 1) as f64);
        let qv_7d = block_sum_d(qv1, &b_qv1, s7d_base, u1, BLK1) / ((u1 - s7d_base + 1) as f64);
        let rel_act = clamp_d_finite((qv_2h / qv_7d.max(1e-12)).ln_1p() - ln2, -ln2, 3.0);

        let k2h = k.saturating_sub(23);
        let k24h = k.saturating_sub(287);
        let k7d = k.saturating_sub(2015);
        let atr_2h = block_sum_d(&atr_d, &b_atr_d, k2h, k, BLK5) / ((k - k2h + 1) as f64);
        let atr_24h = block_sum_d(&atr_d, &b_atr_d, k24h, k, BLK5) / ((k - k24h + 1) as f64);
        let atr_7d = block_sum_d(&atr_d, &b_atr_d, k7d, k, BLK5) / ((k - k7d + 1) as f64);

        let atr_fee_2h = clamp_d_finite((atr_2h / eff_fee).ln_1p(), 0.0, 5.0);
        let atr_fee_24h_7d = 0.5 * clamp_d_finite((atr_24h / eff_fee).ln_1p(), 0.0, 5.0)
            + 0.5 * clamp_d_finite((atr_7d / eff_fee).ln_1p(), 0.0, 5.0);
        let atr_ratio_2h7d = clamp_d_finite(atr_2h / atr_7d.max(0.5), 0.15, 4.0);

        let u5_24h = u5.saturating_sub(287);
        let wb_24h = block_sum_d(&wb5, &b_wb5, u5_24h, u5, BLK5) / ((u5 - u5_24h + 1) as f64);

        let row = &mut regime_out[k * N_REGIME_FEAT_STEP3..(k + 1) * N_REGIME_FEAT_STEP3];
        row[0] = vr_5_1_24 as f32;
        row[1] = vr_15_5_24 as f32;
        row[2] = vr_60_15_24 as f32;
        row[3] = vr_5_1_7d as f32;
        row[4] = vr_15_5_7d as f32;
        row[5] = vr_60_15_7d as f32;
        row[6] = acf1_15m as f32;
        row[7] = beta15_24 as f32;
        row[8] = beta60_24 as f32;
        row[9] = beta15_7d as f32;
        row[10] = beta60_7d as f32;
        row[11] = corr_7d as f32;
        row[12] = clamp_d_finite(zf_24h, 0.0, 1.0) as f32;
        row[13] = clamp_d_finite(zf_7d, 0.0, 1.0) as f32;
        row[14] = jump_7d as f32;
        row[15] = rel_act as f32;
        row[16] = atr_fee_2h as f32;
        row[17] = atr_fee_24h_7d as f32;
        row[18] = atr_ratio_2h7d as f32;
        row[19] = clamp_d_finite(wb_24h, 0.0, 4.0) as f32;
    }
}
