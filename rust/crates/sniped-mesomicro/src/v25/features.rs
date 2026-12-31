//! Bit-exact pure-Rust port of `MesoFM v2.5` & `Coupling v2.5` feature engineering:
//!   - `rwa_gap8` (DST-aware `America/New_York` 2024..2029, NO NYSE holiday calendar)
//!   - `SymXsecCausalSeries` & `0.0 ULP` Leave-One-Out `xsec10`
//!   - `augment_xsec10` (10D -> 16D)
//!   - `directional_meso_v25_envelopes_and_risk`, `build_micro_prob_features_3`,
//!     `build_entry_film_cond_24`, `sanitize_lc16_zero_group_id_v25`,
//!     `build_lifecycle_lc_clean_16`, `build_meso_v25_envelope_12` (`FEAT_ENV_FLOOR_*`).

use crate::kernels::regime::{america_new_york_utcoffset_sec, PreparedTfBars, ONE_MIN_MS};

use super::{
    Side, V25Error, ENTRY_COND_SCALAR_DIM_V25, FEAT_ENV_FLOOR_MAE_Q80_15M_BPS,
    FEAT_ENV_FLOOR_MAE_Q80_5M_BPS, FEAT_ENV_FLOOR_MFE_Q50_15M_BPS, FEAT_ENV_FLOOR_MFE_Q80_15M_BPS,
    LC_CLEAN_DIM_V25, MESO_ENV_DIM_V25, MICRO_PROB_FEAT_DIM_V25, N_RWA_GAP_V25, N_XSEC_AUG_V25,
    N_XSEC_FEAT_V25,
};

const BASE_HOUR_2024: i64 = 1_704_067_200 / 3600; // 2024-01-01T00:00:00Z
const END_HOUR_2029: i64 = 1_861_920_000 / 3600; // 2029-01-01T00:00:00Z

/// Exact mirror of `get_ny_offset_table_np()` in `mesofm_v2_5_numpy_ref.py:165-178`
/// (statutory EDT `-14400` / EST `-18000` clamped to `[2024-01-01, 2029-01-01)`).
#[inline]
pub fn america_new_york_utcoffset_sec_v25(utc_epoch_sec: i64) -> i64 {
    let clamped_hour = utc_epoch_sec
        .div_euclid(3600)
        .clamp(BASE_HOUR_2024, END_HOUR_2029 - 1);
    america_new_york_utcoffset_sec(clamped_hour * 3600)
}

/// Exact mirror of NumPy `np.sign(x)`: returns `0.0` for `0.0` / `-0.0` (unlike Rust `f32::signum`).
#[inline]
fn np_sign_f32(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Exact mirror of `compute_rwa_session_gap_features_8_np` (`mesofm_v2_5_numpy_ref.py:181-287`).
/// Preserves EDT/EST DST transitions and intentionally includes NO NYSE holiday calendar
/// (`is_weekday = ny_dow < 5`) to match training/inference distribution bit-for-bit.
pub fn compute_rwa_session_gap_features_8(
    t_dec_ms: &[i64],
    idx_1: &[usize],
    bars_1m: &PreparedTfBars,
) -> Result<Vec<[f32; N_RWA_GAP_V25]>, V25Error> {
    let m = t_dec_ms.len();
    if m != idx_1.len() {
        return Err(V25Error::NonFiniteInput(format!(
            "rwa_gap8 length mismatch: t_dec_ms={} vs idx_1={}",
            m,
            idx_1.len()
        )));
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let n1 = bars_1m.c.len();
    if n1 == 0 {
        return Err(V25Error::NonFiniteInput(
            "empty bars_1m in compute_rwa_session_gap_features_8".to_string(),
        ));
    }

    let cts = &bars_1m.close_ts;
    let h1 = &bars_1m.h;
    let l1 = &bars_1m.l;
    let c1 = &bars_1m.c;
    let v1 = &bars_1m.v;

    for k in 0..m {
        let u1 = idx_1[k];
        if u1 >= n1 {
            return Err(V25Error::CausalViolation(format!(
                "idx_1[{k}]={u1} >= n1={n1} in rwa_gap8"
            )));
        }
        if cts[u1] > t_dec_ms[k] {
            return Err(V25Error::CausalViolation(format!(
                "1m bar close_ts={} > t_dec_ms={} in rwa_gap8",
                cts[u1], t_dec_ms[k]
            )));
        }
    }

    let mut csum_live = Vec::with_capacity(n1 + 1);
    let mut csum_tr = Vec::with_capacity(n1 + 1);
    csum_live.push(0.0f64);
    csum_tr.push(0.0f64);

    let mut acc_live = 0.0f64;
    let mut acc_tr = 0.0f64;
    for u in 0..n1 {
        let rng1_bps = (h1[u] - l1[u]) / c1[u].max(1e-12) * 1e4;
        let ret1_abs_bps = if u > 0 {
            (c1[u] - c1[u - 1]).abs() / c1[u - 1].max(1e-12) * 1e4
        } else {
            0.0
        };
        let tr1_bps = rng1_bps.max(ret1_abs_bps);
        let live1 = if v1[u] > 0.0 && rng1_bps >= 0.25 {
            1.0
        } else {
            0.0
        };
        acc_live += live1;
        acc_tr += tr1_bps;
        csum_live.push(acc_live);
        csum_tr.push(acc_tr);
    }

    let t_open_first = cts[0] - ONE_MIN_MS;
    let one_min_f = ONE_MIN_MS as f64;
    let sqrt5 = 5.0f64.sqrt();
    let sqrt15 = 15.0f64.sqrt();
    let tau = std::f64::consts::TAU;

    let mut out = vec![[0.0f32; N_RWA_GAP_V25]; m];
    for k in 0..m {
        let td = t_dec_ms[k];
        let u1 = idx_1[k];

        let sec = td.div_euclid(1000);
        let ny_off = america_new_york_utcoffset_sec_v25(sec);
        let ny_sec = sec + ny_off;
        let ny_dow = (ny_sec.div_euclid(86_400) + 3).rem_euclid(7); // 0=Mon..6=Sun
        let ny_min = ny_sec.div_euclid(60).rem_euclid(1440) as f64;

        let delta_since_open = (ny_min - 570.0).rem_euclid(1440.0);
        let ang = tau * (delta_since_open / 1440.0);
        out[k][0] = ang.sin() as f32;
        out[k][1] = ang.cos() as f32;

        let is_weekday = ny_dow < 5;
        out[k][2] = if is_weekday && (570.0..=960.0).contains(&ny_min) {
            (-(ny_min - 570.0) / 30.0).exp() as f32
        } else {
            0.0
        };
        out[k][3] = if is_weekday && (390.0..570.0).contains(&ny_min) {
            (-(570.0 - ny_min) / 30.0).exp() as f32
        } else {
            0.0
        };

        let e_idx = u1 + 1;
        let s_3h = e_idx.min(cts.partition_point(|&x| x <= td - 180 * ONE_MIN_MS));
        let avail_3h = (((td - t_open_first.max(td - 180 * ONE_MIN_MS)) as f64) / one_min_f)
            .clamp(1.0, 180.0);
        let dead_frac_3h = (1.0 - (csum_live[e_idx] - csum_live[s_3h]) / avail_3h).clamp(0.0, 1.0);

        let s_12h = e_idx.min(cts.partition_point(|&x| x <= td - 720 * ONE_MIN_MS));
        let avail_12h = (((td - t_open_first.max(td - 720 * ONE_MIN_MS)) as f64) / one_min_f)
            .clamp(1.0, 720.0);
        let dead_frac_12h =
            (1.0 - (csum_live[e_idx] - csum_live[s_12h]) / avail_12h).clamp(0.0, 1.0);

        out[k][4] = dead_frac_3h as f32;
        out[k][5] = dead_frac_12h as f32;

        let s_5m = e_idx.min(cts.partition_point(|&x| x <= td - 5 * ONE_MIN_MS));
        let s_15m = e_idx.min(cts.partition_point(|&x| x <= td - 15 * ONE_MIN_MS));
        let s_185m = s_5m.min(cts.partition_point(|&x| x <= td - 185 * ONE_MIN_MS));
        let avail_prev3h = ((((td - 5 * ONE_MIN_MS)
            - t_open_first.max(td - 185 * ONE_MIN_MS)) as f64)
            / one_min_f)
            .clamp(1.0, 180.0);
        let mean_tr1_prev3h = ((csum_tr[s_5m] - csum_tr[s_185m]) / avail_prev3h).max(0.0);
        let dead_atr5_bps = (sqrt5 * mean_tr1_prev3h).max(1.0);
        let dead_atr15_bps = (sqrt15 * mean_tr1_prev3h).max(1.5);

        let p_ref5 = c1[s_5m.saturating_sub(1)].max(1e-12);
        let p_ref15 = c1[s_15m.saturating_sub(1)].max(1e-12);

        let mut hi5 = f64::NEG_INFINITY;
        let mut lo5 = f64::INFINITY;
        let mut hi15 = f64::NEG_INFINITY;
        let mut lo15 = f64::INFINITY;
        for off in -14isize..=0 {
            let cand = ((u1 as isize) + off).max(0) as usize;
            let v5_h = if cand >= s_5m { h1[cand] } else { p_ref5 };
            let v5_l = if cand >= s_5m { l1[cand] } else { p_ref5 };
            hi5 = hi5.max(v5_h);
            lo5 = lo5.min(v5_l);

            let v15_h = if cand >= s_15m { h1[cand] } else { p_ref15 };
            let v15_l = if cand >= s_15m { l1[cand] } else { p_ref15 };
            hi15 = hi15.max(v15_h);
            lo15 = lo15.min(v15_l);
        }

        let ret5 = (c1[u1] - p_ref5).abs() / p_ref5 * 1e4;
        let rng5 = (hi5 - lo5) / p_ref5 * 1e4;
        let cur_5m_shock_bps = ret5.max(rng5);

        let ret15 = (c1[u1] - p_ref15).abs() / p_ref15 * 1e4;
        let rng15 = (hi15 - lo15) / p_ref15 * 1e4;
        let cur_15m_shock_bps = ret15.max(rng15);

        let gap_infl_log = (cur_5m_shock_bps.max(0.25) / dead_atr5_bps)
            .ln()
            .clamp(-3.0, 4.5);
        let dead_to_live =
            (dead_frac_12h * (cur_15m_shock_bps / dead_atr15_bps).ln_1p()).clamp(0.0, 5.0);

        out[k][6] = gap_infl_log as f32;
        out[k][7] = dead_to_live as f32;
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Leave-One-Out Cross-Sectional `xsec10` (0.0 ULP Zero Self-Leakage)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct SymXsecCausalSeries {
    pub t_dec_ms: Vec<i64>,
    pub ret15_z: Vec<f32>,
    pub ret60_z: Vec<f32>,
    pub active_15m: Vec<bool>,
    pub active_60m: Vec<bool>,
    pub w_cont24: Vec<f32>,
    pub w_noncont: Vec<f32>,
    pub w_liq: Vec<f32>,
}

impl SymXsecCausalSeries {
    /// Construct an explicitly inactive single-epoch entry for symbols that timed out (`>15s`)
    /// or missed closing at `t_barrier_ms` (never substitutes stale `t_barrier_ms - 5m` bars).
    pub fn inactive_at(t_barrier_ms: i64) -> Self {
        Self {
            t_dec_ms: vec![t_barrier_ms],
            ret15_z: vec![0.0],
            ret60_z: vec![0.0],
            active_15m: vec![false],
            active_60m: vec![false],
            w_cont24: vec![0.0],
            w_noncont: vec![0.0],
            w_liq: vec![0.0],
        }
    }
}

/// Exact mirror of `compute_symbol_xsec_causal_inputs_np` (`mesofm_v2_5_numpy_ref.py:290-425`).
pub fn compute_symbol_xsec_causal_inputs(
    t_dec_ms: &[i64],
    idx_1: &[usize],
    atr15_bps: &[f32],
    bars_1m: &PreparedTfBars,
) -> Result<SymXsecCausalSeries, V25Error> {
    let m = t_dec_ms.len();
    if m != idx_1.len() || m != atr15_bps.len() {
        return Err(V25Error::NonFiniteInput(
            "mismatched slice lengths in compute_symbol_xsec_causal_inputs".to_string(),
        ));
    }
    if m == 0 {
        return Ok(SymXsecCausalSeries::default());
    }
    let n1 = bars_1m.c.len();
    if n1 == 0 {
        return Err(V25Error::NonFiniteInput(
            "empty bars_1m in compute_symbol_xsec_causal_inputs".to_string(),
        ));
    }

    let cts = &bars_1m.close_ts;
    let h1 = &bars_1m.h;
    let l1 = &bars_1m.l;
    let c1 = &bars_1m.c;
    let v1 = &bars_1m.v;
    let qv1 = &bars_1m.qv;

    for k in 0..m {
        let u1 = idx_1[k];
        if u1 >= n1 || cts[u1] > t_dec_ms[k] {
            return Err(V25Error::CausalViolation(format!(
                "causal violation in xsec inputs at k={k}, idx_1={u1}"
            )));
        }
    }

    let mut csum_live = Vec::with_capacity(n1 + 1);
    let mut csum_qv = Vec::with_capacity(n1 + 1);
    let mut csum_rth_qv = Vec::with_capacity(n1 + 1);
    csum_live.push(0.0f64);
    csum_qv.push(0.0f64);
    csum_rth_qv.push(0.0f64);

    let mut acc_live = 0.0f64;
    let mut acc_qv = 0.0f64;
    let mut acc_rth_qv = 0.0f64;
    for u in 0..n1 {
        let sec1 = cts[u].div_euclid(1000);
        let ny_sec1 = sec1 + america_new_york_utcoffset_sec_v25(sec1);
        let ny_dow1 = (ny_sec1.div_euclid(86_400) + 3).rem_euclid(7);
        let ny_min1 = ny_sec1.div_euclid(60).rem_euclid(1440);
        let in_rth1 = ny_dow1 < 5 && (570..=960).contains(&ny_min1);

        let rng1_bps = (h1[u] - l1[u]) / c1[u].max(1e-12) * 1e4;
        let live1 = if v1[u] > 0.0 && rng1_bps >= 0.25 {
            1.0
        } else {
            0.0
        };
        let q_pos = qv1[u].max(0.0);
        acc_live += live1;
        acc_qv += q_pos;
        if in_rth1 {
            acc_rth_qv += q_pos;
        }
        csum_live.push(acc_live);
        csum_qv.push(acc_qv);
        csum_rth_qv.push(acc_rth_qv);
    }

    let t_open_first = cts[0] - ONE_MIN_MS;
    let one_min_f = ONE_MIN_MS as f64;

    let mut ret15_z = Vec::with_capacity(m);
    let mut ret60_z = Vec::with_capacity(m);
    let mut active_15m = Vec::with_capacity(m);
    let mut active_60m = Vec::with_capacity(m);
    let mut w_cont24 = Vec::with_capacity(m);
    let mut w_noncont = Vec::with_capacity(m);
    let mut w_liq = Vec::with_capacity(m);

    for k in 0..m {
        let td = t_dec_ms[k];
        let u1 = idx_1[k];
        let atr = f64::from(atr15_bps[k]).max(3.0);
        let e_idx = u1 + 1;

        let s_15m = e_idx.min(cts.partition_point(|&x| x <= td - 15 * ONE_MIN_MS));
        let s_60m = e_idx.min(cts.partition_point(|&x| x <= td - 60 * ONE_MIN_MS));
        let s_7d = e_idx.min(cts.partition_point(|&x| x <= td - 10_080 * ONE_MIN_MS));

        let p0 = c1[u1].max(1e-12);
        let p15 = c1[s_15m.saturating_sub(1)].max(1e-12);
        let p60 = c1[s_60m.saturating_sub(1)].max(1e-12);

        let past15_bps = (p0 - p15) / p15 * 1e4;
        let past60_bps = (p0 - p60) / p60 * 1e4;
        ret15_z.push((past15_bps / atr).clamp(-8.0, 8.0) as f32);
        ret60_z.push((past60_bps / (2.0 * atr)).clamp(-8.0, 8.0) as f32);

        let live_15m = csum_live[e_idx] - csum_live[s_15m];
        let qv_15m = csum_qv[e_idx] - csum_qv[s_15m];
        active_15m.push(live_15m >= 1.0 && qv_15m > 0.0);

        let live_60m = csum_live[e_idx] - csum_live[s_60m];
        let qv_60m = csum_qv[e_idx] - csum_qv[s_60m];
        active_60m.push(live_60m >= 1.0 && qv_60m > 0.0);

        let avail_7d = (((td - t_open_first.max(td - 10_080 * ONE_MIN_MS)) as f64) / one_min_f)
            .clamp(60.0, 10_080.0);
        let duty_7d = ((csum_live[e_idx] - csum_live[s_7d]) / avail_7d).clamp(0.0, 1.0);
        let tot_qv_7d = (csum_qv[e_idx] - csum_qv[s_7d]).max(0.0);
        let rth_qv_7d = (csum_rth_qv[e_idx] - csum_rth_qv[s_7d]).max(0.0);
        let rth_share = rth_qv_7d / tot_qv_7d.max(1e-9);

        let wc24 = (((duty_7d - 0.94) / 0.05).clamp(0.0, 1.0)
            * (1.0 - ((rth_share - 0.42) / 0.15).clamp(0.0, 1.0))) as f32;
        let wnc = 1.0f32 - wc24;
        let wl = ((tot_qv_7d * 1e-6).powf(0.75)).max(1e-4) as f32;

        w_cont24.push(wc24);
        w_noncont.push(wnc);
        w_liq.push(wl);
    }

    Ok(SymXsecCausalSeries {
        t_dec_ms: t_dec_ms.to_vec(),
        ret15_z,
        ret60_z,
        active_15m,
        active_60m,
        w_cont24,
        w_noncont,
        w_liq,
    })
}

fn loo_weighted_mean_row(vals: &[f32], weights: &[f32], min_w: f64, out: &mut [f32]) {
    let s = vals.len();
    if s <= 1 {
        out.fill(0.0);
        return;
    }
    let mut w = vec![0.0f64; s];
    let mut wv = vec![0.0f64; s];
    for i in 0..s {
        if vals[i].is_finite() && weights[i].is_finite() && weights[i] > 0.0 {
            let wi = f64::from(weights[i]);
            w[i] = wi;
            wv[i] = wi * f64::from(vals[i]);
        }
    }

    let mut w_pref = vec![0.0f64; s];
    let mut wv_pref = vec![0.0f64; s];
    for i in 1..s {
        w_pref[i] = w_pref[i - 1] + w[i - 1];
        wv_pref[i] = wv_pref[i - 1] + wv[i - 1];
    }

    let mut w_suff = vec![0.0f64; s];
    let mut wv_suff = vec![0.0f64; s];
    for i in (0..s - 1).rev() {
        w_suff[i] = w_suff[i + 1] + w[i + 1];
        wv_suff[i] = wv_suff[i + 1] + wv[i + 1];
    }

    for i in 0..s {
        let w_loo = w_pref[i] + w_suff[i];
        let wv_loo = wv_pref[i] + wv_suff[i];
        out[i] = if w_loo >= min_w {
            (wv_loo / w_loo.max(min_w)) as f32
        } else {
            0.0
        };
    }
}

fn loo_median_and_iqr_row(
    vals: &[f32],
    active: &[bool],
    loo_med_out: &mut [f32],
    loo_iqr_out: &mut [f32],
) {
    let s = vals.len();
    if s <= 2 {
        loo_med_out.fill(0.0);
        loo_iqr_out.fill(0.0);
        return;
    }

    let mut act = vec![false; s];
    let mut v_inf = vec![f64::INFINITY; s];
    let mut k_tot = 0usize;
    for i in 0..s {
        if active[i] && vals[i].is_finite() {
            act[i] = true;
            v_inf[i] = f64::from(vals[i]);
            k_tot += 1;
        }
    }

    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| v_inf[a].total_cmp(&v_inf[b]));

    let mut v_safe = vec![0.0f64; s];
    let mut rank_of_sym = vec![0usize; s];
    for (r, &sym_i) in order.iter().enumerate() {
        let v = v_inf[sym_i];
        v_safe[r] = if v.is_finite() { v } else { 0.0 };
        rank_of_sym[sym_i] = r;
    }

    for i in 0..s {
        let m_peers = k_tot - usize::from(act[i]);
        let rank_i = rank_of_sym[i];
        let eval_q = |q: f64| -> f64 {
            let pos = q * (m_peers.saturating_sub(1) as f64);
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let frac = pos - (lo as f64);
            let lo_orig = (lo + usize::from(lo >= rank_i)).min(s - 1);
            let hi_orig = (hi + usize::from(hi >= rank_i)).min(s - 1);
            v_safe[lo_orig] + frac * (v_safe[hi_orig] - v_safe[lo_orig])
        };

        let q25 = eval_q(0.25);
        let q50 = eval_q(0.50);
        let q75 = eval_q(0.75);

        loo_med_out[i] = if m_peers >= 2 { q50 as f32 } else { 0.0 };
        loo_iqr_out[i] = if m_peers >= 3 {
            (q75 - q25).clamp(0.0, 8.0) as f32
        } else {
            0.0
        };
    }
}

/// Exact `0.0 ULP` mirror of `compute_loo_cross_sectional_features_10_np`
/// (`mesofm_v2_5_numpy_ref.py:497-577`). Zero `symbol_id`, zero `asset_group_id`.
pub fn compute_loo_cross_sectional_features_10(
    t_grid_ms: &[i64],
    sym_inputs: &[SymXsecCausalSeries],
) -> Vec<Vec<[f32; N_XSEC_FEAT_V25]>> {
    let t_len = t_grid_ms.len();
    let s_len = sym_inputs.len();
    if s_len == 0 {
        return Vec::new();
    }
    if t_len == 0 {
        return sym_inputs
            .iter()
            .map(|inp| vec![[0.0f32; N_XSEC_FEAT_V25]; inp.t_dec_ms.len()])
            .collect();
    }

    let mut ret15_mat = vec![0.0f32; t_len * s_len];
    let mut ret60_mat = vec![0.0f32; t_len * s_len];
    let mut act15_mat = vec![false; t_len * s_len];
    let mut act60_mat = vec![false; t_len * s_len];
    let mut wc24_mat = vec![0.0f32; t_len * s_len];
    let mut wnc_mat = vec![0.0f32; t_len * s_len];
    let mut wliq_mat = vec![0.0f32; t_len * s_len];

    let mut pos_by_sym: Vec<Vec<Option<usize>>> = Vec::with_capacity(s_len);
    for (si, inp) in sym_inputs.iter().enumerate() {
        let mut positions = Vec::with_capacity(inp.t_dec_ms.len());
        for (k, &td) in inp.t_dec_ms.iter().enumerate() {
            let pos = t_grid_ms.partition_point(|&x| x < td);
            if pos < t_len && t_grid_ms[pos] == td {
                let idx = pos * s_len + si;
                ret15_mat[idx] = inp.ret15_z[k];
                ret60_mat[idx] = inp.ret60_z[k];
                act15_mat[idx] = inp.active_15m[k];
                act60_mat[idx] = inp.active_60m[k];
                wc24_mat[idx] = inp.w_cont24[k];
                wnc_mat[idx] = inp.w_noncont[k];
                wliq_mat[idx] = inp.w_liq[k];
                positions.push(Some(pos));
            } else {
                positions.push(None);
            }
        }
        pos_by_sym.push(positions);
    }

    let mut grid_out = vec![[0.0f32; N_XSEC_FEAT_V25]; t_len * s_len];

    let mut sgn15 = vec![0.0f32; s_len];
    let mut sgn60 = vec![0.0f32; s_len];
    let mut w_all15 = vec![0.0f32; s_len];
    let mut w_all60 = vec![0.0f32; s_len];
    let mut w_c24_15 = vec![0.0f32; s_len];
    let mut w_nc_15 = vec![0.0f32; s_len];
    let mut w_lead_c24_15 = vec![0.0f32; s_len];
    let mut w_lead_c24_60 = vec![0.0f32; s_len];
    let mut w_lead_nc_15 = vec![0.0f32; s_len];
    let mut w_lead_nc_60 = vec![0.0f32; s_len];

    let mut c0 = vec![0.0f32; s_len];
    let mut c1 = vec![0.0f32; s_len];
    let mut c2 = vec![0.0f32; s_len];
    let mut c3 = vec![0.0f32; s_len];
    let mut c4 = vec![0.0f32; s_len];
    let mut c5 = vec![0.0f32; s_len];
    let mut c6 = vec![0.0f32; s_len];
    let mut c7 = vec![0.0f32; s_len];
    let mut loo_med15 = vec![0.0f32; s_len];
    let mut c8 = vec![0.0f32; s_len];

    for t in 0..t_len {
        let base = t * s_len;
        let r15 = &ret15_mat[base..base + s_len];
        let r60 = &ret60_mat[base..base + s_len];
        let a15 = &act15_mat[base..base + s_len];
        let a60 = &act60_mat[base..base + s_len];
        let wc24 = &wc24_mat[base..base + s_len];
        let wnc = &wnc_mat[base..base + s_len];
        let wliq = &wliq_mat[base..base + s_len];

        let mut act15_sum = 0usize;
        for si in 0..s_len {
            sgn15[si] = np_sign_f32(r15[si]);
            sgn60[si] = np_sign_f32(r60[si]);
            if a15[si] {
                act15_sum += 1;
                w_all15[si] = 1.0;
                w_c24_15[si] = wc24[si];
                w_nc_15[si] = wnc[si];
                w_lead_c24_15[si] = wc24[si] * wliq[si];
                w_lead_nc_15[si] = wnc[si] * wliq[si];
            } else {
                w_all15[si] = 0.0;
                w_c24_15[si] = 0.0;
                w_nc_15[si] = 0.0;
                w_lead_c24_15[si] = 0.0;
                w_lead_nc_15[si] = 0.0;
            }
            if a60[si] {
                w_all60[si] = 1.0;
                w_lead_c24_60[si] = wc24[si] * wliq[si];
                w_lead_nc_60[si] = wnc[si] * wliq[si];
            } else {
                w_all60[si] = 0.0;
                w_lead_c24_60[si] = 0.0;
                w_lead_nc_60[si] = 0.0;
            }
        }

        loo_weighted_mean_row(&sgn15, &w_all15, 1.0, &mut c0);
        loo_weighted_mean_row(&sgn15, &w_c24_15, 0.5, &mut c1);
        loo_weighted_mean_row(&sgn15, &w_nc_15, 0.5, &mut c2);
        loo_weighted_mean_row(&sgn60, &w_all60, 1.0, &mut c3);

        loo_weighted_mean_row(r15, &w_lead_c24_15, 1e-4, &mut c4);
        loo_weighted_mean_row(r60, &w_lead_c24_60, 1e-4, &mut c5);
        loo_weighted_mean_row(r15, &w_lead_nc_15, 1e-4, &mut c6);
        loo_weighted_mean_row(r60, &w_lead_nc_60, 1e-4, &mut c7);

        loo_median_and_iqr_row(r15, a15, &mut loo_med15, &mut c8);

        for si in 0..s_len {
            let peer_cnt15 = act15_sum - usize::from(a15[si]);
            let c9 = if a15[si] && peer_cnt15 >= 2 {
                (r15[si] - loo_med15[si]).clamp(-8.0, 8.0)
            } else {
                0.0
            };
            grid_out[base + si] = [
                c0[si],
                c1[si],
                c2[si],
                c3[si],
                c4[si].clamp(-8.0, 8.0),
                c5[si].clamp(-8.0, 8.0),
                c6[si].clamp(-8.0, 8.0),
                c7[si].clamp(-8.0, 8.0),
                c8[si],
                c9,
            ];
        }
    }

    let mut per_sym_out = Vec::with_capacity(s_len);
    for (si, positions) in pos_by_sym.iter().enumerate() {
        let mut sym_arr = vec![[0.0f32; N_XSEC_FEAT_V25]; positions.len()];
        for (k, &pos_opt) in positions.iter().enumerate() {
            if let Some(pos) = pos_opt {
                sym_arr[k] = grid_out[pos * s_len + si];
            }
        }
        per_sym_out.push(sym_arr);
    }
    per_sym_out
}

/// Exact mirror of `augment_xsec10_np` (`mesofm_v2_5_numpy_ref.py:139-157`).
#[inline]
pub fn augment_xsec10(
    x_xsec_raw_clipped: &[f32; N_XSEC_FEAT_V25],
    nxsec: &[f32; N_XSEC_FEAT_V25],
) -> [f32; N_XSEC_AUG_V25] {
    let mut out = [0.0f32; N_XSEC_AUG_V25];
    out[0..10].copy_from_slice(nxsec);
    out[10] = x_xsec_raw_clipped[0].abs();
    out[11] = x_xsec_raw_clipped[1].abs();
    out[12] = x_xsec_raw_clipped[2].abs();
    out[13] = x_xsec_raw_clipped[3].abs();
    out[14] = x_xsec_raw_clipped[1] * x_xsec_raw_clipped[2];
    out[15] = (x_xsec_raw_clipped[9].abs() * 0.5f32).clamp(0.0, 4.0);
    out
}

// ---------------------------------------------------------------------------
// Coupling v2.5 Feature Builders (Explicit `.is_finite()` Guards + Zero Static ID)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct DirectionalMesoV25Risk {
    pub mfe_q50_5m: f32,
    pub mfe_q50_15m: f32,
    pub mfe_q80_15m: f32,
    pub mae_q80_5m: f32,
    pub mae_q80_15m: f32,
    pub p_liq_dir: f32,
    pub p_tox_dir: f32,
}

pub fn directional_meso_v25_envelopes_and_risk(
    up_q50: &[f32; 4],
    up_q80: &[f32; 4],
    dn_q50: &[f32; 4],
    dn_q80: &[f32; 4],
    p_liq50_1h: &[f32; 2],
    p_tox: &[f32; 2],
    side: Side,
) -> Result<DirectionalMesoV25Risk, V25Error> {
    for (name, arr) in [
        ("up_q50", up_q50),
        ("up_q80", up_q80),
        ("dn_q50", dn_q50),
        ("dn_q80", dn_q80),
    ] {
        if arr.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(V25Error::NonFiniteInput(format!(
                "invalid or non-finite quantile envelope '{name}'"
            )));
        }
    }
    for (name, arr) in [("p_liq50_1h", p_liq50_1h), ("p_tox", p_tox)] {
        if arr.iter().any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
            return Err(V25Error::NonFiniteInput(format!(
                "invalid or non-finite risk probability '{name}'"
            )));
        }
    }

    Ok(if side.is_long() {
        DirectionalMesoV25Risk {
            mfe_q50_5m: up_q50[0],
            mfe_q50_15m: up_q50[1],
            mfe_q80_15m: up_q80[1],
            mae_q80_5m: dn_q80[0],
            mae_q80_15m: dn_q80[1],
            p_liq_dir: p_liq50_1h[0],
            p_tox_dir: p_tox[1],
        }
    } else {
        DirectionalMesoV25Risk {
            mfe_q50_5m: dn_q50[0],
            mfe_q50_15m: dn_q50[1],
            mfe_q80_15m: dn_q80[1],
            mae_q80_5m: up_q80[0],
            mae_q80_15m: up_q80[1],
            p_liq_dir: p_liq50_1h[1],
            p_tox_dir: p_tox[0],
        }
    })
}

pub fn build_micro_prob_features_3(
    probs: &[f32; 3],
    side: Side,
) -> Result<[f32; MICRO_PROB_FEAT_DIM_V25], V25Error> {
    if probs.iter().any(|v| !v.is_finite()) {
        return Err(V25Error::NonFiniteInput(
            "non-finite probs in build_micro_prob_features_3".to_string(),
        ));
    }
    let sd = side.sign_f32();
    let m_edge = (sd * (probs[1] - probs[2])).clamp(-1.0, 1.0);
    let p_hold = probs[0].clamp(0.0, 1.0);
    let p_dir = if side.is_long() { probs[1] } else { probs[2] };
    let p_exc = (p_dir - 0.20f32).clamp(-0.20, 0.80);
    Ok([m_edge, p_hold, p_exc])
}

#[allow(clippy::too_many_arguments)]
pub fn build_entry_film_cond_24(
    z_edge_h: &[f32; 4],
    up_q50: &[f32; 4],
    up_q80: &[f32; 4],
    dn_q50: &[f32; 4],
    dn_q80: &[f32; 4],
    xsec10: &[f32; N_XSEC_FEAT_V25],
    rwa_gap8: &[f32; N_RWA_GAP_V25],
    p_whipsaw: f32,
    p_liq50_1h: &[f32; 2],
    p_tox: &[f32; 2],
    fee_bp: f64,
    spread_bp: f64,
    side: Side,
) -> Result<[f32; ENTRY_COND_SCALAR_DIM_V25], V25Error> {
    if z_edge_h.iter().any(|v| !v.is_finite())
        || xsec10.iter().any(|v| !v.is_finite())
        || rwa_gap8.iter().any(|v| !v.is_finite())
        || !p_whipsaw.is_finite()
        || !fee_bp.is_finite()
        || !spread_bp.is_finite()
    {
        return Err(V25Error::NonFiniteInput(
            "non-finite input in build_entry_film_cond_24".to_string(),
        ));
    }

    let env = directional_meso_v25_envelopes_and_risk(
        up_q50, up_q80, dn_q50, dn_q80, p_liq50_1h, p_tox, side,
    )?;
    let sd = side.sign_f32();
    let rt_fee = 2.0f32 * (fee_bp as f32);
    let sp_c = (spread_bp as f32).clamp(0.0, 12.5);

    let sz_5 = (sd * z_edge_h[0] * 5.0).clamp(-4.0, 4.0);
    let sz_15 = (sd * z_edge_h[1] * 5.0).clamp(-4.0, 4.0);
    let sz_30 = (sd * z_edge_h[2] * 5.0).clamp(-4.0, 4.0);
    let sz_60 = (sd * z_edge_h[3] * 5.0).clamp(-4.0, 4.0);
    let abs_z30 = (z_edge_h[2].abs() * 5.0).clamp(0.0, 4.0);
    let abs_z60 = (z_edge_h[3].abs() * 5.0).clamp(0.0, 4.0);
    let div_5_60 = (sz_5 - sz_60).clamp(-4.0, 4.0);
    let exh_coll = (abs_z60 * (-sz_5 + 0.35 * abs_z60).max(0.0)).clamp(0.0, 4.0);

    let b_all = xsec10[0];
    let b_c24 = xsec10[1];
    let b_nc = xsec10[2];
    let pol60 = xsec10[3];
    let same_dir_sec = (sd * b_c24).max(sd * b_nc);
    let other_dir_sec = (sd * b_c24).min(sd * b_nc);
    let macro_res = (sd * b_all).min(other_dir_sec).clamp(-1.0, 1.0);
    let iso_pol = (b_c24.abs().max(b_nc.abs()) - (b_c24 * b_nc).max(0.0)).clamp(0.0, 1.5);
    let chase_iso =
        ((same_dir_sec - 0.50).max(0.0) / 0.35 * (0.45 - other_dir_sec).clamp(0.0, 1.25))
            .clamp(0.0, 2.0);
    let s_b_all = (sd * b_all).clamp(-1.0, 1.0);
    let s_pol60 = (sd * pol60).clamp(-1.0, 1.0);
    let s_rel15 = (sd * xsec10[9] * 0.5).clamp(-3.0, 3.0);
    let disp15 = (xsec10[8] * 0.5).clamp(0.0, 3.0);
    let s_lead60 = (0.25 * sd * (xsec10[5] + xsec10[7])).clamp(-3.0, 3.0);

    let pw_n = (p_whipsaw / 0.04).clamp(0.0, 4.0);
    let pl_n = (env.p_liq_dir / 0.15).clamp(0.0, 4.0);
    let pt_n = (env.p_tox_dir / 0.25).clamp(0.0, 4.0);
    let rth_haz = (rwa_gap8[5] * (rwa_gap8[2] + rwa_gap8[3]) + 0.6 * rwa_gap8[7]).clamp(0.0, 4.0);

    let env_rr = ((env.mfe_q50_15m + 2.0) / (0.65 * env.mae_q80_15m + 2.0))
        .ln()
        .clamp(-2.0, 2.0);
    let net_room = ((env.mfe_q50_15m - 2.0 * (rt_fee + 0.5 * sp_c)) / 25.0).clamp(-2.0, 3.0);
    let fee_n = (rt_fee / 4.0).clamp(0.0, 2.5);
    let sp_n = (sp_c / 5.0).clamp(0.0, 2.5);

    Ok([
        sz_5, sz_15, sz_30, sz_60, abs_z30, abs_z60, div_5_60, exh_coll, s_b_all, s_pol60,
        macro_res, iso_pol, chase_iso, s_rel15, disp15, s_lead60, pw_n, pl_n, pt_n, rth_haz,
        env_rr, net_room, fee_n, sp_n,
    ])
}

/// Hard-zero legacy static group one-hot channels `[10, 11, 12]` unconditionally.
#[inline]
pub fn sanitize_lc16_zero_group_id_v25(lc16: &[f32; LC_CLEAN_DIM_V25]) -> [f32; LC_CLEAN_DIM_V25] {
    let mut out = *lc16;
    out[10] = 0.0;
    out[11] = 0.0;
    out[12] = 0.0;
    out
}

/// Exact mirror of `build_lifecycle_lc_clean_16_np` (`coupling_v2_5_numpy_ref.py:546-592`).
#[allow(clippy::too_many_arguments)]
pub fn build_lifecycle_lc_clean_16(
    side: Side,
    net_ret_bp: f64,
    mfe_net_bp: f64,
    mae_net_bp: f64,
    hold_sec: f64,
    max_hold_sec: f64,
    fee_bp: f64,
    curr_spread_bp: f64,
    entry_spread_bp: f64,
    stacks: usize,
) -> Result<[f32; LC_CLEAN_DIM_V25], V25Error> {
    if !(net_ret_bp.is_finite()
        && mfe_net_bp.is_finite()
        && mae_net_bp.is_finite()
        && hold_sec.is_finite()
        && max_hold_sec.is_finite()
        && fee_bp.is_finite()
        && curr_spread_bp.is_finite()
        && entry_spread_bp.is_finite())
    {
        return Err(V25Error::NonFiniteInput(
            "non-finite input in build_lifecycle_lc_clean_16".to_string(),
        ));
    }

    let u_roe_bp = net_ret_bp + fee_bp;
    let mfe_n = 0.0f64.max(mfe_net_bp).max(net_ret_bp);
    let mae_n = 0.0f64.min(mae_net_bp).min(net_ret_bp);
    let gb_bp = (mfe_n - net_ret_bp).max(0.0);
    let mh = max_hold_sec.max(60.0);
    let hs = hold_sec.max(0.0);

    let mut out = [0.0f32; LC_CLEAN_DIM_V25];
    out[0] = side.sign_f32();
    out[1] = (u_roe_bp / 100.0).clamp(-2.0, 6.0) as f32;
    out[2] = (mfe_n / 100.0).clamp(0.0, 6.0) as f32;
    out[3] = (mae_n / 100.0).clamp(-2.0, 0.0) as f32;
    out[4] = (gb_bp / 100.0).clamp(0.0, 4.0) as f32;
    out[5] = ((mh - hs) / mh).clamp(0.0, 1.0) as f32;
    out[6] = ((stacks as f64) / 5.0).clamp(0.2, 1.0) as f32;
    out[7] = ((2.0 * fee_bp) / 4.0).clamp(0.0, 2.5) as f32;
    out[8] = (curr_spread_bp / 5.0).clamp(0.0, 2.5) as f32;
    out[9] = (entry_spread_bp / 5.0).clamp(0.0, 2.5) as f32;
    // Channels [10, 11, 12] strictly 0.0 (zero static asset_group_id)
    out[13] = (hs.ln_1p() / (1800.0f64).ln_1p()).clamp(0.0, 1.2) as f32;
    out[14] = (gb_bp / mfe_n.max(8.0)).clamp(0.0, 1.5) as f32;
    out[15] = (net_ret_bp / 100.0).clamp(-2.0, 6.0) as f32;
    Ok(out)
}

/// Exact mirror of `build_meso_v25_envelope_12_np` (`coupling_v2_5_numpy_ref.py:595-677`).
/// Explicitly uses `FEAT_ENV_FLOOR_*` (`4/6/4/6`) and checks `.is_finite()` before clamping.
#[allow(clippy::too_many_arguments)]
pub fn build_meso_v25_envelope_12(
    side: Side,
    net_ret_bp: f64,
    mfe_net_bp: f64,
    mfe_gross_bp: f64,
    mae_net_bp: f64,
    fee_bp: f64,
    curr_spread_bp: f64,
    z_edge_h: &[f32; 4],
    up_q50: &[f32; 4],
    up_q80: &[f32; 4],
    dn_q50: &[f32; 4],
    dn_q80: &[f32; 4],
    p_tox: &[f32; 2],
    p_whipsaw: f32,
    xsec10: &[f32; N_XSEC_FEAT_V25],
    rwa_gap8: &[f32; N_RWA_GAP_V25],
) -> Result<[f32; MESO_ENV_DIM_V25], V25Error> {
    if !(net_ret_bp.is_finite()
        && mfe_net_bp.is_finite()
        && mfe_gross_bp.is_finite()
        && mae_net_bp.is_finite()
        && fee_bp.is_finite()
        && curr_spread_bp.is_finite()
        && p_whipsaw.is_finite())
        || z_edge_h.iter().any(|v| !v.is_finite())
        || p_tox.iter().any(|v| !v.is_finite())
        || xsec10.iter().any(|v| !v.is_finite())
        || rwa_gap8.iter().any(|v| !v.is_finite())
    {
        return Err(V25Error::NonFiniteInput(
            "non-finite input in build_meso_v25_envelope_12".to_string(),
        ));
    }

    let sd = side.sign_f64();
    let is_long = side.is_long();
    let u_roe_bp = net_ret_bp + fee_bp;

    let raw_mfe_q50_15m = f64::from(if is_long { up_q50[1] } else { dn_q50[1] });
    let raw_mfe_q80_15m = f64::from(if is_long { up_q80[1] } else { dn_q80[1] });
    let raw_mae_q80_5m = f64::from(if is_long { dn_q80[0] } else { up_q80[0] });
    let raw_mae_q80_15m = f64::from(if is_long { dn_q80[1] } else { up_q80[1] });
    if !(raw_mfe_q50_15m.is_finite()
        && raw_mfe_q80_15m.is_finite()
        && raw_mae_q80_5m.is_finite()
        && raw_mae_q80_15m.is_finite())
    {
        return Err(V25Error::NonFiniteInput(
            "non-finite MesoFM v2.5 quantile envelope in build_meso_v25_envelope_12".to_string(),
        ));
    }

    let mfe_q50_15m = raw_mfe_q50_15m.max(FEAT_ENV_FLOOR_MFE_Q50_15M_BPS);
    let mfe_q80_15m = raw_mfe_q80_15m.max(FEAT_ENV_FLOOR_MFE_Q80_15M_BPS);
    let mae_q80_5m = raw_mae_q80_5m.max(FEAT_ENV_FLOOR_MAE_Q80_5M_BPS);
    let mae_q80_15m = raw_mae_q80_15m.max(FEAT_ENV_FLOOR_MAE_Q80_15M_BPS);
    let p_tox_dir = f64::from(if is_long { p_tox[1] } else { p_tox[0] });

    let mfe_n = 0.0f64.max(mfe_net_bp).max(net_ret_bp);
    let mfe_g = 0.0f64.max(mfe_gross_bp).max(u_roe_bp + fee_bp);
    let abs_mae = 0.0f64.min(mae_net_bp).min(net_ret_bp).abs();
    let cur_adv = (-net_ret_bp).max(0.0);
    let gb_bp = (mfe_n - net_ret_bp).max(0.0);

    let b_c24 = f64::from(xsec10[1]);
    let b_nc = f64::from(xsec10[2]);
    let iso_pol = (b_c24.abs().max(b_nc.abs()) - (b_c24 * b_nc).max(0.0)).max(0.0);
    let rth_gap_haz = f64::from(rwa_gap8[5]) * (f64::from(rwa_gap8[2]) + f64::from(rwa_gap8[3]))
        + 0.6 * f64::from(rwa_gap8[7]);
    let haz = rth_gap_haz + iso_pol;
    let cost_denom = 2.0 * fee_bp + curr_spread_bp.clamp(0.0, 12.0) + 2.0;

    Ok([
        (u_roe_bp / mfe_q50_15m).clamp(-3.0, 4.0) as f32,
        (mfe_g / mfe_q80_15m).clamp(0.0, 4.0) as f32,
        (abs_mae / mae_q80_15m).clamp(0.0, 4.0) as f32,
        (p_tox_dir / 0.25).clamp(0.0, 4.0) as f32,
        (f64::from(p_whipsaw) / 0.05).clamp(0.0, 4.0) as f32,
        (sd * f64::from(z_edge_h[0]) * 5.0).clamp(-4.0, 4.0) as f32,
        (mfe_n / mfe_q50_15m).clamp(0.0, 4.0) as f32,
        (cur_adv / mae_q80_5m).clamp(0.0, 4.0) as f32,
        (gb_bp / mfe_q50_15m).clamp(0.0, 4.0) as f32,
        (sd * 0.5 * (f64::from(z_edge_h[1]) + f64::from(z_edge_h[2])) * 5.0).clamp(-4.0, 4.0)
            as f32,
        ((mfe_q80_15m + 1.0) / cost_denom).ln().clamp(-1.0, 4.0) as f32,
        haz.clamp(0.0, 4.0) as f32,
    ])
}
