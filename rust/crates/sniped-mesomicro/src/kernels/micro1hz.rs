//! Pure-safe-Rust zero-allocation stack-resident port of `extract_micro_1hz_c` (`microfm_1hz_kernel.c`).

pub const MICRO_SEQ_LEN: usize = 32;
pub const MICRO_FAST_DIM: usize = 24;
pub const MICRO_SLOW_DIM: usize = 6;
pub const BAR_NUM_COLS: usize = 13;

/// 13-column 1Hz bar row matching `BAR_COL_*` in `numpy_models_v2.py`:
/// `0:sec, 1:open, 2:high, 3:low, 4:close, 5:volume, 6:flow,
///  7:bid, 8:ask, 9:bid_qty, 10:ask_qty, 11:min_bid, 12:max_ask`.
pub type BarRow13 = [f64; BAR_NUM_COLS];

#[derive(Debug, Clone, Copy)]
pub struct Micro1HzTelemetry {
    pub spread_bps: f64,
    pub arena_vol15: f64,
    pub arena_range60: f64,
    pub arena_pos60: f64,
    pub bid: f64,
    pub ask: f64,
    pub min_bid: f64,
    pub max_ask: f64,
}

/// Extract scaled `(xf [32 * 24], xs [6])` and telemetry directly on stack arrays (zero heap allocs).
pub fn extract_micro_1hz_scaled(
    bars: &[BarRow13],
    f_med: &[f32; MICRO_FAST_DIM],
    f_iqr: &[f32; MICRO_FAST_DIM],
    s_med: &[f32; MICRO_SLOW_DIM],
    s_iqr: &[f32; MICRO_SLOW_DIM],
    xf_out: &mut [f32; MICRO_SEQ_LEN * MICRO_FAST_DIM],
    xs_out: &mut [f32; MICRO_SLOW_DIM],
) -> Option<Micro1HzTelemetry> {
    if bars.len() < 65 {
        return None;
    }
    let slice = if bars.len() > 302 {
        &bars[bars.len() - 302..]
    } else {
        bars
    };
    let m = slice.len();
    let eps = 1e-9f64;
    let sl_start = m - MICRO_SEQ_LEN;
    let fast_base = sl_start.saturating_sub(60);

    let mut h = [0.0f64; 304];
    let mut l = [0.0f64; 304];
    let mut c = [0.0f64; 304];
    let mut lcs = [0.0f64; 304];
    let mut r1 = [0.0f64; 304];
    let mut cs_r = [0.0f64; 304];
    let mut cs_r2 = [0.0f64; 304];

    for i in 0..m {
        let row = &slice[i];
        let hi = row[2];
        let li = row[3];
        let ci = row[4];
        h[i] = hi;
        l[i] = li;
        c[i] = ci;
        let c_safe = if ci > eps { ci } else { eps };
        lcs[i] = c_safe.ln();
        let r = if i == 0 {
            0.0
        } else {
            (lcs[i] - lcs[i - 1]) * 1e4
        };
        r1[i] = r;
        if i == 0 {
            cs_r[0] = r;
            cs_r2[0] = r * r;
        } else {
            cs_r[i] = cs_r[i - 1] + r;
            cs_r2[i] = cs_r2[i - 1] + r * r;
        }
    }

    let mut o_f = [0.0f64; 96];
    let mut fl_f = [0.0f64; 96];
    let mut vls_f = [0.0f64; 96];
    let mut bi_f = [0.0f64; 96];
    let mut mb_f = [0.0f64; 96];
    let mut spb_f = [0.0f64; 96];
    let mut cs_vl = [0.0f64; 96];
    let mut cs_vl2 = [0.0f64; 96];
    let mut cs_fl = [0.0f64; 96];
    let mut cs_bi = [0.0f64; 96];
    let mut pv = [0.0f64; 96];
    let mut vv = [0.0f64; 96];
    let mut cs_up = [0.0f64; 96];
    let mut cs_dn = [0.0f64; 96];
    let nf = m - fast_base;

    for u in 0..nf {
        let i = fast_base + u;
        let row = &slice[i];
        let oi = row[1];
        let hi = h[i];
        let li = l[i];
        let ci = c[i];
        let vi = row[5];
        let fli = row[6];
        let bidi = row[7];
        let aski = row[8];
        let bszi = row[9];
        let aszi = row[10];

        o_f[u] = oi;
        fl_f[u] = fli;
        let c_safe = if ci > eps { ci } else { eps };
        let vli = (if vi > 0.0 { vi } else { 0.0 }).ln_1p();
        vls_f[u] = vli;

        let tot_sz = bszi + aszi;
        let tot_safe = if tot_sz > eps { tot_sz } else { eps };
        let valid_q = (bidi > 0.0) && (aski >= bidi);
        let has_bbo = valid_q && (tot_sz > 1e-8);

        let bi_proxy = fli.clamp(-1.0, 1.0);
        let spb_proxy = (((hi - li) / c_safe) * 1e4).clamp(0.5, 5.0);
        let mb_proxy = bi_proxy * 0.5 * spb_proxy;

        if has_bbo {
            bi_f[u] = (bszi - aszi) / tot_safe;
            let micro_px = (bidi * aszi + aski * bszi) / tot_safe;
            mb_f[u] = ((micro_px - ci) / c_safe) * 1e4;
        } else {
            bi_f[u] = bi_proxy;
            mb_f[u] = mb_proxy;
        }
        spb_f[u] = if valid_q {
            ((aski - bidi) / c_safe) * 1e4
        } else {
            spb_proxy
        };

        let r = r1[i];
        let up = if r > 0.0 { r } else { 0.0 };
        let dn = if r < 0.0 { -r } else { 0.0 };
        let vc = if vi > 1e-6 { vi } else { 1e-6 };

        if u == 0 {
            cs_vl[0] = vli;
            cs_vl2[0] = vli * vli;
            cs_fl[0] = fli;
            cs_bi[0] = bi_f[0];
            pv[0] = ci * vc;
            vv[0] = vc;
            cs_up[0] = up;
            cs_dn[0] = dn;
        } else {
            cs_vl[u] = cs_vl[u - 1] + vli;
            cs_vl2[u] = cs_vl2[u - 1] + vli * vli;
            cs_fl[u] = cs_fl[u - 1] + fli;
            cs_bi[u] = cs_bi[u - 1] + bi_f[u];
            pv[u] = pv[u - 1] + ci * vc;
            vv[u] = vv[u - 1] + vc;
            cs_up[u] = cs_up[u - 1] + up;
            cs_dn[u] = cs_dn[u - 1] + dn;
        }
    }

    let mut pos60_last = 0.5f64;
    let mut vol15_last = 0.0f64;

    for k in 0..MICRO_SEQ_LEN {
        let i = sl_start + k;
        let u = i - fast_base;
        let ci = c[i];
        let oi = o_f[u];
        let hi = h[i];
        let li = l[i];
        let c_safe = if ci > eps { ci } else { eps };

        let r3_i = (lcs[i] - lcs[i - 3]) * 1e4;
        let r10_i = (lcs[i] - lcs[i - 10]) * 1e4;
        let r30_i = (lcs[i] - lcs[i - 30]) * 1e4;
        let r60_i = if i >= 60 {
            (lcs[i] - lcs[i - 60]) * 1e4
        } else {
            0.0
        };

        let body = ((ci - oi) / c_safe) * 1e4;
        let rng = ((hi - li) / c_safe) * 1e4;
        let mx_oc = if oi > ci { oi } else { ci };
        let mn_oc = if oi < ci { oi } else { ci };
        let uwick = ((hi - mx_oc) / c_safe) * 1e4;
        let lwick = ((mn_oc - li) / c_safe) * 1e4;
        let wick_imb = (lwick - uwick) / (if rng > 0.1 { rng } else { 0.1 });

        let d15 = if (i + 1) < 15 { (i + 1) as f64 } else { 15.0 };
        let sr15 = cs_r[i] - if i >= 15 { cs_r[i - 15] } else { 0.0 };
        let sr2_15 = cs_r2[i] - if i >= 15 { cs_r2[i - 15] } else { 0.0 };
        let mur15 = sr15 / d15;
        let vol15 = (sr2_15 / d15 - mur15 * mur15).max(0.0).sqrt();

        let d60 = if (u + 1) < 60 { (u + 1) as f64 } else { 60.0 };
        let svl60 = cs_vl[u] - if u >= 60 { cs_vl[u - 60] } else { 0.0 };
        let svl2_60 = cs_vl2[u] - if u >= 60 { cs_vl2[u - 60] } else { 0.0 };
        let muvl60 = svl60 / d60;
        let stdvl60 = (svl2_60 / d60 - muvl60 * muvl60).max(0.0).sqrt();
        let v_z = (vls_f[u] - muvl60) / (if stdvl60 > 0.1 { stdvl60 } else { 0.1 });

        let d5 = if (u + 1) < 5 { (u + 1) as f64 } else { 5.0 };
        let d15_u = if (u + 1) < 15 { (u + 1) as f64 } else { 15.0 };
        let fl5 = (cs_fl[u] - if u >= 5 { cs_fl[u - 5] } else { 0.0 }) / d5;
        let fl15 = (cs_fl[u] - if u >= 15 { cs_fl[u - 15] } else { 0.0 }) / d15_u;
        let bi5 = (cs_bi[u] - if u >= 5 { cs_bi[u - 5] } else { 0.0 }) / d5;

        let pv60 = pv[u] - if u >= 60 { pv[u - 60] } else { 0.0 };
        let vv60 = vv[u] - if u >= 60 { vv[u - 60] } else { 0.0 };
        let vwap60 = pv60 / (if vv60 > eps { vv60 } else { eps });
        let vwap_diff = ((ci - vwap60) / (if vwap60 > eps { vwap60 } else { eps })) * 1e4;

        let d14 = if (u + 1) < 14 { (u + 1) as f64 } else { 14.0 };
        let au = (cs_up[u] - if u >= 14 { cs_up[u - 14] } else { 0.0 }) / d14;
        let ad = (cs_dn[u] - if u >= 14 { cs_dn[u - 14] } else { 0.0 }) / d14;
        let rsi14 = (100.0 * au / (au + ad).max(1e-6) - 50.0) / 50.0;

        let j0 = i.saturating_sub(59);
        let mut h60 = h[j0];
        let mut l60 = l[j0];
        for j in (j0 + 1)..=i {
            if h[j] > h60 {
                h60 = h[j];
            }
            if l[j] < l60 {
                l60 = l[j];
            }
        }
        let pos60 = ((ci - l60) / (h60 - l60).max(1e-6)).clamp(0.0, 1.0);

        let raw_f: [f32; MICRO_FAST_DIM] = [
            r1[i] as f32,
            r3_i as f32,
            r10_i as f32,
            r30_i as f32,
            r60_i as f32,
            body as f32,
            rng as f32,
            wick_imb as f32,
            v_z as f32,
            fl_f[u] as f32,
            fl5 as f32,
            fl15 as f32,
            (fl5 - fl15) as f32,
            (fl_f[u] * vls_f[u]) as f32,
            vwap_diff as f32,
            vol15 as f32,
            rsi14 as f32,
            pos60 as f32,
            bi_f[u] as f32,
            bi5 as f32,
            (bi_f[u] - bi5) as f32,
            mb_f[u] as f32,
            spb_f[u] as f32,
            (bi_f[u] - fl_f[u]) as f32,
        ];

        let dst = &mut xf_out[k * MICRO_FAST_DIM..(k + 1) * MICRO_FAST_DIM];
        for c_idx in 0..MICRO_FAST_DIM {
            dst[c_idx] = ((raw_f[c_idx] - f_med[c_idx]) / f_iqr[c_idx]).clamp(-8.0, 8.0);
        }
        if k == MICRO_SEQ_LEN - 1 {
            pos60_last = pos60;
            vol15_last = vol15;
        }
    }

    let last = m - 1;
    let d60_l = if m < 60 { m as f64 } else { 60.0 };
    let sr60_l = cs_r[last] - if m > 60 { cs_r[m - 61] } else { 0.0 };
    let sr2_60_l = cs_r2[last] - if m > 60 { cs_r2[m - 61] } else { 0.0 };
    let mur60_l = sr60_l / d60_l;
    let vol60_last = (sr2_60_l / d60_l - mur60_l * mur60_l).max(0.0).sqrt();

    let d300_l = if m < 300 { m as f64 } else { 300.0 };
    let sr300_l = cs_r[last] - if m > 300 { cs_r[m - 301] } else { 0.0 };
    let sr2_300_l = cs_r2[last] - if m > 300 { cs_r2[m - 301] } else { 0.0 };
    let mur300_l = sr300_l / d300_l;
    let vol300_last = (sr2_300_l / d300_l - mur300_l * mur300_l).max(0.0).sqrt();

    let j15 = m.saturating_sub(15);
    let mut h15_l = h[j15];
    let mut l15_l = l[j15];
    for j in (j15 + 1)..m {
        if h[j] > h15_l {
            h15_l = h[j];
        }
        if l[j] < l15_l {
            l15_l = l[j];
        }
    }

    let j60 = m.saturating_sub(60);
    let mut h60_l = h[j60];
    let mut l60_l = l[j60];
    for j in (j60 + 1)..m {
        if h[j] > h60_l {
            h60_l = h[j];
        }
        if l[j] < l60_l {
            l60_l = l[j];
        }
    }

    let j300 = m.saturating_sub(300);
    let mut h300_l = h[j300];
    let mut l300_l = l[j300];
    for j in (j300 + 1)..m {
        if h[j] > h300_l {
            h300_l = h[j];
        }
        if l[j] < l300_l {
            l300_l = l[j];
        }
    }

    let c_last = c[last];
    let c_last_safe = if c_last > eps { c_last } else { eps };
    let pos300_last = ((c_last - l300_l) / (h300_l - l300_l).max(1e-6)).clamp(0.0, 1.0);
    let r300_last = if m >= 301 {
        (lcs[last] - lcs[m - 301]) * 1e4
    } else {
        0.0
    };

    let raw_s: [f32; MICRO_SLOW_DIM] = [
        vol60_last as f32,
        vol300_last as f32,
        (vol15_last / vol300_last.max(0.5)) as f32,
        r300_last as f32,
        pos60_last as f32,
        pos300_last as f32,
    ];
    for s_idx in 0..MICRO_SLOW_DIM {
        xs_out[s_idx] = ((raw_s[s_idx] - s_med[s_idx]) / s_iqr[s_idx]).clamp(-8.0, 8.0);
    }

    let last_row = &slice[last];
    Some(Micro1HzTelemetry {
        spread_bps: spb_f[nf - 1],
        arena_vol15: ((h15_l - l15_l) / c_last_safe) * 1e4,
        arena_range60: ((h60_l - l60_l) / c_last_safe) * 1e4,
        arena_pos60: pos60_last,
        bid: last_row[7],
        ask: last_row[8],
        min_bid: last_row[11],
        max_ask: last_row[12],
    })
}
