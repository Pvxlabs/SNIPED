//! Pure-safe-Rust port of `mesofm_v2_smc_kernel.c` (`compute_tf_features_v2_step2`, 34 channels).
//!
//! Strictly causal (`0.0 ULP` design): output at bar `i` depends ONLY on bars `0..=i`.

use crate::math::clamp_d_finite;

pub const N_TF_FEAT_STEP2: usize = 34;
const MAX_ZONES_S2: usize = 8;
const MAX_LIQ_POOLS: usize = 12;
const CLEAR_AIR_CAP: f64 = 10.0;

#[derive(Debug, Clone, Copy, Default)]
struct Zone {
    lo: f64,
    hi: f64,
    age_idx: i64,
    active: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct LiqPool {
    level: f64,
    strength: f64,
    eq_touches: i32,
    age_idx: i64,
    active: bool,
}

#[inline]
fn push_zone(arr: &mut [Zone; MAX_ZONES_S2], lo: f64, hi: f64, idx: i64) {
    let slot = match arr.iter().position(|z| !z.active) {
        Some(pos) => pos,
        None => {
            for j in 0..(MAX_ZONES_S2 - 1) {
                arr[j] = arr[j + 1];
            }
            MAX_ZONES_S2 - 1
        }
    };
    arr[slot] = Zone {
        lo,
        hi,
        age_idx: idx,
        active: true,
    };
}

#[inline]
fn push_or_merge_pool(
    arr: &mut [LiqPool; MAX_LIQ_POOLS],
    level: f64,
    is_high: bool,
    tol: f64,
    vol_bonus: f64,
    idx: i64,
) {
    for pool in arr.iter_mut() {
        if pool.active && (level - pool.level).abs() <= tol {
            pool.level = if is_high {
                pool.level.max(level)
            } else {
                pool.level.min(level)
            };
            pool.eq_touches += 1;
            pool.strength = clamp_d_finite(pool.strength + 1.0 + 0.25 * vol_bonus, 1.0, 6.0);
            pool.age_idx = idx;
            return;
        }
    }
    let slot = match arr.iter().position(|p| !p.active) {
        Some(pos) => pos,
        None => {
            for j in 0..(MAX_LIQ_POOLS - 1) {
                arr[j] = arr[j + 1];
            }
            MAX_LIQ_POOLS - 1
        }
    };
    arr[slot] = LiqPool {
        level,
        strength: clamp_d_finite(1.0 + 0.25 * vol_bonus, 1.0, 6.0),
        eq_touches: 1,
        age_idx: idx,
        active: true,
    };
}

/// Compute 34-channel causal SMC Step 2 features (`feat_out` length `n * 34`) and `atr_bps_out` (`n`).
#[allow(clippy::too_many_arguments)]
pub fn compute_tf_features_v2_step2(
    o: &[f64],
    h: &[f64],
    l: &[f64],
    c: &[f64],
    vol: &[f64],
    qvol: &[f64],
    tbv: &[f64],
    tcnt: &[i64],
    has_tcnt: bool,
    tf_min: i32,
    feat_out: &mut [f32],
    atr_bps_out: &mut [f32],
) {
    let n = c.len();
    if n == 0 {
        return;
    }
    assert_eq!(o.len(), n);
    assert_eq!(h.len(), n);
    assert_eq!(l.len(), n);
    assert_eq!(vol.len(), n);
    assert_eq!(qvol.len(), n);
    assert_eq!(tbv.len(), n);
    assert_eq!(tcnt.len(), n);
    assert_eq!(feat_out.len(), n * N_TF_FEAT_STEP2);
    assert_eq!(atr_bps_out.len(), n);

    let swing_l: usize = if tf_min <= 5 { 4 } else { 5 };
    let swing_r: usize = 2;

    let mut bull_fvg = [Zone::default(); MAX_ZONES_S2];
    let mut bear_fvg = [Zone::default(); MAX_ZONES_S2];
    let mut bull_ob = [Zone::default(); MAX_ZONES_S2];
    let mut bear_ob = [Zone::default(); MAX_ZONES_S2];
    let mut bsl_pool = [LiqPool::default(); MAX_LIQ_POOLS];
    let mut ssl_pool = [LiqPool::default(); MAX_LIQ_POOLS];

    let mut atr = 0.0f64;
    let mut atr_fast5 = 0.0f64;
    let mut atr_slow30 = 0.0f64;
    let mut vol_ema = 0.0f64;
    let mut vol_ema_prev1 = 0.0f64;
    let mut active_ema = 0.0f64;

    let alpha_atr = 2.0 / 15.0;
    let alpha_atr5 = 2.0 / 6.0;
    let alpha_atr30 = 2.0 / 31.0;
    let alpha_vol = 2.0 / 21.0;
    let alpha_ofi3 = 2.0 / 4.0;
    let alpha_ofi10 = 2.0 / 11.0;
    let alpha_act = 2.0 / 11.0;
    let ln2 = std::f64::consts::LN_2;
    let sqrt10 = 10.0f64.sqrt();

    let mut has_sh = false;
    let mut has_sl = false;
    let mut last_sh = 0.0f64;
    let mut last_sl = 0.0f64;
    let mut sh_broken = false;
    let mut sl_broken = false;
    let mut struct_dir: i32 = 0;

    let mut ssl_raid_active = false;
    let mut ssl_raid_age: i32 = 0;
    let mut ssl_raid_lvl = 0.0f64;
    let mut ssl_raid_extr = 0.0f64;
    let mut bsl_raid_active = false;
    let mut bsl_raid_age: i32 = 0;
    let mut bsl_raid_lvl = 0.0f64;
    let mut bsl_raid_extr = 0.0f64;

    let mut age_bull_sweep: i32 = 1000;
    let mut age_bear_sweep: i32 = 1000;
    let mut last_sweep_dir: i32 = 0;
    let mut age_bull_choch: i32 = 1000;
    let mut age_bear_choch: i32 = 1000;
    let mut last_choch_dir: i32 = 0;

    let mut bos_dec = 0.0f64;
    let mut choch_dec = 0.0f64;
    let mut sweep_abs_dec = 0.0f64;
    let mut ofi_ema3 = 0.0f64;
    let mut ofi_ema10 = 0.0f64;

    let mut d10_buf = [0.0f64; 10];
    let mut v10_buf = [0.0f64; 10];
    let mut d10_sum = 0.0f64;
    let mut v10_sum = 0.0f64;

    let mut c60_buf = [0.0f64; 60];
    let mut c60_sum = 0.0f64;
    let mut c60_sum2 = 0.0f64;
    let mut c60_cnt: usize = 0;

    let mut ts60_buf = [0.0f64; 60];
    let mut ts60_sum = 0.0f64;
    let mut ts60_sum2 = 0.0f64;
    let mut ts60_cnt: usize = 0;
    let mut ts60_pos: usize = 0;

    for i in 0..n {
        let i_i64 = i as i64;
        let oi = o[i];
        let hi = h[i];
        let li = l[i];
        let ci = c[i];
        let vi = vol[i];
        let safe_c = ci.max(1e-12);

        if i == 0 {
            let tr = hi - li;
            let floor_tr = tr.max(1e-6 * safe_c);
            atr = floor_tr;
            atr_fast5 = floor_tr;
            atr_slow30 = floor_tr;
            vol_ema = vi;
            vol_ema_prev1 = vi.max(1e-12);
            active_ema = if vi > 0.0 { 1.0 } else { -1.0 };
        } else {
            let pc = c[i - 1];
            let tr = (hi - li).max((hi - pc).abs().max((li - pc).abs()));
            atr = (alpha_atr * tr + (1.0 - alpha_atr) * atr).max(1e-6 * safe_c);
            atr_fast5 = (alpha_atr5 * tr + (1.0 - alpha_atr5) * atr_fast5).max(1e-6 * safe_c);
            atr_slow30 = (alpha_atr30 * tr + (1.0 - alpha_atr30) * atr_slow30).max(1e-6 * safe_c);
            let act_v = if vi > 0.0 { 1.0 } else { -1.0 };
            active_ema = alpha_act * act_v + (1.0 - alpha_act) * active_ema;
        }

        let prev_vol_ema = if i == 0 {
            vi.max(1e-12)
        } else {
            vol_ema.max(1e-12)
        };
        let prev2_vol_ema = if i <= 1 {
            prev_vol_ema
        } else {
            vol_ema_prev1.max(1e-12)
        };
        if i > 0 {
            vol_ema_prev1 = vol_ema;
            vol_ema = alpha_vol * vi + (1.0 - alpha_vol) * vol_ema;
        }

        let rng = (hi - li).max(1e-8 * safe_c);
        let vol_impulse = clamp_d_finite((vi / prev_vol_ema).ln_1p() - ln2, -1.5, 4.0);

        if age_bull_sweep < 1000 {
            age_bull_sweep += 1;
        }
        if age_bear_sweep < 1000 {
            age_bear_sweep += 1;
        }
        if age_bull_choch < 1000 {
            age_bull_choch += 1;
        }
        if age_bear_choch < 1000 {
            age_bear_choch += 1;
        }
        if ssl_raid_active {
            ssl_raid_age += 1;
            if ssl_raid_age > 4 {
                ssl_raid_active = false;
            }
        }
        if bsl_raid_active {
            bsl_raid_age += 1;
            if bsl_raid_age > 4 {
                bsl_raid_active = false;
            }
        }

        let mut pierce_bull = 0.0f64;
        let mut pierce_bear = 0.0f64;
        let mut reclaim_bull = 0.0f64;
        let mut reclaim_bear = 0.0f64;
        let mut raw_pierce_dn_bps = 0.0f64;
        let mut raw_pierce_up_bps = 0.0f64;
        let mut best_ssl_ref = 0.0f64;
        let mut best_bsl_ref = 0.0f64;
        let mut raided_ssl = false;
        let mut raided_bsl = false;

        if has_sl && li < last_sl {
            pierce_bull = clamp_d_finite((last_sl - li) / atr, 0.0, 3.0);
            let rec = clamp_d_finite((ci - li) / rng, 0.0, 1.0);
            reclaim_bull = rec * if ci >= last_sl { 1.0 } else { 0.4 };
            raw_pierce_dn_bps = ((last_sl - li) / safe_c) * 10000.0;
            best_ssl_ref = last_sl;
            raided_ssl = true;
        }
        if has_sh && hi > last_sh {
            pierce_bear = clamp_d_finite((hi - last_sh) / atr, 0.0, 3.0);
            let rec = clamp_d_finite((hi - ci) / rng, 0.0, 1.0);
            reclaim_bear = rec * if ci <= last_sh { 1.0 } else { 0.4 };
            raw_pierce_up_bps = ((hi - last_sh) / safe_c) * 10000.0;
            best_bsl_ref = last_sh;
            raided_bsl = true;
        }

        for j in 0..MAX_LIQ_POOLS {
            if ssl_pool[j].active {
                if (i_i64 - ssl_pool[j].age_idx) > 240 {
                    ssl_pool[j].active = false;
                } else if li < ssl_pool[j].level {
                    let eq_boost = 1.0 + 0.15 * f64::from(ssl_pool[j].eq_touches - 1);
                    let pbps = ((ssl_pool[j].level - li) / safe_c) * 10000.0 * eq_boost;
                    if pbps > raw_pierce_dn_bps {
                        raw_pierce_dn_bps = pbps;
                        best_ssl_ref = ssl_pool[j].level;
                    }
                    raided_ssl = true;
                    ssl_pool[j].active = false;
                }
            }
            if bsl_pool[j].active {
                if (i_i64 - bsl_pool[j].age_idx) > 240 {
                    bsl_pool[j].active = false;
                } else if hi > bsl_pool[j].level {
                    let eq_boost = 1.0 + 0.15 * f64::from(bsl_pool[j].eq_touches - 1);
                    let pbps = ((hi - bsl_pool[j].level) / safe_c) * 10000.0 * eq_boost;
                    if pbps > raw_pierce_up_bps {
                        raw_pierce_up_bps = pbps;
                        best_bsl_ref = bsl_pool[j].level;
                    }
                    raided_bsl = true;
                    bsl_pool[j].active = false;
                }
            }
        }

        let sweep_pierce_dn_bps = clamp_d_finite(raw_pierce_dn_bps.max(0.0).ln_1p(), 0.0, 6.0);
        let sweep_pierce_up_bps = clamp_d_finite(raw_pierce_up_bps.max(0.0).ln_1p(), 0.0, 6.0);

        if raided_ssl {
            ssl_raid_active = true;
            ssl_raid_lvl = best_ssl_ref;
            ssl_raid_extr = li;
            ssl_raid_age = 0;
            age_bull_sweep = 0;
        }
        if raided_bsl {
            bsl_raid_active = true;
            bsl_raid_lvl = best_bsl_ref;
            bsl_raid_extr = hi;
            bsl_raid_age = 0;
            age_bear_sweep = 0;
        }
        if raided_ssl && !raided_bsl {
            last_sweep_dir = 1;
        } else if raided_bsl && !raided_ssl {
            last_sweep_dir = -1;
        } else if raided_ssl && raided_bsl {
            last_sweep_dir = if reclaim_bull >= reclaim_bear { 1 } else { -1 };
        }

        if ssl_raid_active && li < ssl_raid_extr {
            ssl_raid_extr = li;
        }
        if bsl_raid_active && hi > bsl_raid_extr {
            bsl_raid_extr = hi;
        }

        let mut rec_bull = 0.0f64;
        let mut rec_bear = 0.0f64;
        let mut clear_ssl_after = false;
        let mut clear_bsl_after = false;
        if ssl_raid_active && ci > ssl_raid_extr {
            let denom_dn = (ssl_raid_lvl - ssl_raid_extr).max(0.25 * atr);
            let mult = if ci >= ssl_raid_lvl { 1.25 } else { 0.45 };
            rec_bull = clamp_d_finite(
                ((ci - ssl_raid_extr) / denom_dn) / (1.0 + 0.5 * f64::from(ssl_raid_age)),
                0.0,
                3.0,
            ) * mult;
            if ci >= ssl_raid_lvl && ssl_raid_age >= 1 {
                clear_ssl_after = true;
            }
        }
        if bsl_raid_active && ci < bsl_raid_extr {
            let denom_up = (bsl_raid_extr - bsl_raid_lvl).max(0.25 * atr);
            let mult = if ci <= bsl_raid_lvl { 1.25 } else { 0.45 };
            rec_bear = clamp_d_finite(
                ((bsl_raid_extr - ci) / denom_up) / (1.0 + 0.5 * f64::from(bsl_raid_age)),
                0.0,
                3.0,
            ) * mult;
            if ci <= bsl_raid_lvl && bsl_raid_age >= 1 {
                clear_bsl_after = true;
            }
        }
        let reclaim_speed_ratio = clamp_d_finite(rec_bull - rec_bear, -3.5, 3.5);

        let sweep_pierce = pierce_bull - pierce_bear;
        let sweep_reclaim = reclaim_bull - reclaim_bear;
        let lwick = clamp_d_finite((oi.min(ci) - li) / rng, 0.0, 1.0);
        let uwick = clamp_d_finite((hi - oi.max(ci)) / rng, 0.0, 1.0);
        let wick_asym = lwick - uwick;

        if i >= swing_l + swing_r {
            let p = i - swing_r;
            let hp = h[p];
            let lp = l[p];
            let mut is_sh = true;
            let mut is_sl = true;
            for k in (p - swing_l)..p {
                if h[k] > hp {
                    is_sh = false;
                }
                if l[k] < lp {
                    is_sl = false;
                }
            }
            for k in (p + 1)..=i {
                if h[k] >= hp {
                    is_sh = false;
                }
                if l[k] <= lp {
                    is_sl = false;
                }
            }
            let vol_bonus_p = clamp_d_finite((vol[p] / prev_vol_ema).ln_1p() - ln2, 0.0, 3.0);
            if is_sh {
                last_sh = hp;
                has_sh = true;
                sh_broken = false;
                push_or_merge_pool(&mut bsl_pool, hp, true, 0.35 * atr, vol_bonus_p, i_i64);
            }
            if is_sl {
                last_sl = lp;
                has_sl = true;
                sl_broken = false;
                push_or_merge_pool(&mut ssl_pool, lp, false, 0.35 * atr, vol_bonus_p, i_i64);
            }
        }

        for j in 0..MAX_ZONES_S2 {
            if bull_fvg[j].active && (li <= bull_fvg[j].lo || (i_i64 - bull_fvg[j].age_idx) > 96) {
                bull_fvg[j].active = false;
            }
            if bear_fvg[j].active && (hi >= bear_fvg[j].hi || (i_i64 - bear_fvg[j].age_idx) > 96) {
                bear_fvg[j].active = false;
            }
            if bull_ob[j].active && (ci < bull_ob[j].lo || (i_i64 - bull_ob[j].age_idx) > 120) {
                bull_ob[j].active = false;
            }
            if bear_ob[j].active && (ci > bear_ob[j].hi || (i_i64 - bear_ob[j].age_idx) > 120) {
                bear_ob[j].active = false;
            }
        }

        bos_dec *= 0.75;
        choch_dec *= 0.75;
        let mut just_broke_sh = false;
        let mut just_broke_sl = false;
        let mut st_sh = 0.0f64;
        let mut st_sl = 0.0f64;

        if has_sh && !sh_broken && ci > last_sh {
            st_sh = clamp_d_finite((ci - last_sh) / atr, 0.0, 5.0);
            if struct_dir == -1 {
                choch_dec += st_sh;
                age_bull_choch = 0;
                last_choch_dir = 1;
            } else {
                bos_dec += st_sh;
            }
            struct_dir = 1;
            sh_broken = true;
            just_broke_sh = true;
        } else if has_sl && !sl_broken && ci < last_sl {
            st_sl = clamp_d_finite((last_sl - ci) / atr, 0.0, 5.0);
            if struct_dir == 1 {
                choch_dec -= st_sl;
                age_bear_choch = 0;
                last_choch_dir = -1;
            } else {
                bos_dec -= st_sl;
            }
            struct_dir = -1;
            sl_broken = true;
            just_broke_sl = true;
        }
        bos_dec = clamp_d_finite(bos_dec, -5.0, 5.0);
        choch_dec = clamp_d_finite(choch_dec, -5.0, 5.0);

        let vol_ok = vi > 0.0 && vi >= 0.80 * prev_vol_ema;
        let bull_disp_ob = vol_ok
            && ((just_broke_sh && st_sh >= 0.25)
                || ((ci - oi) >= 1.25 * atr && i >= 1 && ci > h[i - 1]));
        let bear_disp_ob = vol_ok
            && ((just_broke_sl && st_sl >= 0.25)
                || ((oi - ci) >= 1.25 * atr && i >= 1 && ci < l[i - 1]));

        if bull_disp_ob {
            let kmin = i.saturating_sub(8);
            for k in (kmin..i).rev() {
                if c[k] < o[k] && l[k] < ci {
                    push_zone(&mut bull_ob, l[k], h[k], i_i64);
                    break;
                }
            }
        }
        if bear_disp_ob {
            let kmin = i.saturating_sub(8);
            for k in (kmin..i).rev() {
                if c[k] > o[k] && h[k] > ci {
                    push_zone(&mut bear_ob, l[k], h[k], i_i64);
                    break;
                }
            }
        }

        if i >= 2 {
            let disp3 = (ci - o[i - 2]).abs();
            let active_mid = vol[i - 1] > 0.0 && vol[i - 1] >= 0.80 * prev2_vol_ema;
            if active_mid && disp3 > 1.00 * atr {
                if li > h[i - 2] && (li - h[i - 2]) > 0.20 * atr {
                    push_zone(&mut bull_fvg, h[i - 2], li, i_i64);
                }
                if hi < l[i - 2] && (l[i - 2] - hi) > 0.20 * atr {
                    push_zone(&mut bear_fvg, hi, l[i - 2], i_i64);
                }
            }
        }

        let mut min_d_bfvg = 50.0f64;
        let mut min_d_sfvg = 50.0f64;
        let mut min_d_bob = 50.0f64;
        let mut min_d_sob = 50.0f64;
        let mut clear_air_up_atr = CLEAR_AIR_CAP;
        let mut clear_air_dn_atr = CLEAR_AIR_CAP;

        for j in 0..MAX_ZONES_S2 {
            if bull_fvg[j].active {
                let d = if ci >= bull_fvg[j].lo && ci <= bull_fvg[j].hi {
                    0.0
                } else if ci > bull_fvg[j].hi {
                    (ci - bull_fvg[j].hi) / atr
                } else {
                    50.0
                };
                if d < min_d_bfvg {
                    min_d_bfvg = d;
                }
                if bull_fvg[j].lo <= ci {
                    let d_dn = if ci <= bull_fvg[j].hi {
                        0.0
                    } else {
                        (ci - bull_fvg[j].hi) / atr
                    };
                    if d_dn < clear_air_dn_atr {
                        clear_air_dn_atr = d_dn;
                    }
                }
            }
            if bear_fvg[j].active {
                let d = if ci >= bear_fvg[j].lo && ci <= bear_fvg[j].hi {
                    0.0
                } else if ci < bear_fvg[j].lo {
                    (bear_fvg[j].lo - ci) / atr
                } else {
                    50.0
                };
                if d < min_d_sfvg {
                    min_d_sfvg = d;
                }
                if bear_fvg[j].hi >= ci {
                    let d_up = if ci >= bear_fvg[j].lo {
                        0.0
                    } else {
                        (bear_fvg[j].lo - ci) / atr
                    };
                    if d_up < clear_air_up_atr {
                        clear_air_up_atr = d_up;
                    }
                }
            }
            if bull_ob[j].active {
                let d = if ci >= bull_ob[j].lo && ci <= bull_ob[j].hi {
                    0.0
                } else if ci > bull_ob[j].hi {
                    (ci - bull_ob[j].hi) / atr
                } else {
                    50.0
                };
                if d < min_d_bob {
                    min_d_bob = d;
                }
                if bull_ob[j].lo <= ci {
                    let d_dn = if ci <= bull_ob[j].hi {
                        0.0
                    } else {
                        (ci - bull_ob[j].hi) / atr
                    };
                    if d_dn < clear_air_dn_atr {
                        clear_air_dn_atr = d_dn;
                    }
                }
            }
            if bear_ob[j].active {
                let d = if ci >= bear_ob[j].lo && ci <= bear_ob[j].hi {
                    0.0
                } else if ci < bear_ob[j].lo {
                    (bear_ob[j].lo - ci) / atr
                } else {
                    50.0
                };
                if d < min_d_sob {
                    min_d_sob = d;
                }
                if bear_ob[j].hi >= ci {
                    let d_up = if ci >= bear_ob[j].lo {
                        0.0
                    } else {
                        (bear_ob[j].lo - ci) / atr
                    };
                    if d_up < clear_air_up_atr {
                        clear_air_up_atr = d_up;
                    }
                }
            }
        }
        clear_air_up_atr = clamp_d_finite(clear_air_up_atr, 0.0, CLEAR_AIR_CAP);
        clear_air_dn_atr = clamp_d_finite(clear_air_dn_atr, 0.0, CLEAR_AIR_CAP);
        let disp_fvg_prox = (-min_d_bfvg).exp() - (-min_d_sfvg).exp();
        let disp_ob_prox = (-min_d_bob).exp() - (-min_d_sob).exp();

        let mut min_bsl_d = 0.0f64;
        let mut min_ssl_d = 0.0f64;
        let mut has_bsl_above = false;
        let mut has_ssl_below = false;
        let mut pull_up = 0.0f64;
        let mut pull_dn = 0.0f64;
        for j in 0..MAX_LIQ_POOLS {
            if bsl_pool[j].active && bsl_pool[j].level > ci {
                let d = (bsl_pool[j].level - ci) / atr;
                if !has_bsl_above || d < min_bsl_d {
                    min_bsl_d = d;
                    has_bsl_above = true;
                }
                pull_up += bsl_pool[j].strength
                    * (if bsl_pool[j].eq_touches >= 2 { 1.5 } else { 1.0 })
                    * (-d / 4.0).exp();
            }
            if ssl_pool[j].active && ssl_pool[j].level < ci {
                let d = (ci - ssl_pool[j].level) / atr;
                if !has_ssl_below || d < min_ssl_d {
                    min_ssl_d = d;
                    has_ssl_below = true;
                }
                pull_dn += ssl_pool[j].strength
                    * (if ssl_pool[j].eq_touches >= 2 { 1.5 } else { 1.0 })
                    * (-d / 4.0).exp();
            }
        }
        let liq_draw_up_atr = if has_bsl_above {
            clamp_d_finite(min_bsl_d, 0.0, CLEAR_AIR_CAP)
        } else {
            0.0
        };
        let liq_draw_dn_atr = if has_ssl_below {
            clamp_d_finite(min_ssl_d, 0.0, CLEAR_AIR_CAP)
        } else {
            0.0
        };
        let eqh_up_density = clamp_d_finite(pull_up, 0.0, 6.0);
        let eql_dn_density = clamp_d_finite(pull_dn, 0.0, 6.0);

        let eff_up = clear_air_up_atr * (1.0 + 0.15 * eqh_up_density.min(3.0));
        let eff_dn = clear_air_dn_atr * (1.0 + 0.15 * eql_dn_density.min(3.0));
        let clear_air_asym = clamp_d_finite(((eff_up + 0.5) / (eff_dn + 0.5)).ln(), -3.0, 3.0);
        let chop_squeeze_flag =
            clamp_d_finite(1.0 - clear_air_up_atr.max(clear_air_dn_atr) / 1.5, 0.0, 1.0);

        let (r_hi, r_lo) = if has_sh && has_sl && last_sh > last_sl + 0.5 * atr {
            (last_sh, last_sl)
        } else {
            let k0 = i.saturating_sub(23);
            let mut r_hi_v = hi;
            let mut r_lo_v = li;
            for k in k0..i {
                if h[k] > r_hi_v {
                    r_hi_v = h[k];
                }
                if l[k] < r_lo_v {
                    r_lo_v = l[k];
                }
            }
            (r_hi_v, r_lo_v)
        };
        let pd_pos = clamp_d_finite((ci - r_lo) / (r_hi - r_lo).max(atr), 0.0, 1.0);
        let pd_disc = 0.5 - pd_pos;

        let delta = 2.0 * tbv[i] - vi;
        let ofi_bar = if vi > 1e-12 {
            clamp_d_finite(delta / vi, -1.0, 1.0)
        } else {
            0.0
        };
        let tbr = if vi > 1e-12 {
            clamp_d_finite((tbv[i] / vi) - 0.5, -0.5, 0.5)
        } else {
            0.0
        };
        if i == 0 {
            ofi_ema3 = ofi_bar;
            ofi_ema10 = ofi_bar;
        } else {
            ofi_ema3 = alpha_ofi3 * ofi_bar + (1.0 - alpha_ofi3) * ofi_ema3;
            ofi_ema10 = alpha_ofi10 * ofi_bar + (1.0 - alpha_ofi10) * ofi_ema10;
        }
        let ofi_accel = clamp_d_finite(ofi_bar - ofi_ema10, -2.0, 2.0);

        let p10 = i % 10;
        if i >= 10 {
            d10_sum -= d10_buf[p10];
            v10_sum -= v10_buf[p10];
        }
        d10_buf[p10] = delta;
        v10_buf[p10] = vi;
        d10_sum += delta;
        v10_sum += vi;
        let cvd10 = if v10_sum > 1e-12 {
            clamp_d_finite(d10_sum / v10_sum, -1.0, 1.0)
        } else {
            0.0
        };

        let p60 = i % 60;
        if c60_cnt < 60 {
            c60_buf[p60] = cvd10;
            c60_sum += cvd10;
            c60_sum2 += cvd10 * cvd10;
            c60_cnt += 1;
        } else {
            let old = c60_buf[p60];
            c60_sum += cvd10 - old;
            c60_sum2 += cvd10 * cvd10 - old * old;
            c60_buf[p60] = cvd10;
        }
        let cvd_z = if c60_cnt >= 20 {
            let m60 = c60_sum / (c60_cnt as f64);
            let v60 = c60_sum2 / (c60_cnt as f64) - m60 * m60;
            clamp_d_finite((cvd10 - m60) / v60.max(0.0).sqrt().max(0.05), -4.0, 4.0)
        } else {
            0.0
        };

        let bull_pierce_sig = if sweep_pierce_dn_bps > 0.0 {
            sweep_pierce_dn_bps
        } else if ssl_raid_active {
            0.5
        } else {
            0.0
        };
        let bear_pierce_sig = if sweep_pierce_up_bps > 0.0 {
            sweep_pierce_up_bps
        } else if bsl_raid_active {
            0.5
        } else {
            0.0
        };
        let abs_bull = bull_pierce_sig
            * rec_bull.max(0.2)
            * (1.0
                + ofi_accel.max(0.0)
                + ofi_bar.max(0.0)
                + 0.5 * vol_impulse.max(0.0) * (-ofi_bar).max(0.0));
        let abs_bear = bear_pierce_sig
            * rec_bear.max(0.2)
            * (1.0
                + (-ofi_accel).max(0.0)
                + (-ofi_bar).max(0.0)
                + 0.5 * vol_impulse.max(0.0) * ofi_bar.max(0.0));
        sweep_abs_dec = clamp_d_finite(0.55 * sweep_abs_dec + (abs_bull - abs_bear), -5.0, 5.0);

        if clear_ssl_after {
            ssl_raid_active = false;
        }
        if clear_bsl_after {
            bsl_raid_active = false;
        }

        let disp_eff = if i >= 2 {
            let net_disp = ci - o[i - 2];
            let path3 = (h[i] - l[i]) + (h[i - 1] - l[i - 1]) + (h[i - 2] - l[i - 2]) + 1e-8 * safe_c;
            let mag = clamp_d_finite(net_disp.abs() / (1.5 * atr), 0.0, 2.0);
            clamp_d_finite((net_disp / path3) * mag, -2.0, 2.0)
        } else {
            0.0
        };

        let min_age_sw = f64::from(age_bull_sweep.min(age_bear_sweep));
        let min_age_ch = f64::from(age_bull_choch.min(age_bear_choch));
        let bars_since_sweep = if last_sweep_dir != 0 {
            (-min_age_sw / 6.0).exp() * f64::from(last_sweep_dir)
        } else {
            0.0
        };
        let bars_since_choch = if last_choch_dir != 0 {
            (-min_age_ch / 8.0).exp() * f64::from(last_choch_dir)
        } else {
            0.0
        };

        let ret_z10 = if i >= 10 {
            clamp_d_finite((ci - c[i - 10]) / (atr * sqrt10), -4.0, 4.0)
        } else {
            0.0
        };
        let ret_bar = if i >= 1 {
            clamp_d_finite((ci - c[i - 1]) / atr, -4.0, 4.0)
        } else {
            0.0
        };

        let atr_bps = (atr / safe_c) * 10000.0;
        let atr_bps_log = clamp_d_finite(atr_bps.max(0.0).ln_1p() - 3.0, -3.0, 4.0);
        let vol_atr_ratio =
            clamp_d_finite(atr_fast5 / atr_slow30.max(1e-8 * safe_c) - 1.0, -0.8, 3.0);

        let mut trade_size_z = 0.0f64;
        if has_tcnt && tcnt[i] > 0 && qvol[i] > 0.0 {
            let lv = (qvol[i] / (tcnt[i] as f64)).ln_1p();
            if ts60_cnt < 60 {
                ts60_buf[ts60_pos] = lv;
                ts60_sum += lv;
                ts60_sum2 += lv * lv;
                ts60_pos = (ts60_pos + 1) % 60;
                ts60_cnt += 1;
            } else {
                let old = ts60_buf[ts60_pos];
                ts60_sum += lv - old;
                ts60_sum2 += lv * lv - old * old;
                ts60_buf[ts60_pos] = lv;
                ts60_pos = (ts60_pos + 1) % 60;
            }
            if ts60_cnt >= 20 {
                let m = ts60_sum / (ts60_cnt as f64);
                let var = ts60_sum2 / (ts60_cnt as f64) - m * m;
                trade_size_z = clamp_d_finite((lv - m) / var.max(0.0).sqrt().max(0.10), -4.0, 4.0);
            }
        }

        let row = &mut feat_out[i * N_TF_FEAT_STEP2..(i + 1) * N_TF_FEAT_STEP2];
        row[0] = ofi_ema3 as f32;
        row[1] = cvd_z as f32;
        row[2] = tbr as f32;
        row[3] = ofi_accel as f32;
        row[4] = pd_disc as f32;
        row[5] = bos_dec as f32;
        row[6] = choch_dec as f32;
        row[7] = sweep_pierce as f32;
        row[8] = sweep_reclaim as f32;
        row[9] = wick_asym as f32;
        row[10] = vol_impulse as f32;
        row[11] = disp_fvg_prox as f32;
        row[12] = disp_ob_prox as f32;
        row[13] = ret_z10 as f32;
        row[14] = ret_bar as f32;
        row[15] = atr_bps_log as f32;
        row[16] = vol_atr_ratio as f32;
        row[17] = active_ema as f32;
        row[18] = trade_size_z as f32;
        row[19] = sweep_pierce_up_bps as f32;
        row[20] = sweep_pierce_dn_bps as f32;
        row[21] = reclaim_speed_ratio as f32;
        row[22] = sweep_abs_dec as f32;
        row[23] = disp_eff as f32;
        row[24] = bars_since_sweep as f32;
        row[25] = bars_since_choch as f32;
        row[26] = clear_air_up_atr as f32;
        row[27] = clear_air_dn_atr as f32;
        row[28] = liq_draw_up_atr as f32;
        row[29] = liq_draw_dn_atr as f32;
        row[30] = eqh_up_density as f32;
        row[31] = eql_dn_density as f32;
        row[32] = clear_air_asym as f32;
        row[33] = chop_squeeze_flag as f32;
        atr_bps_out[i] = atr_bps as f32;
    }
}
