//! Microstructure + SMC feature vector mirroring `arena_features.py`.

use serde::{Deserialize, Serialize};

use crate::types::{
    py_round, ArenaPositionSide, ArenaRoundSnapshot, ArenaRoundStatus, ArenaTickPoint,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SmcLevelZone {
    pub top: f64,
    pub bottom: f64,
    pub distance_bps: f64,
    pub inside: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SmcTelemetryFeatures {
    pub internal_trend: String,
    pub swing_trend: String,
    pub last_internal_break: String,
    pub last_internal_break_bars_ago: Option<i64>,
    pub last_swing_break: String,
    pub last_swing_break_bars_ago: Option<i64>,
    pub price_zone: String,
    pub range_position_pct: f64,
    pub trailing_high: Option<f64>,
    pub trailing_low: Option<f64>,
    pub nearest_bull_ob: Option<SmcLevelZone>,
    pub nearest_bear_ob: Option<SmcLevelZone>,
    pub nearest_bull_fvg: Option<SmcLevelZone>,
    pub nearest_bear_fvg: Option<SmcLevelZone>,
    pub p1m_high: Option<f64>,
    pub p1m_low: Option<f64>,
    #[serde(default)]
    pub range_bps: f64,
    #[serde(default)]
    pub is_compression: bool,
    #[serde(default)]
    pub last_sweep: String,
}

impl Default for SmcTelemetryFeatures {
    fn default() -> Self {
        Self {
            internal_trend: "NEUTRAL".to_string(),
            swing_trend: "NEUTRAL".to_string(),
            last_internal_break: "NONE".to_string(),
            last_internal_break_bars_ago: None,
            last_swing_break: "NONE".to_string(),
            last_swing_break_bars_ago: None,
            price_zone: "UNKNOWN".to_string(),
            range_position_pct: 0.5,
            trailing_high: None,
            trailing_low: None,
            nearest_bull_ob: None,
            nearest_bear_ob: None,
            nearest_bull_fvg: None,
            nearest_bear_fvg: None,
            p1m_high: None,
            p1m_low: None,
            range_bps: 0.0,
            is_compression: false,
            last_sweep: "NONE".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ArenaLiteFeatures {
    pub mark_price: f64,
    pub unrealized_roe_pct: f64,
    pub vol_15s_bps: f64,
}

pub fn compute_lite_arena_features(
    history: &[ArenaTickPoint],
    mark: f64,
    position_side: ArenaPositionSide,
    initial_margin: f64,
    net_pnl: f64,
) -> ArenaLiteFeatures {
    let win15: &[ArenaTickPoint] = if history.len() > 15 {
        &history[history.len() - 15..]
    } else {
        history
    };
    let mut hi15 = f64::NEG_INFINITY;
    let mut lo15 = f64::INFINITY;
    for point in win15 {
        hi15 = hi15.max(point.high);
        lo15 = lo15.min(point.low);
    }
    let vol_15s_bps = if !win15.is_empty() && mark > 0.0 && hi15 >= lo15 {
        ((hi15 - lo15) / mark) * 10_000.0
    } else {
        0.0
    };
    let roe_pct = if position_side != ArenaPositionSide::Flat && initial_margin > 0.0 {
        (net_pnl / initial_margin) * 100.0
    } else {
        0.0
    };
    ArenaLiteFeatures {
        mark_price: py_round(mark, 4),
        unrealized_roe_pct: py_round(roe_pct, 2),
        vol_15s_bps: py_round(vol_15s_bps, 2),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaFeatureVector {
    pub mark_price: f64,
    pub vwap_60s: f64,
    pub vwap_diff_bps: f64,
    pub delta_15s: f64,
    pub delta_1s: f64,
    pub delta_label: String,
    pub vol_15s_bps: f64,
    pub vol_regime: String,
    pub cvd: f64,
    pub cvd_ema14: f64,
    pub cvd_above_ema: bool,
    pub cvd_divergence: String,
    pub fire_score: u32,
    pub strike_action: String,
    pub exit_alert: String,
    pub unrealized_roe_pct: f64,
    pub valid_actions: Vec<String>,
    pub smc: SmcTelemetryFeatures,
}

fn zone_distance_bps(mark: f64, top: f64, bottom: f64) -> (f64, bool) {
    let lo = top.min(bottom);
    let hi = top.max(bottom);
    if mark <= 0.0 {
        return (0.0, false);
    }
    if lo <= mark && mark <= hi {
        return (0.0, true);
    }
    if mark > hi {
        return (py_round(((mark - hi) / mark) * 10_000.0, 2), false);
    }
    (py_round(((lo - mark) / mark) * 10_000.0, 2), false)
}

fn pick_nearest(zones: &[(f64, f64)], mark_price: f64) -> Option<SmcLevelZone> {
    if zones.is_empty() {
        return None;
    }
    let best = zones
        .iter()
        .min_by(|left, right| {
            let left_dist = zone_distance_bps(mark_price, left.0, left.1).0;
            let right_dist = zone_distance_bps(mark_price, right.0, right.1).0;
            left_dist
                .partial_cmp(&right_dist)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()?;
    let (distance_bps, inside) = zone_distance_bps(mark_price, best.0, best.1);
    Some(SmcLevelZone {
        top: py_round(best.0, 4),
        bottom: py_round(best.1, 4),
        distance_bps,
        inside,
    })
}

fn infer_tick_size(bars: &[ArenaTickPoint], ref_price: f64) -> f64 {
    let mut min_step = f64::INFINITY;
    let mut consider = |a: f64, b: f64| {
        if a.is_finite() && b.is_finite() {
            let d = (a - b).abs();
            if d > 1e-6 && d < min_step {
                min_step = d;
            }
        }
    };
    for (idx, bar) in bars.iter().enumerate() {
        let levels = [bar.open, bar.high, bar.low, bar.close];
        for x in 0..levels.len() {
            for y in (x + 1)..levels.len() {
                consider(levels[x], levels[y]);
            }
        }
        if idx > 0 {
            let prev = &bars[idx - 1];
            consider(bar.close, prev.close);
            consider(bar.high, prev.high);
            consider(bar.low, prev.low);
        }
    }
    if min_step.is_finite() {
        min_step
    } else {
        let fallback = ref_price.abs() * 0.0001;
        if fallback > 0.0 {
            fallback
        } else {
            1e-8
        }
    }
}

fn passes_displacement(
    bars: &[ArenaTickPoint],
    bullish: bool,
    level: f64,
    pivot_idx: usize,
    current_idx: usize,
    required: f64,
) -> bool {
    let start = pivot_idx
        .min(current_idx)
        .min(bars.len().saturating_sub(1));
    let end = current_idx.min(bars.len().saturating_sub(1));
    if start > end {
        return false;
    }
    let amplitude = if bullish {
        let reverse_low = bars[start..=end]
            .iter()
            .map(|bar| bar.low)
            .fold(f64::INFINITY, f64::min);
        level - reverse_low
    } else {
        let reverse_high = bars[start..=end]
            .iter()
            .map(|bar| bar.high)
            .fold(f64::NEG_INFINITY, f64::max);
        reverse_high - level
    };
    amplitude >= required
}

fn has_orderflow_support(
    bars: &[ArenaTickPoint],
    bullish: bool,
    pulse_idx: usize,
    current_idx: usize,
    total_volume: f64,
    avg_nonzero_volume: f64,
) -> bool {
    if total_volume <= 0.0 {
        return true;
    }
    let last_idx = bars.len().saturating_sub(1);
    let pulse = pulse_idx.min(last_idx);
    let current = current_idx.min(last_idx);
    let from = pulse.saturating_sub(2);
    let cluster_vol: f64 = bars[from..=pulse]
        .iter()
        .map(|bar| bar.volume.max(0.0))
        .sum();
    let pulse_vol = bars[pulse].volume.max(0.0);
    if pulse_vol <= 0.0 || cluster_vol <= 0.0 {
        return false;
    }
    let cluster_avg = cluster_vol / (pulse - from + 1) as f64;
    let volume_supported = avg_nonzero_volume > 0.0
        && (pulse_vol >= 0.8 * avg_nonzero_volume || cluster_avg >= 0.8 * avg_nonzero_volume);
    let pulse_flow = bars[pulse].flow;
    let current_flow = bars[current].flow;
    let flow_aligned = if bullish {
        pulse_flow > 0.0 || current_flow > 0.0
    } else {
        pulse_flow < 0.0 || current_flow < 0.0
    };
    volume_supported || flow_aligned
}

fn passes_sweep_leg(
    bars: &[ArenaTickPoint],
    high_side: bool,
    pivot_idx: usize,
    bar_idx: usize,
    required: f64,
) -> bool {
    let last_idx = bars.len().saturating_sub(1);
    let start = pivot_idx.min(bar_idx).min(last_idx);
    let end = bar_idx.min(last_idx);
    if start > end {
        return false;
    }
    let mut reverse_extreme = if high_side {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    let mut sweep_extreme = if high_side {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    for bar in &bars[start..=end] {
        if high_side {
            reverse_extreme = reverse_extreme.min(bar.low);
            sweep_extreme = sweep_extreme.max(bar.high);
        } else {
            reverse_extreme = reverse_extreme.max(bar.high);
            sweep_extreme = sweep_extreme.min(bar.low);
        }
    }
    let amplitude = if high_side {
        sweep_extreme - reverse_extreme
    } else {
        reverse_extreme - sweep_extreme
    };
    amplitude >= required
}

pub fn compute_smc_summary(
    bars: &[ArenaTickPoint],
    mark_price: f64,
    taker_fee_rate: f64,
) -> SmcTelemetryFeatures {
    let n = bars.len();
    if n < 8 {
        return SmcTelemetryFeatures::default();
    }
    let ref_price = if mark_price > 0.0 {
        mark_price
    } else {
        let last = bars.last().map(|bar| bar.close).unwrap_or(1.0).abs();
        if last > 0.0 { last } else { 1.0 }
    };
    let inferred_tick = infer_tick_size(bars, ref_price);
    let round_trip_fee_bps = taker_fee_rate * 20_000.0;
    let min_struct_span = (4.0 * inferred_tick).max(
        ref_price * ((2.5 * round_trip_fee_bps).max(4.0)) / 10_000.0,
    );
    let displacement_required = (0.6 * min_struct_span).max(3.0 * inferred_tick);
    let total_volume: f64 = bars.iter().map(|bar| bar.volume.max(0.0)).sum();
    let mut nonzero_volume_sum = 0.0f64;
    let mut nonzero_volume_count = 0usize;
    for bar in bars {
        let vol = bar.volume.max(0.0);
        if vol > 0.0 {
            nonzero_volume_sum += vol;
            nonzero_volume_count += 1;
        }
    }
    let avg_nonzero_volume = if nonzero_volume_count > 0 {
        nonzero_volume_sum / nonzero_volume_count as f64
    } else {
        0.0
    };
    let swing_len = (n / 5).clamp(6, 30);
    let int_len = 5usize;

    let mut swing_leg = 0i32;
    let mut int_leg = 0i32;
    let mut swing_high_lvl: Option<f64> = None;
    let mut swing_high_idx = 0usize;
    let mut swing_high_crossed = false;
    let mut swing_low_lvl: Option<f64> = None;
    let mut swing_low_idx = 0usize;
    let mut swing_low_crossed = false;
    let mut int_high_lvl: Option<f64> = None;
    let mut int_high_idx = 0usize;
    let mut int_high_crossed = false;
    let mut int_low_lvl: Option<f64> = None;
    let mut int_low_idx = 0usize;
    let mut int_low_crossed = false;
    let mut int_bias = 0i32;
    let mut swing_bias = 0i32;
    let mut last_int_break = "NONE".to_string();
    let mut last_int_break_idx: Option<usize> = None;
    let mut last_swg_break = "NONE".to_string();
    let mut last_swg_break_idx: Option<usize> = None;
    let mut last_sweep = "NONE".to_string();
    let mut trailing_top: Option<f64> = None;
    let mut trailing_bot: Option<f64> = None;
    let mut parsed_highs: Vec<f64> = Vec::with_capacity(n);
    let mut parsed_lows: Vec<f64> = Vec::with_capacity(n);
    let mut cum_tr = 0.0f64;
    let mut atr = 0.0f64;
    let mut bull_obs: Vec<(f64, f64)> = Vec::new();
    let mut bear_obs: Vec<(f64, f64)> = Vec::new();
    let mut bull_fvgs: Vec<(f64, f64)> = Vec::new();
    let mut bear_fvgs: Vec<(f64, f64)> = Vec::new();
    let mut cum_abs_fvg = 0.0f64;

    for i in 0..n {
        let bar = &bars[i];
        let prev_c = if i > 0 { bars[i - 1].close } else { bar.close };
        let tr = if i == 0 {
            bar.high - bar.low
        } else {
            (bar.high - bar.low)
                .max((bar.high - prev_c).abs())
                .max((bar.low - prev_c).abs())
        };
        cum_tr += tr;
        if i < 200 {
            atr = cum_tr / (i + 1) as f64;
        } else {
            atr = (atr * 199.0 + tr) / 200.0;
        }
        let hv = atr > 0.0 && (bar.high - bar.low) >= 2.0 * atr;
        parsed_highs.push(if hv { bar.low } else { bar.high });
        parsed_lows.push(if hv { bar.high } else { bar.low });

        if let Some(top) = trailing_top {
            if bar.high >= top {
                trailing_top = Some(bar.high);
            }
        }
        if let Some(bottom) = trailing_bot {
            if bar.low <= bottom {
                trailing_bot = Some(bar.low);
            }
        }
        bull_fvgs.retain(|(_, bottom)| bar.low >= *bottom);
        bear_fvgs.retain(|(top, _)| bar.high <= *top);

        if i >= swing_len {
            let p_idx = i - swing_len;
            let ch = bars[p_idx].high;
            let cl = bars[p_idx].low;
            let mut rec_h = f64::NEG_INFINITY;
            let mut rec_l = f64::INFINITY;
            for bar_k in &bars[(p_idx + 1)..=i] {
                rec_h = rec_h.max(bar_k.high);
                rec_l = rec_l.min(bar_k.low);
            }
            let prev_l = swing_leg;
            if ch > rec_h {
                swing_leg = 0;
            } else if cl < rec_l {
                swing_leg = 1;
            }
            let diff = swing_leg - prev_l;
            if diff == 1 {
                swing_low_lvl = Some(cl);
                swing_low_idx = p_idx;
                swing_low_crossed = false;
                trailing_bot = Some(cl);
            } else if diff == -1 {
                swing_high_lvl = Some(ch);
                swing_high_idx = p_idx;
                swing_high_crossed = false;
                trailing_top = Some(ch);
            }
        }

        if i >= int_len {
            let p_idx = i - int_len;
            let ch = bars[p_idx].high;
            let cl = bars[p_idx].low;
            let mut rec_h = f64::NEG_INFINITY;
            let mut rec_l = f64::INFINITY;
            for bar_k in &bars[(p_idx + 1)..=i] {
                rec_h = rec_h.max(bar_k.high);
                rec_l = rec_l.min(bar_k.low);
            }
            let prev_l = int_leg;
            if ch > rec_h {
                int_leg = 0;
            } else if cl < rec_l {
                int_leg = 1;
            }
            let diff = int_leg - prev_l;
            if diff == 1 {
                int_low_lvl = Some(cl);
                int_low_idx = p_idx;
                int_low_crossed = false;
            } else if diff == -1 {
                int_high_lvl = Some(ch);
                int_high_idx = p_idx;
                int_high_crossed = false;
            }
        }

        // Liquidity sweep: wick pierces key high/low then closes back inside with displacement
        let mut sweep_high_hit = false;
        let mut sweep_low_hit = false;
        if let Some(level) = swing_high_lvl {
            if bar.high > level
                && bar.close < level
                && passes_sweep_leg(bars, true, swing_high_idx, i, displacement_required)
            {
                sweep_high_hit = true;
            }
        }
        if !sweep_high_hit {
            if let Some(level) = int_high_lvl {
                if bar.high > level
                    && bar.close < level
                    && passes_sweep_leg(bars, true, int_high_idx, i, displacement_required)
                {
                    sweep_high_hit = true;
                }
            }
        }
        if let Some(level) = swing_low_lvl {
            if bar.low < level
                && bar.close > level
                && passes_sweep_leg(bars, false, swing_low_idx, i, displacement_required)
            {
                sweep_low_hit = true;
            }
        }
        if !sweep_low_hit {
            if let Some(level) = int_low_lvl {
                if bar.low < level
                    && bar.close > level
                    && passes_sweep_leg(bars, false, int_low_idx, i, displacement_required)
                {
                    sweep_low_hit = true;
                }
            }
        }
        if sweep_high_hit {
            last_sweep = "SWEEP_HIGH".to_string();
        }
        if sweep_low_hit {
            last_sweep = "SWEEP_LOW".to_string();
        }

        if let Some(level) = int_high_lvl {
            if i > 0
                && !int_high_crossed
                && swing_high_lvl != Some(level)
                && prev_c <= level
                && level < bar.close
                && passes_displacement(
                    bars,
                    true,
                    level,
                    int_high_idx,
                    i,
                    displacement_required,
                )
            {
                let tag = if int_bias == -1 {
                    "CHoCH_BULL"
                } else {
                    "BOS_BULL"
                };
                int_high_crossed = true;
                int_bias = 1;
                last_int_break = tag.to_string();
                last_int_break_idx = Some(i);
                let sl_start = int_high_idx.min(i);
                let sl_end = (sl_start + 1).max(i);
                let mut ob_i = sl_start;
                for k in (sl_start + 1)..sl_end {
                    if k < parsed_lows.len() && parsed_lows[k] < parsed_lows[ob_i] {
                        ob_i = k;
                    }
                }
                if ob_i < parsed_lows.len()
                    && ob_i < parsed_highs.len()
                    && has_orderflow_support(
                        bars,
                        true,
                        i,
                        i,
                        total_volume,
                        avg_nonzero_volume,
                    )
                {
                    bull_obs.insert(
                        0,
                        (
                            parsed_highs[ob_i].max(parsed_lows[ob_i]),
                            parsed_highs[ob_i].min(parsed_lows[ob_i]),
                        ),
                    );
                }
            }
        }
        if let Some(level) = int_low_lvl {
            if i > 0
                && !int_low_crossed
                && swing_low_lvl != Some(level)
                && prev_c >= level
                && level > bar.close
                && passes_displacement(
                    bars,
                    false,
                    level,
                    int_low_idx,
                    i,
                    displacement_required,
                )
            {
                let tag = if int_bias == 1 {
                    "CHoCH_BEAR"
                } else {
                    "BOS_BEAR"
                };
                int_low_crossed = true;
                int_bias = -1;
                last_int_break = tag.to_string();
                last_int_break_idx = Some(i);
                let sl_start = int_low_idx.min(i);
                let sl_end = (sl_start + 1).max(i);
                let mut ob_i = sl_start;
                for k in (sl_start + 1)..sl_end {
                    if k < parsed_highs.len() && parsed_highs[k] > parsed_highs[ob_i] {
                        ob_i = k;
                    }
                }
                if ob_i < parsed_lows.len()
                    && ob_i < parsed_highs.len()
                    && has_orderflow_support(
                        bars,
                        false,
                        i,
                        i,
                        total_volume,
                        avg_nonzero_volume,
                    )
                {
                    bear_obs.insert(
                        0,
                        (
                            parsed_highs[ob_i].max(parsed_lows[ob_i]),
                            parsed_highs[ob_i].min(parsed_lows[ob_i]),
                        ),
                    );
                }
            }
        }
        if let Some(level) = swing_high_lvl {
            if i > 0
                && !swing_high_crossed
                && prev_c <= level
                && level < bar.close
                && passes_displacement(
                    bars,
                    true,
                    level,
                    swing_high_idx,
                    i,
                    displacement_required,
                )
            {
                let tag = if swing_bias == -1 {
                    "CHoCH_BULL"
                } else {
                    "BOS_BULL"
                };
                swing_high_crossed = true;
                swing_bias = 1;
                last_swg_break = tag.to_string();
                last_swg_break_idx = Some(i);
                let sl_start = swing_high_idx.min(i);
                let sl_end = (sl_start + 1).max(i);
                let mut ob_i = sl_start;
                for k in (sl_start + 1)..sl_end {
                    if k < parsed_lows.len() && parsed_lows[k] < parsed_lows[ob_i] {
                        ob_i = k;
                    }
                }
                if ob_i < parsed_lows.len()
                    && ob_i < parsed_highs.len()
                    && has_orderflow_support(
                        bars,
                        true,
                        i,
                        i,
                        total_volume,
                        avg_nonzero_volume,
                    )
                {
                    bull_obs.insert(
                        0,
                        (
                            parsed_highs[ob_i].max(parsed_lows[ob_i]),
                            parsed_highs[ob_i].min(parsed_lows[ob_i]),
                        ),
                    );
                }
            }
        }
        if let Some(level) = swing_low_lvl {
            if i > 0
                && !swing_low_crossed
                && prev_c >= level
                && level > bar.close
                && passes_displacement(
                    bars,
                    false,
                    level,
                    swing_low_idx,
                    i,
                    displacement_required,
                )
            {
                let tag = if swing_bias == 1 {
                    "CHoCH_BEAR"
                } else {
                    "BOS_BEAR"
                };
                swing_low_crossed = true;
                swing_bias = -1;
                last_swg_break = tag.to_string();
                last_swg_break_idx = Some(i);
                let sl_start = swing_low_idx.min(i);
                let sl_end = (sl_start + 1).max(i);
                let mut ob_i = sl_start;
                for k in (sl_start + 1)..sl_end {
                    if k < parsed_highs.len() && parsed_highs[k] > parsed_highs[ob_i] {
                        ob_i = k;
                    }
                }
                if ob_i < parsed_lows.len()
                    && ob_i < parsed_highs.len()
                    && has_orderflow_support(
                        bars,
                        false,
                        i,
                        i,
                        total_volume,
                        avg_nonzero_volume,
                    )
                {
                    bear_obs.insert(
                        0,
                        (
                            parsed_highs[ob_i].max(parsed_lows[ob_i]),
                            parsed_highs[ob_i].min(parsed_lows[ob_i]),
                        ),
                    );
                }
            }
        }

        bull_obs.retain(|(_, bottom)| bar.low >= *bottom);
        bear_obs.retain(|(top, _)| bar.high <= *top);
        bull_obs.truncate(12);
        bear_obs.truncate(12);

        if i >= 2 {
            let last = &bars[i - 1];
            let last2 = &bars[i - 2];
            let delta_pct = if last.open > 0.0 {
                (last.close - last.open) / (last.open * 100.0)
            } else {
                0.0
            };
            cum_abs_fvg += delta_pct.abs();
            let thresh = (cum_abs_fvg / i.max(1) as f64) * 2.0;
            let fvg_displacement_ok = (last.high - last.low) >= 2.0 * inferred_tick
                && (total_volume <= 0.0 || last.volume > 0.0);
            if fvg_displacement_ok
                && bar.low > last2.high
                && last.close > last2.high
                && delta_pct > thresh
            {
                bull_fvgs.insert(0, (bar.low, last2.high));
            }
            if fvg_displacement_ok
                && bar.high < last2.low
                && last.close < last2.low
                && -delta_pct > thresh
            {
                bear_fvgs.insert(0, (last2.low, bar.high));
            }
        }
    }

    let trailing_top = trailing_top.unwrap_or_else(|| {
        bars[bars.len().saturating_sub(60)..]
            .iter()
            .map(|bar| bar.high)
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let trailing_bot = trailing_bot.unwrap_or_else(|| {
        bars[bars.len().saturating_sub(60)..]
            .iter()
            .map(|bar| bar.low)
            .fold(f64::INFINITY, f64::min)
    });
    let trailing_span = trailing_top - trailing_bot;
    let range_bps = if ref_price > 0.0 {
        (trailing_span / ref_price) * 10_000.0
    } else {
        0.0
    };
    let is_compression = trailing_span < min_struct_span;
    let span = trailing_span.max(1e-9);
    let pos_pct = ((mark_price - trailing_bot) / span).clamp(0.0, 1.0);
    let price_zone = if is_compression {
        "COMPRESSION"
    } else if pos_pct >= 0.65 {
        "PREMIUM"
    } else if pos_pct <= 0.35 {
        "DISCOUNT"
    } else {
        "EQUILIBRIUM"
    };

    let (p1m_high, p1m_low) = if n >= 120 {
        let slice = &bars[(n - 120)..(n - 60)];
        (
            slice
                .iter()
                .map(|bar| bar.high)
                .fold(f64::NEG_INFINITY, f64::max),
            slice
                .iter()
                .map(|bar| bar.low)
                .fold(f64::INFINITY, f64::min),
        )
    } else {
        let end = n.saturating_sub(15);
        if end == 0 {
            (f64::NAN, f64::NAN)
        } else {
            let slice = &bars[..end];
            (
                slice
                    .iter()
                    .map(|bar| bar.high)
                    .fold(f64::NEG_INFINITY, f64::max),
                slice
                    .iter()
                    .map(|bar| bar.low)
                    .fold(f64::INFINITY, f64::min),
            )
        }
    };

    SmcTelemetryFeatures {
        internal_trend: if int_bias > 0 {
            "BULLISH"
        } else if int_bias < 0 {
            "BEARISH"
        } else {
            "NEUTRAL"
        }
        .to_string(),
        swing_trend: if swing_bias > 0 {
            "BULLISH"
        } else if swing_bias < 0 {
            "BEARISH"
        } else {
            "NEUTRAL"
        }
        .to_string(),
        last_internal_break: last_int_break,
        last_internal_break_bars_ago: last_int_break_idx.map(|idx| (n - 1 - idx) as i64),
        last_swing_break: last_swg_break,
        last_swing_break_bars_ago: last_swg_break_idx.map(|idx| (n - 1 - idx) as i64),
        price_zone: price_zone.to_string(),
        range_position_pct: py_round(pos_pct, 4),
        trailing_high: Some(py_round(trailing_top, 4)),
        trailing_low: Some(py_round(trailing_bot, 4)),
        nearest_bull_ob: pick_nearest(&bull_obs, mark_price),
        nearest_bear_ob: pick_nearest(&bear_obs, mark_price),
        nearest_bull_fvg: pick_nearest(&bull_fvgs, mark_price),
        nearest_bear_fvg: pick_nearest(&bear_fvgs, mark_price),
        p1m_high: if p1m_high.is_nan() {
            None
        } else {
            Some(py_round(p1m_high, 4))
        },
        p1m_low: if p1m_low.is_nan() {
            None
        } else {
            Some(py_round(p1m_low, 4))
        },
        range_bps: py_round(range_bps, 2),
        is_compression,
        last_sweep,
    }
}

pub fn compute_arena_features(snapshot: &ArenaRoundSnapshot) -> ArenaFeatureVector {
    let history = &snapshot.history;
    let mark = snapshot.mark_price;
    let win60: &[ArenaTickPoint] = if history.len() > 60 {
        &history[history.len() - 60..]
    } else {
        history
    };
    let mut pv_sum = 0.0f64;
    let mut v_sum = 0.0f64;
    for point in win60 {
        let typical = (point.high + point.low + point.close) / 3.0;
        let volume = point.volume.max(0.0);
        pv_sum += typical * volume;
        v_sum += volume;
    }
    let vwap_60s = if v_sum > 0.0 { pv_sum / v_sum } else { mark };
    let vwap_diff_bps = if vwap_60s > 0.0 {
        ((mark - vwap_60s) / vwap_60s) * 10_000.0
    } else {
        0.0
    };

    let win15: &[ArenaTickPoint] = if history.len() > 15 {
        &history[history.len() - 15..]
    } else {
        history
    };
    let mut w_flow = 0.0f64;
    let mut v15 = 0.0f64;
    let mut hi15 = f64::NEG_INFINITY;
    let mut lo15 = f64::INFINITY;
    for point in win15 {
        let volume = point.volume.max(0.0);
        w_flow += point.flow * volume;
        v15 += volume;
        hi15 = hi15.max(point.high);
        lo15 = lo15.min(point.low);
    }
    let delta_15s = if v15 > 0.0 {
        w_flow / v15
    } else {
        snapshot.flow
    };
    let delta_1s = snapshot.flow;
    let delta_label = if delta_15s >= 0.12 {
        "BUY_TREND"
    } else if delta_15s <= -0.12 {
        "SELL_TREND"
    } else {
        "BALANCED"
    };
    let vol_15s_bps = if !win15.is_empty() && mark > 0.0 && hi15 >= lo15 {
        ((hi15 - lo15) / mark) * 10_000.0
    } else {
        0.0
    };
    let vol_regime = if vol_15s_bps < 10.0 {
        "CALM"
    } else if vol_15s_bps < 22.0 {
        "ACTIVE"
    } else {
        "SPIKE"
    };

    let alpha = 2.0 / 15.0;
    let mut cvd = 0.0f64;
    let mut ema = 0.0f64;
    let mut cvd_series: Vec<f64> = Vec::with_capacity(win60.len());
    for (idx, point) in win60.iter().enumerate() {
        cvd += point.flow * point.volume.max(0.0);
        ema = if idx == 0 {
            cvd
        } else {
            alpha * cvd + (1.0 - alpha) * ema
        };
        cvd_series.push(cvd);
    }
    let mut cvd_divergence = "NONE";
    if win60.len() >= 12 {
        let p_diff = win60[win60.len() - 1].close - win60[win60.len() - 12].close;
        let c_diff = cvd_series[cvd_series.len() - 1] - cvd_series[cvd_series.len() - 12];
        let p_bps = if mark > 0.0 {
            (p_diff / mark) * 10_000.0
        } else {
            0.0
        };
        let recent = &cvd_series[cvd_series.len() - 12..];
        let max_val = recent.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_val = recent.iter().copied().fold(f64::INFINITY, f64::min);
        let c_span = (max_val - min_val).max(1e-6);
        if p_bps <= -1.2 && (c_diff / c_span) >= 0.18 {
            cvd_divergence = "BULL_DIV";
        } else if p_bps >= 1.2 && (c_diff / c_span) <= -0.18 {
            cvd_divergence = "BEAR_DIV";
        }
    }

    let mut long_votes = 0u32;
    let mut short_votes = 0u32;
    if vwap_diff_bps >= 0.6 {
        long_votes += 1;
    } else if vwap_diff_bps <= -0.6 {
        short_votes += 1;
    }
    if delta_15s >= 0.15 && delta_1s >= 0.05 {
        long_votes += 1;
    } else if delta_15s <= -0.15 && delta_1s <= -0.05 {
        short_votes += 1;
    }
    let vol_ok = (3.0..=28.0).contains(&vol_15s_bps);
    let regime_trend = snapshot.market_dimensions.trend.to_uppercase();
    if regime_trend.contains("UP") || regime_trend.contains("BULL") {
        long_votes += 1;
    } else if regime_trend.contains("DOWN") || regime_trend.contains("BEAR") {
        short_votes += 1;
    }
    let dominant = long_votes.max(short_votes);
    let fire_score = dominant
        + if dominant > 0 && vol_ok { 1 } else { 0 };
    let strike_action = if fire_score >= 3 && long_votes > short_votes {
        "STRIKE_LONG"
    } else if fire_score >= 3 && short_votes > long_votes {
        "STRIKE_SHORT"
    } else if vol_15s_bps < 2.2 {
        "HOLD_FIRE"
    } else {
        "WAIT"
    };

    let roe_pct = if snapshot.position_side != ArenaPositionSide::Flat
        && snapshot.initial_margin > 0.0
    {
        (snapshot.net_pnl / snapshot.initial_margin) * 100.0
    } else {
        0.0
    };
    let mut exit_alert = "NONE";
    if snapshot.position_side != ArenaPositionSide::Flat {
        let opposing = (snapshot.position_side == ArenaPositionSide::Long && delta_15s <= -0.18)
            || (snapshot.position_side == ArenaPositionSide::Short && delta_15s >= 0.18);
        if roe_pct >= 25.0 {
            exit_alert = "TAKE_PROFIT";
        } else if roe_pct <= -35.0 || (roe_pct <= -25.0 && opposing) {
            exit_alert = "CUT_LOSS";
        }
    }

    let valid_actions: Vec<String> = if snapshot.status != ArenaRoundStatus::Running {
        vec!["NEXT_ROUND".to_string()]
    } else if snapshot.position_side == ArenaPositionSide::Flat {
        vec!["LONG".to_string(), "SHORT".to_string(), "HOLD".to_string()]
    } else {
        let mut actions = vec![
            "CLOSE".to_string(),
            "EXTEND".to_string(),
            "HOLD".to_string(),
        ];
        if snapshot.position_stacks < 5 {
            actions.insert(0, snapshot.position_side.as_str().to_string());
        }
        for skill in &snapshot.skills {
            if skill.status == crate::types::ArenaSkillState::Ready {
                actions.push(skill.code.clone());
            }
        }
        actions
    };

    ArenaFeatureVector {
        mark_price: py_round(mark, 4),
        vwap_60s: py_round(vwap_60s, 4),
        vwap_diff_bps: py_round(vwap_diff_bps, 2),
        delta_15s: py_round(delta_15s, 4),
        delta_1s: py_round(delta_1s, 4),
        delta_label: delta_label.to_string(),
        vol_15s_bps: py_round(vol_15s_bps, 2),
        vol_regime: vol_regime.to_string(),
        cvd: py_round(cvd, 3),
        cvd_ema14: py_round(ema, 3),
        cvd_above_ema: cvd >= ema,
        cvd_divergence: cvd_divergence.to_string(),
        fire_score,
        strike_action: strike_action.to_string(),
        exit_alert: exit_alert.to_string(),
        unrealized_roe_pct: py_round(roe_pct, 2),
        valid_actions,
        smc: compute_smc_summary(history, mark, snapshot.taker_fee_rate),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn tick(idx: i64, open: f64, high: f64, low: f64, close: f64, volume: f64, flow: f64) -> ArenaTickPoint {
        ArenaTickPoint {
            price: close,
            open,
            high,
            low,
            close,
            flow,
            volume,
            bid: None,
            ask: None,
            bid_qty: None,
            ask_qty: None,
            timestamp: format!("2026-12-25T00:00:{:02}Z", idx),
        }
    }

    fn base_breakout_bars(zero_breakout_volume: bool) -> Vec<ArenaTickPoint> {
        let mut bars = vec![
            tick(0, 99.0, 99.5, 98.5, 99.0, 4.0, 0.1),
            tick(1, 99.0, 99.2, 98.2, 98.4, 4.0, -0.1),
            tick(2, 98.4, 98.6, 98.0, 98.2, 4.0, -0.2),
            tick(3, 98.2, 99.0, 98.1, 98.9, 4.0, 0.2),
            tick(4, 98.9, 99.8, 98.8, 99.7, 4.0, 0.3),
            tick(5, 99.7, 100.4, 99.6, 100.3, 4.0, 0.3),
            tick(6, 100.3, 100.8, 100.2, 100.7, 4.0, 0.3),
            tick(7, 100.7, 101.0, 100.5, 100.8, 4.0, 0.2),
            tick(8, 100.8, 100.9, 100.3, 100.4, 4.0, -0.1),
            tick(9, 100.4, 100.6, 99.9, 100.0, 4.0, -0.2),
            tick(10, 100.0, 100.3, 99.4, 99.5, 4.0, -0.2),
            tick(11, 99.5, 99.8, 99.2, 99.4, 4.0, -0.1),
            tick(12, 99.4, 99.9, 99.3, 99.8, 4.0, 0.1),
            tick(13, 99.8, 100.1, 99.5, 99.9, 4.0, 0.1),
            tick(14, 99.9, 100.2, 99.4, 99.6, 4.0, -0.1),
            tick(15, 99.6, 100.0, 99.3, 99.8, 4.0, 0.1),
            tick(16, 99.8, 100.2, 99.4, 99.7, 4.0, 0.0),
            tick(17, 99.7, 100.1, 99.3, 99.9, 4.0, 0.1),
            tick(18, 99.9, 100.2, 99.4, 99.6, 4.0, -0.1),
        ];
        bars.push(tick(19, 99.6, 100.1, 99.3, 100.0, 4.0, 0.1));
        let sweep_v = if zero_breakout_volume { 0.0 } else { 6.0 };
        let impulse_v = if zero_breakout_volume { 0.0 } else { 60.0 };
        let follow_v = if zero_breakout_volume { 0.0 } else { 40.0 };
        bars.push(tick(20, 100.0, 101.15, 99.4, 100.2, sweep_v, if zero_breakout_volume { 0.0 } else { -0.2 }));
        bars.push(tick(21, 100.2, 103.0, 100.1, 102.8, impulse_v, if zero_breakout_volume { 0.0 } else { 0.9 }));
        bars.push(tick(22, 102.8, 103.6, 102.0, 103.2, follow_v, if zero_breakout_volume { 0.0 } else { 0.7 }));
        bars
    }

    #[test]
    fn two_tick_compression_returns_compression_zone() {
        let bars: Vec<ArenaTickPoint> = (0..24)
            .map(|i| {
                let close = match i % 3 {
                    0 => 100.0,
                    1 => 100.02,
                    _ => 100.01,
                };
                let open = if i == 0 { 100.01 } else { 100.0 + ((i % 4) as f64) * 0.005 };
                let high = 100.02_f64.max(open).max(close);
                let low = 100.0_f64.min(open).min(close);
                tick(i, open, high, low, close, 5.0, if i % 2 == 0 { 0.1 } else { -0.1 })
            })
            .collect();
        let res = compute_smc_summary(&bars, 100.01, 0.00015);
        assert_eq!(res.price_zone, "COMPRESSION");
        assert!(res.is_compression);
        assert!(res.range_bps > 0.0 && res.range_bps < 4.0);
        assert_eq!(res.last_internal_break, "NONE");
        assert!(res.nearest_bull_ob.is_none());
        assert!(res.nearest_bear_ob.is_none());
    }

    #[test]
    fn filters_one_tick_fake_break_and_accepts_volume_backed_displacement_sweep() {
        let backed_bars = base_breakout_bars(false);
        let backed = compute_smc_summary(&backed_bars, 103.2, 0.00015);
        assert!(backed.last_swing_break.contains("BULL"));
        assert!(backed.swing_trend == "BULLISH");
        assert!(backed.nearest_bull_ob.is_some());
        assert!(backed.nearest_bull_fvg.is_some());
        assert_eq!(backed.last_sweep, "SWEEP_HIGH");

        let unbacked_bars = base_breakout_bars(true);
        let unbacked = compute_smc_summary(&unbacked_bars, 103.2, 0.00015);
        assert!(unbacked.nearest_bull_ob.is_none());
    }

    #[test]
    fn one_tick_wick_fake_choch_is_blocked() {
        // Construct a bearish internal bias then a 1-tick close above internal high
        let mut bars = vec![
            tick(0, 100.0, 100.2, 99.8, 100.0, 5.0, 0.0),
            tick(1, 100.0, 100.8, 99.9, 100.7, 5.0, 0.2),
            tick(2, 100.7, 100.9, 99.6, 99.8, 5.0, -0.2),
            tick(3, 99.8, 100.0, 99.4, 99.6, 5.0, -0.2),
            tick(4, 99.6, 100.3, 99.5, 100.1, 5.0, 0.1),
            tick(5, 100.1, 100.4, 99.7, 99.9, 5.0, -0.1),
            tick(6, 99.9, 100.2, 99.3, 99.5, 5.0, -0.2),
            tick(7, 99.5, 99.9, 99.2, 99.4, 5.0, -0.1),
            tick(8, 99.4, 99.8, 99.1, 99.3, 5.0, -0.1),
            tick(9, 99.3, 99.7, 99.0, 99.2, 5.0, -0.1),
            tick(10, 99.2, 99.6, 98.95, 99.4, 5.0, 0.1),
            tick(11, 99.4, 99.8, 99.3, 99.7, 5.0, 0.1),
            tick(12, 99.7, 100.0, 99.5, 99.8, 5.0, 0.1),
            tick(13, 99.8, 100.01, 99.6, 99.9, 5.0, 0.1),
        ];
        // Force a tiny 1-tick close above the 5-bar pivot high (100.4) after bearish leg
        bars.push(tick(14, 99.9, 100.42, 99.8, 100.41, 5.0, 0.1));
        let res = compute_smc_summary(&bars, 100.41, 0.00015);
        assert_eq!(res.last_internal_break, "NONE");
        assert!(res.nearest_bull_ob.is_none());
    }
}
