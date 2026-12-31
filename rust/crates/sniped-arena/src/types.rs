//! Wire-compatible Arena models mirroring Python Pydantic schemas.

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

pub const MAX_TOTAL_HOLD_SECONDS: f64 = 3600.0;
/// Unified physical max-hold safety cap (60s single-window forced close removed).
pub const MAX_HOLD_SECONDS: f64 = MAX_TOTAL_HOLD_SECONDS;
pub const MAX_COMBO_STACKS: usize = 5;
pub const MAX_EXCHANGE_LEVERAGE: u32 = 200;
pub const DEFAULT_MARGIN_USDT: f64 = 10.0;
pub const DEFAULT_LEVERAGE: u32 = 100;

/// Real-order tactical mechanics (all symmetric, exchange-like fill economics).
pub const PYRAMID_ADD_FRAC: f64 = 0.50;
pub const TRIM_CLOSE_FRACTION: f64 = 0.50;
pub const FLIP_NOTIONAL_MULT: f64 = 1.0;
pub const TRAILING_PEAK_GIVEBACK_FRAC: f64 = 0.25;

pub const AGENT_INDICATOR_PALETTE: [&str; 8] = [
    "#38bdf8", "#f472b6", "#a78bfa", "#f5b942", "#2dd4bf", "#fb7185", "#c6ff2e", "#fb923c",
];
pub const AGENT_INDICATOR_MAX_SERIES: usize = 12;
pub const AGENT_INDICATOR_MAX_POINTS: usize = 120;
pub const AGENT_INDICATOR_TTL_SECONDS: f64 = 60.0;

pub const STARTING_BANKROLL_USDT: f64 = 1000.0;
pub const MAX_STORED_ATTRIBUTIONS: usize = 500;
pub const MAX_SYMBOL_RECENT_PNLS: usize = 500;
pub const ADMISSION_TARGET_SAMPLES: u32 = 200;
pub const ADMISSION_TARGET_TRADING_DAYS: u32 = 3;

pub fn normalize_arena_symbol(raw: &str) -> String {
    sniped_core::Symbol::parse_symbol(raw)
        .map(|sym| sym.as_str().to_string())
        .unwrap_or_else(|_| raw.trim().to_ascii_uppercase())
}

pub fn extract_utc_day(iso_ts: &str) -> Option<String> {
    let trimmed = iso_ts.trim();
    if let Ok(parsed) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(parsed.with_timezone(&Utc).format("%Y-%m-%d").to_string());
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 10
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return Some(trimmed[..10].to_string());
    }
    None
}

/// Deterministic 95% one-sided lower confidence bound (5th percentile of 1,000 bootstrap
/// sample means) for per-round Net EV in USDT.
pub fn compute_bootstrap_p05_usdt(pnls: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = pnls.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 2 {
        return None;
    }
    let first = finite[0];
    if finite.iter().all(|v| (*v - first).abs() < 1e-12) {
        return Some(py_round(first, 2));
    }

    // Seed SplitMix64 deterministically from sample count and quantized PnL stream.
    let mut seed: u64 = 0x534E_4950_4544_5035 ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &val in &finite {
        let cents = (val * 10_000.0).round() as i64 as u64;
        seed ^= cents.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        seed = seed.rotate_left(13).wrapping_add(0x94D0_49BB_1331_11EB);
    }

    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    const B: usize = 1_000;
    let n_u64 = n as u64;
    let inv_n = 1.0 / (n as f64);
    let mut means = Vec::with_capacity(B);
    for _ in 0..B {
        let mut sum = 0.0;
        for _ in 0..n {
            let idx = (((next_u64() >> 32) * n_u64) >> 32) as usize;
            sum += finite[idx];
        }
        means.push(sum * inv_n);
    }
    means.sort_by(f64::total_cmp);

    let pos = 0.05 * ((B - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(B - 1);
    let frac = pos - (lo as f64);
    let p05 = means[lo] * (1.0 - frac) + means[hi] * frac;
    Some(py_round(p05, 2))
}

/// Python-compatible `round(value, decimals)`.
///
/// Python rounds the shortest decimal representation (half-to-even on the
/// exact binary value), which matches Rust's decimal formatter more closely
/// than multiplying by powers of ten (e.g. `round(0.065, 2) == 0.07`).
pub fn py_round(value: f64, decimals: i32) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let digits = decimals.max(0) as usize;
    let formatted = format!("{value:.digits$}");
    let rounded = formatted.parse::<f64>().unwrap_or(value);
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

pub fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::AutoSi, false)
}

pub fn resolve_fee_group(symbol: &str) -> (&'static str, f64) {
    let sym = symbol.trim().to_ascii_uppercase();
    if let Ok(parsed) = sniped_core::Symbol::parse_symbol(&sym) {
        let group = parsed.fee_group();
        return (group.as_str(), group.taker_fee_rate());
    }
    // Legacy alias retained for pre-OMD-72 persisted records.
    if sym == "GLD-USDT" {
        return ("C", 0.000065);
    }
    ("B", 0.00020)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ArenaActionType {
    Long,
    Short,
    Close,
    Extend,
    Overdrive,
    Aegis,
    Flip,
    Lock,
}

impl ArenaActionType {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_uppercase().as_str() {
            "LONG" => Ok(Self::Long),
            "SHORT" => Ok(Self::Short),
            "CLOSE" => Ok(Self::Close),
            "EXTEND" => Ok(Self::Extend),
            "OVERDRIVE" => Ok(Self::Overdrive),
            "AEGIS" => Ok(Self::Aegis),
            "FLIP" => Ok(Self::Flip),
            "LOCK" => Ok(Self::Lock),
            other => Err(format!("Unknown action type: {other}")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Long => "LONG",
            Self::Short => "SHORT",
            Self::Close => "CLOSE",
            Self::Extend => "EXTEND",
            Self::Overdrive => "OVERDRIVE",
            Self::Aegis => "AEGIS",
            Self::Flip => "FLIP",
            Self::Lock => "LOCK",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ArenaRoundStatus {
    Running,
    Win,
    Loss,
}

impl ArenaRoundStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "RUNNING",
            Self::Win => "WIN",
            Self::Loss => "LOSS",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ArenaEndReason {
    TargetHit,
    Liquidated,
    TimeUp,
}

impl ArenaEndReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TargetHit => "TARGET_HIT",
            Self::Liquidated => "LIQUIDATED",
            Self::TimeUp => "TIME_UP",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ArenaPositionSide {
    Flat,
    Long,
    Short,
}

impl ArenaPositionSide {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "FLAT",
            Self::Long => "LONG",
            Self::Short => "SHORT",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ArenaSkillState {
    Ready,
    Active,
    Used,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaSkillSnapshot {
    pub code: String,
    pub name: String,
    pub hotkey: String,
    pub description: String,
    pub status: ArenaSkillState,
    pub remaining_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaTickPoint {
    pub price: f64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub flow: f64,
    pub volume: f64,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub bid_qty: Option<f64>,
    pub ask_qty: Option<f64>,
    pub timestamp: String,
}

impl ArenaTickPoint {
    pub fn from_candle(candle: &sniped_core::CandleBar) -> Self {
        let close = candle.close;
        Self {
            price: close,
            open: candle.open,
            high: candle.high,
            low: candle.low,
            close,
            flow: candle.flow,
            volume: candle.volume,
            bid: candle.bid,
            ask: candle.ask,
            bid_qty: candle.bid_qty,
            ask_qty: candle.ask_qty,
            timestamp: candle.timestamp.clone(),
        }
    }

    pub fn key(&self) -> String {
        self.timestamp.clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaEventItem {
    pub id: String,
    pub timestamp: String,
    pub message: String,
    pub tone: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaPlayerStats {
    pub rounds_played: u32,
    pub wins: u32,
    pub losses: u32,
    pub win_streak: u32,
    pub cumulative_pnl: f64,
    pub cumulative_fees: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaMarketDimensions {
    pub trend: String,
    pub volatility: String,
    pub condition: String,
    pub regime: String,
    pub pressure: String,
}

impl Default for ArenaMarketDimensions {
    fn default() -> Self {
        Self {
            trend: "FLAT".to_string(),
            volatility: "LOW".to_string(),
            condition: "NORMAL".to_string(),
            regime: "RANGE".to_string(),
            pressure: "LOW".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaAgentIndicatorPoint {
    pub timestamp: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaAgentIndicatorSeries {
    pub name: String,
    pub actor: String,
    pub color: String,
    pub overlay: bool,
    pub latest: f64,
    pub points: Vec<ArenaAgentIndicatorPoint>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum ArenaSkillCode {
    Overdrive,
    Aegis,
    Flip,
    Lock,
}

impl ArenaSkillCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Overdrive => "OVERDRIVE",
            Self::Aegis => "AEGIS",
            Self::Flip => "FLIP",
            Self::Lock => "LOCK",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArenaCompactSkill {
    pub code: ArenaSkillCode,
    pub status: ArenaSkillState,
}

/// Zero-history, zero-indicator lightweight round summary for `lite=1` agent streams.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaLiteRoundSummary {
    pub round_id: Uuid,
    pub round_number: u32,
    pub symbol: String,
    pub status: ArenaRoundStatus,
    pub end_reason: Option<ArenaEndReason>,
    pub initial_margin: f64,
    pub target_profit: f64,
    pub base_leverage: u32,
    pub effective_leverage: u32,
    pub duration_seconds: f64,
    pub remaining_seconds: f64,
    pub timer_active: bool,
    pub balance: f64,
    pub unrealized_pnl: f64,
    pub equity: f64,
    pub net_pnl: f64,
    pub peak_pnl: f64,
    pub fee_group: String,
    pub taker_fee_rate: f64,
    pub fees_paid: f64,
    pub trade_count: u32,
    pub position_side: ArenaPositionSide,
    pub position_stacks: usize,
    pub entry_price: Option<f64>,
    pub liquidation_price: Option<f64>,
    pub target_price: Option<f64>,
    pub mark_price: f64,
    pub flow: f64,
    pub trailing_lock_armed: bool,
    pub trailing_peak_pnl: Option<f64>,
    pub skills: [ArenaCompactSkill; 4],
    pub events: Vec<ArenaEventItem>,
    pub stats: ArenaPlayerStats,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaRoundSnapshot {
    pub round_id: Uuid,
    pub round_number: u32,
    pub symbol: String,
    pub status: ArenaRoundStatus,
    pub end_reason: Option<ArenaEndReason>,
    pub initial_margin: f64,
    pub target_profit: f64,
    pub base_leverage: u32,
    pub effective_leverage: u32,
    pub duration_seconds: f64,
    pub remaining_seconds: f64,
    pub timer_active: bool,
    pub balance: f64,
    pub unrealized_pnl: f64,
    pub equity: f64,
    pub net_pnl: f64,
    pub peak_pnl: f64,
    pub fee_group: String,
    pub taker_fee_rate: f64,
    pub fees_paid: f64,
    pub trade_count: u32,
    pub position_side: ArenaPositionSide,
    pub position_stacks: usize,
    pub entry_price: Option<f64>,
    pub liquidation_price: Option<f64>,
    pub target_price: Option<f64>,
    pub mark_price: f64,
    pub flow: f64,
    pub market_dimensions: ArenaMarketDimensions,
    pub trailing_lock_armed: bool,
    pub trailing_peak_pnl: Option<f64>,
    pub skills: Vec<ArenaSkillSnapshot>,
    pub history: Vec<ArenaTickPoint>,
    pub events: Vec<ArenaEventItem>,
    pub stats: ArenaPlayerStats,
    pub agent_indicators: Vec<ArenaAgentIndicatorSeries>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ArenaAgentMode {
    Manual,
    S1Auto,
    LlmDirect,
    Dual,
}

impl ArenaAgentMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "MANUAL",
            Self::S1Auto => "S1_AUTO",
            Self::LlmDirect => "LLM_DIRECT",
            Self::Dual => "DUAL",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_uppercase().as_str() {
            "MANUAL" => Ok(Self::Manual),
            "S1_AUTO" => Ok(Self::S1Auto),
            "LLM_DIRECT" => Ok(Self::LlmDirect),
            "DUAL" => Ok(Self::Dual),
            other => Err(format!("Invalid agent mode: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArenaDirectionalBias {
    #[serde(rename = "BOTH")]
    Both,
    #[serde(rename = "LONG_ONLY")]
    LongOnly,
    #[serde(rename = "SHORT_ONLY")]
    ShortOnly,
}

impl ArenaDirectionalBias {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_uppercase().as_str() {
            "BOTH" => Ok(Self::Both),
            "LONG_ONLY" => Ok(Self::LongOnly),
            "SHORT_ONLY" => Ok(Self::ShortOnly),
            other => Err(format!("Invalid directional_bias: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArenaSmcZoneGate {
    #[serde(rename = "ANY")]
    Any,
    #[serde(rename = "DISCOUNT_PREMIUM")]
    DiscountPremium,
    #[serde(rename = "OB_OR_FVG")]
    ObOrFvg,
}

impl ArenaSmcZoneGate {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_uppercase().as_str() {
            "ANY" => Ok(Self::Any),
            "DISCOUNT_PREMIUM" => Ok(Self::DiscountPremium),
            "OB_OR_FVG" => Ok(Self::ObOrFvg),
            other => Err(format!("Invalid smc_zone_gate: {other}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ArenaAgentPolicy {
    pub policy_version: u32,
    pub updated_at: String,
    pub updated_by: String,
    pub note: String,
    pub mode: ArenaAgentMode,
    pub paused: bool,
    pub symbol: String,
    pub initial_margin: u32,
    pub base_leverage: u32,
    pub directional_bias: ArenaDirectionalBias,
    pub microfm_threshold: f64,
    pub min_fire_score: u32,
    pub smc_zone_gate: ArenaSmcZoneGate,
    pub max_vol_bps: f64,
    pub combo_max_stacks: u32,
    pub tp_roe_pct: f64,
    pub sl_roe_pct: f64,
    pub aegis_roe_pct: f64,
    pub lock_arm_roe_pct: f64,
    pub overdrive_on_bos: bool,
    pub flip_on_choch: bool,
    pub auto_next_round: bool,
}

impl Default for ArenaAgentPolicy {
    fn default() -> Self {
        Self {
            policy_version: 1,
            updated_at: now_iso(),
            updated_by: "SYSTEM".to_string(),
            note: "Default dual-speed sniper policy".to_string(),
            mode: ArenaAgentMode::Dual,
            paused: false,
            symbol: "ETH-USDT".to_string(),
            initial_margin: 10,
            base_leverage: 100,
            directional_bias: ArenaDirectionalBias::Both,
            microfm_threshold: 0.60,
            min_fire_score: 2,
            smc_zone_gate: ArenaSmcZoneGate::Any,
            max_vol_bps: 35.0,
            combo_max_stacks: 2,
            tp_roe_pct: 45.0,
            sl_roe_pct: -35.0,
            aegis_roe_pct: -60.0,
            lock_arm_roe_pct: 30.0,
            overdrive_on_bos: true,
            flip_on_choch: false,
            auto_next_round: true,
        }
    }
}

/// Partial policy update with Pydantic-like optional fields.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ArenaPolicyPatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ArenaAgentMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_margin: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_leverage: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub directional_bias: Option<ArenaDirectionalBias>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub microfm_threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_fire_score: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smc_zone_gate: Option<ArenaSmcZoneGate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_vol_bps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub combo_max_stacks: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tp_roe_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sl_roe_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aegis_roe_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock_arm_roe_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overdrive_on_bos: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flip_on_choch: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_next_round: Option<bool>,
}

impl ArenaPolicyPatch {
    pub fn is_empty(&self) -> bool {
        self.mode.is_none()
            && self.paused.is_none()
            && self.symbol.is_none()
            && self.initial_margin.is_none()
            && self.base_leverage.is_none()
            && self.directional_bias.is_none()
            && self.microfm_threshold.is_none()
            && self.min_fire_score.is_none()
            && self.smc_zone_gate.is_none()
            && self.max_vol_bps.is_none()
            && self.combo_max_stacks.is_none()
            && self.tp_roe_pct.is_none()
            && self.sl_roe_pct.is_none()
            && self.aegis_roe_pct.is_none()
            && self.lock_arm_roe_pct.is_none()
            && self.overdrive_on_bos.is_none()
            && self.flip_on_choch.is_none()
            && self.auto_next_round.is_none()
    }

    pub fn validate(&self) -> Result<(), String> {
        if let Some(value) = self.symbol.as_ref() {
            let normalized = value.trim();
            if normalized.is_empty() || normalized.chars().count() > 24 {
                return Err("symbol must be between 1 and 24 characters".to_string());
            }
        }
        if let Some(value) = self.initial_margin {
            if !matches!(value, 1 | 5 | 10) {
                return Err("initial_margin must be one of 1, 5, 10".to_string());
            }
        }
        if let Some(value) = self.base_leverage {
            if !matches!(value, 50 | 100 | 200) {
                return Err("base_leverage must be one of 50, 100, 200".to_string());
            }
        }
        if let Some(value) = self.microfm_threshold {
            if !(0.0..=1.0).contains(&value) {
                return Err("microfm_threshold must be between 0.0 and 1.0".to_string());
            }
        }
        if let Some(value) = self.min_fire_score {
            if value > 4 {
                return Err("min_fire_score must be between 0 and 4".to_string());
            }
        }
        if let Some(value) = self.max_vol_bps {
            if !(1.0..=500.0).contains(&value) {
                return Err("max_vol_bps must be between 1 and 500".to_string());
            }
        }
        if let Some(value) = self.combo_max_stacks {
            if !(1..=5).contains(&value) {
                return Err("combo_max_stacks must be between 1 and 5".to_string());
            }
        }
        if let Some(value) = self.tp_roe_pct {
            if !(2.0..=200.0).contains(&value) {
                return Err("tp_roe_pct must be between 2 and 200".to_string());
            }
        }
        if let Some(value) = self.sl_roe_pct {
            if !(-100.0..=-2.0).contains(&value) {
                return Err("sl_roe_pct must be between -100 and -2".to_string());
            }
        }
        if let Some(value) = self.aegis_roe_pct {
            if !(-98.0..=-5.0).contains(&value) {
                return Err("aegis_roe_pct must be between -98 and -5".to_string());
            }
        }
        if let Some(value) = self.lock_arm_roe_pct {
            if !(5.0..=150.0).contains(&value) {
                return Err("lock_arm_roe_pct must be between 5 and 150".to_string());
            }
        }
        Ok(())
    }

    /// Human-readable diff summary used for policy event messages.
    pub fn summary_parts(&self) -> Vec<String> {
        let mut parts = Vec::new();
        if let Some(value) = self.paused {
            parts.push(format!("paused={value}"));
        }
        if let Some(value) = self.mode {
            parts.push(format!("mode={}", value.as_str()));
        }
        if let Some(value) = self.initial_margin {
            parts.push(format!("initial_margin={value}"));
        }
        if let Some(value) = self.base_leverage {
            parts.push(format!("base_leverage={value}"));
        }
        if let Some(value) = self.directional_bias {
            parts.push(format!(
                "directional_bias={}",
                match value {
                    ArenaDirectionalBias::Both => "BOTH",
                    ArenaDirectionalBias::LongOnly => "LONG_ONLY",
                    ArenaDirectionalBias::ShortOnly => "SHORT_ONLY",
                }
            ));
        }
        if let Some(value) = self.microfm_threshold {
            parts.push(format!("microfm_threshold={value}"));
        }
        if let Some(value) = self.min_fire_score {
            parts.push(format!("min_fire_score={value}"));
        }
        if let Some(value) = self.smc_zone_gate {
            parts.push(format!(
                "smc_zone_gate={}",
                match value {
                    ArenaSmcZoneGate::Any => "ANY",
                    ArenaSmcZoneGate::DiscountPremium => "DISCOUNT_PREMIUM",
                    ArenaSmcZoneGate::ObOrFvg => "OB_OR_FVG",
                }
            ));
        }
        if let Some(value) = self.max_vol_bps {
            parts.push(format!("max_vol_bps={value}"));
        }
        if let Some(value) = self.combo_max_stacks {
            parts.push(format!("combo_max_stacks={value}"));
        }
        if let Some(value) = self.tp_roe_pct {
            parts.push(format!("tp_roe_pct={value}"));
        }
        if let Some(value) = self.sl_roe_pct {
            parts.push(format!("sl_roe_pct={value}"));
        }
        if let Some(value) = self.aegis_roe_pct {
            parts.push(format!("aegis_roe_pct={value}"));
        }
        if let Some(value) = self.lock_arm_roe_pct {
            parts.push(format!("lock_arm_roe_pct={value}"));
        }
        if let Some(value) = self.overdrive_on_bos {
            parts.push(format!("overdrive_on_bos={value}"));
        }
        if let Some(value) = self.flip_on_choch {
            parts.push(format!("flip_on_choch={value}"));
        }
        if let Some(value) = self.auto_next_round {
            parts.push(format!("auto_next_round={value}"));
        }
        parts.retain(|part| !part.starts_with("symbol="));
        parts
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ArenaConditionalTriggers {
    pub enabled: bool,
    pub actor: String,
    pub note: String,
    pub long_when: Option<String>,
    pub short_when: Option<String>,
    pub close_when: Option<String>,
    pub flip_when: Option<String>,
    pub overdrive_roe_pct: Option<f64>,
    pub lock_roe_pct: Option<f64>,
    pub aegis_roe_pct: Option<f64>,
    pub tp_roe_pct: Option<f64>,
    pub sl_roe_pct: Option<f64>,
    pub min_remaining_sec: f64,
    pub cooldown_sec: f64,
    pub auto_next_round: bool,
    pub indicator_formulas: BTreeMap<String, String>,
    pub version: u32,
    pub updated_at: Option<String>,
    pub last_fired_action: Option<String>,
    pub last_fired_at: Option<String>,
}

impl Default for ArenaConditionalTriggers {
    fn default() -> Self {
        Self {
            enabled: false,
            actor: "EXTERNAL AI".to_string(),
            note: String::new(),
            long_when: None,
            short_when: None,
            close_when: None,
            flip_when: None,
            overdrive_roe_pct: None,
            lock_roe_pct: None,
            aegis_roe_pct: None,
            tp_roe_pct: None,
            sl_roe_pct: None,
            min_remaining_sec: 10.0,
            cooldown_sec: 8.0,
            auto_next_round: false,
            indicator_formulas: BTreeMap::new(),
            version: 0,
            updated_at: None,
            last_fired_action: None,
            last_fired_at: None,
        }
    }
}

impl ArenaConditionalTriggers {
    pub fn validate(&self) -> Result<(), String> {
        if self.actor.is_empty() || self.actor.chars().count() > 40 {
            return Err("actor must be between 1 and 40 characters".to_string());
        }
        if self.note.chars().count() > 240 {
            return Err("note must be at most 240 characters".to_string());
        }
        for (name, expr) in [
            ("long_when", &self.long_when),
            ("short_when", &self.short_when),
            ("close_when", &self.close_when),
            ("flip_when", &self.flip_when),
        ] {
            if let Some(expr) = expr {
                if expr.chars().count() > 400 {
                    return Err(format!("{name} exceeds 400 characters"));
                }
                crate::formula::compile_formula(expr)
                    .map_err(|error| format!("Invalid {name}: {error}"))?;
            }
        }
        if let Some(value) = self.overdrive_roe_pct {
            if !(1.0..=200.0).contains(&value) {
                return Err("overdrive_roe_pct must be between 1 and 200".to_string());
            }
        }
        if let Some(value) = self.lock_roe_pct {
            if !(3.0..=200.0).contains(&value) {
                return Err("lock_roe_pct must be between 3 and 200".to_string());
            }
        }
        if let Some(value) = self.aegis_roe_pct {
            if !(-98.0..=-2.0).contains(&value) {
                return Err("aegis_roe_pct must be between -98 and -2".to_string());
            }
        }
        if let Some(value) = self.tp_roe_pct {
            if !(2.0..=200.0).contains(&value) {
                return Err("tp_roe_pct must be between 2 and 200".to_string());
            }
        }
        if let Some(value) = self.sl_roe_pct {
            if !(-100.0..=-2.0).contains(&value) {
                return Err("sl_roe_pct must be between -100 and -2".to_string());
            }
        }
        if !(0.0..=59.0).contains(&self.min_remaining_sec) {
            return Err("min_remaining_sec must be between 0 and 59".to_string());
        }
        if !(0.5..=60.0).contains(&self.cooldown_sec) {
            return Err("cooldown_sec must be between 0.5 and 60".to_string());
        }
        if self.indicator_formulas.len() > 8 {
            return Err("At most 8 indicator_formulas are allowed.".to_string());
        }
        for (name, expr) in &self.indicator_formulas {
            let clean_name = name.trim();
            if clean_name.is_empty() || clean_name.chars().count() > 24 {
                return Err(format!("Invalid indicator name '{name}'."));
            }
            crate::formula::compile_formula(expr)
                .map_err(|error| format!("Invalid indicator '{name}': {error}"))?;
        }
        Ok(())
    }
}

fn default_attribution_direction() -> String {
    "FLAT".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaRoundAttribution {
    pub round_number: u32,
    pub symbol: String,
    #[serde(default = "default_attribution_direction")]
    pub direction: String,
    pub outcome: String,
    pub end_reason: String,
    pub initial_margin: f64,
    pub base_leverage: u32,
    pub net_pnl: f64,
    pub net_roe_pct: f64,
    pub mfe_roe_pct: f64,
    pub mae_roe_pct: f64,
    pub trade_count: u32,
    pub hold_seconds: f64,
    pub actor: String,
    pub policy_version: u32,
    pub settled_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ArenaSymbolStatsRecord {
    pub rounds: u32,
    pub wins: u32,
    pub losses: u32,
    pub net_pnl_usdt: f64,
    pub best_trade_usdt: Option<f64>,
    pub worst_trade_usdt: Option<f64>,
    #[serde(default)]
    pub notional_sum_usdt: f64,
    #[serde(default)]
    pub settled_days: BTreeSet<String>,
    #[serde(default)]
    pub peak_equity_usdt: f64,
    #[serde(default)]
    pub max_drawdown_pct: f64,
    #[serde(default)]
    pub recent_pnls: Vec<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PersistedPlayerStats {
    pub rounds_started: u32,
    pub rounds_played: u32,
    pub wins: u32,
    pub losses: u32,
    pub win_streak: u32,
    pub cumulative_pnl: f64,
    pub cumulative_fees: f64,
    #[serde(default)]
    pub gross_profit_usdt: f64,
    #[serde(default)]
    pub gross_loss_usdt: f64,
    #[serde(default)]
    pub peak_account_equity_usdt: f64,
    #[serde(default)]
    pub max_account_drawdown_pct: f64,
    #[serde(default)]
    pub last_settled_at: Option<String>,
    pub by_symbol: BTreeMap<String, ArenaSymbolStatsRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ArenaScoreboardGates {
    pub samples_200: bool,
    pub days_3: bool,
    pub positive_ev: bool,
    pub positive_p05: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaScoreboardSymbolRow {
    pub symbol: String,
    pub fee_group: String,
    pub samples: u32,
    pub target_samples: u32,
    pub rounds: u32,
    pub wins: u32,
    pub losses: u32,
    pub trading_days: f64,
    pub target_trading_days: u32,
    pub win_rate_pct: f64,
    pub net_ev_usdt: f64,
    pub net_ev_bp: f64,
    pub bootstrap_p05_usdt: Option<f64>,
    pub max_drawdown_pct: f64,
    pub net_pnl_usdt: f64,
    pub avg_pnl_usdt: f64,
    pub best_trade_usdt: f64,
    pub worst_trade_usdt: f64,
    pub gates: ArenaScoreboardGates,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaTradeHistoryRow {
    pub round_number: u32,
    pub settled_at: String,
    pub symbol: String,
    pub direction: String,
    pub outcome: String,
    pub end_reason: String,
    pub hold_seconds: f64,
    pub mfe_pct: f64,
    pub mae_pct: f64,
    pub net_pnl_usdt: f64,
    pub actor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaScoreboardResponse {
    pub starting_bankroll_usdt: f64,
    pub account_equity_usdt: f64,
    pub cumulative_pnl_usdt: f64,
    pub roi_pct: f64,
    pub rounds_played: u32,
    pub wins: u32,
    pub losses: u32,
    pub win_rate_pct: f64,
    pub win_streak: u32,
    #[serde(default)]
    pub payoff_ratio: Option<f64>,
    #[serde(default)]
    pub profit_factor: Option<f64>,
    #[serde(default)]
    pub max_dd_pct: f64,
    #[serde(default)]
    pub net_ev_usd: f64,
    pub arenas: Vec<ArenaScoreboardSymbolRow>,
    pub trade_history: Vec<ArenaTradeHistoryRow>,
}

/// Strictly non-sensitive registered player metadata passed into leaderboard aggregation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArenaLeaderboardPlayerSeed {
    pub user_id: Uuid,
    pub username: String,
    pub display_name: String,
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaLeaderboardEntry {
    pub rank: u32,
    pub user_id: Uuid,
    pub username: String,
    pub display_name: String,
    pub is_self: bool,
    pub initial_capital: f64,
    pub current_equity: f64,
    pub cumulative_net_pnl: f64,
    pub roi_pct: f64,
    pub total_rounds: u32,
    pub wins: u32,
    pub losses: u32,
    pub win_rate_pct: f64,
    pub payoff_ratio: Option<f64>,
    pub profit_factor: Option<f64>,
    pub max_dd_pct: f64,
    pub net_ev_usd: f64,
    pub active_arenas: u32,
    pub actor_tags: Vec<String>,
    pub last_settled_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaLeaderboardResponse {
    pub updated_at: String,
    pub total_players: usize,
    pub active_players: usize,
    pub entries: Vec<ArenaLeaderboardEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArenaPlayerScoreboardResponse {
    pub user_id: Uuid,
    pub username: String,
    pub display_name: String,
    pub is_self: bool,
    pub active_arenas: u32,
    pub actor_tags: Vec<String>,
    pub last_settled_at: Option<String>,
    #[serde(flatten)]
    pub scoreboard: ArenaScoreboardResponse,
}

/// Normalize an execution actor label by trimming per-symbol suffixes such as `-SUI-USDT`,
/// `_BTC_USDT`, or base-asset tags like `-HYPE` / `-NVDA` so multi-symbol agents collapse cleanly
/// (e.g. `MICROFM-V4R2-SUI-USDT` -> `MICROFM-V4R2`, `MESOMICRO-V2-HYPE` -> `MESOMICRO-V2`).
pub fn normalize_actor_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut upper: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                c.to_ascii_uppercase()
            } else {
                c
            }
        })
        .collect();
    if matches!(upper.as_str(), "SYSTEM" | "NONE" | "UNKNOWN") {
        return None;
    }
    let mut stripped_symbol = false;
    for suffix in ["-USDT", "_USDT"] {
        if let Some(without_quote) = upper.strip_suffix(suffix) {
            if let Some(sep_idx) = without_quote.rfind(['-', '_']) {
                let base_asset = &without_quote[sep_idx + 1..];
                let prefix = without_quote[..sep_idx].trim();
                if !prefix.is_empty()
                    && (2..=10).contains(&base_asset.len())
                    && base_asset.chars().all(|c| c.is_ascii_alphanumeric())
                {
                    upper = prefix.to_string();
                    stripped_symbol = true;
                    break;
                }
            }
        }
    }
    if !stripped_symbol {
        if let Some(sep_idx) = upper.rfind(['-', '_']) {
            let tail = &upper[sep_idx + 1..];
            let prefix = upper[..sep_idx].trim();
            let is_known_arena_base = sniped_core::Symbol::ARENA_MARKETS.iter().any(|sym| {
                sym.as_str()
                    .strip_suffix("-USDT")
                    .is_some_and(|base| base.eq_ignore_ascii_case(tail))
            });
            if !prefix.is_empty() && is_known_arena_base {
                upper = prefix.to_string();
            }
        }
    }
    let clean = upper.trim();
    if clean.is_empty() {
        None
    } else {
        Some(clean.to_string())
    }
}

/// Infer an AI model tag from a player's `display_name` or `username` when the account is a
/// dedicated AI player (such as `MESOMICRO-V2` / `mesomicro_v2` or `MICROFM-V4R2`).
pub fn infer_ai_identity_tag(display_name: &str, username: &str) -> Option<String> {
    for candidate in [display_name, username] {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            continue;
        }
        let upper = trimmed.to_ascii_uppercase();
        if upper.contains("VERIFY") {
            continue;
        }
        let normalized = upper.replace('_', "-");
        let is_ai = [
            "MICROFM",
            "MESOMICRO",
            "MESOFM",
            "ORION",
            "GEMINI",
            "S1-",
            "S2-",
            "AGENT-",
            "-AGENT",
            "-BOT",
        ]
        .iter()
        .any(|needle| normalized.contains(needle));
        if is_ai {
            return normalize_actor_tag(&normalized);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistedUserArenaState {
    pub user_id: Uuid,
    #[serde(default)]
    pub policy: Option<ArenaAgentPolicy>,
    #[serde(default)]
    pub triggers: Option<ArenaConditionalTriggers>,
    #[serde(default)]
    pub stats: PersistedPlayerStats,
    #[serde(default)]
    pub attributions: Vec<ArenaRoundAttribution>,
    #[serde(default = "now_iso")]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PersistedArenaSnapshot {
    pub version: u32,
    pub updated_at: String,
    pub users: BTreeMap<Uuid, PersistedUserArenaState>,
}

/// Helper for server request deserialization of policy patch.
pub fn policy_patch_from_value(value: &Value) -> Result<ArenaPolicyPatch, String> {
    let Some(object) = value.as_object() else {
        return Err("policy payload must be a JSON object".to_string());
    };
    let allowed = [
        "mode",
        "paused",
        "symbol",
        "initial_margin",
        "base_leverage",
        "directional_bias",
        "microfm_threshold",
        "min_fire_score",
        "smc_zone_gate",
        "max_vol_bps",
        "combo_max_stacks",
        "tp_roe_pct",
        "sl_roe_pct",
        "aegis_roe_pct",
        "lock_arm_roe_pct",
        "overdrive_on_bos",
        "flip_on_choch",
        "auto_next_round",
    ];
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Extra inputs are not permitted: {key}"));
        }
    }
    let patch = ArenaPolicyPatch {
        mode: match object.get("mode") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(ArenaAgentMode::parse(text)?),
            Some(_) => return Err("mode must be a string".to_string()),
        },
        paused: parse_opt_bool(object, "paused")?,
        symbol: parse_opt_string(object, "symbol")?,
        initial_margin: parse_opt_u32(object, "initial_margin")?,
        base_leverage: parse_opt_u32(object, "base_leverage")?,
        directional_bias: match object.get("directional_bias") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(ArenaDirectionalBias::parse(text)?),
            Some(_) => return Err("directional_bias must be a string".to_string()),
        },
        microfm_threshold: parse_opt_f64(object, "microfm_threshold")?,
        min_fire_score: parse_opt_u32(object, "min_fire_score")?,
        smc_zone_gate: match object.get("smc_zone_gate") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(ArenaSmcZoneGate::parse(text)?),
            Some(_) => return Err("smc_zone_gate must be a string".to_string()),
        },
        max_vol_bps: parse_opt_f64(object, "max_vol_bps")?,
        combo_max_stacks: parse_opt_u32(object, "combo_max_stacks")?,
        tp_roe_pct: parse_opt_f64(object, "tp_roe_pct")?,
        sl_roe_pct: parse_opt_f64(object, "sl_roe_pct")?,
        aegis_roe_pct: parse_opt_f64(object, "aegis_roe_pct")?,
        lock_arm_roe_pct: parse_opt_f64(object, "lock_arm_roe_pct")?,
        overdrive_on_bos: parse_opt_bool(object, "overdrive_on_bos")?,
        flip_on_choch: parse_opt_bool(object, "flip_on_choch")?,
        auto_next_round: parse_opt_bool(object, "auto_next_round")?,
    };
    patch.validate()?;
    Ok(patch)
}

fn parse_opt_bool(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{key} must be a boolean")),
    }
}

fn parse_opt_u32(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<u32>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| format!("{key} must be an integer")),
        Some(_) => Err(format!("{key} must be an integer")),
    }
}

fn parse_opt_f64(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<f64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number")),
        Some(_) => Err(format!("{key} must be a number")),
    }
}

fn parse_opt_string(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(format!("{key} must be a string")),
    }
}
