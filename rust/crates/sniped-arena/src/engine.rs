//! Pure-Rust `PerpetualArenaEngine` mirroring the Python Arena service.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use serde_json::Value;
use uuid::Uuid;

use crate::features::{compute_lite_arena_features, ArenaLiteFeatures};
use crate::persistence::ArenaPersistenceNotifier;
use crate::provider::{ArenaMarket, MarketTickInputs};
use crate::types::*;

#[derive(Debug, Clone, PartialEq)]
pub enum ArenaError {
    RoundNotFound,
    RoundFinished,
    AgentPaused,
    SlippageExceeded(String),
    InvalidValue(String),
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArenaError::RoundNotFound => write!(formatter, "Arena round not found."),
            ArenaError::RoundFinished => write!(formatter, "Round has already settled."),
            ArenaError::AgentPaused => write!(formatter, "Agent execution is paused by operator."),
            ArenaError::SlippageExceeded(message) => write!(formatter, "{message}"),
            ArenaError::InvalidValue(message) => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for ArenaError {}

pub trait ArenaClock: Send + Sync {
    fn now_secs(&self) -> f64;

    fn now_utc_iso(&self) -> String {
        now_iso()
    }
}

#[derive(Debug)]
pub struct SystemArenaClock {
    start: Instant,
}

impl SystemArenaClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemArenaClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ArenaClock for SystemArenaClock {
    fn now_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

#[derive(Debug)]
pub struct ManualArenaClock {
    secs: Mutex<f64>,
}

impl ManualArenaClock {
    pub fn new(secs: f64) -> Self {
        Self {
            secs: Mutex::new(secs),
        }
    }

    pub fn set(&self, secs: f64) {
        *self.secs.lock() = secs;
    }

    pub fn advance(&self, delta: f64) {
        *self.secs.lock() += delta;
    }
}

impl ArenaClock for ManualArenaClock {
    fn now_secs(&self) -> f64 {
        *self.secs.lock()
    }

    fn now_utc_iso(&self) -> String {
        let secs = *self.secs.lock();
        if secs.is_finite() && secs >= 946_684_800.0 {
            let whole = secs.floor() as i64;
            let nanos = ((secs - (whole as f64)).clamp(0.0, 0.999_999_999) * 1_000_000_000.0) as u32;
            if let Some(dt) = DateTime::<Utc>::from_timestamp(whole, nanos) {
                return dt.to_rfc3339_opts(SecondsFormat::AutoSi, false);
            }
        }
        now_iso()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ActionOptions {
    pub actor: Option<String>,
    pub confidence: Option<f64>,
    pub reason: Option<String>,
    pub ref_price: Option<f64>,
    pub max_slippage_bps: Option<f64>,
}

#[derive(Debug, Clone)]
struct RoundRecord {
    round_id: Uuid,
    user_id: Uuid,
    round_number: u32,
    symbol: String,
    status: ArenaRoundStatus,
    end_reason: Option<ArenaEndReason>,
    finished_remaining_seconds: Option<f64>,
    clip_margin: f64,
    initial_margin: f64,
    target_profit: f64,
    base_leverage: u32,
    balance: f64,
    window_elapsed_seconds: f64,
    window_started_mono: Option<f64>,
    total_hold_elapsed_seconds: f64,
    position_side: ArenaPositionSide,
    last_traded_side: ArenaPositionSide,
    position_stacks: usize,
    entry_price: Option<f64>,
    entry_notional: f64,
    peak_pnl: f64,
    fees_paid: f64,
    trade_count: u32,
    last_price: f64,
    last_flow: f64,
    last_bid: Option<f64>,
    last_ask: Option<f64>,
    dimensions: ArenaMarketDimensions,
    pyramid_used: bool,
    trim_used: bool,
    flip_used: bool,
    lock_used: bool,
    trailing_lock_armed: bool,
    trailing_peak_pnl: Option<f64>,
    trailing_floor_pnl: Option<f64>,
    history: Vec<ArenaTickPoint>,
    last_bar_ts_ns: Option<i64>,
    last_tick_sec: Option<i64>,
    mfe_roe_pct: f64,
    mae_roe_pct: f64,
    last_actor: String,
    policy_version_at_entry: u32,
    events: Vec<ArenaEventItem>,
    settled_in_stats: bool,
}

#[derive(Debug, Clone)]
struct IndicatorBuffer {
    name: String,
    actor: String,
    color: String,
    overlay: bool,
    updated_mono: f64,
    points: Vec<ArenaAgentIndicatorPoint>,
}

#[derive(Debug, Default)]
struct UserState {
    policy: Option<ArenaAgentPolicy>,
    stats: PersistedPlayerStats,
    attributions: Vec<ArenaRoundAttribution>,
    indicators: Vec<(String, IndicatorBuffer)>,
    triggers: Option<ArenaConditionalTriggers>,
    dirty_generation: u64,
}

impl UserState {
    fn policy(&mut self) -> &mut ArenaAgentPolicy {
        self.policy.get_or_insert_with(ArenaAgentPolicy::default)
    }

    fn triggers(&mut self) -> &mut ArenaConditionalTriggers {
        self.triggers
            .get_or_insert_with(ArenaConditionalTriggers::default)
    }
}

const MAX_RETAINED_SETTLED_ROUNDS_PER_USER: usize = 128;
const HUD_HTTP_POLL_TTL_SECONDS: f64 = 12.0;

#[derive(Debug, Default)]
struct HudSubscriptionState {
    ws_viewers: HashMap<(Uuid, String), usize>,
    http_polls: HashMap<(Uuid, String), f64>,
}

#[derive(Debug, Clone)]
pub struct ArenaLitePollResult {
    pub round_id: Uuid,
    pub status: ArenaRoundStatus,
    pub position_side: ArenaPositionSide,
    pub policy: ArenaAgentPolicy,
    pub round_summary: ArenaLiteRoundSummary,
    pub recent_bars: Vec<ArenaTickPoint>,
    pub features: ArenaLiteFeatures,
    pub hud_active: bool,
    pub full_round_if_new: Option<ArenaRoundSnapshot>,
}

#[derive(Debug, Default)]
struct InnerState {
    rounds: HashMap<Uuid, RoundRecord>,
    active_rounds_by_user_symbol: HashMap<(Uuid, String), Uuid>,
    user_active_symbol: HashMap<Uuid, String>,
    users: HashMap<Uuid, UserState>,
}

impl InnerState {
    fn active_round_ids_for_user(&self, user_id: Uuid) -> Vec<Uuid> {
        let mut ids: Vec<Uuid> = self
            .active_rounds_by_user_symbol
            .iter()
            .filter_map(|((uid, _), round_id)| (*uid == user_id).then_some(*round_id))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn prune_settled_rounds_for_user(&mut self, user_id: Uuid) {
        let active_ids: HashSet<Uuid> = self
            .active_rounds_by_user_symbol
            .iter()
            .filter_map(|((uid, _), round_id)| (*uid == user_id).then_some(*round_id))
            .collect();
        let mut inactive_settled: Vec<(u32, Uuid)> = self
            .rounds
            .iter()
            .filter_map(|(round_id, rec)| {
                (rec.user_id == user_id
                    && rec.status != ArenaRoundStatus::Running
                    && !active_ids.contains(round_id))
                .then_some((rec.round_number, *round_id))
            })
            .collect();
        if inactive_settled.len() <= MAX_RETAINED_SETTLED_ROUNDS_PER_USER {
            return;
        }
        inactive_settled.sort_unstable_by_key(|(round_number, _)| *round_number);
        let remove_count = inactive_settled.len() - MAX_RETAINED_SETTLED_ROUNDS_PER_USER;
        for (_, round_id) in inactive_settled.into_iter().take(remove_count) {
            self.rounds.remove(&round_id);
        }
    }
}

/// Shared server-authoritative Arena round engine.
#[derive(Clone)]
pub struct ArenaEngine {
    clock: Arc<dyn ArenaClock>,
    market: Arc<dyn ArenaMarket>,
    state: Arc<Mutex<InnerState>>,
    hud_subs: Arc<Mutex<HudSubscriptionState>>,
    persistence: Option<Arc<dyn ArenaPersistenceNotifier>>,
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn sanitize_bbo(bid: Option<f64>, ask: Option<f64>) -> Option<(f64, f64)> {
    let bid = bid?;
    let ask = ask?;
    if bid.is_finite() && ask.is_finite() && bid > 0.0 && ask >= bid {
        Some((bid, ask))
    } else {
        None
    }
}

fn fmt_money(value: f64) -> String {
    let raw = format!("{value:.2}");
    let (sign, digits) = match raw.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", raw.as_str()),
    };
    let mut parts = digits.split('.');
    let integer = parts.next().unwrap_or("0");
    let fraction = parts.next().unwrap_or("00");
    let mut grouped = String::new();
    let chars: Vec<char> = integer.chars().collect();
    for (index, character) in chars.iter().enumerate() {
        if index > 0 && (chars.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(*character);
    }
    format!("{sign}{grouped}.{fraction}")
}

impl ArenaEngine {
    pub fn new(market: Arc<dyn ArenaMarket>) -> Self {
        Self::with_clock(Arc::new(SystemArenaClock::new()), market)
    }

    pub fn with_clock(clock: Arc<dyn ArenaClock>, market: Arc<dyn ArenaMarket>) -> Self {
        Self {
            clock,
            market,
            state: Arc::new(Mutex::new(InnerState::default())),
            hud_subs: Arc::new(Mutex::new(HudSubscriptionState::default())),
            persistence: None,
        }
    }

    pub fn set_hud_ws_subscribed(&self, user_id: Uuid, symbol: &str, subscribed: bool) {
        let norm = normalize_arena_symbol(symbol);
        if norm.is_empty() {
            return;
        }
        let mut guard = self.hud_subs.lock();
        let key = (user_id, norm);
        if subscribed {
            *guard.ws_viewers.entry(key).or_insert(0) += 1;
        } else if let Some(count) = guard.ws_viewers.get_mut(&key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                guard.ws_viewers.remove(&key);
            }
        }
    }

    pub fn touch_hud_http_poll(&self, user_id: Uuid, symbol: &str) {
        let norm = normalize_arena_symbol(symbol);
        if norm.is_empty() {
            return;
        }
        let now_mono = self.clock.now_secs();
        let mut guard = self.hud_subs.lock();
        guard.http_polls.insert((user_id, norm), now_mono);
        if guard.http_polls.len() > 256 {
            guard
                .http_polls
                .retain(|_, last| now_mono - *last <= HUD_HTTP_POLL_TTL_SECONDS * 2.0);
        }
    }

    pub fn is_hud_subscribed(&self, user_id: Uuid, symbol: &str) -> bool {
        let norm = normalize_arena_symbol(symbol);
        if norm.is_empty() {
            return false;
        }
        let now_mono = self.clock.now_secs();
        let guard = self.hud_subs.lock();
        let key = (user_id, norm);
        if guard.ws_viewers.get(&key).copied().unwrap_or(0) > 0 {
            return true;
        }
        guard
            .http_polls
            .get(&key)
            .is_some_and(|last| now_mono - *last <= HUD_HTTP_POLL_TTL_SECONDS)
    }

    pub fn with_persistence(
        mut self,
        notifier: Arc<dyn ArenaPersistenceNotifier>,
    ) -> Self {
        self.persistence = Some(notifier);
        self
    }

    fn notify_user_dirty(&self, user_id: Uuid) {
        if let Some(notifier) = &self.persistence {
            notifier.notify_dirty(user_id);
        }
    }

    /// Hydrate user states on startup without ever resetting or clobbering tuned policies.
    pub fn hydrate_persisted_states(&self, states: Vec<PersistedUserArenaState>) {
        let mut guard = self.state.lock();
        for mut item in states {
            if item.attributions.len() > MAX_STORED_ATTRIBUTIONS {
                item.attributions.truncate(MAX_STORED_ATTRIBUTIONS);
            }
            for attr in &mut item.attributions {
                attr.symbol = normalize_arena_symbol(&attr.symbol);
            }

            if !item.stats.by_symbol.is_empty() {
                let mut normalized_map: BTreeMap<String, ArenaSymbolStatsRecord> = BTreeMap::new();
                for (raw_sym, rec) in std::mem::take(&mut item.stats.by_symbol) {
                    let sym = normalize_arena_symbol(&raw_sym);
                    let dst = normalized_map.entry(sym).or_default();
                    dst.rounds += rec.rounds;
                    dst.wins += rec.wins;
                    dst.losses += rec.losses;
                    dst.net_pnl_usdt = py_round(dst.net_pnl_usdt + rec.net_pnl_usdt, 2);
                    dst.best_trade_usdt = match (dst.best_trade_usdt, rec.best_trade_usdt) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    dst.worst_trade_usdt = match (dst.worst_trade_usdt, rec.worst_trade_usdt) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    dst.notional_sum_usdt =
                        py_round(dst.notional_sum_usdt + rec.notional_sum_usdt, 2);
                    dst.settled_days.extend(rec.settled_days);
                    dst.peak_equity_usdt = dst.peak_equity_usdt.max(rec.peak_equity_usdt);
                    dst.max_drawdown_pct = dst.max_drawdown_pct.max(rec.max_drawdown_pct);
                    dst.recent_pnls.extend(rec.recent_pnls);
                    if dst.recent_pnls.len() > MAX_SYMBOL_RECENT_PNLS {
                        let drop_n = dst.recent_pnls.len() - MAX_SYMBOL_RECENT_PNLS;
                        dst.recent_pnls.drain(0..drop_n);
                    }
                }
                item.stats.by_symbol = normalized_map;
            }

            if item.stats.by_symbol.is_empty() && !item.attributions.is_empty() {
                for attr in item.attributions.iter().rev() {
                    let entry = item
                        .stats
                        .by_symbol
                        .entry(attr.symbol.clone())
                        .or_default();
                    apply_settled_to_symbol_stats(
                        entry,
                        py_round(attr.net_pnl, 2),
                        attr.outcome == "WIN",
                        attr.initial_margin * f64::from(attr.base_leverage),
                        &attr.settled_at,
                    );
                }
            } else if !item.attributions.is_empty() {
                // Backfill per-symbol recent_pnls / settled_days / drawdown for pre-upgrade records.
                let mut by_sym_attrs: BTreeMap<String, Vec<&ArenaRoundAttribution>> =
                    BTreeMap::new();
                for attr in item.attributions.iter().rev() {
                    by_sym_attrs
                        .entry(attr.symbol.clone())
                        .or_default()
                        .push(attr);
                }
                for (sym, attrs) in by_sym_attrs {
                    if let Some(entry) = item.stats.by_symbol.get_mut(&sym) {
                        let need_pnls = entry.recent_pnls.is_empty();
                        let need_days = entry.settled_days.is_empty();
                        let need_notional = entry.notional_sum_usdt <= 0.0;
                        let need_dd =
                            entry.peak_equity_usdt <= 0.0 && entry.max_drawdown_pct <= 0.0;
                        let mut running_cum = 0.0;
                        let mut running_peak = STARTING_BANKROLL_USDT;
                        for attr in attrs {
                            let pnl = py_round(attr.net_pnl, 2);
                            if need_pnls {
                                entry.recent_pnls.push(pnl);
                            }
                            if need_days {
                                if let Some(day) = extract_utc_day(&attr.settled_at) {
                                    entry.settled_days.insert(day);
                                }
                            }
                            if need_notional {
                                entry.notional_sum_usdt = py_round(
                                    entry.notional_sum_usdt
                                        + (attr.initial_margin * f64::from(attr.base_leverage))
                                            .max(0.0),
                                    2,
                                );
                            }
                            if need_dd {
                                running_cum = py_round(running_cum + pnl, 2);
                                let eq = STARTING_BANKROLL_USDT + running_cum;
                                running_peak = running_peak.max(eq);
                                if running_peak > 0.0 && eq < running_peak {
                                    let dd = py_round(
                                        ((running_peak - eq) / running_peak) * 100.0,
                                        2,
                                    );
                                    entry.max_drawdown_pct = entry.max_drawdown_pct.max(dd);
                                }
                            }
                        }
                        if need_dd {
                            entry.peak_equity_usdt = running_peak;
                        }
                        if entry.recent_pnls.len() > MAX_SYMBOL_RECENT_PNLS {
                            let drop_n = entry.recent_pnls.len() - MAX_SYMBOL_RECENT_PNLS;
                            entry.recent_pnls.drain(0..drop_n);
                        }
                    }
                }
            }

            let by_sym_rounds: u32 = item.stats.by_symbol.values().map(|s| s.rounds).sum();
            if by_sym_rounds > 0 && by_sym_rounds == item.stats.rounds_played {
                item.stats.cumulative_pnl = py_round(
                    item.stats
                        .by_symbol
                        .values()
                        .map(|s| s.net_pnl_usdt)
                        .sum::<f64>(),
                    2,
                );
            }

            if !item.attributions.is_empty() {
                let need_gross =
                    item.stats.gross_profit_usdt <= 0.0 && item.stats.gross_loss_usdt <= 0.0;
                let need_acct_dd = item.stats.peak_account_equity_usdt <= 0.0
                    && item.stats.max_account_drawdown_pct <= 0.0;
                if need_gross || need_acct_dd {
                    let mut running_cum = 0.0;
                    let mut running_peak = STARTING_BANKROLL_USDT;
                    for attr in item.attributions.iter().rev() {
                        let pnl = py_round(attr.net_pnl, 2);
                        if need_gross {
                            if pnl > 0.0 {
                                item.stats.gross_profit_usdt =
                                    py_round(item.stats.gross_profit_usdt + pnl, 2);
                            } else if pnl < 0.0 {
                                item.stats.gross_loss_usdt =
                                    py_round(item.stats.gross_loss_usdt + pnl.abs(), 2);
                            }
                        }
                        if need_acct_dd {
                            running_cum = py_round(running_cum + pnl, 2);
                            let eq = STARTING_BANKROLL_USDT + running_cum;
                            running_peak = running_peak.max(eq);
                            if running_peak > 0.0 && eq < running_peak {
                                let dd =
                                    py_round(((running_peak - eq) / running_peak) * 100.0, 2);
                                item.stats.max_account_drawdown_pct =
                                    item.stats.max_account_drawdown_pct.max(dd);
                            }
                        }
                    }
                    if need_acct_dd {
                        item.stats.peak_account_equity_usdt = running_peak;
                    }
                }
                if item.stats.last_settled_at.is_none() {
                    item.stats.last_settled_at =
                        item.attributions.first().map(|a| a.settled_at.clone());
                }
            }

            let max_attr_round = item
                .attributions
                .iter()
                .map(|attr| attr.round_number)
                .max()
                .unwrap_or(0);
            item.stats.rounds_started = item
                .stats
                .rounds_started
                .max(item.stats.rounds_played)
                .max(max_attr_round);

            if let Some(policy) = &item.policy {
                let sym = normalize_arena_symbol(&policy.symbol);
                if !sym.is_empty() {
                    guard.user_active_symbol.entry(item.user_id).or_insert(sym);
                }
            }

            let user = guard.users.entry(item.user_id).or_default();
            if item.policy.is_some() {
                user.policy = item.policy;
            }
            if item.triggers.is_some() {
                user.triggers = item.triggers;
            }
            user.stats = item.stats;
            user.attributions = item.attributions;
        }
    }

    pub fn export_users_states(&self, user_ids: &[Uuid]) -> Vec<PersistedUserArenaState> {
        let guard = self.state.lock();
        let ts = now_iso();
        user_ids
            .iter()
            .filter_map(|user_id| {
                let user = guard.users.get(user_id)?;
                Some(PersistedUserArenaState {
                    user_id: *user_id,
                    policy: user.policy.clone(),
                    triggers: user.triggers.clone(),
                    stats: user.stats.clone(),
                    attributions: user.attributions.clone(),
                    updated_at: ts.clone(),
                })
            })
            .collect()
    }

    pub fn export_all_persisted_state(&self) -> PersistedArenaSnapshot {
        let guard = self.state.lock();
        let ts = now_iso();
        let mut users = BTreeMap::new();
        for (user_id, user) in &guard.users {
            users.insert(
                *user_id,
                PersistedUserArenaState {
                    user_id: *user_id,
                    policy: user.policy.clone(),
                    triggers: user.triggers.clone(),
                    stats: user.stats.clone(),
                    attributions: user.attributions.clone(),
                    updated_at: ts.clone(),
                },
            );
        }
        PersistedArenaSnapshot {
            version: 1,
            updated_at: ts,
            users,
        }
    }

    pub fn get_scoreboard(&self, user_id: Uuid, history_limit: usize) -> ArenaScoreboardResponse {
        let guard = self.state.lock();
        let user = guard.users.get(&user_id);
        let stats = user.map(|u| &u.stats).cloned().unwrap_or_default();

        let mut symbol_roster: Vec<String> = sniped_core::Symbol::ARENA_MARKETS
            .iter()
            .map(|sym| sym.as_str().to_string())
            .collect();
        for (extra_sym, rec) in &stats.by_symbol {
            if rec.rounds > 0 && !symbol_roster.iter().any(|s| s == extra_sym) {
                symbol_roster.push(extra_sym.clone());
            }
        }

        let arenas: Vec<ArenaScoreboardSymbolRow> = symbol_roster
            .into_iter()
            .map(|symbol| {
                let (fee_group_code, _) = resolve_fee_group(&symbol);
                let record = stats.by_symbol.get(&symbol);
                build_scoreboard_symbol_row(symbol, fee_group_code, record)
            })
            .collect();

        let by_sym_rounds: u32 = arenas.iter().map(|row| row.rounds).sum();
        let cumulative_pnl_usdt = if by_sym_rounds == stats.rounds_played {
            py_round(arenas.iter().map(|row| row.net_pnl_usdt).sum::<f64>(), 2)
        } else {
            py_round(stats.cumulative_pnl, 2)
        };
        let account_equity_usdt = py_round(STARTING_BANKROLL_USDT + cumulative_pnl_usdt, 2);
        let roi_pct = py_round((cumulative_pnl_usdt / STARTING_BANKROLL_USDT) * 100.0, 2);
        let win_rate_pct = if stats.rounds_played > 0 {
            py_round(
                (f64::from(stats.wins) / f64::from(stats.rounds_played)) * 100.0,
                1,
            )
        } else {
            0.0
        };
        let (payoff_ratio, profit_factor, max_dd_pct, net_ev_usd) =
            compute_account_risk_metrics(&stats, cumulative_pnl_usdt);

        let limit = history_limit.clamp(1, MAX_STORED_ATTRIBUTIONS);
        let trade_history = user
            .map(|u| {
                u.attributions
                    .iter()
                    .take(limit)
                    .map(|attr| ArenaTradeHistoryRow {
                        round_number: attr.round_number,
                        settled_at: attr.settled_at.clone(),
                        symbol: attr.symbol.clone(),
                        direction: attr.direction.clone(),
                        outcome: attr.outcome.clone(),
                        end_reason: attr.end_reason.clone(),
                        hold_seconds: py_round(attr.hold_seconds, 1),
                        mfe_pct: py_round(attr.mfe_roe_pct, 2),
                        mae_pct: py_round(attr.mae_roe_pct, 2),
                        net_pnl_usdt: py_round(attr.net_pnl, 2),
                        actor: attr.actor.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        ArenaScoreboardResponse {
            starting_bankroll_usdt: STARTING_BANKROLL_USDT,
            account_equity_usdt,
            cumulative_pnl_usdt,
            roi_pct,
            rounds_played: stats.rounds_played,
            wins: stats.wins,
            losses: stats.losses,
            win_rate_pct,
            win_streak: stats.win_streak,
            payoff_ratio,
            profit_factor,
            max_dd_pct,
            net_ev_usd,
            arenas,
            trade_history,
        }
    }

    pub fn get_leaderboard(
        &self,
        registered_players: &[ArenaLeaderboardPlayerSeed],
        viewer_user_id: Option<Uuid>,
    ) -> ArenaLeaderboardResponse {
        let updated_at = self.clock.now_utc_iso();
        let guard = self.state.lock();
        let mut seen = HashSet::with_capacity(registered_players.len());
        let mut entries: Vec<ArenaLeaderboardEntry> = Vec::with_capacity(registered_players.len());

        for seed in registered_players {
            if !seen.insert(seed.user_id) {
                continue;
            }
            entries.push(build_leaderboard_entry_locked(
                &guard,
                seed,
                viewer_user_id == Some(seed.user_id),
            ));
        }

        entries.sort_by(|a, b| {
            let a_settled = a.total_rounds > 0;
            let b_settled = b.total_rounds > 0;
            b_settled
                .cmp(&a_settled)
                .then_with(|| b.current_equity.total_cmp(&a.current_equity))
                .then_with(|| b.roi_pct.total_cmp(&a.roi_pct))
                .then_with(|| b.total_rounds.cmp(&a.total_rounds))
                .then_with(|| b.win_rate_pct.total_cmp(&a.win_rate_pct))
                .then_with(|| b.active_arenas.cmp(&a.active_arenas))
                .then_with(|| (!b.actor_tags.is_empty()).cmp(&(!a.actor_tags.is_empty())))
                .then_with(|| {
                    a.username
                        .to_ascii_lowercase()
                        .cmp(&b.username.to_ascii_lowercase())
                })
                .then_with(|| a.user_id.cmp(&b.user_id))
        });

        for (index, entry) in entries.iter_mut().enumerate() {
            entry.rank = (index + 1) as u32;
        }

        let total_players = entries.len();
        let active_players = entries
            .iter()
            .filter(|entry| entry.total_rounds > 0 || entry.active_arenas > 0)
            .count();

        ArenaLeaderboardResponse {
            updated_at,
            total_players,
            active_players,
            entries,
        }
    }

    pub fn get_player_scoreboard(
        &self,
        seed: &ArenaLeaderboardPlayerSeed,
        viewer_user_id: Option<Uuid>,
        history_limit: usize,
    ) -> ArenaPlayerScoreboardResponse {
        let scoreboard = self.get_scoreboard(seed.user_id, history_limit);
        let guard = self.state.lock();
        let summary = build_leaderboard_entry_locked(
            &guard,
            seed,
            viewer_user_id == Some(seed.user_id),
        );
        ArenaPlayerScoreboardResponse {
            user_id: summary.user_id,
            username: summary.username,
            display_name: summary.display_name,
            is_self: summary.is_self,
            active_arenas: summary.active_arenas,
            actor_tags: summary.actor_tags,
            last_settled_at: summary.last_settled_at,
            scoreboard,
        }
    }

    pub fn get_stats(&self, user_id: Uuid) -> ArenaPlayerStats {
        let guard = self.state.lock();
        let stats = guard
            .users
            .get(&user_id)
            .map(|user| &user.stats)
            .cloned()
            .unwrap_or_default();
        to_stats(&stats)
    }

    pub fn start_round(
        &self,
        user_id: Uuid,
        symbol: &str,
        initial_margin: f64,
        base_leverage: u32,
        actor: Option<String>,
    ) -> ArenaRoundSnapshot {
        let normalized_symbol = normalize_arena_symbol(symbol);
        let margin = if [1.0, 5.0, 10.0].contains(&initial_margin) {
            initial_margin
        } else {
            DEFAULT_MARGIN_USDT
        };
        let leverage = if [50, 100, 200].contains(&base_leverage) {
            base_leverage
        } else {
            DEFAULT_LEVERAGE
        };
        let sample = self.market.sample(&normalized_symbol);
        let mut price = sample.price;
        let mut flow = sample.flow;
        let mut history: Vec<ArenaTickPoint> = Vec::new();
        let mut last_bar_ts_ns: Option<i64> = None;
        let candles = self.market.recent_candles(&normalized_symbol, 300);
        for candle in &candles {
            if let Some(ts) = candle.ts_ns {
                last_bar_ts_ns = Some(ts);
            }
            history.push(ArenaTickPoint::from_candle(candle));
        }
        if !history.is_empty() {
            if let Some(last) = history.last() {
                price = last.price;
                flow = last.flow;
            }
        }
        let now_mono = self.clock.now_secs();
        let now_text = self.clock.now_utc_iso();
        if history.is_empty() {
            history.push(ArenaTickPoint {
                price,
                open: price,
                high: price,
                low: price,
                close: price,
                flow,
                volume: 0.0,
                bid: None,
                ask: None,
                bid_qty: None,
                ask_qty: None,
                timestamp: now_text.clone(),
            });
        }
        if history.len() > 300 {
            let drop_count = history.len() - 300;
            history.drain(0..drop_count);
        }
        let last_bid_ask = sanitize_bbo(
            history.last().and_then(|point| point.bid),
            history.last().and_then(|point| point.ask),
        )
        .or_else(|| {
            self.market
                .bbo(&normalized_symbol)
                .and_then(|(bid, ask)| sanitize_bbo(Some(bid), Some(ask)))
        });
        let (last_bid, last_ask) = match last_bid_ask {
            Some((bid, ask)) => (Some(bid), Some(ask)),
            None => (None, None),
        };

        let mut guard = self.state.lock();
        let InnerState {
            rounds,
            active_rounds_by_user_symbol,
            user_active_symbol,
            users,
        } = &mut *guard;
        let user = users.entry(user_id).or_default();
        let policy_version = user.policy().policy_version;
        let max_attr_round = user
            .attributions
            .first()
            .map(|attr| attr.round_number)
            .unwrap_or(0);
        let stats = &mut user.stats;
        stats.rounds_started = (stats.rounds_started + 1)
            .max(stats.rounds_played + 1)
            .max(max_attr_round + 1);
        let round_number = stats.rounds_started;
        let record = RoundRecord {
            round_id: Uuid::new_v4(),
            user_id,
            round_number,
            symbol: normalized_symbol.clone(),
            status: ArenaRoundStatus::Running,
            end_reason: None,
            finished_remaining_seconds: None,
            clip_margin: margin,
            initial_margin: margin,
            target_profit: margin,
            base_leverage: leverage,
            balance: margin,
            window_elapsed_seconds: 0.0,
            window_started_mono: None,
            total_hold_elapsed_seconds: 0.0,
            position_side: ArenaPositionSide::Flat,
            last_traded_side: ArenaPositionSide::Flat,
            position_stacks: 0,
            entry_price: None,
            entry_notional: 0.0,
            peak_pnl: 0.0,
            fees_paid: 0.0,
            trade_count: 0,
            last_price: price,
            last_flow: flow,
            last_bid,
            last_ask,
            dimensions: sample.dimensions,
            pyramid_used: false,
            trim_used: false,
            flip_used: false,
            lock_used: false,
            trailing_lock_armed: false,
            trailing_peak_pnl: None,
            trailing_floor_pnl: None,
            history,
            last_bar_ts_ns,
            last_tick_sec: Some(now_mono as i64),
            mfe_roe_pct: 0.0,
            mae_roe_pct: 0.0,
            last_actor: actor
                .clone()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "HUMAN".to_string()),
            policy_version_at_entry: policy_version,
            events: Vec::new(),
            settled_in_stats: false,
        };
        let mut record = record;
        let actor_tag = actor
            .as_deref()
            .filter(|value| !value.is_empty())
            .map(|value| format!("[{value}] "))
            .unwrap_or_default();
        append_event(
            &mut record,
            &format!(
                "{actor_tag}ROUND #{round_number:02} READY · {normalized_symbol} · ${margin:.0} MARGIN · {leverage}x · WAIT ENTRY"
            ),
            "cyan",
        );
        let round_id = record.round_id;
        let snapshot = build_snapshot(&record, user, now_mono);
        rounds.insert(round_id, record);
        active_rounds_by_user_symbol.insert((user_id, normalized_symbol.clone()), round_id);
        user_active_symbol.insert(user_id, normalized_symbol);
        guard.prune_settled_rounds_for_user(user_id);
        snapshot
    }

    pub fn get_round(&self, user_id: Uuid, round_id: Uuid) -> Result<ArenaRoundSnapshot, ArenaError> {
        let (snapshot, settled_dirty) = {
            let mut guard = self.state.lock();
            let now_mono = self.clock.now_secs();
            let now_utc = self.clock.now_utc_iso();
            let InnerState { rounds, users, .. } = &mut *guard;
            let user = users.entry(user_id).or_default();
            let prev_dirty = user.dirty_generation;
            let record = rounds
                .get_mut(&round_id)
                .filter(|record| record.user_id == user_id)
                .ok_or(ArenaError::RoundNotFound)?;
            if record.status == ArenaRoundStatus::Running {
                tick_locked(record, user, self.market.as_ref(), now_mono, &now_utc);
            }
            let snapshot = build_snapshot(record, user, now_mono);
            let settled_dirty = user.dirty_generation != prev_dirty;
            (snapshot, settled_dirty)
        };
        if settled_dirty {
            self.notify_user_dirty(user_id);
        }
        Ok(snapshot)
    }

    pub fn get_active_round(&self, user_id: Uuid, auto_create: bool) -> Option<ArenaRoundSnapshot> {
        self.get_active_round_for_symbol(user_id, None, auto_create)
    }

    pub fn get_active_round_for_symbol(
        &self,
        user_id: Uuid,
        symbol: Option<&str>,
        auto_create: bool,
    ) -> Option<ArenaRoundSnapshot> {
        let requested_symbol = symbol
            .map(normalize_arena_symbol)
            .filter(|sym| !sym.is_empty());
        let pre_inputs = requested_symbol
            .as_deref()
            .map(|sym| (sym.to_string(), self.market.tick_inputs(sym)));
        let mut settled_dirty = false;
        let active_snapshot = {
            let mut guard = self.state.lock();
            let now_mono = self.clock.now_secs();
            let now_utc = self.clock.now_utc_iso();
            let target_symbol = requested_symbol
                .clone()
                .or_else(|| guard.user_active_symbol.get(&user_id).cloned());
            let InnerState {
                rounds,
                active_rounds_by_user_symbol,
                users,
                ..
            } = &mut *guard;
            let active_id = target_symbol
                .and_then(|sym| active_rounds_by_user_symbol.get(&(user_id, sym)).copied());
            if let Some(round_id) = active_id {
                if rounds.contains_key(&round_id) {
                    let user = users.entry(user_id).or_default();
                    let prev_dirty = user.dirty_generation;
                    let record = rounds.get_mut(&round_id)?;
                    if record.status == ArenaRoundStatus::Running {
                        let fetched = match &pre_inputs {
                            Some((sym, inp)) if *sym == record.symbol => Some(inp),
                            _ => None,
                        };
                        tick_locked_with_opt_inputs(
                            record,
                            user,
                            self.market.as_ref(),
                            fetched,
                            now_mono,
                            &now_utc,
                        );
                    }
                    let snap = build_snapshot(record, user, now_mono);
                    settled_dirty = user.dirty_generation != prev_dirty;
                    Some(snap)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if settled_dirty {
            self.notify_user_dirty(user_id);
        }
        if active_snapshot.is_some() {
            return active_snapshot;
        }
        if auto_create {
            let policy = self.get_policy(user_id);
            let chosen_symbol = requested_symbol.unwrap_or_else(|| policy.symbol.clone());
            return Some(self.start_round(
                user_id,
                &chosen_symbol,
                f64::from(policy.initial_margin),
                policy.base_leverage,
                Some("AGENT".to_string()),
            ));
        }
        None
    }

    /// Ultra-lightweight agent poll for `lite=1` WS streams:
    /// - Fetches market inputs outside `self.state` lock.
    /// - Avoids cloning 300-bar history and 1,440-point indicator series on every tick.
    /// - Avoids running 300-bar SMC computation on the server.
    pub fn poll_agent_lite(
        &self,
        user_id: Uuid,
        symbol: Option<&str>,
        last_round_id: Option<Uuid>,
        auto_create: bool,
    ) -> Option<ArenaLitePollResult> {
        let requested_symbol = symbol
            .map(normalize_arena_symbol)
            .filter(|sym| !sym.is_empty());
        let pre_inputs = requested_symbol
            .as_deref()
            .map(|sym| (sym.to_string(), self.market.tick_inputs(sym)));
        let mut settled_dirty = false;
        let polled = {
            let mut guard = self.state.lock();
            let now_mono = self.clock.now_secs();
            let now_utc = self.clock.now_utc_iso();
            let target_symbol = requested_symbol
                .clone()
                .or_else(|| guard.user_active_symbol.get(&user_id).cloned());
            let InnerState {
                rounds,
                active_rounds_by_user_symbol,
                users,
                ..
            } = &mut *guard;
            let active_id = target_symbol
                .and_then(|sym| active_rounds_by_user_symbol.get(&(user_id, sym)).copied());
            if let Some(round_id) = active_id {
                if rounds.contains_key(&round_id) {
                    let user = users.entry(user_id).or_default();
                    let prev_dirty = user.dirty_generation;
                    let record = rounds.get_mut(&round_id)?;
                    if record.status == ArenaRoundStatus::Running {
                        let fetched = match &pre_inputs {
                            Some((sym, inp)) if *sym == record.symbol => Some(inp),
                            _ => None,
                        };
                        tick_locked_with_opt_inputs(
                            record,
                            user,
                            self.market.as_ref(),
                            fetched,
                            now_mono,
                            &now_utc,
                        );
                    }
                    settled_dirty = user.dirty_generation != prev_dirty;
                    let policy = user.policy().clone();
                    let round_summary = build_lite_round_summary(record, user, now_mono);
                    let recent_start = record.history.len().saturating_sub(3);
                    let recent_bars = record.history[recent_start..].to_vec();
                    let features = compute_lite_arena_features(
                        &record.history,
                        round_summary.mark_price,
                        record.position_side,
                        record.initial_margin,
                        round_summary.net_pnl,
                    );
                    let full_round_if_new = if last_round_id != Some(record.round_id) {
                        Some(build_snapshot(record, user, now_mono))
                    } else {
                        None
                    };
                    Some((
                        record.round_id,
                        record.status,
                        record.position_side,
                        record.symbol.clone(),
                        policy,
                        round_summary,
                        recent_bars,
                        features,
                        full_round_if_new,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if settled_dirty {
            self.notify_user_dirty(user_id);
        }
        if let Some((
            round_id,
            status,
            position_side,
            sym,
            policy,
            round_summary,
            recent_bars,
            features,
            full_round_if_new,
        )) = polled
        {
            let hud_active = self.is_hud_subscribed(user_id, &sym);
            return Some(ArenaLitePollResult {
                round_id,
                status,
                position_side,
                policy,
                round_summary,
                recent_bars,
                features,
                hud_active,
                full_round_if_new,
            });
        }
        if auto_create {
            let policy = self.get_policy(user_id);
            let chosen_symbol = requested_symbol.unwrap_or_else(|| policy.symbol.clone());
            let snap = self.start_round(
                user_id,
                &chosen_symbol,
                f64::from(policy.initial_margin),
                policy.base_leverage,
                Some("AGENT".to_string()),
            );
            let hud_active = self.is_hud_subscribed(user_id, &snap.symbol);
            let round_summary = lite_summary_from_snapshot(&snap);
            let recent_start = snap.history.len().saturating_sub(3);
            let recent_bars = snap.history[recent_start..].to_vec();
            let features = compute_lite_arena_features(
                &snap.history,
                snap.mark_price,
                snap.position_side,
                snap.initial_margin,
                snap.net_pnl,
            );
            return Some(ArenaLitePollResult {
                round_id: snap.round_id,
                status: snap.status,
                position_side: snap.position_side,
                policy,
                round_summary,
                recent_bars,
                features,
                hud_active,
                full_round_if_new: Some(snap),
            });
        }
        None
    }

    pub fn get_policy(&self, user_id: Uuid) -> ArenaAgentPolicy {
        let mut guard = self.state.lock();
        let user = guard.users.entry(user_id).or_default();
        user.policy().clone()
    }

    pub fn update_policy(
        &self,
        user_id: Uuid,
        patch: ArenaPolicyPatch,
        actor: &str,
        reason: Option<&str>,
    ) -> Result<ArenaAgentPolicy, ArenaError> {
        patch.validate().map_err(ArenaError::InvalidValue)?;
        let merged = {
            let mut guard = self.state.lock();
            let active_ids = guard.active_round_ids_for_user(user_id);
            let InnerState { rounds, users, .. } = &mut *guard;
            let user = users.entry(user_id).or_default();
            let current = user.policy().clone();
            let bump =
                u32::from(!patch.is_empty() || reason.is_some_and(|value| !value.is_empty()));
            let next_version = current.policy_version + bump;
            let mut updated = current;
            updated.policy_version = next_version;
            updated.updated_at = now_iso();
            updated.updated_by = actor.to_string();
            if let Some(reason_text) = reason.filter(|value| !value.is_empty()) {
                updated.note = truncate_chars(reason_text, 200);
            }
            let mut merged = updated.clone();
            apply_policy_patch(&mut merged, &patch);
            merged.policy_version = next_version;
            user.policy = Some(merged.clone());
            let parts = patch.summary_parts();
            let summary = if parts.is_empty() {
                format!("MODE={}", merged.mode.as_str())
            } else {
                parts.into_iter().take(5).collect::<Vec<_>>().join(", ")
            };
            let note_suffix = reason
                .filter(|value| !value.is_empty())
                .map(|value| format!(" · {}", truncate_chars(value, 120)))
                .unwrap_or_default();
            let msg = format!(
                "[{actor}] POLICY v{} -> {summary}{note_suffix}",
                merged.policy_version
            );
            for active_id in active_ids {
                if let Some(record) = rounds.get_mut(&active_id) {
                    append_event(record, &msg, "warning");
                }
            }
            merged
        };
        self.notify_user_dirty(user_id);
        Ok(merged)
    }

    pub fn get_triggers(&self, user_id: Uuid) -> ArenaConditionalTriggers {
        let mut guard = self.state.lock();
        let user = guard.users.entry(user_id).or_default();
        user.triggers().clone()
    }

    pub fn set_triggers(
        &self,
        user_id: Uuid,
        triggers: ArenaConditionalTriggers,
    ) -> Result<ArenaConditionalTriggers, ArenaError> {
        triggers.validate().map_err(ArenaError::InvalidValue)?;
        let stored = {
            let mut guard = self.state.lock();
            let active_ids = guard.active_round_ids_for_user(user_id);
            let InnerState { rounds, users, .. } = &mut *guard;
            let user = users.entry(user_id).or_default();
            let previous = user.triggers().clone();
            let next_version = previous.version + 1;
            let stored = ArenaConditionalTriggers {
                enabled: triggers.enabled,
                actor: triggers.actor.clone(),
                note: triggers.note.clone(),
                long_when: triggers.long_when.clone(),
                short_when: triggers.short_when.clone(),
                close_when: triggers.close_when.clone(),
                flip_when: triggers.flip_when.clone(),
                overdrive_roe_pct: triggers.overdrive_roe_pct,
                lock_roe_pct: triggers.lock_roe_pct,
                aegis_roe_pct: triggers.aegis_roe_pct,
                tp_roe_pct: triggers.tp_roe_pct,
                sl_roe_pct: triggers.sl_roe_pct,
                min_remaining_sec: triggers.min_remaining_sec,
                cooldown_sec: triggers.cooldown_sec,
                auto_next_round: triggers.auto_next_round,
                indicator_formulas: triggers.indicator_formulas.clone(),
                version: next_version,
                updated_at: Some(now_iso()),
                last_fired_action: previous.last_fired_action.clone(),
                last_fired_at: previous.last_fired_at.clone(),
            };
            user.triggers = Some(stored.clone());
            let state_label = if stored.enabled { "ARMED" } else { "DISARMED" };
            let note_suffix = if stored.note.is_empty() {
                String::new()
            } else {
                format!(" · {}", truncate_chars(&stored.note, 90))
            };
            let msg = format!(
                "[{}] TRIGGERS v{} {state_label}{note_suffix}",
                stored.actor, stored.version
            );
            for active_id in active_ids {
                if let Some(record) = rounds.get_mut(&active_id) {
                    append_event(record, &msg, "warning");
                }
            }
            stored
        };
        self.notify_user_dirty(user_id);
        Ok(stored)
    }

    pub fn clear_triggers(&self, user_id: Uuid, actor: &str) -> ArenaConditionalTriggers {
        let cleared = {
            let mut guard = self.state.lock();
            let active_ids = guard.active_round_ids_for_user(user_id);
            let InnerState { rounds, users, .. } = &mut *guard;
            let user = users.entry(user_id).or_default();
            let previous = user.triggers().clone();
            let cleared = ArenaConditionalTriggers {
                enabled: false,
                actor: actor.to_string(),
                note: "Cleared by operator".to_string(),
                version: previous.version + 1,
                updated_at: Some(now_iso()),
                ..ArenaConditionalTriggers::default()
            };
            user.triggers = Some(cleared.clone());
            let msg = format!("[{actor}] CONDITIONAL TRIGGERS CLEARED");
            for active_id in active_ids {
                if let Some(record) = rounds.get_mut(&active_id) {
                    append_event(record, &msg, "info");
                }
            }
            cleared
        };
        self.notify_user_dirty(user_id);
        cleared
    }

    pub fn get_recent_attributions(
        &self,
        user_id: Uuid,
        limit: usize,
    ) -> Vec<ArenaRoundAttribution> {
        self.get_recent_attributions_for_symbol(user_id, None, limit)
    }

    pub fn get_recent_attributions_for_symbol(
        &self,
        user_id: Uuid,
        symbol: Option<&str>,
        limit: usize,
    ) -> Vec<ArenaRoundAttribution> {
        let target_symbol = symbol
            .map(normalize_arena_symbol)
            .filter(|sym| !sym.is_empty());
        let guard = self.state.lock();
        let Some(user) = guard.users.get(&user_id) else {
            return Vec::new();
        };
        user.attributions
            .iter()
            .filter(|attr| match target_symbol.as_deref() {
                Some(sym) => attr.symbol == sym,
                None => true,
            })
            .take(limit.max(1))
            .cloned()
            .collect()
    }

    pub fn publish_agent_indicators(
        &self,
        user_id: Uuid,
        values: &[(String, f64)],
        actor: &str,
        meta: Option<&Value>,
        timestamp: Option<String>,
    ) -> Vec<ArenaAgentIndicatorSeries> {
        let now_mono = self.clock.now_secs();
        let ts_iso = timestamp.unwrap_or_else(|| self.clock.now_utc_iso());
        let trimmed_actor = actor.trim();
        let clean_actor = if trimmed_actor.is_empty() {
            "CUSTOM AGENT".to_string()
        } else {
            truncate_chars(trimmed_actor, 40)
        };
        let mut guard = self.state.lock();
        let InnerState {
            rounds,
            active_rounds_by_user_symbol,
            user_active_symbol,
            users,
        } = &mut *guard;
        let reference_price = user_active_symbol
            .get(&user_id)
            .and_then(|sym| active_rounds_by_user_symbol.get(&(user_id, sym.clone())))
            .and_then(|round_id| rounds.get(round_id))
            .map(|record| record.last_price)
            .unwrap_or(0.0);
        let user = users.entry(user_id).or_default();
        user.indicators.retain(|(_, buffer)| {
            now_mono - buffer.updated_mono <= AGENT_INDICATOR_TTL_SECONDS
        });
        for (raw_name, raw_value) in values.iter().take(AGENT_INDICATOR_MAX_SERIES) {
            let name = truncate_chars(raw_name.trim(), 32);
            if name.is_empty() || !raw_value.is_finite() {
                continue;
            }
            let meta_entry = meta
                .and_then(|value| value.as_object())
                .and_then(|object| object.get(raw_name).or_else(|| object.get(&name)));
            let explicit_color = meta_entry
                .and_then(|entry| entry.get("color"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let explicit_overlay = meta_entry
                .and_then(|entry| entry.get("overlay"))
                .and_then(Value::as_bool);
            let is_overlay = explicit_overlay.unwrap_or_else(|| {
                if reference_price > 0.0 {
                    reference_price * 0.5 <= *raw_value && *raw_value <= reference_price * 1.5
                } else {
                    raw_value.abs() > 100.0
                }
            });
            let valid_color = explicit_color.starts_with('#')
                && matches!(explicit_color.chars().count(), 4 | 7);
            if let Some((_, buffer)) = user.indicators.iter_mut().find(|(key, _)| *key == name) {
                buffer.actor = clean_actor.clone();
                buffer.updated_mono = now_mono;
                buffer.overlay = is_overlay;
                if valid_color {
                    buffer.color = explicit_color;
                }
                let point = ArenaAgentIndicatorPoint {
                    timestamp: ts_iso.clone(),
                    value: py_round(*raw_value, 6),
                };
                if buffer.points.last().map(|last| last.timestamp == ts_iso) == Some(true) {
                    if let Some(last) = buffer.points.last_mut() {
                        *last = point;
                    }
                } else {
                    buffer.points.push(point);
                }
                if buffer.points.len() > AGENT_INDICATOR_MAX_POINTS {
                    let drop_count = buffer.points.len() - AGENT_INDICATOR_MAX_POINTS;
                    buffer.points.drain(0..drop_count);
                }
            } else {
                if user.indicators.len() >= AGENT_INDICATOR_MAX_SERIES {
                    if let Some((oldest_index, _)) = user
                        .indicators
                        .iter()
                        .enumerate()
                        .min_by(|(_, (_, left)), (_, (_, right))| {
                            left.updated_mono
                                .partial_cmp(&right.updated_mono)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    {
                        user.indicators.remove(oldest_index);
                    }
                }
                let color = if valid_color {
                    explicit_color
                } else {
                    AGENT_INDICATOR_PALETTE
                        [user.indicators.len() % AGENT_INDICATOR_PALETTE.len()]
                    .to_string()
                };
                let point = ArenaAgentIndicatorPoint {
                    timestamp: ts_iso.clone(),
                    value: py_round(*raw_value, 6),
                };
                user.indicators.push((
                    name.clone(),
                    IndicatorBuffer {
                        name,
                        actor: clean_actor.clone(),
                        color,
                        overlay: is_overlay,
                        updated_mono: now_mono,
                        points: vec![point],
                    },
                ));
            }
        }
        build_agent_indicators_locked(&mut user.indicators, now_mono)
    }

    pub fn execute_action_for_symbol(
        &self,
        user_id: Uuid,
        symbol: Option<&str>,
        action_type: ArenaActionType,
        options: ActionOptions,
    ) -> Result<ArenaRoundSnapshot, ArenaError> {
        let round_id = {
            let guard = self.state.lock();
            let target_symbol = symbol
                .map(normalize_arena_symbol)
                .filter(|sym| !sym.is_empty())
                .or_else(|| guard.user_active_symbol.get(&user_id).cloned())
                .ok_or(ArenaError::RoundNotFound)?;
            guard
                .active_rounds_by_user_symbol
                .get(&(user_id, target_symbol))
                .copied()
                .ok_or(ArenaError::RoundNotFound)?
        };
        self.execute_action(user_id, round_id, action_type, options)
    }

    pub fn execute_action(
        &self,
        user_id: Uuid,
        round_id: Uuid,
        action_type: ArenaActionType,
        options: ActionOptions,
    ) -> Result<ArenaRoundSnapshot, ArenaError> {
        let mut guard = self.state.lock();
        let now_mono = self.clock.now_secs();
        let now_utc = self.clock.now_utc_iso();
        let InnerState { rounds, users, .. } = &mut *guard;
        let user = users.entry(user_id).or_default();
        let prev_dirty = user.dirty_generation;
        let policy = user.policy().clone();
        if options
            .actor
            .as_deref()
            .map(|value| !value.is_empty() && value.to_uppercase() != "HUMAN")
            .unwrap_or(false)
            && policy.paused
        {
            return Err(ArenaError::AgentPaused);
        }
        let record = rounds
            .get_mut(&round_id)
            .filter(|record| record.user_id == user_id)
            .ok_or(ArenaError::RoundNotFound)?;
        if record.status == ArenaRoundStatus::Running {
            tick_locked(record, user, self.market.as_ref(), now_mono, &now_utc);
        }
        if record.status != ArenaRoundStatus::Running {
            let settled_dirty = user.dirty_generation != prev_dirty;
            drop(guard);
            if settled_dirty {
                self.notify_user_dirty(user_id);
            }
            return Err(ArenaError::RoundFinished);
        }
        if let (Some(ref_price), Some(max_slippage_bps)) =
            (options.ref_price, options.max_slippage_bps)
        {
            if ref_price > 0.0
                && matches!(action_type, ArenaActionType::Long | ArenaActionType::Short)
            {
                let fill_price = if action_type == ArenaActionType::Long {
                    entry_fill_price(record, ArenaPositionSide::Long)
                } else {
                    entry_fill_price(record, ArenaPositionSide::Short)
                };
                let adverse_diff = if action_type == ArenaActionType::Long {
                    fill_price - ref_price
                } else {
                    ref_price - fill_price
                };
                let adverse_bps = (adverse_diff / ref_price) * 10_000.0;
                if adverse_bps > max_slippage_bps {
                    let actor_label = options
                        .actor
                        .as_deref()
                        .filter(|value| !value.is_empty())
                        .unwrap_or("AGENT");
                    append_event(
                        record,
                        &format!(
                            "[{actor_label} SLIPPAGE GUARD] REJECTED {} ({adverse_bps:.1}bp > {max_slippage_bps:.1}bp)",
                            action_type.as_str()
                        ),
                        "warning",
                    );
                    return Err(ArenaError::SlippageExceeded(format!(
                        "Adverse slippage {adverse_bps:.2} bps exceeded max_slippage_bps {max_slippage_bps:.2}."
                    )));
                }
            }
        }

        let actor_present = options
            .actor
            .as_deref()
            .filter(|value| !value.is_empty())
            .is_some();
        let actor_label = if let Some(actor) = options.actor.as_deref().filter(|v| !v.is_empty()) {
            record.last_actor = actor.to_string();
            record.policy_version_at_entry = policy.policy_version;
            let confidence_text = options
                .confidence
                .map(|value| format!(" {:.0}%", value * 100.0))
                .unwrap_or_default();
            format!("[{actor}{confidence_text}] ")
        } else {
            String::new()
        };
        let reason_sfx = options
            .reason
            .as_deref()
            .filter(|value| !value.is_empty())
            .map(|value| format!(" · {}", truncate_chars(value, 110)))
            .unwrap_or_default();

        match action_type {
            ArenaActionType::Long => {
                enter_direction(
                    record,
                    ArenaPositionSide::Long,
                    now_mono,
                    &actor_label,
                    &reason_sfx,
                    1.0,
                );
            }
            ArenaActionType::Short => {
                enter_direction(
                    record,
                    ArenaPositionSide::Short,
                    now_mono,
                    &actor_label,
                    &reason_sfx,
                    1.0,
                );
            }
            ArenaActionType::Close => {
                if record.position_side != ArenaPositionSide::Flat {
                    let close_tag = if actor_present {
                        format!("{actor_label}CLOSE")
                    } else {
                        "MANUAL CLOSE".to_string()
                    };
                    let closed_direction = record.position_side.as_str().to_string();
                    let pre_margin = record.initial_margin;
                    let pre_lev = record.base_leverage;
                    let pre_trades = record.trade_count;
                    let pre_mfe = record.mfe_roe_pct;
                    let pre_mae = record.mae_roe_pct;
                    close_position(record, now_mono, &close_tag, &reason_sfx);
                    let realized_net = py_round(record.balance - pre_margin, 4);
                    let roe_pct = if pre_margin > 0.0 {
                        py_round((realized_net / pre_margin) * 100.0, 2)
                    } else {
                        0.0
                    };
                    let is_win = realized_net >= 0.0;
                    record_attribution_locked(
                        user,
                        AttributionInput {
                            round_number: record.round_number,
                            symbol: record.symbol.clone(),
                            direction: closed_direction,
                            outcome: if is_win { "WIN" } else { "LOSS" }.to_string(),
                            end_reason: if actor_present {
                                "AGENT_CLOSE"
                            } else {
                                "MANUAL_CLOSE"
                            }
                            .to_string(),
                            initial_margin: pre_margin,
                            base_leverage: pre_lev,
                            net_pnl: py_round(realized_net, 2),
                            net_roe_pct: roe_pct,
                            mfe_roe_pct: py_round(pre_mfe.max(roe_pct), 2),
                            mae_roe_pct: py_round(pre_mae.min(roe_pct), 2),
                            trade_count: pre_trades,
                            hold_seconds: py_round(record.total_hold_elapsed_seconds, 1),
                            actor: record.last_actor.clone(),
                            policy_version: record.policy_version_at_entry,
                            settled_at: now_utc.clone(),
                        },
                    );
                    record_settled_stats_locked(
                        user,
                        &record.symbol,
                        realized_net,
                        record.fees_paid,
                        is_win,
                        pre_margin * f64::from(pre_lev),
                        &now_utc,
                    );
                    record.round_number += 1;
                    user.stats.rounds_started = user.stats.rounds_started.max(record.round_number);
                    record.initial_margin = record.clip_margin;
                    record.target_profit = record.clip_margin;
                    record.balance = record.clip_margin;
                    record.peak_pnl = 0.0;
                    record.mfe_roe_pct = 0.0;
                    record.mae_roe_pct = 0.0;
                    record.fees_paid = 0.0;
                    record.trade_count = 0;
                    record.window_elapsed_seconds = 0.0;
                    record.window_started_mono = None;
                    record.total_hold_elapsed_seconds = 0.0;
                    record.last_traded_side = ArenaPositionSide::Flat;
                    record.pyramid_used = false;
                    record.trim_used = false;
                    record.flip_used = false;
                    record.lock_used = false;
                    record.trailing_lock_armed = false;
                    record.trailing_peak_pnl = None;
                    record.trailing_floor_pnl = None;
                }
            }
            ArenaActionType::Extend => {
                if record.position_side != ArenaPositionSide::Flat
                    && record.entry_price.is_some()
                    && record.entry_notional > 0.0
                {
                    flush_active_hold_span(record, now_mono);
                    record.window_elapsed_seconds = 0.0;
                    record.window_started_mono = Some(now_mono);
                    let stacks = record.position_stacks;
                    append_event(
                        record,
                        &format!(
                            "{actor_label}EXTEND · HOLD TIMER RESET 60.0s ({stacks}x · $0.00 FEE){reason_sfx}"
                        ),
                        "protocol",
                    );
                }
            }
            ArenaActionType::Overdrive => {
                // Wire code OVERDRIVE now executes a real PYRAMID add (+50% base notional).
                if !record.pyramid_used && record.position_side != ArenaPositionSide::Flat {
                    let side = record.position_side;
                    if let Some(entry_price) = record.entry_price.filter(|value| *value > 0.0) {
                        let fill_price = entry_fill_price(record, side);
                        let base_notional =
                            record.clip_margin * f64::from(record.base_leverage);
                        let add_notional = base_notional * PYRAMID_ADD_FRAC;
                        let old_qty = record.entry_notional / entry_price;
                        let add_qty = add_notional / fill_price;
                        let new_notional = record.entry_notional + add_notional;
                        let new_entry = new_notional / (old_qty + add_qty).max(f64::EPSILON);
                        let add_fee = charge_taker_fee(record, add_notional);
                        record.balance = py_round(record.balance - add_fee, 4).max(0.0);
                        record.entry_notional = new_notional;
                        record.entry_price = Some(new_entry);
                        record.pyramid_used = true;
                        record.trade_count += 1;
                        append_event(
                            record,
                            &format!(
                                "{actor_label}PYRAMID // +50% · ADD {} ${} @ ${} · AVG ${} · FEE -${add_fee:.2}{reason_sfx}",
                                side.as_str(),
                                fmt_money(add_notional),
                                fmt_money(fill_price),
                                fmt_money(new_entry),
                            ),
                            if side == ArenaPositionSide::Long { "long" } else { "short" },
                        );
                    }
                }
            }
            ArenaActionType::Aegis => {
                // Wire code AEGIS now executes a real TRIM (market-close 50%).
                if !record.trim_used && record.position_side != ArenaPositionSide::Flat {
                    let side = record.position_side;
                    if let Some(entry_price) = record.entry_price.filter(|value| *value > 0.0) {
                        let exit_price = exit_fill_price(record);
                        let upnl = compute_unrealized_pnl(record);
                        let closed_entry_notional = record.entry_notional * TRIM_CLOSE_FRACTION;
                        let exit_notional = closed_entry_notional * (exit_price / entry_price);
                        let close_fee = charge_taker_fee(record, exit_notional);
                        let realized_net =
                            py_round(upnl * TRIM_CLOSE_FRACTION - close_fee, 4);
                        record.balance =
                            py_round(record.balance + realized_net, 4).max(0.0);
                        record.entry_notional =
                            (record.entry_notional - closed_entry_notional).max(0.0);
                        record.trim_used = true;
                        record.trade_count += 1;
                        if record.trailing_lock_armed {
                            record.trailing_peak_pnl = record
                                .trailing_peak_pnl
                                .map(|peak| peak * (1.0 - TRIM_CLOSE_FRACTION));
                            record.trailing_floor_pnl = record
                                .trailing_floor_pnl
                                .map(|floor| floor * (1.0 - TRIM_CLOSE_FRACTION));
                        }
                        let sign = if realized_net >= 0.0 { "+" } else { "" };
                        append_event(
                            record,
                            &format!(
                                "{actor_label}TRIM // 50% · CLOSE {} @ ${} · REALIZED {sign}${realized_net:.2} (FEE -${close_fee:.2}){reason_sfx}",
                                side.as_str(),
                                fmt_money(exit_price),
                            ),
                            if realized_net >= 0.0 { "long" } else { "short" },
                        );
                    }
                }
            }
            ArenaActionType::Flip => {
                if !record.flip_used {
                    record.flip_used = true;
                    let target = match record.position_side {
                        ArenaPositionSide::Long => ArenaPositionSide::Short,
                        ArenaPositionSide::Short => ArenaPositionSide::Long,
                        ArenaPositionSide::Flat => {
                            if record.last_flow >= 0.0 {
                                ArenaPositionSide::Long
                            } else {
                                ArenaPositionSide::Short
                            }
                        }
                    };
                    if record.position_side != ArenaPositionSide::Flat {
                        close_position(record, now_mono, &format!("{actor_label}FLIP CLOSE"), &reason_sfx);
                    }
                    record.trailing_lock_armed = false;
                    record.trailing_peak_pnl = None;
                    record.trailing_floor_pnl = None;
                    enter_direction(
                        record,
                        target,
                        now_mono,
                        &format!("{actor_label}FLIP 1.0x -> "),
                        &reason_sfx,
                        FLIP_NOTIONAL_MULT,
                    );
                }
            }
            ArenaActionType::Lock => {
                if !record.lock_used && record.position_side != ArenaPositionSide::Flat {
                    let current_upnl = compute_unrealized_pnl(record);
                    if current_upnl > 0.0 {
                        record.lock_used = true;
                        record.trailing_lock_armed = true;
                        record.trailing_peak_pnl = Some(current_upnl);
                        let floor = current_upnl * (1.0 - TRAILING_PEAK_GIVEBACK_FRAC);
                        record.trailing_floor_pnl = Some(floor);
                        append_event(
                            record,
                            &format!(
                                "{actor_label}LOCK // TRAIL ARMED · PEAK +${current_upnl:.2} · FLOOR +${floor:.2}{reason_sfx}"
                            ),
                            "protocol",
                        );
                    }
                }
            }
        }
        evaluate_settlement(record, user, now_mono, &now_utc);
        let snapshot = build_snapshot(record, user, now_mono);
        let settled_dirty = user.dirty_generation != prev_dirty;
        drop(guard);
        if settled_dirty {
            self.notify_user_dirty(user_id);
        }
        Ok(snapshot)
    }
}

fn apply_policy_patch(policy: &mut ArenaAgentPolicy, patch: &ArenaPolicyPatch) {
    if let Some(value) = patch.mode {
        policy.mode = value;
    }
    if let Some(value) = patch.paused {
        policy.paused = value;
    }
    if let Some(value) = patch.symbol.as_ref() {
        policy.symbol = normalize_arena_symbol(value);
    }
    if let Some(value) = patch.initial_margin {
        policy.initial_margin = value;
    }
    if let Some(value) = patch.base_leverage {
        policy.base_leverage = value;
    }
    if let Some(value) = patch.directional_bias {
        policy.directional_bias = value;
    }
    if let Some(value) = patch.microfm_threshold {
        policy.microfm_threshold = value;
    }
    if let Some(value) = patch.min_fire_score {
        policy.min_fire_score = value;
    }
    if let Some(value) = patch.smc_zone_gate {
        policy.smc_zone_gate = value;
    }
    if let Some(value) = patch.max_vol_bps {
        policy.max_vol_bps = value;
    }
    if let Some(value) = patch.combo_max_stacks {
        policy.combo_max_stacks = value;
    }
    if let Some(value) = patch.tp_roe_pct {
        policy.tp_roe_pct = value;
    }
    if let Some(value) = patch.sl_roe_pct {
        policy.sl_roe_pct = value;
    }
    if let Some(value) = patch.aegis_roe_pct {
        policy.aegis_roe_pct = value;
    }
    if let Some(value) = patch.lock_arm_roe_pct {
        policy.lock_arm_roe_pct = value;
    }
    if let Some(value) = patch.overdrive_on_bos {
        policy.overdrive_on_bos = value;
    }
    if let Some(value) = patch.flip_on_choch {
        policy.flip_on_choch = value;
    }
    if let Some(value) = patch.auto_next_round {
        policy.auto_next_round = value;
    }
}

fn to_stats(stats: &PersistedPlayerStats) -> ArenaPlayerStats {
    ArenaPlayerStats {
        rounds_played: stats.rounds_played,
        wins: stats.wins,
        losses: stats.losses,
        win_streak: stats.win_streak,
        cumulative_pnl: py_round(stats.cumulative_pnl, 2),
        cumulative_fees: py_round(stats.cumulative_fees, 2),
    }
}

fn apply_settled_to_symbol_stats(
    sym_stats: &mut ArenaSymbolStatsRecord,
    rounded_pnl: f64,
    is_win: bool,
    base_notional_usdt: f64,
    settled_at: &str,
) {
    sym_stats.rounds += 1;
    if is_win {
        sym_stats.wins += 1;
    } else {
        sym_stats.losses += 1;
    }
    sym_stats.net_pnl_usdt = py_round(sym_stats.net_pnl_usdt + rounded_pnl, 2);
    sym_stats.best_trade_usdt = Some(
        sym_stats
            .best_trade_usdt
            .map_or(rounded_pnl, |best| best.max(rounded_pnl)),
    );
    sym_stats.worst_trade_usdt = Some(
        sym_stats
            .worst_trade_usdt
            .map_or(rounded_pnl, |worst| worst.min(rounded_pnl)),
    );
    sym_stats.notional_sum_usdt = py_round(
        sym_stats.notional_sum_usdt + base_notional_usdt.max(0.0),
        2,
    );
    if let Some(day) = extract_utc_day(settled_at) {
        sym_stats.settled_days.insert(day);
    }

    let prev_peak = if sym_stats.peak_equity_usdt > 0.0 {
        sym_stats.peak_equity_usdt
    } else {
        STARTING_BANKROLL_USDT
    };
    let sym_equity = STARTING_BANKROLL_USDT + sym_stats.net_pnl_usdt;
    let peak = prev_peak.max(sym_equity);
    sym_stats.peak_equity_usdt = peak;
    if peak > 0.0 && sym_equity < peak {
        let dd_pct = py_round(((peak - sym_equity) / peak) * 100.0, 2);
        if dd_pct > sym_stats.max_drawdown_pct {
            sym_stats.max_drawdown_pct = dd_pct;
        }
    }

    sym_stats.recent_pnls.push(rounded_pnl);
    if sym_stats.recent_pnls.len() > MAX_SYMBOL_RECENT_PNLS {
        let drop_n = sym_stats.recent_pnls.len() - MAX_SYMBOL_RECENT_PNLS;
        sym_stats.recent_pnls.drain(0..drop_n);
    }
}

fn build_scoreboard_symbol_row(
    symbol: String,
    fee_group_code: &str,
    record: Option<&ArenaSymbolStatsRecord>,
) -> ArenaScoreboardSymbolRow {
    let Some(record) = record.filter(|rec| rec.rounds > 0) else {
        return ArenaScoreboardSymbolRow {
            symbol,
            fee_group: fee_group_code.to_string(),
            samples: 0,
            target_samples: ADMISSION_TARGET_SAMPLES,
            rounds: 0,
            wins: 0,
            losses: 0,
            trading_days: 0.0,
            target_trading_days: ADMISSION_TARGET_TRADING_DAYS,
            win_rate_pct: 0.0,
            net_ev_usdt: 0.0,
            net_ev_bp: 0.0,
            bootstrap_p05_usdt: None,
            max_drawdown_pct: 0.0,
            net_pnl_usdt: 0.0,
            avg_pnl_usdt: 0.0,
            best_trade_usdt: 0.0,
            worst_trade_usdt: 0.0,
            gates: ArenaScoreboardGates::default(),
            status: "NO-GO".to_string(),
        };
    };

    let samples = record.rounds;
    let trading_days = (record.settled_days.len().max(1)) as f64;
    let win_rate_pct = py_round(
        (f64::from(record.wins) / f64::from(record.rounds)) * 100.0,
        1,
    );
    let net_pnl_usdt = py_round(record.net_pnl_usdt, 2);
    let raw_ev = record.net_pnl_usdt / f64::from(record.rounds);
    let net_ev_usdt = py_round(raw_ev, 2);
    let avg_notional = if record.notional_sum_usdt > 0.0 {
        record.notional_sum_usdt / f64::from(record.rounds)
    } else {
        DEFAULT_MARGIN_USDT * f64::from(DEFAULT_LEVERAGE)
    };
    let net_ev_bp = if avg_notional > 0.0 {
        py_round((raw_ev / avg_notional) * 10_000.0, 2)
    } else {
        0.0
    };
    let bootstrap_p05_usdt = compute_bootstrap_p05_usdt(&record.recent_pnls);
    let max_drawdown_pct = py_round(record.max_drawdown_pct, 2);

    let gates = ArenaScoreboardGates {
        samples_200: samples >= ADMISSION_TARGET_SAMPLES,
        days_3: trading_days >= f64::from(ADMISSION_TARGET_TRADING_DAYS),
        positive_ev: net_ev_usdt > 0.0,
        positive_p05: bootstrap_p05_usdt.is_some_and(|p05| p05 > 0.0),
    };
    let is_go = gates.samples_200 && gates.days_3 && gates.positive_ev && gates.positive_p05;

    ArenaScoreboardSymbolRow {
        symbol,
        fee_group: fee_group_code.to_string(),
        samples,
        target_samples: ADMISSION_TARGET_SAMPLES,
        rounds: samples,
        wins: record.wins,
        losses: record.losses,
        trading_days,
        target_trading_days: ADMISSION_TARGET_TRADING_DAYS,
        win_rate_pct,
        net_ev_usdt,
        net_ev_bp,
        bootstrap_p05_usdt,
        max_drawdown_pct,
        net_pnl_usdt,
        avg_pnl_usdt: net_ev_usdt,
        best_trade_usdt: py_round(record.best_trade_usdt.unwrap_or(0.0), 2),
        worst_trade_usdt: py_round(record.worst_trade_usdt.unwrap_or(0.0), 2),
        gates,
        status: if is_go { "GO" } else { "NO-GO" }.to_string(),
    }
}

fn record_settled_stats_locked(
    user: &mut UserState,
    symbol: &str,
    net_pnl: f64,
    fees_paid: f64,
    is_win: bool,
    base_notional_usdt: f64,
    settled_at: &str,
) {
    let normalized_symbol = normalize_arena_symbol(symbol);
    let rounded_pnl = py_round(net_pnl, 2);

    user.stats.rounds_played += 1;
    user.stats.cumulative_fees = py_round(user.stats.cumulative_fees + fees_paid, 2);
    if rounded_pnl > 0.0 {
        user.stats.gross_profit_usdt = py_round(user.stats.gross_profit_usdt + rounded_pnl, 2);
    } else if rounded_pnl < 0.0 {
        user.stats.gross_loss_usdt = py_round(user.stats.gross_loss_usdt + rounded_pnl.abs(), 2);
    }
    user.stats.last_settled_at = Some(settled_at.to_string());
    if is_win {
        user.stats.wins += 1;
        user.stats.win_streak += 1;
    } else {
        user.stats.losses += 1;
        user.stats.win_streak = 0;
    }

    let sym_stats = user
        .stats
        .by_symbol
        .entry(normalized_symbol)
        .or_default();
    apply_settled_to_symbol_stats(
        sym_stats,
        rounded_pnl,
        is_win,
        base_notional_usdt,
        settled_at,
    );

    let by_sym_rounds: u32 = user.stats.by_symbol.values().map(|s| s.rounds).sum();
    if by_sym_rounds == user.stats.rounds_played {
        user.stats.cumulative_pnl = py_round(
            user.stats
                .by_symbol
                .values()
                .map(|s| s.net_pnl_usdt)
                .sum::<f64>(),
            2,
        );
    } else {
        user.stats.cumulative_pnl = py_round(user.stats.cumulative_pnl + rounded_pnl, 2);
    }
    let prev_peak = if user.stats.peak_account_equity_usdt > 0.0 {
        user.stats.peak_account_equity_usdt
    } else {
        STARTING_BANKROLL_USDT
    };
    let account_equity = STARTING_BANKROLL_USDT + user.stats.cumulative_pnl;
    let peak = prev_peak.max(account_equity);
    user.stats.peak_account_equity_usdt = peak;
    if peak > 0.0 && account_equity < peak {
        let dd_pct = py_round(((peak - account_equity) / peak) * 100.0, 2);
        if dd_pct > user.stats.max_account_drawdown_pct {
            user.stats.max_account_drawdown_pct = dd_pct;
        }
    }
    user.dirty_generation = user.dirty_generation.wrapping_add(1);
}

fn compute_account_risk_metrics(
    stats: &PersistedPlayerStats,
    cumulative_pnl_usdt: f64,
) -> (Option<f64>, Option<f64>, f64, f64) {
    let gross_profit = stats.gross_profit_usdt.max(0.0);
    let gross_loss = stats.gross_loss_usdt.max(0.0);

    let profit_factor = if stats.rounds_played == 0 {
        None
    } else if gross_loss > 0.0 {
        Some(py_round(gross_profit / gross_loss, 2))
    } else if gross_profit > 0.0 {
        None
    } else {
        Some(0.0)
    };

    let payoff_ratio = if stats.wins > 0 && stats.losses > 0 && gross_loss > 0.0 {
        let avg_win = gross_profit / f64::from(stats.wins);
        let avg_loss = gross_loss / f64::from(stats.losses);
        if avg_loss > 0.0 {
            Some(py_round(avg_win / avg_loss, 2))
        } else {
            None
        }
    } else {
        None
    };

    let mut max_dd_pct = stats.max_account_drawdown_pct.max(0.0);
    if cumulative_pnl_usdt < 0.0 {
        let floor_dd = py_round(
            ((-cumulative_pnl_usdt).min(STARTING_BANKROLL_USDT) / STARTING_BANKROLL_USDT) * 100.0,
            2,
        );
        max_dd_pct = max_dd_pct.max(floor_dd);
    }
    let max_dd_pct = py_round(max_dd_pct, 2);

    let net_ev_usd = if stats.rounds_played > 0 {
        py_round(cumulative_pnl_usdt / f64::from(stats.rounds_played), 2)
    } else {
        0.0
    };

    (payoff_ratio, profit_factor, max_dd_pct, net_ev_usd)
}

fn push_unique_actor_tag(tags: &mut Vec<String>, candidate: Option<String>, max_tags: usize) {
    if tags.len() >= max_tags {
        return;
    }
    let Some(tag) = candidate else {
        return;
    };
    if !tags.iter().any(|existing| existing.eq_ignore_ascii_case(&tag)) {
        tags.push(tag);
    }
}

fn build_leaderboard_entry_locked(
    guard: &InnerState,
    seed: &ArenaLeaderboardPlayerSeed,
    is_self: bool,
) -> ArenaLeaderboardEntry {
    let user = guard.users.get(&seed.user_id);
    let stats = user.map(|u| &u.stats).cloned().unwrap_or_default();

    let by_sym_rounds: u32 = stats.by_symbol.values().map(|rec| rec.rounds).sum();
    let cumulative_net_pnl = if stats.rounds_played > 0 && by_sym_rounds == stats.rounds_played {
        py_round(
            stats
                .by_symbol
                .values()
                .map(|rec| py_round(rec.net_pnl_usdt, 2))
                .sum::<f64>(),
            2,
        )
    } else {
        py_round(stats.cumulative_pnl, 2)
    };
    let current_equity = py_round(STARTING_BANKROLL_USDT + cumulative_net_pnl, 2);
    let roi_pct = py_round((cumulative_net_pnl / STARTING_BANKROLL_USDT) * 100.0, 2);
    let total_rounds = stats.rounds_played;
    let win_rate_pct = if total_rounds > 0 {
        py_round((f64::from(stats.wins) / f64::from(total_rounds)) * 100.0, 1)
    } else {
        0.0
    };
    let (payoff_ratio, profit_factor, max_dd_pct, net_ev_usd) =
        compute_account_risk_metrics(&stats, cumulative_net_pnl);

    let mut active_symbols: HashSet<String> = stats
        .by_symbol
        .iter()
        .filter(|(_, rec)| rec.rounds > 0)
        .map(|(sym, _)| normalize_arena_symbol(sym))
        .collect();
    for ((uid, sym), round_id) in &guard.active_rounds_by_user_symbol {
        if *uid == seed.user_id {
            if let Some(rec) = guard.rounds.get(round_id) {
                if rec.status == ArenaRoundStatus::Running {
                    active_symbols.insert(normalize_arena_symbol(sym));
                }
            }
        }
    }
    let active_arenas = active_symbols.len() as u32;

    const MAX_ACTOR_TAGS: usize = 4;
    let mut actor_tags: Vec<String> = Vec::new();
    if let Some(u) = user {
        for attr in &u.attributions {
            push_unique_actor_tag(
                &mut actor_tags,
                normalize_actor_tag(&attr.actor),
                MAX_ACTOR_TAGS,
            );
            if actor_tags.len() >= MAX_ACTOR_TAGS {
                break;
            }
        }
    }
    for ((uid, _), round_id) in &guard.active_rounds_by_user_symbol {
        if *uid == seed.user_id {
            if let Some(rec) = guard.rounds.get(round_id) {
                let is_generic_placeholder = rec.trade_count == 0
                    && (rec.last_actor.eq_ignore_ascii_case("HUMAN")
                        || rec.last_actor.eq_ignore_ascii_case("AGENT")
                        || rec.last_actor.eq_ignore_ascii_case("SYSTEM"));
                if !is_generic_placeholder {
                    push_unique_actor_tag(
                        &mut actor_tags,
                        normalize_actor_tag(&rec.last_actor),
                        MAX_ACTOR_TAGS,
                    );
                }
            }
        }
    }
    if let Some(u) = user {
        for (_, buf) in &u.indicators {
            push_unique_actor_tag(
                &mut actor_tags,
                normalize_actor_tag(&buf.actor),
                MAX_ACTOR_TAGS,
            );
        }
        if let Some(triggers) = &u.triggers {
            if triggers.enabled {
                push_unique_actor_tag(
                    &mut actor_tags,
                    normalize_actor_tag(&triggers.actor),
                    MAX_ACTOR_TAGS,
                );
            }
        }
        if let Some(policy) = &u.policy {
            push_unique_actor_tag(
                &mut actor_tags,
                normalize_actor_tag(&policy.updated_by),
                MAX_ACTOR_TAGS,
            );
        }
    }
    push_unique_actor_tag(
        &mut actor_tags,
        infer_ai_identity_tag(&seed.display_name, &seed.username),
        MAX_ACTOR_TAGS,
    );

    let last_settled_at = stats.last_settled_at.or_else(|| {
        user.and_then(|u| u.attributions.first().map(|attr| attr.settled_at.clone()))
    });

    let display_name = if seed.display_name.trim().is_empty() {
        seed.username.clone()
    } else {
        seed.display_name.trim().to_string()
    };

    ArenaLeaderboardEntry {
        rank: 0,
        user_id: seed.user_id,
        username: seed.username.clone(),
        display_name,
        is_self,
        initial_capital: STARTING_BANKROLL_USDT,
        current_equity,
        cumulative_net_pnl,
        roi_pct,
        total_rounds,
        wins: stats.wins,
        losses: stats.losses,
        win_rate_pct,
        payoff_ratio,
        profit_factor,
        max_dd_pct,
        net_ev_usd,
        active_arenas,
        actor_tags,
        last_settled_at,
    }
}

fn append_event(record: &mut RoundRecord, message: &str, tone: &str) {
    record.events.push(ArenaEventItem {
        id: Uuid::new_v4().to_string(),
        timestamp: now_iso(),
        message: message.to_string(),
        tone: tone.to_string(),
    });
    if record.events.len() > 25 {
        let drop_count = record.events.len() - 25;
        record.events.drain(0..drop_count);
    }
}

fn effective_leverage(record: &RoundRecord) -> u32 {
    record.base_leverage.min(MAX_EXCHANGE_LEVERAGE)
}

fn flush_active_hold_span(record: &mut RoundRecord, now_mono: f64) {
    if let Some(started) = record.window_started_mono.take() {
        let raw_span = (now_mono - started).max(0.0);
        let max_window_add = (MAX_HOLD_SECONDS - record.window_elapsed_seconds).max(0.0);
        let max_total_add = (MAX_TOTAL_HOLD_SECONDS - record.total_hold_elapsed_seconds).max(0.0);
        let span = raw_span.min(max_window_add).min(max_total_add);
        record.window_elapsed_seconds += span;
        record.total_hold_elapsed_seconds += span;
    }
}

fn current_total_hold_seconds(record: &RoundRecord, now_mono: f64) -> f64 {
    if record.position_side == ArenaPositionSide::Flat {
        return record.total_hold_elapsed_seconds;
    }
    let raw_span = record
        .window_started_mono
        .map(|started| (now_mono - started).max(0.0))
        .unwrap_or(0.0);
    let max_window_add = (MAX_HOLD_SECONDS - record.window_elapsed_seconds).max(0.0);
    let max_total_add = (MAX_TOTAL_HOLD_SECONDS - record.total_hold_elapsed_seconds).max(0.0);
    record.total_hold_elapsed_seconds + raw_span.min(max_window_add).min(max_total_add)
}

fn remaining_hold_seconds(record: &RoundRecord, now_mono: f64) -> f64 {
    if let Some(finished) = record.finished_remaining_seconds {
        return finished;
    }
    if record.position_side == ArenaPositionSide::Flat {
        return (MAX_HOLD_SECONDS - record.window_elapsed_seconds).max(0.0);
    }
    let active_span = record
        .window_started_mono
        .map(|started| (now_mono - started).max(0.0))
        .unwrap_or(0.0);
    let window_rem = (MAX_HOLD_SECONDS - (record.window_elapsed_seconds + active_span)).max(0.0);
    let total_rem =
        (MAX_TOTAL_HOLD_SECONDS - (record.total_hold_elapsed_seconds + active_span)).max(0.0);
    window_rem.min(total_rem)
}

fn current_bbo(record: &RoundRecord) -> Option<(f64, f64)> {
    sanitize_bbo(record.last_bid, record.last_ask)
}

/// Strict real-BBO taker fill price for opening/adding a direction.
fn entry_fill_price(record: &RoundRecord, side: ArenaPositionSide) -> f64 {
    match (current_bbo(record), side) {
        (Some((_bid, ask)), ArenaPositionSide::Long) => ask,
        (Some((bid, _ask)), ArenaPositionSide::Short) => bid,
        _ => record.last_price,
    }
}

/// Strict real-BBO taker fill price for closing the held position.
fn exit_fill_price(record: &RoundRecord) -> f64 {
    match (current_bbo(record), record.position_side) {
        (Some((bid, _ask)), ArenaPositionSide::Long) => bid,
        (Some((_ask, ask)), ArenaPositionSide::Short) => ask,
        _ => record.last_price,
    }
}

fn compute_unrealized_pnl(record: &RoundRecord) -> f64 {
    let Some(entry_price) = record.entry_price else {
        return 0.0;
    };
    if record.position_side == ArenaPositionSide::Flat
        || entry_price <= 0.0
        || record.entry_notional <= 0.0
    {
        return 0.0;
    }
    let exit_price = exit_fill_price(record);
    let direction = if record.position_side == ArenaPositionSide::Long {
        1.0
    } else {
        -1.0
    };
    record.entry_notional * (((exit_price - entry_price) / entry_price) * direction)
}

fn compute_reference_prices(record: &RoundRecord) -> (Option<f64>, Option<f64>) {
    let Some(entry_price) = record.entry_price else {
        return (None, None);
    };
    if record.position_side == ArenaPositionSide::Flat
        || entry_price <= 0.0
        || record.entry_notional <= 0.0
    {
        return (None, None);
    }
    let direction = if record.position_side == ArenaPositionSide::Long {
        1.0
    } else {
        -1.0
    };
    let liq_price = (entry_price
        * (1.0 + direction * (-record.balance / record.entry_notional)))
        .max(0.01);
    let target_price = (entry_price
        * (1.0
            + direction
                * (((record.initial_margin + record.target_profit) - record.balance)
                    / record.entry_notional)))
        .max(0.01);
    (Some(py_round(liq_price, 4)), Some(py_round(target_price, 4)))
}

fn charge_taker_fee(record: &mut RoundRecord, notional: f64) -> f64 {
    let (_, fee_rate) = resolve_fee_group(&record.symbol);
    let fee = py_round(notional.max(0.0) * fee_rate, 4);
    record.fees_paid = py_round(record.fees_paid + fee, 4);
    fee
}

fn enter_direction(
    record: &mut RoundRecord,
    side: ArenaPositionSide,
    now_mono: f64,
    prefix: &str,
    suffix: &str,
    notional_mult: f64,
) {
    let leverage = record.base_leverage;
    let displayed_leverage = effective_leverage(record);
    if side != ArenaPositionSide::Flat {
        record.last_traded_side = side;
    }
    let tone = if side == ArenaPositionSide::Long {
        "long"
    } else {
        "short"
    };

    if record.position_side == side
        && record.entry_price.is_some()
        && record.entry_notional > 0.0
    {
        flush_active_hold_span(record, now_mono);
        record.window_elapsed_seconds = 0.0;
        record.window_started_mono = Some(now_mono);
        if record.position_stacks < MAX_COMBO_STACKS {
            let add_margin = record.clip_margin;
            let add_notional = add_margin.max(0.01) * f64::from(leverage);
            let Some(entry_price) = record.entry_price else {
                return;
            };
            let fill_price = entry_fill_price(record, side);
            let old_qty = record.entry_notional / entry_price;
            let add_qty = add_notional / fill_price;
            let new_notional = record.entry_notional + add_notional;
            let new_entry = new_notional / (old_qty + add_qty).max(f64::EPSILON);
            let add_fee = charge_taker_fee(record, add_notional);
            record.initial_margin = py_round(record.initial_margin + add_margin, 2);
            record.target_profit = py_round(record.target_profit + add_margin, 2);
            record.balance = py_round(record.balance + add_margin - add_fee, 4).max(0.0);
            record.entry_notional = new_notional;
            record.entry_price = Some(new_entry);
            record.position_stacks += 1;
            record.trade_count += 1;
            append_event(
                record,
                &format!(
                    "{prefix}COMBO x{} · +${add_margin:.0} {} {leverage}x @ ${} (TOTAL ${:.0} · AVG ${} · FEE -${add_fee:.2}){suffix}",
                    record.position_stacks,
                    side.as_str(),
                    fmt_money(fill_price),
                    record.initial_margin,
                    fmt_money(new_entry),
                ),
                tone,
            );
        } else {
            append_event(
                record,
                &format!("MAX COMBO x{MAX_COMBO_STACKS} · HOLD TIMER RESET 60.0s"),
                tone,
            );
        }
        return;
    }

    if record.position_side != ArenaPositionSide::Flat {
        close_position(record, now_mono, "REVERSE", "");
    }
    let fill_price = entry_fill_price(record, side);
    let open_notional =
        record.balance.max(0.01) * f64::from(leverage) * notional_mult.max(0.1);
    let open_fee = charge_taker_fee(record, open_notional);
    record.balance = (py_round(record.balance - open_fee, 4)).max(0.0);
    record.position_side = side;
    record.position_stacks = 1;
    record.entry_price = Some(fill_price);
    record.entry_notional = open_notional;
    record.window_elapsed_seconds = 0.0;
    record.window_started_mono = Some(now_mono);
    record.trade_count += 1;
    if record.trailing_lock_armed {
        record.trailing_peak_pnl = Some(0.0);
    }
    append_event(
        record,
        &format!(
            "{prefix}SNIPED {} {displayed_leverage}x @ ${} (${:.0} · FEE -${open_fee:.2}){suffix}",
            side.as_str(),
            fmt_money(fill_price),
            record.entry_notional
        ),
        tone,
    );
}

fn close_position(
    record: &mut RoundRecord,
    now_mono: f64,
    reason: &str,
    suffix: &str,
) {
    if record.position_side == ArenaPositionSide::Flat {
        return;
    }
    let exit_price = exit_fill_price(record);
    let upnl = compute_unrealized_pnl(record);
    let old_side = record.position_side.as_str();
    let exit_notional = match record.entry_price {
        Some(entry) if entry > 0.0 => record.entry_notional * (exit_price / entry),
        _ => record.entry_notional,
    };
    let close_fee = charge_taker_fee(record, exit_notional);
    let net_close = upnl - close_fee;
    record.balance = py_round(record.balance + net_close, 4).max(0.0);
    flush_active_hold_span(record, now_mono);
    record.position_side = ArenaPositionSide::Flat;
    record.position_stacks = 0;
    record.entry_price = None;
    record.entry_notional = 0.0;
    record.trailing_lock_armed = false;
    record.trailing_peak_pnl = None;
    record.trailing_floor_pnl = None;
    let sign = if net_close >= 0.0 { "+" } else { "" };
    append_event(
        record,
        &format!(
            "{reason} {old_side} @ ${} · LOCKED {sign}${net_close:.2} (FEE -${close_fee:.2}){suffix}",
            fmt_money(exit_price)
        ),
        if net_close >= 0.0 { "long" } else { "short" },
    );
}

struct AttributionInput {
    round_number: u32,
    symbol: String,
    direction: String,
    outcome: String,
    end_reason: String,
    initial_margin: f64,
    base_leverage: u32,
    net_pnl: f64,
    net_roe_pct: f64,
    mfe_roe_pct: f64,
    mae_roe_pct: f64,
    trade_count: u32,
    hold_seconds: f64,
    actor: String,
    policy_version: u32,
    settled_at: String,
}

fn record_attribution_locked(user: &mut UserState, input: AttributionInput) {
    user.attributions.insert(
        0,
        ArenaRoundAttribution {
            round_number: input.round_number,
            symbol: normalize_arena_symbol(&input.symbol),
            direction: input.direction,
            outcome: input.outcome,
            end_reason: input.end_reason,
            initial_margin: input.initial_margin,
            base_leverage: input.base_leverage,
            net_pnl: input.net_pnl,
            net_roe_pct: input.net_roe_pct,
            mfe_roe_pct: input.mfe_roe_pct,
            mae_roe_pct: input.mae_roe_pct,
            trade_count: input.trade_count,
            hold_seconds: input.hold_seconds,
            actor: input.actor,
            policy_version: input.policy_version,
            settled_at: input.settled_at,
        },
    );
    if user.attributions.len() > MAX_STORED_ATTRIBUTIONS {
        user.attributions.truncate(MAX_STORED_ATTRIBUTIONS);
    }
}

fn finalize(
    record: &mut RoundRecord,
    user: &mut UserState,
    status: ArenaRoundStatus,
    reason: ArenaEndReason,
    remaining: f64,
    settled_at: &str,
) {
    record.status = status;
    record.end_reason = Some(reason);
    record.finished_remaining_seconds = Some(py_round(remaining, 1));
    let net_pnl = record.balance - record.initial_margin;
    let sign = if net_pnl >= 0.0 { "+" } else { "" };
    append_event(
        record,
        &format!(
            "ROUND #{:02} {} ({}) · NET {sign}${net_pnl:.2}",
            record.round_number,
            status.as_str(),
            reason.as_str()
        ),
        if status == ArenaRoundStatus::Win {
            "long"
        } else {
            "short"
        },
    );
    if record.settled_in_stats {
        return;
    }
    record.settled_in_stats = true;
    let roe_final = if record.initial_margin > 0.0 {
        py_round((net_pnl / record.initial_margin) * 100.0, 2)
    } else {
        0.0
    };
    let traded_direction = if record.position_side != ArenaPositionSide::Flat {
        record.position_side
    } else {
        record.last_traded_side
    };
    record_attribution_locked(
        user,
        AttributionInput {
            round_number: record.round_number,
            symbol: record.symbol.clone(),
            direction: traded_direction.as_str().to_string(),
            outcome: status.as_str().to_string(),
            end_reason: reason.as_str().to_string(),
            initial_margin: record.initial_margin,
            base_leverage: record.base_leverage,
            net_pnl: py_round(net_pnl, 2),
            net_roe_pct: roe_final,
            mfe_roe_pct: py_round(record.mfe_roe_pct.max(roe_final), 2),
            mae_roe_pct: py_round(record.mae_roe_pct.min(roe_final), 2),
            trade_count: record.trade_count,
            hold_seconds: py_round(record.total_hold_elapsed_seconds.max(0.0), 1),
            actor: record.last_actor.clone(),
            policy_version: record.policy_version_at_entry,
            settled_at: settled_at.to_string(),
        },
    );
    record_settled_stats_locked(
        user,
        &record.symbol,
        net_pnl,
        record.fees_paid,
        status == ArenaRoundStatus::Win,
        record.initial_margin * f64::from(record.base_leverage),
        settled_at,
    );
}

fn evaluate_settlement(
    record: &mut RoundRecord,
    user: &mut UserState,
    now_mono: f64,
    now_utc: &str,
) {
    if record.status != ArenaRoundStatus::Running {
        return;
    }
    let upnl = compute_unrealized_pnl(record);
    let equity = record.balance + upnl;
    let net_pnl = equity - record.initial_margin;
    if net_pnl > record.peak_pnl {
        record.peak_pnl = net_pnl;
    }
    if record.position_side != ArenaPositionSide::Flat && record.initial_margin > 0.0 {
        let roe_now = (net_pnl / record.initial_margin) * 100.0;
        if roe_now > record.mfe_roe_pct {
            record.mfe_roe_pct = roe_now;
        }
        if roe_now < record.mae_roe_pct {
            record.mae_roe_pct = roe_now;
        }
    }
    let remaining = remaining_hold_seconds(record, now_mono);
    let target_equity = record.initial_margin + record.target_profit;
    if equity >= target_equity {
        if record.position_side != ArenaPositionSide::Flat {
            close_position(record, now_mono, "TARGET HIT", "");
        }
        finalize(
            record,
            user,
            ArenaRoundStatus::Win,
            ArenaEndReason::TargetHit,
            remaining,
            now_utc,
        );
        return;
    }
    if equity <= 0.0 {
        flush_active_hold_span(record, now_mono);
        record.balance = 0.0;
        record.position_side = ArenaPositionSide::Flat;
        record.position_stacks = 0;
        record.entry_price = None;
        record.entry_notional = 0.0;
        record.trailing_lock_armed = false;
        record.trailing_peak_pnl = None;
        record.trailing_floor_pnl = None;
        finalize(
            record,
            user,
            ArenaRoundStatus::Loss,
            ArenaEndReason::Liquidated,
            remaining,
            now_utc,
        );
        return;
    }
    if remaining <= 0.0 {
        if record.position_side != ArenaPositionSide::Flat {
            let max_label =
                if current_total_hold_seconds(record, now_mono) >= MAX_TOTAL_HOLD_SECONDS {
                    "MAX HOLD 3600s"
                } else {
                    "MAX HOLD 60s"
                };
            close_position(record, now_mono, max_label, "");
        }
        let outcome = if (record.balance - record.initial_margin) > 0.0 {
            ArenaRoundStatus::Win
        } else {
            ArenaRoundStatus::Loss
        };
        finalize(record, user, outcome, ArenaEndReason::TimeUp, 0.0, now_utc);
    }
}

fn tick_locked(
    record: &mut RoundRecord,
    user: &mut UserState,
    market: &dyn ArenaMarket,
    now_mono: f64,
    now_utc: &str,
) {
    tick_locked_with_opt_inputs(record, user, market, None, now_mono, now_utc);
}

fn tick_locked_with_opt_inputs(
    record: &mut RoundRecord,
    user: &mut UserState,
    market: &dyn ArenaMarket,
    pre_inputs: Option<&MarketTickInputs>,
    now_mono: f64,
    now_utc: &str,
) {
    let owned_inputs;
    let inputs = match pre_inputs {
        Some(inp) => inp,
        None => {
            owned_inputs = market.tick_inputs(&record.symbol);
            &owned_inputs
        }
    };
    let price = inputs.sample.price;
    let flow = inputs.sample.flow;
    record.last_price = price;
    record.last_flow = flow;
    record.dimensions = inputs.sample.dimensions.clone();
    let now_text = now_utc.to_string();
    let latest_candle = inputs.latest_candle.clone();
    let live_bbo = inputs
        .bbo
        .and_then(|(bid, ask)| sanitize_bbo(Some(bid), Some(ask)))
        .or_else(|| {
            latest_candle
                .as_ref()
                .and_then(|candle| sanitize_bbo(candle.bid, candle.ask))
        });
    match live_bbo {
        Some((bid, ask)) => {
            record.last_bid = Some(bid);
            record.last_ask = Some(ask);
        }
        None => {
            record.last_bid = None;
            record.last_ask = None;
        }
    }
    let tick_sec = now_mono as i64;
    if let Some(candle) = latest_candle {
        let bar_ts_ns = candle.ts_ns;
        let point = ArenaTickPoint::from_candle(&candle);
        if bar_ts_ns.is_some()
            && !record.history.is_empty()
            && record.last_bar_ts_ns == bar_ts_ns
        {
            if let Some(last) = record.history.last_mut() {
                *last = point;
            }
        } else {
            let mut synced_from_recent = false;
            if let (Some(bar_ts), Some(last_ts)) = (bar_ts_ns, record.last_bar_ts_ns) {
                if bar_ts > last_ts {
                    let gap_sec = ((bar_ts - last_ts) / 1_000_000_000).max(1);
                    let fetch_count = if gap_sec > 60 {
                        300
                    } else {
                        (gap_sec + 3).min(300) as usize
                    };
                    let recent = market.recent_candles(&record.symbol, fetch_count);
                    let recent_with_ts: Vec<(i64, ArenaTickPoint)> = recent
                        .iter()
                        .filter_map(|bar| {
                            bar.ts_ns
                                .map(|ts| (ts, ArenaTickPoint::from_candle(bar)))
                        })
                        .collect();
                    if let Some((last_any, _)) = recent_with_ts.last() {
                        if *last_any >= bar_ts {
                            let last_recent_ts = *last_any;
                            if gap_sec > 60 {
                                let skip = recent_with_ts.len().saturating_sub(300);
                                record.history = recent_with_ts
                                    .into_iter()
                                    .skip(skip)
                                    .map(|(_, point)| point)
                                    .collect();
                            } else {
                                for (c_ts, recent_point) in recent_with_ts {
                                    if Some(c_ts) == record.last_bar_ts_ns && !record.history.is_empty() {
                                        if let Some(last) = record.history.last_mut() {
                                            *last = recent_point;
                                        }
                                    } else if c_ts > record.last_bar_ts_ns.unwrap_or(i64::MIN) {
                                        record.history.push(recent_point);
                                    }
                                }
                            }
                            record.last_bar_ts_ns = Some(last_recent_ts);
                            record.last_tick_sec = Some(tick_sec);
                            synced_from_recent = true;
                        }
                    }
                }
            }
            if !synced_from_recent {
                record.history.push(point);
                record.last_bar_ts_ns = bar_ts_ns;
                record.last_tick_sec = Some(tick_sec);
            }
        }
    } else if !record.history.is_empty() && record.last_tick_sec == Some(tick_sec) {
        if let Some(previous) = record.history.last().cloned() {
            if let Some(last) = record.history.last_mut() {
                *last = ArenaTickPoint {
                    price,
                    open: previous.open,
                    high: previous.high.max(price),
                    low: previous.low.min(price),
                    close: price,
                    flow,
                    volume: previous.volume,
                    bid: None,
                    ask: None,
                    bid_qty: None,
                    ask_qty: None,
                    timestamp: previous.timestamp,
                };
            }
        }
    } else {
        let previous_close = record
            .history
            .last()
            .map(|point| point.close)
            .unwrap_or(price);
        record.history.push(ArenaTickPoint {
            price,
            open: previous_close,
            high: previous_close.max(price),
            low: previous_close.min(price),
            close: price,
            flow,
            volume: 0.0,
            bid: None,
            ask: None,
            bid_qty: None,
            ask_qty: None,
            timestamp: now_text,
        });
        record.last_tick_sec = Some(tick_sec);
    }
    if record.history.len() > 300 {
        let drop_count = record.history.len() - 300;
        record.history.drain(0..drop_count);
    }

    if record.trailing_lock_armed && record.position_side != ArenaPositionSide::Flat {
        let upnl = compute_unrealized_pnl(record);
        let peak = record.trailing_peak_pnl.unwrap_or(0.0).max(upnl);
        record.trailing_peak_pnl = Some(peak);
        let trail_floor = peak * (1.0 - TRAILING_PEAK_GIVEBACK_FRAC);
        let floor = record
            .trailing_floor_pnl
            .map(|existing| existing.max(trail_floor))
            .unwrap_or(trail_floor);
        record.trailing_floor_pnl = Some(floor);
        if upnl <= floor {
            close_position(record, now_mono, "TRAIL LOCK", "");
        }
    }
    evaluate_settlement(record, user, now_mono, now_utc);
}

fn build_agent_indicators_locked(
    indicators: &mut Vec<(String, IndicatorBuffer)>,
    now_mono: f64,
) -> Vec<ArenaAgentIndicatorSeries> {
    let mut out = Vec::new();
    let mut index = 0;
    while index < indicators.len() {
        let expired = now_mono - indicators[index].1.updated_mono > AGENT_INDICATOR_TTL_SECONDS
            || indicators[index].1.points.is_empty();
        if expired {
            indicators.remove(index);
            continue;
        }
        let buffer = &indicators[index].1;
        let latest = buffer
            .points
            .last()
            .map(|point| point.value)
            .unwrap_or(buffer.points[0].value);
        out.push(ArenaAgentIndicatorSeries {
            name: buffer.name.clone(),
            actor: buffer.actor.clone(),
            color: buffer.color.clone(),
            overlay: buffer.overlay,
            latest,
            points: buffer.points.clone(),
        });
        index += 1;
    }
    out
}

fn build_skills(record: &RoundRecord, _now_mono: f64) -> Vec<ArenaSkillSnapshot> {
    let pyramid_status = if record.pyramid_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let trim_status = if record.trim_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let flip_status = if record.flip_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let lock_status = if record.trailing_lock_armed {
        ArenaSkillState::Active
    } else if record.lock_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    vec![
        ArenaSkillSnapshot {
            code: "OVERDRIVE".to_string(),
            name: "PYRAMID".to_string(),
            hotkey: "1".to_string(),
            description: "ONCE PER ROUND · ADD 0.5x BASE NOTIONAL AT REAL BBO · TAKER FEE".to_string(),
            status: pyramid_status,
            remaining_seconds: 0.0,
        },
        ArenaSkillSnapshot {
            code: "AEGIS".to_string(),
            name: "TRIM".to_string(),
            hotkey: "2".to_string(),
            description: "ONCE PER ROUND · CLOSE 50% AT REAL BBO · SETTLES PNL & TAKER FEE".to_string(),
            status: trim_status,
            remaining_seconds: 0.0,
        },
        ArenaSkillSnapshot {
            code: "FLIP".to_string(),
            name: "FLIP".to_string(),
            hotkey: "3".to_string(),
            description: "ONCE PER ROUND · CLOSE AT REAL BBO THEN REOPEN 1.0x REVERSE · TAKER FEE".to_string(),
            status: flip_status,
            remaining_seconds: 0.0,
        },
        ArenaSkillSnapshot {
            code: "LOCK".to_string(),
            name: "LOCK".to_string(),
            hotkey: "4".to_string(),
            description: "ONCE PER ROUND · ARMS ONLY IN PROFIT · 25% TRAILING GIVEBACK AT REAL BBO".to_string(),
            status: lock_status,
            remaining_seconds: 0.0,
        },
    ]
}

fn build_compact_skills(record: &RoundRecord) -> [ArenaCompactSkill; 4] {
    let pyramid_status = if record.pyramid_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let trim_status = if record.trim_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let flip_status = if record.flip_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    let lock_status = if record.trailing_lock_armed {
        ArenaSkillState::Active
    } else if record.lock_used {
        ArenaSkillState::Used
    } else {
        ArenaSkillState::Ready
    };
    [
        ArenaCompactSkill {
            code: ArenaSkillCode::Overdrive,
            status: pyramid_status,
        },
        ArenaCompactSkill {
            code: ArenaSkillCode::Aegis,
            status: trim_status,
        },
        ArenaCompactSkill {
            code: ArenaSkillCode::Flip,
            status: flip_status,
        },
        ArenaCompactSkill {
            code: ArenaSkillCode::Lock,
            status: lock_status,
        },
    ]
}

fn build_lite_round_summary(
    record: &RoundRecord,
    user: &UserState,
    now_mono: f64,
) -> ArenaLiteRoundSummary {
    let upnl = if record.status == ArenaRoundStatus::Running {
        compute_unrealized_pnl(record)
    } else {
        0.0
    };
    let equity = (record.balance + upnl).max(0.0);
    let net_pnl = equity - record.initial_margin;
    let remaining = remaining_hold_seconds(record, now_mono);
    let timer_active =
        record.status == ArenaRoundStatus::Running && record.position_side != ArenaPositionSide::Flat;
    let (liquidation_price, target_price) = compute_reference_prices(record);
    let (fee_group, taker_fee_rate) = resolve_fee_group(&record.symbol);
    ArenaLiteRoundSummary {
        round_id: record.round_id,
        round_number: record.round_number,
        symbol: record.symbol.clone(),
        status: record.status,
        end_reason: record.end_reason,
        initial_margin: record.initial_margin,
        target_profit: record.target_profit,
        base_leverage: record.base_leverage,
        effective_leverage: effective_leverage(record),
        duration_seconds: MAX_HOLD_SECONDS,
        remaining_seconds: py_round(remaining, 1),
        timer_active,
        balance: py_round(record.balance, 2),
        unrealized_pnl: py_round(upnl, 2),
        equity: py_round(equity, 2),
        net_pnl: py_round(net_pnl, 2),
        peak_pnl: py_round(record.peak_pnl, 2),
        fee_group: fee_group.to_string(),
        taker_fee_rate,
        fees_paid: py_round(record.fees_paid, 2),
        trade_count: record.trade_count,
        position_side: record.position_side,
        position_stacks: record.position_stacks,
        entry_price: record.entry_price.map(|value| py_round(value, 4)),
        liquidation_price,
        target_price,
        mark_price: py_round(record.last_price, 4),
        flow: py_round(record.last_flow, 4),
        trailing_lock_armed: record.trailing_lock_armed,
        trailing_peak_pnl: record.trailing_peak_pnl.map(|value| py_round(value, 2)),
        skills: build_compact_skills(record),
        events: record.events.iter().rev().take(8).cloned().collect(),
        stats: to_stats(&user.stats),
    }
}

pub fn lite_summary_from_snapshot(snap: &ArenaRoundSnapshot) -> ArenaLiteRoundSummary {
    let find_skill = |code: &str| {
        snap.skills
            .iter()
            .find(|sk| sk.code == code)
            .map(|sk| sk.status)
            .unwrap_or(ArenaSkillState::Ready)
    };
    ArenaLiteRoundSummary {
        round_id: snap.round_id,
        round_number: snap.round_number,
        symbol: snap.symbol.clone(),
        status: snap.status,
        end_reason: snap.end_reason,
        initial_margin: snap.initial_margin,
        target_profit: snap.target_profit,
        base_leverage: snap.base_leverage,
        effective_leverage: snap.effective_leverage,
        duration_seconds: snap.duration_seconds,
        remaining_seconds: snap.remaining_seconds,
        timer_active: snap.timer_active,
        balance: snap.balance,
        unrealized_pnl: snap.unrealized_pnl,
        equity: snap.equity,
        net_pnl: snap.net_pnl,
        peak_pnl: snap.peak_pnl,
        fee_group: snap.fee_group.clone(),
        taker_fee_rate: snap.taker_fee_rate,
        fees_paid: snap.fees_paid,
        trade_count: snap.trade_count,
        position_side: snap.position_side,
        position_stacks: snap.position_stacks,
        entry_price: snap.entry_price,
        liquidation_price: snap.liquidation_price,
        target_price: snap.target_price,
        mark_price: snap.mark_price,
        flow: snap.flow,
        trailing_lock_armed: snap.trailing_lock_armed,
        trailing_peak_pnl: snap.trailing_peak_pnl,
        skills: [
            ArenaCompactSkill {
                code: ArenaSkillCode::Overdrive,
                status: find_skill("OVERDRIVE"),
            },
            ArenaCompactSkill {
                code: ArenaSkillCode::Aegis,
                status: find_skill("AEGIS"),
            },
            ArenaCompactSkill {
                code: ArenaSkillCode::Flip,
                status: find_skill("FLIP"),
            },
            ArenaCompactSkill {
                code: ArenaSkillCode::Lock,
                status: find_skill("LOCK"),
            },
        ],
        events: snap.events.iter().take(8).cloned().collect(),
        stats: snap.stats.clone(),
    }
}

fn build_snapshot(record: &RoundRecord, user: &mut UserState, now_mono: f64) -> ArenaRoundSnapshot {
    let upnl = if record.status == ArenaRoundStatus::Running {
        compute_unrealized_pnl(record)
    } else {
        0.0
    };
    let equity = (record.balance + upnl).max(0.0);
    let net_pnl = equity - record.initial_margin;
    let remaining = remaining_hold_seconds(record, now_mono);
    let timer_active =
        record.status == ArenaRoundStatus::Running && record.position_side != ArenaPositionSide::Flat;
    let (liquidation_price, target_price) = compute_reference_prices(record);
    let (fee_group, taker_fee_rate) = resolve_fee_group(&record.symbol);
    ArenaRoundSnapshot {
        round_id: record.round_id,
        round_number: record.round_number,
        symbol: record.symbol.clone(),
        status: record.status,
        end_reason: record.end_reason,
        initial_margin: record.initial_margin,
        target_profit: record.target_profit,
        base_leverage: record.base_leverage,
        effective_leverage: effective_leverage(record),
        duration_seconds: MAX_HOLD_SECONDS,
        remaining_seconds: py_round(remaining, 1),
        timer_active,
        balance: py_round(record.balance, 2),
        unrealized_pnl: py_round(upnl, 2),
        equity: py_round(equity, 2),
        net_pnl: py_round(net_pnl, 2),
        peak_pnl: py_round(record.peak_pnl, 2),
        fee_group: fee_group.to_string(),
        taker_fee_rate,
        fees_paid: py_round(record.fees_paid, 2),
        trade_count: record.trade_count,
        position_side: record.position_side,
        position_stacks: record.position_stacks,
        entry_price: record.entry_price.map(|value| py_round(value, 4)),
        liquidation_price,
        target_price,
        mark_price: py_round(record.last_price, 4),
        flow: py_round(record.last_flow, 4),
        market_dimensions: record.dimensions.clone(),
        trailing_lock_armed: record.trailing_lock_armed,
        trailing_peak_pnl: record.trailing_peak_pnl.map(|value| py_round(value, 2)),
        skills: build_skills(record, now_mono),
        history: record.history.clone(),
        events: record.events.iter().rev().cloned().collect(),
        stats: to_stats(&user.stats),
        agent_indicators: build_agent_indicators_locked(&mut user.indicators, now_mono),
    }
}
