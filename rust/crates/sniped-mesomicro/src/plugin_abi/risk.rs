//! Portfolio exposure, intraday drawdown circuit breaker, feed-staleness protection,
//! and Bitget fee-tier / round-trip cost guardrails for `orion-mesomicro-plugin`.

use std::collections::HashMap;

use sniped_core::Symbol;

use crate::plugin_abi::config::PluginConfig;
use crate::plugin_abi::protocol::{
    PluginPositionSnapshot, canonical_bitget_perp_symbol, parse_order_or_position_side,
    resolve_omd72_symbol,
};
use crate::v25::Side;
use crate::v25::stepper::MesoV25Packet;

const MS_PER_UTC_DAY: i64 = 86_400_000;

#[derive(Debug, Clone)]
pub struct TrackedPosition {
    pub symbol: Symbol,
    pub wire_symbol: String,
    pub side: Side,
    pub qty: f64,
    pub entry_price: f64,
    pub notional_usdt: f64,
    pub opened_at_ms: i64,
    pub entry_calibrated: bool,
    pub open_fee_accounted: bool,
    pub close_pending_since_ms: Option<i64>,
    pub last_mark_price: f64,
    pub round_tag: String,
}

impl TrackedPosition {
    pub fn unrealized_net_pnl_usdt(&self) -> f64 {
        if !(self.last_mark_price.is_finite()
            && self.last_mark_price > 0.0
            && self.entry_price.is_finite()
            && self.entry_price > 0.0
            && self.qty.is_finite()
            && self.qty > 0.0)
        {
            return 0.0;
        }
        let gross = self.side.sign_f64() * (self.last_mark_price - self.entry_price) * self.qty;
        let est_close_fee =
            (self.last_mark_price * self.qty) * self.symbol.fee_group().taker_fee_rate();
        gross - est_close_fee
    }
}

#[derive(Debug, Clone)]
pub struct PendingEntryIntent {
    pub intent_id: String,
    pub symbol: Symbol,
    pub wire_symbol: String,
    pub side: Side,
    pub reference_price: f64,
    pub reserved_notional_usdt: f64,
    pub created_at_ms: i64,
    pub round_tag: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EntryRiskVerdict {
    Allowed,
    Blocked(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum FillOutcome {
    /// Entry fill confirmed: single-shot calibrate `stepper.entry_px` to `calibrated_entry_price`.
    EntryCalibrated {
        symbol: Symbol,
        side: Side,
        calibrated_entry_price: f64,
        opened_at_ms: i64,
        round_tag: String,
    },
    /// Additional partial fill synced onto an already-calibrated open position.
    PositionSynced {
        symbol: Symbol,
        side: Side,
        qty: f64,
    },
    /// Opposing fill reduced open position to zero (`qty <= 1e-12`).
    ClosedByFill {
        symbol: Symbol,
        exit_price: f64,
        ts_ms: i64,
    },
}

#[derive(Debug)]
pub struct PortfolioRiskManager {
    positions: HashMap<Symbol, TrackedPosition>,
    pending_entries: HashMap<Symbol, PendingEntryIntent>,
    utc_day_index: Option<i64>,
    daily_realized_pnl_usdt: f64,
    daily_hwm_pnl_usdt: f64,
    circuit_breaker_tripped: bool,
    circuit_breaker_reason: Option<String>,
    next_seq: u64,
}

impl Default for PortfolioRiskManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PortfolioRiskManager {
    pub fn new() -> Self {
        Self {
            positions: HashMap::new(),
            pending_entries: HashMap::new(),
            utc_day_index: None,
            daily_realized_pnl_usdt: 0.0,
            daily_hwm_pnl_usdt: 0.0,
            circuit_breaker_tripped: false,
            circuit_breaker_reason: None,
            next_seq: 1,
        }
    }

    pub fn next_round_tag(&mut self, sym: Symbol) -> String {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        format!("abi1-{}-{seq}", sym.bitget_id())
    }

    pub fn open_positions_count(&self) -> usize {
        self.positions.len()
    }

    pub fn pending_entries_count(&self) -> usize {
        self.pending_entries.len()
    }

    pub fn is_flat(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn get_position(&self, sym: Symbol) -> Option<&TrackedPosition> {
        self.positions.get(&sym)
    }

    pub fn get_position_mut(&mut self, sym: Symbol) -> Option<&mut TrackedPosition> {
        self.positions.get_mut(&sym)
    }

    pub fn get_pending_entry(&self, sym: Symbol) -> Option<&PendingEntryIntent> {
        self.pending_entries.get(&sym)
    }

    pub fn open_symbols(&self) -> Vec<Symbol> {
        self.positions.keys().copied().collect()
    }

    pub fn total_open_notional_usdt(&self) -> f64 {
        let open_sum: f64 = self.positions.values().map(|p| p.notional_usdt.max(0.0)).sum();
        let pending_sum: f64 = self
            .pending_entries
            .values()
            .map(|p| p.reserved_notional_usdt.max(0.0))
            .sum();
        open_sum + pending_sum
    }

    pub fn daily_realized_pnl_usdt(&self) -> f64 {
        self.daily_realized_pnl_usdt
    }

    pub fn total_daily_pnl_usdt(&self) -> f64 {
        let unreal: f64 = self
            .positions
            .values()
            .map(TrackedPosition::unrealized_net_pnl_usdt)
            .sum();
        self.daily_realized_pnl_usdt + unreal
    }

    pub fn current_daily_drawdown_usdt(&self) -> f64 {
        (self.daily_hwm_pnl_usdt - self.total_daily_pnl_usdt()).max(0.0)
    }

    pub fn is_circuit_breaker_tripped(&self) -> bool {
        self.circuit_breaker_tripped
    }

    pub fn circuit_breaker_reason(&self) -> Option<&str> {
        self.circuit_breaker_reason.as_deref()
    }

    fn sync_utc_day(&mut self, now_ms: i64) {
        if now_ms <= 0 {
            return;
        }
        let day = now_ms.div_euclid(MS_PER_UTC_DAY);
        if self.utc_day_index != Some(day) {
            self.utc_day_index = Some(day);
            self.daily_realized_pnl_usdt = 0.0;
            self.daily_hwm_pnl_usdt = 0.0;
            self.circuit_breaker_tripped = false;
            self.circuit_breaker_reason = None;
        }
    }

    pub fn refresh_mark_price_and_drawdown(
        &mut self,
        sym: Symbol,
        mark_price: f64,
        now_ms: i64,
        max_daily_drawdown_usdt: f64,
    ) {
        self.sync_utc_day(now_ms);
        if mark_price.is_finite() && mark_price > 0.0 {
            if let Some(pos) = self.positions.get_mut(&sym) {
                pos.last_mark_price = mark_price;
            }
        }
        self.evaluate_drawdown_breaker(max_daily_drawdown_usdt);
    }

    fn evaluate_drawdown_breaker(&mut self, max_daily_drawdown_usdt: f64) {
        let cur_pnl = self.total_daily_pnl_usdt();
        if cur_pnl > self.daily_hwm_pnl_usdt {
            self.daily_hwm_pnl_usdt = cur_pnl;
        }
        let dd = (self.daily_hwm_pnl_usdt - cur_pnl).max(0.0);
        if !self.circuit_breaker_tripped && dd >= max_daily_drawdown_usdt {
            self.circuit_breaker_tripped = true;
            self.circuit_breaker_reason = Some(format!(
                "MAX_DAILY_DRAWDOWN_BREACHED(dd={dd:.4}>={max_daily_drawdown_usdt:.4} USDT)"
            ));
        }
    }

    /// Hydrates initial open positions delivered via `HostToPluginMessage::Init`.
    pub fn hydrate_init_positions(
        &mut self,
        snapshots: &[PluginPositionSnapshot],
        cfg: &PluginConfig,
        now_ms: i64,
    ) -> Result<Vec<TrackedPosition>, String> {
        self.sync_utc_day(now_ms);
        self.positions.clear();
        self.pending_entries.clear();
        let mut hydrated = Vec::with_capacity(snapshots.len());

        for snap in snapshots {
            if !snap.qty.is_finite() || snap.qty <= 0.0 {
                continue;
            }
            if !snap.entry_price.is_finite() || snap.entry_price <= 0.0 {
                return Err(format!(
                    "INVALID_INIT_POSITION: non-positive entry_price {} for `{}`",
                    snap.entry_price, snap.symbol
                ));
            }
            let sym = resolve_omd72_symbol(&snap.symbol)?;
            let side = parse_order_or_position_side(&snap.side)?;
            let wire_symbol = if snap.symbol.trim().is_empty() {
                cfg.wire_symbol_for(sym)
            } else {
                cfg.wire_symbols
                    .get(&sym)
                    .cloned()
                    .unwrap_or_else(|| snap.symbol.trim().to_string())
            };
            let round_tag = self.next_round_tag(sym);
            let notional = snap.entry_price * snap.qty;
            let opened_at_ms = if snap.opened_at_ms > 0 {
                snap.opened_at_ms
            } else {
                now_ms
            };
            let rec = TrackedPosition {
                symbol: sym,
                wire_symbol,
                side,
                qty: snap.qty,
                entry_price: snap.entry_price,
                notional_usdt: notional,
                opened_at_ms,
                entry_calibrated: true,
                open_fee_accounted: true,
                close_pending_since_ms: None,
                last_mark_price: snap.entry_price,
                round_tag,
            };
            self.positions.insert(sym, rec.clone());
            hydrated.push(rec);
        }
        Ok(hydrated)
    }

    /// Expires unconfirmed `PendingEntryIntent` records older than `timeout_ms` and returns
    /// the expired symbols so their per-symbol strategy state can be rolled back cleanly.
    pub fn expire_timed_out_pending_entries(
        &mut self,
        now_ms: i64,
        timeout_ms: u64,
    ) -> Vec<Symbol> {
        let limit = timeout_ms as i64;
        let expired: Vec<Symbol> = self
            .pending_entries
            .iter()
            .filter_map(|(&sym, p)| {
                ((now_ms - p.created_at_ms) >= limit).then_some(sym)
            })
            .collect();
        for sym in &expired {
            self.pending_entries.remove(sym);
        }
        expired
    }

    pub fn clear_all_pending_entries(&mut self) -> Vec<Symbol> {
        let syms: Vec<Symbol> = self.pending_entries.keys().copied().collect();
        self.pending_entries.clear();
        syms
    }

    pub fn register_pending_entry(&mut self, intent: PendingEntryIntent) {
        self.pending_entries.insert(intent.symbol, intent);
    }

    /// Evaluates all portfolio, feed-staleness, and Bitget fee-tier/cost guardrails prior to
    /// running flat-state entry evaluation on `sym`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_entry_allowed(
        &mut self,
        sym: Symbol,
        cfg: &PluginConfig,
        now_ms: i64,
        bbo_age_ms: Option<i64>,
        bid: Option<f64>,
        ask: Option<f64>,
        meso_v25: Option<&MesoV25Packet>,
    ) -> EntryRiskVerdict {
        self.sync_utc_day(now_ms);
        self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);

        if cfg.risk.kill_switch {
            return EntryRiskVerdict::Blocked("BLOCK:RISK_KILL_SWITCH".to_string());
        }
        if self.circuit_breaker_tripped {
            return EntryRiskVerdict::Blocked(
                self.circuit_breaker_reason
                    .clone()
                    .unwrap_or_else(|| "BLOCK:MAX_DAILY_DRAWDOWN".to_string()),
            );
        }
        if !cfg.is_trade_symbol_allowed(sym) {
            return EntryRiskVerdict::Blocked("BLOCK:NOT_IN_TRADE_WHITELIST".to_string());
        }
        if self.positions.contains_key(&sym) || self.pending_entries.contains_key(&sym) {
            return EntryRiskVerdict::Blocked("BLOCK:POSITION_OR_INTENT_ACTIVE".to_string());
        }

        let active_slots = self.positions.len() + self.pending_entries.len();
        if active_slots >= cfg.risk.max_open_positions {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:MAX_OPEN_POSITIONS({active_slots}>={})",
                cfg.risk.max_open_positions
            ));
        }

        let order_notional = cfg.risk.default_order_notional_usdt;
        if order_notional > cfg.risk.max_position_notional_usdt + 1e-9 {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:MAX_POSITION_NOTIONAL({order_notional:.2}>{:.2})",
                cfg.risk.max_position_notional_usdt
            ));
        }
        let projected_total = self.total_open_notional_usdt() + order_notional;
        if projected_total > cfg.risk.max_total_notional_usdt + 1e-9 {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:MAX_TOTAL_NOTIONAL({projected_total:.2}>{:.2})",
                cfg.risk.max_total_notional_usdt
            ));
        }

        // Feed staleness guardrail (`stale_feed_ms`)
        let Some(age_ms) = bbo_age_ms else {
            return EntryRiskVerdict::Blocked("BLOCK:NO_LIVE_FEED".to_string());
        };
        if age_ms < 0 || age_ms > (cfg.risk.stale_feed_ms as i64) {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:STALE_FEED(age_ms={age_ms}>{})",
                cfg.risk.stale_feed_ms
            ));
        }

        let (Some(b), Some(a)) = (bid, ask) else {
            return EntryRiskVerdict::Blocked("BLOCK:MISSING_BBO".to_string());
        };
        if !(b.is_finite() && a.is_finite() && b > 0.0 && a >= b) {
            return EntryRiskVerdict::Blocked("BLOCK:INVALID_BBO".to_string());
        }
        let mid = 0.5 * (b + a);
        let spread_bps = ((a - b) / mid.max(1e-12)) * 1e4;
        if !spread_bps.is_finite() || spread_bps > cfg.risk.max_spread_bps {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:RISK_SPREAD_CAP({spread_bps:.2}>{:.2}bp)",
                cfg.risk.max_spread_bps
            ));
        }

        // Bitget fee-tier & round-trip cost guardrails
        let fee_grp = sym.fee_group();
        let fee_bp = fee_grp.taker_fee_bps();
        let grp_max_fee_bp = cfg.risk.max_fee_bps_for_group(fee_grp);
        if fee_bp > grp_max_fee_bp + 1e-9 {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:FEE_TIER_CAP(group={fee_grp},fee={fee_bp:.2}>{grp_max_fee_bp:.2}bp)"
            ));
        }
        let rt_fee_bp = fee_grp.round_trip_fee_bps();
        let total_rt_cost_bp = rt_fee_bp + spread_bps;
        if total_rt_cost_bp > cfg.risk.max_roundtrip_cost_bps {
            return EntryRiskVerdict::Blocked(format!(
                "BLOCK:ROUNDTRIP_COST_CAP(cost={total_rt_cost_bp:.2}>{:.2}bp)",
                cfg.risk.max_roundtrip_cost_bps
            ));
        }

        if let Some(p25) = meso_v25 {
            // Check 15m median favorable excursion envelope (`up_q50[1]` / `dn_q50[1]`) covers
            // Bitget round-trip taker fee + half-spread + configured `min_edge_over_cost_bps`.
            let mfe_q50_15m_bp = f64::from(p25.up_q50[1]).max(f64::from(p25.dn_q50[1]));
            let required_mfe_bp =
                rt_fee_bp + 0.5 * spread_bps + cfg.risk.min_edge_over_cost_bps;
            if !mfe_q50_15m_bp.is_finite() || mfe_q50_15m_bp < required_mfe_bp {
                return EntryRiskVerdict::Blocked(format!(
                    "BLOCK:MIN_EDGE_OVER_COST(mfe_q50_15m={mfe_q50_15m_bp:.2}<req={required_mfe_bp:.2}bp)"
                ));
            }
        }

        EntryRiskVerdict::Allowed
    }

    /// Processes an execution `Fill` event from the Terminal V2 host:
    /// - Single-shot calibrates `entry_price` on entry fills and syncs `qty`/`notional_usdt`.
    /// - Handles opposing fills by reducing `qty`, booking realized PnL + Bitget taker fees,
    ///   and closing out the tracked position when `qty <= 1e-12`.
    #[allow(clippy::too_many_arguments)]
    pub fn on_fill(
        &mut self,
        raw_symbol: &str,
        raw_side: &str,
        fill_price: f64,
        filled_qty: f64,
        ts_ms: i64,
        cfg: &PluginConfig,
    ) -> Result<FillOutcome, String> {
        if !(fill_price.is_finite() && fill_price > 0.0) {
            return Err(format!("INVALID_FILL_PRICE: {fill_price}"));
        }
        if !(filled_qty.is_finite() && filled_qty > 0.0) {
            return Err(format!("INVALID_FILL_QTY: {filled_qty}"));
        }
        let sym = resolve_omd72_symbol(raw_symbol)?;
        let fill_side = parse_order_or_position_side(raw_side)?;
        self.sync_utc_day(ts_ms);
        let fee_rate = sym.fee_group().taker_fee_rate();

        if let Some(mut existing) = self.positions.remove(&sym) {
            if existing.side == fill_side {
                // Same-direction entry fill
                if !existing.entry_calibrated {
                    existing.entry_price = fill_price;
                    existing.qty = filled_qty;
                    existing.notional_usdt = fill_price * filled_qty;
                    existing.entry_calibrated = true;
                    existing.last_mark_price = fill_price;
                    if !existing.open_fee_accounted {
                        self.daily_realized_pnl_usdt -= existing.notional_usdt * fee_rate;
                        existing.open_fee_accounted = true;
                    }
                    let round_tag = existing.round_tag.clone();
                    let opened_at_ms = existing.opened_at_ms;
                    self.positions.insert(sym, existing);
                    self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);
                    return Ok(FillOutcome::EntryCalibrated {
                        symbol: sym,
                        side: fill_side,
                        calibrated_entry_price: fill_price,
                        opened_at_ms,
                        round_tag,
                    });
                }

                // Already one-shot calibrated: sync additional partial fill qty/notional for risk
                let total_qty = existing.qty + filled_qty;
                let added_notional = fill_price * filled_qty;
                existing.entry_price =
                    (existing.entry_price * existing.qty + added_notional) / total_qty;
                existing.qty = total_qty;
                existing.notional_usdt = existing.entry_price * total_qty;
                existing.last_mark_price = fill_price;
                self.daily_realized_pnl_usdt -= added_notional * fee_rate;
                self.positions.insert(sym, existing);
                self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);
                return Ok(FillOutcome::PositionSynced {
                    symbol: sym,
                    side: fill_side,
                    qty: total_qty,
                });
            }

            // Opposing fill reduces or closes open position
            let closed_qty = filled_qty.min(existing.qty);
            let gross_pnl =
                existing.side.sign_f64() * (fill_price - existing.entry_price) * closed_qty;
            let close_fee = (fill_price * closed_qty) * fee_rate;
            self.daily_realized_pnl_usdt += gross_pnl - close_fee;

            let rem_qty = existing.qty - closed_qty;
            if rem_qty <= 1e-12 {
                self.pending_entries.remove(&sym);
                self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);
                return Ok(FillOutcome::ClosedByFill {
                    symbol: sym,
                    exit_price: fill_price,
                    ts_ms,
                });
            }
            existing.qty = rem_qty;
            existing.notional_usdt = existing.entry_price * rem_qty;
            existing.last_mark_price = fill_price;
            let rem_side = existing.side;
            self.positions.insert(sym, existing);
            self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);
            return Ok(FillOutcome::PositionSynced {
                symbol: sym,
                side: rem_side,
                qty: rem_qty,
            });
        }

        // Flat -> confirm pending entry intent (or adopt external entry fill)
        let pending = self.pending_entries.remove(&sym);
        let (wire_symbol, round_tag, opened_at_ms) = match pending {
            Some(p) if p.side == fill_side => (
                p.wire_symbol,
                p.round_tag,
                if ts_ms > 0 { ts_ms } else { p.created_at_ms },
            ),
            _ => {
                let wire = if raw_symbol.trim().is_empty() {
                    canonical_bitget_perp_symbol(sym)
                } else {
                    cfg.wire_symbols
                        .get(&sym)
                        .cloned()
                        .unwrap_or_else(|| cfg.wire_symbol_for(sym))
                };
                let tag = self.next_round_tag(sym);
                (wire, tag, ts_ms)
            }
        };

        let notional = fill_price * filled_qty;
        self.daily_realized_pnl_usdt -= notional * fee_rate;
        let rec = TrackedPosition {
            symbol: sym,
            wire_symbol,
            side: fill_side,
            qty: filled_qty,
            entry_price: fill_price,
            notional_usdt: notional,
            opened_at_ms,
            entry_calibrated: true,
            open_fee_accounted: true,
            close_pending_since_ms: None,
            last_mark_price: fill_price,
            round_tag: round_tag.clone(),
        };
        self.positions.insert(sym, rec);
        self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);

        Ok(FillOutcome::EntryCalibrated {
            symbol: sym,
            side: fill_side,
            calibrated_entry_price: fill_price,
            opened_at_ms,
            round_tag,
        })
    }

    /// Immediately clears internal position & pending intent on `PositionClosed`
    /// (UI manual close / exchange SL / liquidation) so no ghost position can ever linger.
    pub fn on_position_closed(
        &mut self,
        raw_symbol: &str,
        exit_price: Option<f64>,
        ts_ms: i64,
        cfg: &PluginConfig,
    ) -> Result<(Symbol, bool), String> {
        let sym = resolve_omd72_symbol(raw_symbol)?;
        self.sync_utc_day(ts_ms);
        let had_pending = self.pending_entries.remove(&sym).is_some();
        let removed_pos = self.positions.remove(&sym);
        let had_pos = removed_pos.is_some();

        if let Some(pos) = removed_pos {
            let settle_px = exit_price
                .filter(|&p| p.is_finite() && p > 0.0)
                .unwrap_or(pos.last_mark_price);
            if settle_px.is_finite() && settle_px > 0.0 && pos.qty > 0.0 {
                let gross = pos.side.sign_f64() * (settle_px - pos.entry_price) * pos.qty;
                let close_fee = (settle_px * pos.qty) * sym.fee_group().taker_fee_rate();
                self.daily_realized_pnl_usdt += gross - close_fee;
                self.evaluate_drawdown_breaker(cfg.risk.max_daily_drawdown_usdt);
            }
        }

        Ok((sym, had_pos || had_pending))
    }
}
