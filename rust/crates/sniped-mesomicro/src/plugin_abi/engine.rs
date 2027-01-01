//! Bidirectional stdio NDJSON runtime engine implementing Terminal V2 "Orion Strategy Plugin ABI v1"
//! (`orion.plugin.v1`) for `MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit` (`policy_version = 5`).
//!
//! Guarantees:
//!   - `stdout` emits 100% pure ABI v1 NDJSON messages (`Ready`, `Heartbeat`, `Intent`, `Drained`, `Log`).
//!   - All `tracing` diagnostics go strictly to `stderr`.
//!   - Observes all 72 OMD-72 symbols internally via `sniped-market` 6-shard Bitget WS/REST and
//!     `CausalMeso5mUpdater` 10,800-bar 5m barrier for exact LOO `xsec10` cross-sectional features.
//!   - Emits only standard `LONG`, `SHORT`, and `CLOSE` intents for `[feed].trade_symbols` whitelist,
//!     strictly suppressed until 10,800-bar Meso + 1Hz Micro warmup completes (`warmup_ready == true`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use sniped_core::{CandleBar, MarketConfig, Symbol};
use sniped_market::{MarketEngine, MarketHandles, state::format_epoch_utc};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::kernels::regime::FIVE_MIN_MS;
use crate::meso_updater::{CausalMeso5mUpdater, now_epoch_ms};
use crate::plugin_abi::bundle::{LoadedPluginBundles, load_verified_bundles};
use crate::plugin_abi::config::PluginConfig;
use crate::plugin_abi::protocol::{
    FeedProviderKind, HostToPluginMessage, PLUGIN_NAME, PLUGIN_VERSION, PluginToHostMessage,
    encode_ndjson_line, resolve_omd72_symbol,
};
use crate::plugin_abi::risk::{
    EntryRiskVerdict, FillOutcome, PendingEntryIntent, PortfolioRiskManager,
};
use crate::runtime::{
    now_wall_secs, read_proc_rss_mb, should_refresh_v25_barrier, utc_now_iso,
};
use crate::strategy::{
    BAR_BUFFER_CAP, GroupAConcurrencyCoordinator, LiveBar1s, MesoLivePacket, MesoMicroV2Strategy,
    MesoStateStore, MesoV25BarrierSnapshot, TickInput,
};
use crate::universe::{CLIENT_POLICY_VERSION_V5, SNIPED_72};
use crate::v25::Side;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginCliMode {
    Describe,
    Help,
    Version,
    Run { config_path: Option<PathBuf> },
}

pub fn parse_plugin_cli_args<I, S>(args: I) -> Result<PluginCliMode, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let collected: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut config_path: Option<PathBuf> = std::env::var("TERMINAL_CONFIG_TOML")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let mut i = 0usize;
    while i < collected.len() {
        let arg = collected[i].as_str();
        match arg {
            "--describe" => return Ok(PluginCliMode::Describe),
            "-h" | "--help" => return Ok(PluginCliMode::Help),
            "-V" | "--version" => return Ok(PluginCliMode::Version),
            "--config" => {
                i += 1;
                let val = collected
                    .get(i)
                    .ok_or_else(|| "Missing path value after `--config`".to_string())?;
                config_path = Some(PathBuf::from(val));
            }
            other if other.starts_with("--config=") => {
                let val = &other["--config=".len()..];
                if val.trim().is_empty() {
                    return Err("Empty path in `--config=`".to_string());
                }
                config_path = Some(PathBuf::from(val));
            }
            other => {
                return Err(format!("Unknown CLI argument `{other}`"));
            }
        }
        i += 1;
    }

    Ok(PluginCliMode::Run { config_path })
}

enum MesoBarrierEvent {
    WarmupDone(Result<(HashMap<String, MesoLivePacket>, MesoV25BarrierSnapshot, f64, f64), String>),
    RefreshDone(Result<(HashMap<String, MesoLivePacket>, MesoV25BarrierSnapshot, f64, f64), String>),
}

fn candle_to_live_bar_1s(bar: &CandleBar) -> LiveBar1s {
    let epoch_sec = bar
        .ts_ns
        .map(|ns| ns.div_euclid(1_000_000_000))
        .unwrap_or(0);
    LiveBar1s {
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        volume: bar.volume,
        flow: bar.flow,
        timestamp: bar.timestamp.clone(),
        epoch_sec,
        bid: bar.bid,
        ask: bar.ask,
        bid_qty: bar.bid_qty,
        ask_qty: bar.ask_qty,
    }
}

fn build_market_config(cfg: &PluginConfig) -> MarketConfig {
    // Keep internal ring buffer fresh up to max configurable `stale_feed_ms` (120s);
    // exact per-tick freshness is enforced dynamically against `cfg.risk.stale_feed_ms`
    // so `ReloadConfig` updates take effect instantaneously without restarting `MarketEngine`.
    MarketConfig {
        ws_url: cfg.feed.ws_url.clone(),
        rest_base_url: if cfg.feed.ws_enabled {
            Some(cfg.feed.rest_base_url.clone())
        } else {
            None
        },
        stale_after: Duration::from_secs(120),
        ..MarketConfig::default()
    }
}

fn all_72_base_syms() -> Vec<String> {
    SNIPED_72.iter().map(|s| (*s).to_string()).collect()
}

struct RuntimeSession {
    strategy_id: String,
    workspace_id: String,
    cfg: PluginConfig,
    config_generation: u64,
    bundles: LoadedPluginBundles,
    meso_store: MesoStateStore,
    meso_updater: Arc<CausalMeso5mUpdater>,
    market_engine: Arc<MarketEngine>,
    market_handles: Option<MarketHandles>,
    strategies: HashMap<Symbol, MesoMicroV2Strategy>,
    group_a_coord: GroupAConcurrencyCoordinator,
    risk: PortfolioRiskManager,
    meso_v25_ready: bool,
    meso_warmup_inflight: bool,
    meso_refresh_inflight: bool,
    last_target_5m_ms: i64,
    warmup_ready: bool,
    draining: bool,
    mono_origin: Instant,
    virtual_mono_sec: f64,
    last_eval_sec_by_sym: HashMap<Symbol, i64>,
    last_quote_observed: HashMap<Symbol, Instant>,
    intent_seq: u64,
    meso_task: Option<JoinHandle<()>>,
}

impl Drop for RuntimeSession {
    fn drop(&mut self) {
        if let Some(handles) = self.market_handles.take() {
            handles.abort();
        }
        if let Some(task) = self.meso_task.take() {
            task.abort();
        }
    }
}

impl RuntimeSession {
    async fn initialize(
        strategy_id: String,
        workspace_id: String,
        cfg: PluginConfig,
        open_positions: Vec<crate::plugin_abi::protocol::PluginPositionSnapshot>,
        preloaded: Option<LoadedPluginBundles>,
        meso_tx: mpsc::Sender<MesoBarrierEvent>,
    ) -> Result<Self, String> {
        let bundles = match preloaded {
            Some(b) if cfg.model.bundle_dir.is_none() && b.source_label == "embedded" => b,
            _ => {
                let dir_opt = cfg.model.bundle_dir.clone();
                tokio::task::spawn_blocking(move || load_verified_bundles(dir_opt.as_deref()))
                    .await
                    .map_err(|e| format!("BUNDLE_LOAD_JOIN_ERROR: {e}"))??
            }
        };

        let safe_id: String = strategy_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let default_tail_dir = std::env::temp_dir().join(format!(
            "orion-mesomicro-plugin-tail-{}",
            if safe_id.is_empty() { "default" } else { &safe_id }
        ));
        let tail_dir = cfg.feed.tail_dir.clone().unwrap_or(default_tail_dir);
        let seed_1m_npz = cfg
            .feed
            .seed_1m_npz
            .clone()
            .unwrap_or_else(|| tail_dir.join("__optional_seed_omd72_10800.npz"));

        let shadow_cl = bundles.shadow_bundle.clone();
        let v25_cl = bundles.v25_bundle.clone();
        let meso_updater = Arc::new(
            tokio::task::spawn_blocking(move || {
                CausalMeso5mUpdater::new_with_v25(shadow_cl, v25_cl, seed_1m_npz, tail_dir)
            })
            .await
            .map_err(|e| format!("MESO_UPDATER_INIT_JOIN_ERROR: {e}"))??,
        );

        let meso_store = MesoStateStore::new();
        let group_a_coord = GroupAConcurrencyCoordinator::default();
        let mut strategies = HashMap::with_capacity(Symbol::ALL.len());
        for sym in Symbol::ALL {
            let mut strat = MesoMicroV2Strategy::new_v5(
                sym.as_str(),
                bundles.shadow_bundle.clone(),
                bundles.v25_bundle.clone(),
                meso_store.clone(),
                group_a_coord.clone(),
                cfg.feed.min_micro_warmup_bars,
            )?;
            strat.directional_bias = cfg.strategy.directional_bias.clone();
            strat.max_vol_bps = cfg.strategy.max_vol_15s_bps;
            strat.auto_next_round = false;
            strategies.insert(sym, strat);
        }

        let market_engine = Arc::new(MarketEngine::new(build_market_config(&cfg)));
        let market_handles = if cfg.feed.ws_enabled
            && cfg.feed_provider == FeedProviderKind::PluginInternal
        {
            Some(market_engine.spawn_background())
        } else {
            None
        };

        let now_ms = now_epoch_ms();
        let mut risk = PortfolioRiskManager::new();
        let hydrated = risk.hydrate_init_positions(&open_positions, &cfg, now_ms)?;
        let now_wall = (now_ms as f64) / 1000.0;
        for pos in &hydrated {
            if let Some(strat) = strategies.get_mut(&pos.symbol) {
                let dummy_bars = [LiveBar1s {
                    open: pos.entry_price,
                    high: pos.entry_price,
                    low: pos.entry_price,
                    close: pos.entry_price,
                    volume: 1.0,
                    flow: 0.0,
                    timestamp: format_epoch_utc(now_ms.div_euclid(1000)),
                    epoch_sec: now_ms.div_euclid(1000),
                    bid: Some(pos.entry_price),
                    ask: Some(pos.entry_price),
                    bid_qty: Some(1.0),
                    ask_qty: Some(1.0),
                }];
                let tick_in = TickInput {
                    round_id: &pos.round_tag,
                    round_number: 1,
                    symbol: pos.symbol.as_str(),
                    status: "RUNNING",
                    side: pos.side.as_str(),
                    stacks: 1,
                    mark_price: pos.entry_price,
                    effective_leverage: 50,
                    taker_fee_rate: pos.symbol.fee_group().taker_fee_rate(),
                    remaining_seconds: 1800.0,
                    trailing_lock_armed: false,
                    lock_skill_ready: false,
                    net_pnl: Some(0.0),
                    roe_pct: 0.0,
                    vol_15s_bps: 0.0,
                    is_compression_override: Some(false),
                    seconds_since_last_close: 999.0,
                    entry_event_epoch: Some((pos.opened_at_ms as f64) / 1000.0),
                    entry_price: Some(pos.entry_price),
                    bars: &dummy_bars,
                };
                let _ = strat.on_tick(&tick_in, 0.0, now_wall);
            }
        }

        let mut session = Self {
            strategy_id,
            workspace_id,
            cfg,
            config_generation: 1,
            bundles,
            meso_store,
            meso_updater,
            market_engine,
            market_handles,
            strategies,
            group_a_coord,
            risk,
            meso_v25_ready: false,
            meso_warmup_inflight: false,
            meso_refresh_inflight: false,
            last_target_5m_ms: 0,
            warmup_ready: false,
            draining: false,
            mono_origin: Instant::now(),
            virtual_mono_sec: 1.0,
            last_eval_sec_by_sym: HashMap::new(),
            last_quote_observed: HashMap::new(),
            intent_seq: 1,
            meso_task: None,
        };
        session.spawn_meso_warmup(meso_tx);
        Ok(session)
    }

    fn next_mono_sec(&mut self) -> f64 {
        let elapsed = self.mono_origin.elapsed().as_secs_f64();
        self.virtual_mono_sec = (self.virtual_mono_sec + 1.0).max(elapsed);
        self.virtual_mono_sec
    }

    fn next_intent_id(&mut self, sym: Symbol, action: &str) -> String {
        let seq = self.intent_seq;
        self.intent_seq = self.intent_seq.saturating_add(1);
        format!(
            "ommp-{}-{}-{}-{}",
            sym.bitget_id().to_ascii_lowercase(),
            action.to_ascii_lowercase(),
            seq,
            &Uuid::new_v4().simple().to_string()[..8]
        )
    }

    fn spawn_meso_warmup(&mut self, meso_tx: mpsc::Sender<MesoBarrierEvent>) {
        if self.meso_warmup_inflight {
            return;
        }
        self.meso_warmup_inflight = true;
        let updater = self.meso_updater.clone();
        let fetch_net = self.cfg.feed.meso_fetch_network;
        let syms = all_72_base_syms();
        self.meso_task = Some(tokio::spawn(async move {
            let res = updater
                .warmup_all_v25_barrier(&syms, None, fetch_net)
                .await;
            let _ = meso_tx.send(MesoBarrierEvent::WarmupDone(res)).await;
        }));
    }

    fn maybe_spawn_5m_refresh(&mut self, meso_tx: &mpsc::Sender<MesoBarrierEvent>) {
        if self.draining || self.meso_warmup_inflight || self.meso_refresh_inflight {
            return;
        }
        if !self.cfg.feed.meso_fetch_network {
            return;
        }
        let now_ms = now_epoch_ms();
        let cur_5m = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        let snap = self.meso_store.v25_snapshot();
        if !should_refresh_v25_barrier(now_ms, cur_5m, self.last_target_5m_ms, snap.as_deref()) {
            return;
        }
        self.last_target_5m_ms = cur_5m;
        self.meso_refresh_inflight = true;
        let updater = self.meso_updater.clone();
        let syms = all_72_base_syms();
        let tx = meso_tx.clone();
        self.meso_task = Some(tokio::spawn(async move {
            let res = updater.refresh_5m_v25_barrier(&syms, Some(cur_5m)).await;
            let _ = tx.send(MesoBarrierEvent::RefreshDone(res)).await;
        }));
    }

    fn count_micro_warm_trade_symbols(&self) -> usize {
        let req_bars = self.cfg.feed.min_micro_warmup_bars;
        // Require a full continuous `req_bars` 1s history window plus at least 3 active
        // trade seconds (matching `strategy::GROUP_C_MIN_ACTIVE_BARS`), so real Bitget
        // public WS ~2s trade batches warm up reliably while stale forward-filled-only
        // windows stay unready.
        let min_active_bars = req_bars.clamp(1, 3);
        self.cfg
            .trade_whitelist
            .iter()
            .filter(|&&sym| {
                let bars = self.market_engine.get_recent_candles(sym, req_bars);
                bars.len() >= req_bars
                    && bars.iter().filter(|b| b.volume > 0.0).count() >= min_active_bars
            })
            .count()
    }

    fn symbol_quote_age_ms(&self, sym: Symbol) -> Option<i64> {
        let (_fresh, engine_age) = self.market_engine.bbo_freshness(sym);
        let direct_age = self
            .last_quote_observed
            .get(&sym)
            .map(|t| t.elapsed().as_millis().min(i64::MAX as u128) as i64);
        match (engine_age, direct_age) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn compute_ws_status(&self) -> String {
        if self.cfg.feed_provider == FeedProviderKind::TerminalHost || !self.cfg.feed.ws_enabled {
            let any_fresh = self.cfg.trade_whitelist.iter().any(|&sym| {
                self.symbol_quote_age_ms(sym)
                    .is_some_and(|age| age <= (self.cfg.risk.stale_feed_ms as i64))
            });
            return if any_fresh {
                "HOST_FEED_ACTIVE".to_string()
            } else {
                "HOST_FEED_IDLE".to_string()
            };
        }
        let ws = self.market_engine.ws_status();
        if ws.connected_shards == 0 {
            "CONNECTING".to_string()
        } else if ws.connected_shards < ws.total_shards {
            format!("DEGRADED({}/{})", ws.connected_shards, ws.total_shards)
        } else {
            "CONNECTED".to_string()
        }
    }

    fn maybe_promote_warmup_ready(&mut self) -> Option<Vec<PluginToHostMessage>> {
        if self.warmup_ready || !self.meso_v25_ready {
            return None;
        }
        let micro_ready = self.count_micro_warm_trade_symbols();
        let micro_ok = self.cfg.trade_whitelist.is_empty() || micro_ready >= 1;
        if !micro_ok {
            return None;
        }
        self.warmup_ready = true;
        tracing::info!(
            strategy_id = %self.strategy_id,
            workspace_id = %self.workspace_id,
            micro_ready_trade_symbols = micro_ready,
            "orion-mesomicro-plugin warmup complete; transitioning to READY"
        );
        let ready_msg = PluginToHostMessage::Ready {
            policy_version: Some(CLIENT_POLICY_VERSION_V5),
            active_bundle_sha256: Some(self.bundles.active_bundle_sha256.clone()),
        };
        let hb_msg = self.build_heartbeat_message();
        Some(vec![ready_msg, hb_msg])
    }

    fn build_heartbeat_message(&self) -> PluginToHostMessage {
        let now_ms = now_epoch_ms();
        let (rss_mb, peak_rss_mb) = read_proc_rss_mb();
        let all_72 = all_72_base_syms();
        let (full_10800_n, min_loaded_1m, max_loaded_1m, _) =
            self.meso_updater.loaded_bars_summary(&all_72);
        let (_, meso_cycles, _, last_meso_cycle_ms, last_meso_compute_ms) =
            self.meso_store.telemetry(now_ms);
        let (fresh_v25_n, active_v25_n, inactive_v25_n, t_barrier_ms) =
            self.meso_store.v25_telemetry(now_ms);
        let ws = self.market_engine.ws_status();
        let micro_warm_n = self.count_micro_warm_trade_symbols();
        let stale_cap_ms = self.cfg.risk.stale_feed_ms as i64;
        let fresh_bbo_trade_n = self
            .cfg
            .trade_whitelist
            .iter()
            .filter(|&&sym| self.symbol_quote_age_ms(sym).is_some_and(|a| a <= stale_cap_ms))
            .count();
        let stale_trade_n = self
            .cfg
            .trade_whitelist
            .len()
            .saturating_sub(fresh_bbo_trade_n);

        let warmup_phase = if self.warmup_ready {
            "ready"
        } else if !self.meso_v25_ready {
            "warming_meso_10800"
        } else {
            "warming_micro_1hz"
        };
        let meso_pct = if self.meso_v25_ready {
            50.0
        } else {
            ((active_v25_n as f64) / (self.cfg.feed.min_meso_active_symbols.max(1) as f64) * 50.0)
                .min(49.0)
        };
        let micro_pct = if self.cfg.trade_whitelist.is_empty() || micro_warm_n >= 1 {
            50.0
        } else {
            let max_bars = self
                .cfg
                .trade_whitelist
                .iter()
                .map(|&sym| {
                    self.market_engine
                        .get_recent_candles(sym, self.cfg.feed.min_micro_warmup_bars)
                        .len()
                })
                .max()
                .unwrap_or(0);
            ((max_bars as f64) / (self.cfg.feed.min_micro_warmup_bars.max(1) as f64) * 50.0)
                .min(49.0)
        };
        let warmup_progress_pct = if self.warmup_ready {
            100.0
        } else {
            ((meso_pct + micro_pct) * 10.0).round() / 10.0
        };

        let mut metrics = BTreeMap::new();
        metrics.insert("pid".to_string(), json!(std::process::id()));
        metrics.insert("plugin_version".to_string(), json!(PLUGIN_VERSION));
        metrics.insert("warmup_phase".to_string(), json!(warmup_phase));
        metrics.insert("warmup_progress_pct".to_string(), json!(warmup_progress_pct));
        metrics.insert("observe_universe_size".to_string(), json!(Symbol::ALL.len()));
        metrics.insert(
            "trade_whitelist_count".to_string(),
            json!(self.cfg.trade_whitelist.len()),
        );
        metrics.insert("micro_ready_trade_symbols".to_string(), json!(micro_warm_n));
        metrics.insert(
            "fresh_bbo_trade_symbols".to_string(),
            json!(fresh_bbo_trade_n),
        );
        metrics.insert("stale_trade_symbols".to_string(), json!(stale_trade_n));
        metrics.insert("meso_v25_ready".to_string(), json!(self.meso_v25_ready));
        metrics.insert("meso_cycles_completed".to_string(), json!(meso_cycles));
        metrics.insert("meso_active_symbols".to_string(), json!(active_v25_n));
        metrics.insert("meso_inactive_symbols".to_string(), json!(inactive_v25_n));
        metrics.insert("meso_fresh_symbols".to_string(), json!(fresh_v25_n));
        metrics.insert("meso_t_barrier_ms".to_string(), json!(t_barrier_ms));
        metrics.insert(
            "meso_full_10800_symbols".to_string(),
            json!(full_10800_n),
        );
        metrics.insert("meso_min_loaded_1m_bars".to_string(), json!(min_loaded_1m));
        metrics.insert("meso_max_loaded_1m_bars".to_string(), json!(max_loaded_1m));
        metrics.insert(
            "meso_last_cycle_ms".to_string(),
            json!((last_meso_cycle_ms * 100.0).round() / 100.0),
        );
        metrics.insert(
            "meso_last_compute_ms".to_string(),
            json!((last_meso_compute_ms * 100.0).round() / 100.0),
        );
        metrics.insert("ws_connected_shards".to_string(), json!(ws.connected_shards));
        metrics.insert("ws_total_shards".to_string(), json!(ws.total_shards));
        metrics.insert(
            "ws_reconnect_attempts".to_string(),
            json!(ws.reconnect_attempts),
        );
        metrics.insert(
            "open_positions_count".to_string(),
            json!(self.risk.open_positions_count()),
        );
        metrics.insert(
            "pending_entries_count".to_string(),
            json!(self.risk.pending_entries_count()),
        );
        metrics.insert(
            "total_open_notional_usdt".to_string(),
            json!((self.risk.total_open_notional_usdt() * 100.0).round() / 100.0),
        );
        metrics.insert(
            "daily_realized_pnl_usdt".to_string(),
            json!((self.risk.daily_realized_pnl_usdt() * 10_000.0).round() / 10_000.0),
        );
        metrics.insert(
            "daily_drawdown_usdt".to_string(),
            json!((self.risk.current_daily_drawdown_usdt() * 10_000.0).round() / 10_000.0),
        );
        metrics.insert(
            "risk_circuit_breaker_tripped".to_string(),
            json!(self.risk.is_circuit_breaker_tripped()),
        );
        metrics.insert("risk_kill_switch".to_string(), json!(self.cfg.risk.kill_switch));
        metrics.insert("draining".to_string(), json!(self.draining));
        metrics.insert("config_generation".to_string(), json!(self.config_generation));
        metrics.insert("bundle_source".to_string(), json!(self.bundles.source_label));
        metrics.insert("peak_rss_mb".to_string(), json!(peak_rss_mb));

        PluginToHostMessage::Heartbeat {
            ts_ms: now_ms,
            policy_version: Some(CLIENT_POLICY_VERSION_V5),
            warmup_ready: self.warmup_ready,
            ws_status: Some(self.compute_ws_status()),
            rss_mb: Some(rss_mb),
            metrics,
        }
    }

    fn ingest_host_tick(
        &mut self,
        raw_symbol: &str,
        ts_ms: i64,
        last: f64,
        bid: f64,
        ask: f64,
    ) -> Option<Symbol> {
        let Ok(sym) = resolve_omd72_symbol(raw_symbol) else {
            return None;
        };
        let eff_ts_ms = if ts_ms > 0 { ts_ms } else { now_epoch_ms() };
        let valid_pos = |v: f64| (v.is_finite() && v > 0.0).then_some(v);
        let b_opt = valid_pos(bid);
        let a_opt = valid_pos(ask);
        let l_opt = valid_pos(last);
        let px = match (l_opt, b_opt, a_opt) {
            (Some(p), _, _) => p,
            (None, Some(bv), Some(av)) => 0.5 * (bv + av),
            (None, Some(bv), None) => bv,
            (None, None, Some(av)) => av,
            (None, None, None) => return None,
        };
        let b = b_opt.unwrap_or(px);
        let a = a_opt.filter(|&av| av >= b).unwrap_or(b);
        let mid = 0.5 * (b + a);
        let is_buy = px >= mid;
        let trade_side = if is_buy { "buy" } else { "sell" };
        let (bid_sz, ask_sz) = if a > b && px >= a - 1e-12 {
            ("120.0", "3.0")
        } else if a > b && px <= b + 1e-12 {
            ("3.0", "120.0")
        } else if is_buy {
            ("24.0", "12.0")
        } else {
            ("12.0", "24.0")
        };

        let inst_id = sym.bitget_id();
        self.market_engine.ingest_value(&json!({
            "arg": { "channel": "ticker", "instId": inst_id },
            "data": [{
                "instId": inst_id,
                "lastPr": px.to_string(),
                "bidPr": b.to_string(),
                "askPr": a.to_string(),
                "bidSz": bid_sz,
                "askSz": ask_sz,
                "baseVolume": "1000.0",
                "ts": eff_ts_ms.to_string()
            }]
        }));
        self.market_engine.ingest_value(&json!({
            "arg": { "channel": "trade", "instId": inst_id },
            "data": [{
                "price": px.to_string(),
                "size": "1.0",
                "side": trade_side,
                "ts": eff_ts_ms.to_string()
            }]
        }));

        self.last_quote_observed.insert(sym, Instant::now());
        if let Some(strat) = self.strategies.get_mut(&sym) {
            let iso = format_epoch_utc(eff_ts_ms.div_euclid(1000));
            let entry = strat.subsec_extremes.entry(iso).or_insert((b, a));
            entry.0 = entry.0.min(b);
            entry.1 = entry.1.max(a);
            if strat.subsec_extremes.len() > BAR_BUFFER_CAP + 32 {
                strat.subsec_extremes.clear();
            }
        }
        Some(sym)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_host_bar(
        &mut self,
        raw_symbol: &str,
        open_time_ms: i64,
        close_time_ms: i64,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
    ) -> Option<Symbol> {
        let Ok(sym) = resolve_omd72_symbol(raw_symbol) else {
            return None;
        };
        if !(open.is_finite()
            && high.is_finite()
            && low.is_finite()
            && close.is_finite()
            && open > 0.0
            && high >= low
            && low > 0.0
            && close > 0.0)
        {
            return None;
        }
        let ts_end = if close_time_ms > 0 {
            close_time_ms
        } else if open_time_ms > 0 {
            open_time_ms
        } else {
            now_epoch_ms()
        };
        let inst_id = sym.bitget_id();
        let main_vol = volume.max(0.01);
        let dir = if close >= open { "buy" } else { "sell" };
        self.market_engine.ingest_value(&json!({
            "arg": { "channel": "trade", "instId": inst_id },
            "data": [
                { "price": open.to_string(), "size": "0.001", "side": dir, "ts": ts_end.to_string() },
                { "price": high.to_string(), "size": "0.001", "side": "buy", "ts": ts_end.to_string() },
                { "price": low.to_string(), "size": "0.001", "side": "sell", "ts": ts_end.to_string() },
                { "price": close.to_string(), "size": main_vol.to_string(), "side": dir, "ts": ts_end.to_string() }
            ]
        }));
        let half_sp = close * 0.00002; // 0.4 bp tight quote
        let (bid, ask) = if close >= open {
            (close - 2.0 * half_sp, close)
        } else {
            (close, close + 2.0 * half_sp)
        };
        self.ingest_host_tick(raw_symbol, ts_end, close, bid, ask)
    }

    fn evaluate_all_symbols(&mut self) -> Vec<PluginToHostMessage> {
        let now_ms = now_epoch_ms();
        let expired = self
            .risk
            .expire_timed_out_pending_entries(now_ms, self.cfg.strategy.pending_fill_timeout_ms);
        for sym in expired {
            if let Some(strat) = self.strategies.get_mut(&sym) {
                strat.on_act_result(false, "LONG");
                strat.on_act_result(false, "SHORT");
            }
        }

        // Always evaluate open positions FIRST (even during drain / kill_switch / drawdown trip),
        // then whitelisted symbols.
        let mut ordered: Vec<Symbol> = self.risk.open_symbols();
        for &sym in &self.cfg.trade_whitelist {
            if !ordered.contains(&sym) {
                ordered.push(sym);
            }
        }

        let mut out = Vec::new();
        for sym in ordered {
            if let Some(msg) = self.evaluate_symbol_1hz(sym, false) {
                out.push(msg);
            }
        }
        out
    }

    fn evaluate_symbol_1hz(
        &mut self,
        sym: Symbol,
        require_new_bar_sec: bool,
    ) -> Option<PluginToHostMessage> {
        let candles = self.market_engine.get_recent_candles(sym, BAR_BUFFER_CAP);
        if candles.is_empty() {
            return None;
        }
        let bars: Vec<LiveBar1s> = candles.iter().map(candle_to_live_bar_1s).collect();
        let last_bar = bars.last()?;

        if let Some(bbo) = self.market_engine.get_bbo(sym) {
            if let Some(strat) = self.strategies.get_mut(&sym) {
                let entry = strat
                    .subsec_extremes
                    .entry(last_bar.timestamp.clone())
                    .or_insert((bbo.bid, bbo.ask));
                entry.0 = entry.0.min(bbo.bid);
                entry.1 = entry.1.max(bbo.ask);
                if strat.subsec_extremes.len() > BAR_BUFFER_CAP + 32 {
                    strat.subsec_extremes.clear();
                }
            }
        }

        let has_open_pos = self.risk.get_position(sym).is_some();
        if !has_open_pos && (!self.warmup_ready || self.draining) {
            return None;
        }

        if require_new_bar_sec
            && self
                .last_eval_sec_by_sym
                .get(&sym)
                .is_some_and(|&prev| last_bar.epoch_sec <= prev)
        {
            return None;
        }
        self.last_eval_sec_by_sym.insert(sym, last_bar.epoch_sec);

        let now_ms = now_epoch_ms();
        let now_wall = now_wall_secs().max(last_bar.epoch_sec as f64);
        let mark_price = self
            .market_engine
            .get_bbo(sym)
            .map(|b| 0.5 * (b.bid + b.ask))
            .filter(|p| p.is_finite() && *p > 0.0)
            .unwrap_or(last_bar.close);

        self.risk.refresh_mark_price_and_drawdown(
            sym,
            mark_price,
            now_ms,
            self.cfg.risk.max_daily_drawdown_usdt,
        );

        // Branch A: Open Position Management (`CLOSE` intents only)
        if let Some(pos) = self.risk.get_position(sym).cloned() {
            if let Some(since_ms) = pos.close_pending_since_ms {
                if (now_ms - since_ms) < (self.cfg.strategy.close_retry_cooldown_ms as i64) {
                    return None;
                }
            }
            let now_mono = self.next_mono_sec();
            let strat = self.strategies.get_mut(&sym)?;
            let tick_in = TickInput {
                round_id: &pos.round_tag,
                round_number: 1,
                symbol: sym.as_str(),
                status: "RUNNING",
                side: pos.side.as_str(),
                stacks: 1,
                mark_price,
                effective_leverage: 50,
                taker_fee_rate: sym.fee_group().taker_fee_rate(),
                remaining_seconds: 1800.0,
                trailing_lock_armed: false,
                lock_skill_ready: false,
                net_pnl: None,
                roe_pct: 0.0,
                vol_15s_bps: 0.0,
                is_compression_override: None,
                seconds_since_last_close: 999.0,
                entry_event_epoch: Some((pos.opened_at_ms as f64) / 1000.0),
                entry_price: Some(pos.entry_price),
                bars: &bars,
            };
            let dec = strat.on_tick(&tick_in, now_mono, now_wall)?;
            if !dec.action.eq_ignore_ascii_case("CLOSE") {
                return None;
            }
            if let Some(p_mut) = self.risk.get_position_mut(sym) {
                p_mut.close_pending_since_ms = Some(now_ms);
            }
            let exit_ref_px = match pos.side {
                Side::Long => last_bar.bid.unwrap_or(mark_price),
                Side::Short => last_bar.ask.unwrap_or(mark_price),
            };
            let intent_id = self.next_intent_id(sym, "CLOSE");
            return Some(PluginToHostMessage::Intent {
                intent_id: Some(intent_id),
                symbol: pos.wire_symbol,
                action: "CLOSE".to_string(),
                reference_price: (exit_ref_px.is_finite() && exit_ref_px > 0.0)
                    .then_some(exit_ref_px),
                sl_bps: None,
                tp_bps: None,
                reason: Some(dec.reason),
            });
        }

        // Branch B: Flat State Entry Evaluation (`LONG` / `SHORT` intents)
        // Strict ABI red lines: NEVER open before `warmup_ready` or during `draining`.
        if !self.warmup_ready || self.draining {
            return None;
        }

        let bbo_age_ms = self.symbol_quote_age_ms(sym);
        let live_bbo = self.market_engine.get_bbo(sym);
        let bid = live_bbo.map(|b| b.bid).or(last_bar.bid);
        let ask = live_bbo.map(|b| b.ask).or(last_bar.ask);
        let base_sym = sym.as_str().split('-').next().unwrap_or("");
        let mp25 = self.meso_store.get_v25(base_sym);

        if let EntryRiskVerdict::Blocked(block_reason) = self.risk.check_entry_allowed(
            sym,
            &self.cfg,
            now_ms,
            bbo_age_ms,
            bid,
            ask,
            mp25.as_deref(),
        ) {
            tracing::debug!(symbol = %sym, reason = %block_reason, "1Hz flat entry blocked by risk guardrail");
            if let Some(strat) = self.strategies.get_mut(&sym) {
                strat.last_gate_reason = block_reason;
            }
            self.group_a_coord.clear_candidate_intent(base_sym);
            return None;
        }

        let round_tag = self.risk.next_round_tag(sym);
        let now_mono = self.next_mono_sec();
        let (dec_opt, sl_bps_opt) = {
            let strat = self.strategies.get_mut(&sym)?;
            let tick_in = TickInput {
                round_id: &round_tag,
                round_number: 1,
                symbol: sym.as_str(),
                status: "RUNNING",
                side: "FLAT",
                stacks: 0,
                mark_price,
                effective_leverage: 50,
                taker_fee_rate: sym.fee_group().taker_fee_rate(),
                remaining_seconds: 1800.0,
                trailing_lock_armed: false,
                lock_skill_ready: false,
                net_pnl: None,
                roe_pct: 0.0,
                vol_15s_bps: 0.0,
                is_compression_override: None,
                seconds_since_last_close: 999.0,
                entry_event_epoch: None,
                entry_price: None,
                bars: &bars,
            };
            let d = strat.on_tick(&tick_in, now_mono, now_wall);
            if d.is_none() {
                tracing::debug!(
                    symbol = %sym,
                    bars = bars.len(),
                    p_l = strat.last_p_long,
                    p_s = strat.last_p_short,
                    p_th = strat.p_th,
                    z_meso = ?strat.last_z_meso,
                    ridge_v = ?strat.last_ridge_v,
                    p_whip = ?strat.last_p_whipsaw,
                    sp_bps = strat.last_spread_bps,
                    gate = %strat.last_gate_reason,
                    "1Hz flat evaluation skipped"
                );
            }
            let sl = strat
                .position_state
                .as_ref()
                .map(|st| st.sl_bps)
                .filter(|v| v.is_finite() && *v > 0.0);
            (d, sl)
        };

        let dec = dec_opt?;
        let action_upper = dec.action.trim().to_ascii_uppercase();
        let entry_side = match action_upper.as_str() {
            "LONG" => Side::Long,
            "SHORT" => Side::Short,
            _ => return None,
        };

        let ref_px = match entry_side {
            Side::Long => ask.unwrap_or(mark_price),
            Side::Short => bid.unwrap_or(mark_price),
        };
        let wire_symbol = self.cfg.wire_symbol_for(sym);
        let intent_id = self.next_intent_id(sym, &action_upper);

        self.risk.register_pending_entry(PendingEntryIntent {
            intent_id: intent_id.clone(),
            symbol: sym,
            wire_symbol: wire_symbol.clone(),
            side: entry_side,
            reference_price: ref_px,
            reserved_notional_usdt: self.cfg.risk.default_order_notional_usdt,
            created_at_ms: now_ms,
            round_tag,
        });

        Some(PluginToHostMessage::Intent {
            intent_id: Some(intent_id),
            symbol: wire_symbol,
            action: action_upper,
            reference_price: (ref_px.is_finite() && ref_px > 0.0).then_some(ref_px),
            sl_bps: sl_bps_opt,
            tp_bps: None,
            reason: Some(dec.reason),
        })
    }

    fn apply_fill_calibration_to_strategy(
        &mut self,
        sym: Symbol,
        side: Side,
        calibrated_entry_price: f64,
        opened_at_ms: i64,
        round_tag: &str,
        ts_ms: i64,
    ) {
        let candles = self.market_engine.get_recent_candles(sym, BAR_BUFFER_CAP);
        let mut bars: Vec<LiveBar1s> = candles.iter().map(candle_to_live_bar_1s).collect();
        let eff_sec = if ts_ms > 0 {
            ts_ms.div_euclid(1000)
        } else {
            now_epoch_ms().div_euclid(1000)
        };
        if bars.is_empty() {
            bars.push(LiveBar1s {
                open: calibrated_entry_price,
                high: calibrated_entry_price,
                low: calibrated_entry_price,
                close: calibrated_entry_price,
                volume: 1.0,
                flow: 0.0,
                timestamp: format_epoch_utc(eff_sec),
                epoch_sec: eff_sec,
                bid: Some(calibrated_entry_price),
                ask: Some(calibrated_entry_price),
                bid_qty: Some(1.0),
                ask_qty: Some(1.0),
            });
        }
        let now_wall = now_wall_secs().max(bars.last().map(|b| b.epoch_sec as f64).unwrap_or(0.0));
        let now_mono = self.mono_origin.elapsed().as_secs_f64().max(self.virtual_mono_sec);
        if let Some(strat) = self.strategies.get_mut(&sym) {
            strat.on_act_result(true, side.as_str());
            let tick_in = TickInput {
                round_id: round_tag,
                round_number: 1,
                symbol: sym.as_str(),
                status: "RUNNING",
                side: side.as_str(),
                stacks: 1,
                mark_price: calibrated_entry_price,
                effective_leverage: 50,
                taker_fee_rate: sym.fee_group().taker_fee_rate(),
                remaining_seconds: 1800.0,
                trailing_lock_armed: false,
                lock_skill_ready: false,
                net_pnl: Some(0.0),
                roe_pct: 0.0,
                vol_15s_bps: 0.0,
                is_compression_override: Some(false),
                seconds_since_last_close: 999.0,
                entry_event_epoch: Some((opened_at_ms as f64) / 1000.0),
                entry_price: Some(calibrated_entry_price),
                bars: &bars,
            };
            let _ = strat.on_tick(&tick_in, now_mono, now_wall);
        }
    }

    fn clear_strategy_position(&mut self, sym: Symbol, ts_ms: i64) {
        let exit_wall = if ts_ms > 0 {
            (ts_ms as f64) / 1000.0
        } else {
            now_wall_secs()
        };
        if let Some(strat) = self.strategies.get_mut(&sym) {
            strat.close_and_cleanup_local_state(exit_wall, None);
            // Honor `[strategy].cooldown_after_exit_sec` on top of base 5s cooldown
            let target_cd = exit_wall + self.cfg.strategy.cooldown_after_exit_sec;
            if target_cd > strat.cooldown_until_wall {
                strat.cooldown_until_wall = target_cd;
            }
        }
    }

    fn apply_hot_reload(&mut self, new_raw_toml: &str) -> Result<(), String> {
        let next_cfg = PluginConfig::parse_toml(new_raw_toml)?;
        self.cfg.validate_hot_reload(&next_cfg)?;
        for strat in self.strategies.values_mut() {
            strat.directional_bias = next_cfg.strategy.directional_bias.clone();
            strat.max_vol_bps = next_cfg.strategy.max_vol_15s_bps;
        }
        self.cfg = next_cfg;
        self.config_generation = self.config_generation.saturating_add(1);
        Ok(())
    }
}

async fn emit_msg<W: AsyncWrite + Unpin>(
    out: &mut W,
    msg: &PluginToHostMessage,
) -> Result<(), String> {
    let line = encode_ndjson_line(msg).map_err(|e| format!("NDJSON_ENCODE_FAILED: {e}"))?;
    out.write_all(line.as_bytes())
        .await
        .map_err(|e| format!("STDOUT_WRITE_FAILED: {e}"))?;
    out.flush()
        .await
        .map_err(|e| format!("STDOUT_FLUSH_FAILED: {e}"))?;
    Ok(())
}

/// Runs the full Orion Strategy Plugin ABI v1 bidirectional NDJSON loop over arbitrary async
/// reader/writer streams (used by both the production `stdin`/`stdout` binary and integration tests).
pub async fn run_plugin_with_io<R, W>(
    initial_config_toml: String,
    preloaded_bundles: Option<LoadedPluginBundles>,
    reader: R,
    mut writer: W,
) -> Result<(), String>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let initial_cfg = PluginConfig::parse_toml(&initial_config_toml)?;
    let mut lines = reader.lines();
    let (meso_tx, mut meso_rx) = mpsc::channel::<MesoBarrierEvent>(8);

    let mut session: Option<RuntimeSession> = None;
    let mut eval_interval =
        tokio::time::interval(Duration::from_millis(initial_cfg.strategy.eval_interval_ms));
    eval_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    eval_interval.tick().await;

    let mut hb_interval = tokio::time::interval(Duration::from_millis(
        initial_cfg.strategy.heartbeat_interval_ms,
    ));
    hb_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    hb_interval.tick().await;

    let mut meso_check_interval = tokio::time::interval(Duration::from_secs(5));
    meso_check_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    meso_check_interval.tick().await;

    let mut preloaded = preloaded_bundles;

    loop {
        tokio::select! {
            line_res = lines.next_line() => {
                let raw_line = match line_res {
                    Ok(Some(l)) => l,
                    Ok(None) => {
                        tracing::info!("{PLUGIN_NAME}: stdin closed (EOF); exiting cleanly");
                        return Ok(());
                    }
                    Err(err) => {
                        return Err(format!("STDIN_READ_ERROR: {err}"));
                    }
                };
                let trimmed = raw_line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let host_msg: HostToPluginMessage = match serde_json::from_str(trimmed) {
                    Ok(m) => m,
                    Err(err) => {
                        tracing::warn!("{PLUGIN_NAME}: ignoring malformed stdin JSON ({err})");
                        emit_msg(
                            &mut writer,
                            &PluginToHostMessage::Log {
                                level: "warn".to_string(),
                                message: format!("MALFORMED_HOST_MESSAGE: {err}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                match host_msg {
                    HostToPluginMessage::Init {
                        strategy_id,
                        workspace_id,
                        config_toml,
                        open_positions,
                    } => {
                        let effective_toml = if config_toml.trim().is_empty() {
                            &initial_config_toml
                        } else {
                            &config_toml
                        };
                        let parsed_cfg = PluginConfig::parse_toml(effective_toml)?;
                        eval_interval = tokio::time::interval(Duration::from_millis(
                            parsed_cfg.strategy.eval_interval_ms,
                        ));
                        eval_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                        eval_interval.tick().await;

                        hb_interval = tokio::time::interval(Duration::from_millis(
                            parsed_cfg.strategy.heartbeat_interval_ms,
                        ));
                        hb_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                        hb_interval.tick().await;

                        let sess = RuntimeSession::initialize(
                            strategy_id,
                            workspace_id,
                            parsed_cfg,
                            open_positions,
                            preloaded.take(),
                            meso_tx.clone(),
                        )
                        .await?;
                        let init_hb = sess.build_heartbeat_message();
                        session = Some(sess);
                        emit_msg(&mut writer, &init_hb).await?;
                    }
                    HostToPluginMessage::MarketTick {
                        symbol,
                        ts_ms,
                        last,
                        bid,
                        ask,
                        ..
                    } => {
                        if let Some(ref mut sess) = session {
                            if let Some(sym) = sess.ingest_host_tick(&symbol, ts_ms, last, bid, ask) {
                                if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                                    for m in &ready_msgs {
                                        emit_msg(&mut writer, m).await?;
                                    }
                                }
                                if let Some(intent_msg) = sess.evaluate_symbol_1hz(sym, true) {
                                    emit_msg(&mut writer, &intent_msg).await?;
                                }
                            }
                        }
                    }
                    HostToPluginMessage::MarketBar {
                        symbol,
                        open_time_ms,
                        close_time_ms,
                        open,
                        high,
                        low,
                        close,
                        volume,
                        ..
                    } => {
                        if let Some(ref mut sess) = session {
                            if let Some(sym) = sess.ingest_host_bar(
                                &symbol,
                                open_time_ms,
                                close_time_ms,
                                open,
                                high,
                                low,
                                close,
                                volume,
                            ) {
                                if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                                    for m in &ready_msgs {
                                        emit_msg(&mut writer, m).await?;
                                    }
                                }
                                if let Some(intent_msg) = sess.evaluate_symbol_1hz(sym, true) {
                                    emit_msg(&mut writer, &intent_msg).await?;
                                }
                            }
                        }
                    }
                    HostToPluginMessage::Fill {
                        order_id,
                        symbol,
                        side,
                        entry_price,
                        filled_qty,
                        ts_ms,
                        ..
                    } => {
                        if let Some(ref mut sess) = session {
                            let cfg_snapshot = sess.cfg.clone();
                            match sess.risk.on_fill(
                                &symbol,
                                &side,
                                entry_price,
                                filled_qty,
                                ts_ms,
                                &cfg_snapshot,
                            ) {
                                Ok(FillOutcome::EntryCalibrated {
                                    symbol: sym,
                                    side: pos_side,
                                    calibrated_entry_price,
                                    opened_at_ms,
                                    round_tag,
                                }) => {
                                    sess.apply_fill_calibration_to_strategy(
                                        sym,
                                        pos_side,
                                        calibrated_entry_price,
                                        opened_at_ms,
                                        &round_tag,
                                        ts_ms,
                                    );
                                    let strat_px = sess
                                        .strategies
                                        .get(&sym)
                                        .and_then(|s| s.v5_entry_px())
                                        .unwrap_or(calibrated_entry_price);
                                    tracing::info!(
                                        order_id = %order_id,
                                        symbol = %sym,
                                        side = %pos_side.as_str(),
                                        calibrated_entry_px = strat_px,
                                        qty = filled_qty,
                                        "Fill single-shot entry_px calibrated"
                                    );
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "info".to_string(),
                                            message: format!(
                                                "FILL_CALIBRATED order={order_id} symbol={} side={} entry_px={strat_px:.6} qty={filled_qty:.6}",
                                                sess.cfg.wire_symbol_for(sym),
                                                pos_side.as_str()
                                            ),
                                        },
                                    )
                                    .await?;
                                }
                                Ok(FillOutcome::PositionSynced {
                                    symbol: sym,
                                    side: pos_side,
                                    qty,
                                }) => {
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "info".to_string(),
                                            message: format!(
                                                "FILL_SYNCED order={order_id} symbol={} side={} total_qty={qty:.6}",
                                                sess.cfg.wire_symbol_for(sym),
                                                pos_side.as_str()
                                            ),
                                        },
                                    )
                                    .await?;
                                }
                                Ok(FillOutcome::ClosedByFill {
                                    symbol: sym,
                                    exit_price,
                                    ts_ms: close_ts,
                                }) => {
                                    sess.clear_strategy_position(sym, close_ts);
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "info".to_string(),
                                            message: format!(
                                                "FILL_CLOSED order={order_id} symbol={} exit_px={exit_price:.6}",
                                                sess.cfg.wire_symbol_for(sym)
                                            ),
                                        },
                                    )
                                    .await?;
                                    if sess.draining && sess.risk.is_flat() {
                                        emit_msg(&mut writer, &PluginToHostMessage::Drained).await?;
                                        return Ok(());
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!("Fill rejected ({err})");
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "warn".to_string(),
                                            message: format!("FILL_IGNORED: {err}"),
                                        },
                                    )
                                    .await?;
                                }
                            }
                        }
                    }
                    HostToPluginMessage::PositionClosed {
                        symbol,
                        reason,
                        exit_price,
                        ts_ms,
                    } => {
                        if let Some(ref mut sess) = session {
                            let cfg_snapshot = sess.cfg.clone();
                            match sess.risk.on_position_closed(
                                &symbol,
                                exit_price,
                                ts_ms,
                                &cfg_snapshot,
                            ) {
                                Ok((sym, cleared)) => {
                                    sess.clear_strategy_position(sym, ts_ms);
                                    tracing::info!(
                                        symbol = %sym,
                                        reason = %reason,
                                        cleared,
                                        "PositionClosed handled; local state zeroed"
                                    );
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "info".to_string(),
                                            message: format!(
                                                "POSITION_CLOSED symbol={} reason={reason} cleared={cleared} open_count={}",
                                                sess.cfg.wire_symbol_for(sym),
                                                sess.risk.open_positions_count()
                                            ),
                                        },
                                    )
                                    .await?;
                                    if sess.draining && sess.risk.is_flat() {
                                        emit_msg(&mut writer, &PluginToHostMessage::Drained).await?;
                                        return Ok(());
                                    }
                                }
                                Err(err) => {
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "warn".to_string(),
                                            message: format!("POSITION_CLOSED_IGNORED: {err}"),
                                        },
                                    )
                                    .await?;
                                }
                            }
                        }
                    }
                    HostToPluginMessage::ReloadConfig { config_toml } => {
                        if let Some(ref mut sess) = session {
                            match sess.apply_hot_reload(&config_toml) {
                                Ok(()) => {
                                    eval_interval = tokio::time::interval(Duration::from_millis(
                                        sess.cfg.strategy.eval_interval_ms,
                                    ));
                                    eval_interval.set_missed_tick_behavior(
                                        tokio::time::MissedTickBehavior::Skip,
                                    );
                                    eval_interval.tick().await;

                                    hb_interval = tokio::time::interval(Duration::from_millis(
                                        sess.cfg.strategy.heartbeat_interval_ms,
                                    ));
                                    hb_interval.set_missed_tick_behavior(
                                        tokio::time::MissedTickBehavior::Skip,
                                    );
                                    hb_interval.tick().await;

                                    if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                                        for m in &ready_msgs {
                                            emit_msg(&mut writer, m).await?;
                                        }
                                    }
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "info".to_string(),
                                            message: format!(
                                                "CONFIG_RELOADED gen={} whitelist={} kill_switch={}",
                                                sess.config_generation,
                                                sess.cfg.trade_whitelist.len(),
                                                sess.cfg.risk.kill_switch
                                            ),
                                        },
                                    )
                                    .await?;
                                    let hb = sess.build_heartbeat_message();
                                    emit_msg(&mut writer, &hb).await?;
                                }
                                Err(err) => {
                                    tracing::warn!("ReloadConfig rejected: {err}");
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "error".to_string(),
                                            message: format!("CONFIG_RELOAD_REJECTED: {err}"),
                                        },
                                    )
                                    .await?;
                                }
                            }
                        }
                    }
                    HostToPluginMessage::Drain { reason } => {
                        if let Some(ref mut sess) = session {
                            sess.draining = true;
                            let cancelled_pending = sess.risk.clear_all_pending_entries();
                            for sym in cancelled_pending {
                                if let Some(strat) = sess.strategies.get_mut(&sym) {
                                    strat.on_act_result(false, "LONG");
                                    strat.on_act_result(false, "SHORT");
                                }
                            }
                            tracing::info!(
                                reason = %reason,
                                open_positions = sess.risk.open_positions_count(),
                                "Drain entered; new open intents disabled"
                            );
                            emit_msg(
                                &mut writer,
                                &PluginToHostMessage::Log {
                                    level: "info".to_string(),
                                    message: format!(
                                        "DRAINING reason={reason} open_positions={}",
                                        sess.risk.open_positions_count()
                                    ),
                                },
                            )
                            .await?;
                            if sess.risk.is_flat() {
                                emit_msg(&mut writer, &PluginToHostMessage::Drained).await?;
                                return Ok(());
                            }
                        } else {
                            emit_msg(&mut writer, &PluginToHostMessage::Drained).await?;
                            return Ok(());
                        }
                    }
                    HostToPluginMessage::Shutdown => {
                        tracing::info!("{PLUGIN_NAME}: Shutdown received; exiting cleanly");
                        return Ok(());
                    }
                }
            }
            Some(meso_ev) = meso_rx.recv() => {
                if let Some(ref mut sess) = session {
                    match meso_ev {
                        MesoBarrierEvent::WarmupDone(res) => {
                            sess.meso_warmup_inflight = false;
                            match res {
                                Ok((v2_pkts, v25_snap, total_ms, compute_ms)) => {
                                    let active_n = v25_snap.active_symbols;
                                    let t_bar = v25_snap.t_barrier_ms;
                                    sess.meso_store.swap_v25_barrier_snapshot(
                                        v2_pkts,
                                        v25_snap,
                                        total_ms,
                                        compute_ms,
                                        utc_now_iso(),
                                    );
                                    sess.last_target_5m_ms = t_bar;
                                    if active_n >= sess.cfg.feed.min_meso_active_symbols {
                                        sess.meso_v25_ready = true;
                                        tracing::info!(
                                            active_symbols = active_n,
                                            t_barrier_ms = t_bar,
                                            total_ms,
                                            compute_ms,
                                            "MesoFM v2.5 10,800-bar barrier warmup complete"
                                        );
                                        if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                                            for m in &ready_msgs {
                                                emit_msg(&mut writer, m).await?;
                                            }
                                        }
                                    } else {
                                        tracing::warn!(
                                            active_symbols = active_n,
                                            required = sess.cfg.feed.min_meso_active_symbols,
                                            "MesoFM v2.5 warmup below min_meso_active_symbols; will retry"
                                        );
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!("MesoFM v2.5 barrier warmup failed: {err}");
                                    emit_msg(
                                        &mut writer,
                                        &PluginToHostMessage::Log {
                                            level: "warn".to_string(),
                                            message: format!("MESO_WARMUP_RETRY: {err}"),
                                        },
                                    )
                                    .await?;
                                }
                            }
                        }
                        MesoBarrierEvent::RefreshDone(res) => {
                            sess.meso_refresh_inflight = false;
                            match res {
                                Ok((v2_pkts, v25_snap, total_ms, compute_ms)) => {
                                    let active_n = v25_snap.active_symbols;
                                    sess.meso_store.swap_v25_barrier_snapshot(
                                        v2_pkts,
                                        v25_snap,
                                        total_ms,
                                        compute_ms,
                                        utc_now_iso(),
                                    );
                                    if active_n >= sess.cfg.feed.min_meso_active_symbols {
                                        sess.meso_v25_ready = true;
                                        if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                                            for m in &ready_msgs {
                                                emit_msg(&mut writer, m).await?;
                                            }
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!("MesoFM v2.5 5m barrier refresh warning: {err}");
                                }
                            }
                        }
                    }
                }
            }
            _ = eval_interval.tick() => {
                if let Some(ref mut sess) = session {
                    if let Some(ready_msgs) = sess.maybe_promote_warmup_ready() {
                        for m in &ready_msgs {
                            emit_msg(&mut writer, m).await?;
                        }
                    }
                    let intents = sess.evaluate_all_symbols();
                    for msg in &intents {
                        emit_msg(&mut writer, msg).await?;
                    }
                }
            }
            _ = hb_interval.tick() => {
                if let Some(ref mut sess) = session {
                    if !sess.meso_v25_ready
                        && !sess.meso_warmup_inflight
                        && sess.cfg.feed.meso_fetch_network
                    {
                        sess.spawn_meso_warmup(meso_tx.clone());
                    }
                    let hb = sess.build_heartbeat_message();
                    emit_msg(&mut writer, &hb).await?;
                }
            }
            _ = meso_check_interval.tick() => {
                if let Some(ref mut sess) = session {
                    sess.maybe_spawn_5m_refresh(&meso_tx);
                }
            }
        }
    }
}

/// Entrypoint for running `orion-mesomicro-plugin` against process `stdin` and `stdout`.
pub async fn run_plugin_stdio_loop(config_path: Option<PathBuf>) -> Result<(), String> {
    let initial_toml = match config_path {
        Some(path) => tokio::fs::read_to_string(&path)
            .await
            .map_err(|e| format!("CONFIG_READ_FAILED ({}): {e}", path.display()))?,
        None => String::new(),
    };
    let initial_cfg = PluginConfig::parse_toml(&initial_toml)?;
    let bundle_dir = initial_cfg.model.bundle_dir.clone();
    let preloaded = tokio::task::spawn_blocking(move || load_verified_bundles(bundle_dir.as_deref()))
        .await
        .map_err(|e| format!("STARTUP_BUNDLE_JOIN_ERROR: {e}"))??;

    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_plugin_with_io(initial_toml, Some(preloaded), stdin, stdout).await
}
