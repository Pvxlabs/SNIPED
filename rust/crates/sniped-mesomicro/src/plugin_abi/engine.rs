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

#[derive(Debug, Clone)]
struct EntryCandidate {
    sym: Symbol,
    whitelist_idx: usize,
    action_upper: String,
    entry_side: Side,
    ref_px: f64,
    sl_bps: Option<f64>,
    reason: String,
    round_tag: String,
    created_at_ms: i64,
    entry_meso_bar_ts_ms: Option<i64>,
    v_score: f64,
    dir_edge_over_cost_bps: f64,
    aligned_z: f64,
}

fn cmp_entry_candidates(a: &EntryCandidate, b: &EntryCandidate) -> std::cmp::Ordering {
    b.v_score
        .total_cmp(&a.v_score)
        .then_with(|| b.dir_edge_over_cost_bps.total_cmp(&a.dir_edge_over_cost_bps))
        .then_with(|| b.aligned_z.total_cmp(&a.aligned_z))
        .then_with(|| a.whitelist_idx.cmp(&b.whitelist_idx))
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
        // Size Group A internal pending pool to full universe so simultaneous OMD-72 candidates
        // are never dropped in fixed whitelist order prior to `v_score` ranking in `evaluate_all_symbols()`.
        let group_a_coord = GroupAConcurrencyCoordinator::new(Symbol::ALL.len());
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

        let scan_mono_sec = self.next_mono_sec();
        let mut out = Vec::new();

        // 1. Always evaluate all open positions FIRST (even during drain / kill_switch / drawdown trip);
        //    protective `CLOSE` intents are emitted immediately without delay.
        let mut open_syms = self.risk.open_symbols();
        open_syms.sort_by_key(|s| {
            self.cfg
                .trade_whitelist
                .iter()
                .position(|w| w == s)
                .unwrap_or(usize::MAX)
        });
        for sym in open_syms {
            if let Some(msg) = self.evaluate_open_symbol_1hz(sym, false, Some(scan_mono_sec)) {
                out.push(msg);
            }
        }

        // 2. Evaluate all flat whitelisted candidates. Collect all valid entry intents across the
        //    1Hz scan before reserving slots, rank descending by `(v_score, dir_edge_over_cost_bps,
        //    aligned_z)` with original `trade_whitelist` index tie-break, commit top `avail_slots`
        //    winners, and atomically roll back all remaining candidates.
        if !self.warmup_ready || self.draining {
            return out;
        }

        let avail_slots = self.risk.available_entry_slots(&self.cfg);
        let whitelist = self.cfg.trade_whitelist.clone();
        let mut candidates: Vec<EntryCandidate> = Vec::new();

        for (whitelist_idx, sym) in whitelist.into_iter().enumerate() {
            if self.risk.get_position(sym).is_some() {
                continue;
            }
            if avail_slots == 0 {
                let _ = self.evaluate_flat_candidate_1hz(
                    sym,
                    whitelist_idx,
                    false,
                    Some(scan_mono_sec),
                    false,
                );
                continue;
            }
            if let Some(cand) = self.evaluate_flat_candidate_1hz(
                sym,
                whitelist_idx,
                false,
                Some(scan_mono_sec),
                true,
            ) {
                candidates.push(cand);
            }
        }

        if candidates.is_empty() {
            return out;
        }

        candidates.sort_by(cmp_entry_candidates);
        let eff_slots = self.risk.available_entry_slots(&self.cfg).min(avail_slots);

        for (rank, cand) in candidates.into_iter().enumerate() {
            if rank < eff_slots && self.risk.available_entry_slots(&self.cfg) > 0 {
                out.push(self.commit_entry_candidate(cand));
            } else {
                let reject_reason = format!(
                    "BLOCK:V_SCORE_RANK_OUTCOMPETED(rank={},avail_slots={eff_slots},v={:+.4})",
                    rank + 1,
                    cand.v_score
                );
                tracing::debug!(
                    symbol = %cand.sym,
                    action = %cand.action_upper,
                    v_score = cand.v_score,
                    dir_edge_over_cost_bps = cand.dir_edge_over_cost_bps,
                    aligned_z = cand.aligned_z,
                    rank = rank + 1,
                    avail_slots = eff_slots,
                    "1Hz flat candidate outcompeted on v_score; rolling back optimistic state"
                );
                self.rollback_strategy_entry(cand.sym, &cand.action_upper, reject_reason);
            }
        }

        out
    }

    fn current_meso_v25_bar_ts_ms(&self, sym: Symbol) -> Option<i64> {
        let base_sym = sym.as_str().split('-').next().unwrap_or("");
        self.meso_store
            .get_v25(base_sym)
            .map(|p| p.bar_close_ts_ms)
    }

    fn refresh_subsec_extremes(&mut self, sym: Symbol, bar_timestamp: &str) {
        if let Some(bbo) = self.market_engine.get_bbo(sym) {
            if let Some(strat) = self.strategies.get_mut(&sym) {
                let entry = strat
                    .subsec_extremes
                    .entry(bar_timestamp.to_string())
                    .or_insert((bbo.bid, bbo.ask));
                entry.0 = entry.0.min(bbo.bid);
                entry.1 = entry.1.max(bbo.ask);
                if strat.subsec_extremes.len() > BAR_BUFFER_CAP + 32 {
                    strat.subsec_extremes.clear();
                }
            }
        }
    }

    fn rollback_strategy_entry(&mut self, sym: Symbol, action_upper: &str, reason: String) {
        if let Some(strat) = self.strategies.get_mut(&sym) {
            strat.on_act_result(false, action_upper);
            strat.last_gate_reason = reason;
        }
    }

    fn commit_entry_candidate(&mut self, cand: EntryCandidate) -> PluginToHostMessage {
        let wire_symbol = self.cfg.wire_symbol_for(cand.sym);
        let intent_id = self.next_intent_id(cand.sym, &cand.action_upper);

        self.risk.register_pending_entry(PendingEntryIntent {
            intent_id: intent_id.clone(),
            symbol: cand.sym,
            wire_symbol: wire_symbol.clone(),
            side: cand.entry_side,
            reference_price: cand.ref_px,
            reserved_notional_usdt: self.cfg.risk.default_order_notional_usdt,
            created_at_ms: cand.created_at_ms,
            round_tag: cand.round_tag,
            entry_meso_bar_ts_ms: cand.entry_meso_bar_ts_ms,
        });

        PluginToHostMessage::Intent {
            intent_id: Some(intent_id),
            symbol: wire_symbol,
            action: cand.action_upper,
            reference_price: (cand.ref_px.is_finite() && cand.ref_px > 0.0).then_some(cand.ref_px),
            sl_bps: cand.sl_bps,
            tp_bps: None,
            reason: Some(cand.reason),
        }
    }

    fn evaluate_open_symbol_1hz(
        &mut self,
        sym: Symbol,
        require_new_bar_sec: bool,
        mono_override: Option<f64>,
    ) -> Option<PluginToHostMessage> {
        let candles = self.market_engine.get_recent_candles(sym, BAR_BUFFER_CAP);
        if candles.is_empty() {
            return None;
        }
        let bars: Vec<LiveBar1s> = candles.iter().map(candle_to_live_bar_1s).collect();
        let last_bar = bars.last()?;
        self.refresh_subsec_extremes(sym, &last_bar.timestamp);

        self.risk.get_position(sym)?;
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
        let cur_meso_ts = self.current_meso_v25_bar_ts_ms(sym);
        self.risk.bind_open_position_meso_bar_ts(sym, cur_meso_ts);

        let pos = self.risk.get_position(sym).cloned()?;
        if let Some(since_ms) = pos.close_pending_since_ms {
            if (now_ms - since_ms) < (self.cfg.strategy.close_retry_cooldown_ms as i64) {
                return None;
            }
        }
        let now_mono = mono_override.unwrap_or_else(|| self.next_mono_sec());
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
        self.risk.record_exit_meso_bar_ts(sym, cur_meso_ts);
        if let Some(p_mut) = self.risk.get_position_mut(sym) {
            p_mut.close_pending_since_ms = Some(now_ms);
        }
        let exit_ref_px = match pos.side {
            Side::Long => last_bar.bid.unwrap_or(mark_price),
            Side::Short => last_bar.ask.unwrap_or(mark_price),
        };
        let intent_id = self.next_intent_id(sym, "CLOSE");
        Some(PluginToHostMessage::Intent {
            intent_id: Some(intent_id),
            symbol: pos.wire_symbol,
            action: "CLOSE".to_string(),
            reference_price: (exit_ref_px.is_finite() && exit_ref_px > 0.0).then_some(exit_ref_px),
            sl_bps: None,
            tp_bps: None,
            reason: Some(dec.reason),
        })
    }

    fn evaluate_flat_candidate_1hz(
        &mut self,
        sym: Symbol,
        whitelist_idx: usize,
        require_new_bar_sec: bool,
        mono_override: Option<f64>,
        allow_on_tick: bool,
    ) -> Option<EntryCandidate> {
        let candles = self.market_engine.get_recent_candles(sym, BAR_BUFFER_CAP);
        if candles.is_empty() {
            return None;
        }
        let bars: Vec<LiveBar1s> = candles.iter().map(candle_to_live_bar_1s).collect();
        let last_bar = bars.last()?;
        self.refresh_subsec_extremes(sym, &last_bar.timestamp);

        // Strict ABI red lines: NEVER open before `warmup_ready` or during `draining`.
        if !self.warmup_ready || self.draining || self.risk.get_position(sym).is_some() {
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

        if !allow_on_tick {
            return None;
        }

        let round_tag = self.risk.next_round_tag(sym);
        let now_mono = mono_override.unwrap_or_else(|| self.next_mono_sec());
        let (dec_opt, sl_bps_opt, v_score, raw_z_meso) = {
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
            let v_sc = strat
                .last_ridge_v
                .filter(|v| v.is_finite())
                .unwrap_or(-1e9);
            let z_m = strat.last_z_meso.filter(|v| v.is_finite()).unwrap_or(0.0);
            (d, sl, v_sc, z_m)
        };

        let dec = dec_opt?;
        let action_upper = dec.action.trim().to_ascii_uppercase();
        let entry_side = match action_upper.as_str() {
            "LONG" => Side::Long,
            "SHORT" => Side::Short,
            _ => {
                if let Some(strat) = self.strategies.get_mut(&sym) {
                    strat.on_act_result(false, "LONG");
                    strat.on_act_result(false, "SHORT");
                }
                return None;
            }
        };

        let dir_edge_over_cost_bps = match PortfolioRiskManager::check_directional_edge_over_cost(
            sym,
            entry_side,
            &self.cfg,
            bid,
            ask,
            mp25.as_deref(),
        ) {
            Ok(edge_bps) => edge_bps,
            Err(block_reason) => {
                tracing::debug!(
                    symbol = %sym,
                    side = %entry_side.as_str(),
                    reason = %block_reason,
                    "1Hz flat candidate blocked by directional min_edge_over_cost_bps; rolling back"
                );
                self.rollback_strategy_entry(sym, &action_upper, block_reason);
                return None;
            }
        };

        let raw_aligned_z = entry_side.sign_f64() * raw_z_meso;
        let aligned_z = if raw_aligned_z.is_finite() {
            raw_aligned_z
        } else {
            0.0
        };
        let ref_px = match entry_side {
            Side::Long => ask.unwrap_or(mark_price),
            Side::Short => bid.unwrap_or(mark_price),
        };
        let entry_meso_bar_ts_ms = mp25.as_ref().map(|p| p.bar_close_ts_ms);

        Some(EntryCandidate {
            sym,
            whitelist_idx,
            action_upper,
            entry_side,
            ref_px,
            sl_bps: sl_bps_opt,
            reason: dec.reason,
            round_tag,
            created_at_ms: now_ms,
            entry_meso_bar_ts_ms,
            v_score,
            dir_edge_over_cost_bps,
            aligned_z,
        })
    }

    fn evaluate_symbol_1hz(
        &mut self,
        sym: Symbol,
        require_new_bar_sec: bool,
    ) -> Option<PluginToHostMessage> {
        if self.risk.get_position(sym).is_some() {
            return self.evaluate_open_symbol_1hz(sym, require_new_bar_sec, None);
        }
        let whitelist_idx = self
            .cfg
            .trade_whitelist
            .iter()
            .position(|&w| w == sym)
            .unwrap_or(usize::MAX);
        let cand = self.evaluate_flat_candidate_1hz(
            sym,
            whitelist_idx,
            require_new_bar_sec,
            None,
            true,
        )?;
        if self.risk.available_entry_slots(&self.cfg) > 0 {
            Some(self.commit_entry_candidate(cand))
        } else {
            self.rollback_strategy_entry(
                cand.sym,
                &cand.action_upper,
                "BLOCK:MAX_OPEN_POSITIONS".to_string(),
            );
            None
        }
    }

    /// Evaluates an inbound host `MarketTick` / `MarketBar` event:
    ///   - Always evaluates open positions immediately (`evaluate_open_symbol_1hz`) for low-latency
    ///     protective `CLOSE` intents.
    ///   - Evaluates flat symbols synchronously ONLY in single-symbol mode (`trade_whitelist.len() <= 1`);
    ///     in multi-symbol competition (`trade_whitelist.len() > 1`), flat entry intents are deferred
    ///     strictly to `eval_interval` -> `evaluate_all_symbols()` so all candidates are ranked by `v_score`.
    fn evaluate_on_host_feed_event(&mut self, sym: Symbol) -> Option<PluginToHostMessage> {
        if self.risk.get_position(sym).is_some() {
            return self.evaluate_open_symbol_1hz(sym, true, None);
        }
        if self.cfg.trade_whitelist.len() <= 1 {
            return self.evaluate_symbol_1hz(sym, true);
        }
        if let Some(last_bar) = self.market_engine.get_recent_candles(sym, 1).last() {
            self.refresh_subsec_extremes(sym, &last_bar.timestamp);
        }
        None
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
                                if let Some(intent_msg) = sess.evaluate_on_host_feed_event(sym) {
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
                                if let Some(intent_msg) = sess.evaluate_on_host_feed_event(sym) {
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
                                    let cur_meso_ts = sess.current_meso_v25_bar_ts_ms(sym);
                                    sess.risk.bind_open_position_meso_bar_ts(sym, cur_meso_ts);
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
                                    let cur_meso_ts = sess.current_meso_v25_bar_ts_ms(sym);
                                    sess.risk.bind_open_position_meso_bar_ts(sym, cur_meso_ts);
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
                                    let cur_meso_ts = sess.current_meso_v25_bar_ts_ms(sym);
                                    sess.risk.record_exit_meso_bar_ts(sym, cur_meso_ts);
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
                                    let cur_meso_ts = sess.current_meso_v25_bar_ts_ms(sym);
                                    sess.risk.record_exit_meso_bar_ts(sym, cur_meso_ts);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meso_updater::{
        BITGET_CANDLES_FALLBACK_WEIGHT, MESO_FETCH_CONCURRENCY, MESO_PUBLIC_RATE_LIMIT_PER_SEC,
        PublicRateLimiter, append_bitget_1m_fallback_page, binance_klines_request_weight,
        bitget_fallback_contract_multiplier, compute_binance_klines_limit,
    };
    use crate::models::parse_universe_omd72_json;
    use crate::kernels::regime::Raw1mCandles;
    use crate::v25::stepper::MesoV25Packet;

    fn make_test_meso_v2_pkt(
        sym: &str,
        bar_close_ts_ms: i64,
        z_val: f32,
        p_tox_dir: f32,
    ) -> MesoLivePacket {
        MesoLivePacket {
            symbol: sym.to_string(),
            bar_close_ts_ms,
            computed_at_ms: bar_close_ts_ms + 500,
            infer_ms: 1.0,
            z_meso: [0.1; 64],
            z_regime: [0.05; 16],
            z_edge_h: [z_val, z_val, z_val, z_val],
            mu_h: [12.0, 18.0, 28.0, 42.0],
            sigma_h: [20.0, 28.0, 42.0, 70.0],
            p_liq50_1h: [0.03, 0.03],
            p_liq50_3h: [0.06, 0.06],
            p_tox: [p_tox_dir, p_tox_dir],
            atr15_bps: 24.0,
        }
    }

    fn make_test_meso_v25_pkt(
        sym: &str,
        bar_close_ts_ms: i64,
        z_val: f32,
        up_q50_15m: f32,
        dn_q50_15m: f32,
    ) -> MesoV25Packet {
        MesoV25Packet {
            symbol: sym.to_string(),
            bar_close_ts_ms,
            computed_at_ms: bar_close_ts_ms + 500,
            infer_ms: 1.2,
            atr15_bps: 24.0,
            z_meso: [0.1; 64],
            z_regime: [0.05; 16],
            mu_ret_bps: [10.0, 16.0, 25.0, 38.0],
            sigma_ret_bps: [20.0, 28.0, 42.0, 70.0],
            z_edge_h: [z_val, z_val, z_val, z_val],
            up_q50: [10.0, up_q50_15m, 26.0, 36.0],
            up_q80: [18.0, up_q50_15m.max(20.0) + 10.0, 42.0, 58.0],
            dn_q50: [10.0, dn_q50_15m, 26.0, 36.0],
            dn_q80: [18.0, dn_q50_15m.max(20.0) + 10.0, 42.0, 58.0],
            p_liq50_1h: [0.03, 0.03],
            p_tox: [0.04, 0.04],
            p_whipsaw: 0.06,
            xsec10: [0.0; 10],
            rwa_gap8: [0.0; 8],
        }
    }

    async fn build_ready_test_session(cfg_toml: &str) -> RuntimeSession {
        let cfg = PluginConfig::parse_toml(cfg_toml).expect("parse test plugin config");
        let preloaded = load_verified_bundles(None).expect("load embedded verified bundles");
        let (meso_tx, _meso_rx) = mpsc::channel::<MesoBarrierEvent>(8);
        let mut sess = RuntimeSession::initialize(
            format!("unit_{}", Uuid::new_v4().simple()),
            "ws_unit".to_string(),
            cfg,
            vec![],
            Some(preloaded),
            meso_tx,
        )
        .await
        .expect("initialize RuntimeSession");
        sess.meso_v25_ready = true;
        sess.warmup_ready = true;
        sess
    }

    /// Feeds an `n_bars` 1Hz breakout trajectory (`dir_sign = +1.0` for `LONG`, `-1.0` for `SHORT`)
    /// ending at `end_sec` into `sess` for `wire_sym`.
    fn feed_breakout_1s_bars(
        sess: &mut RuntimeSession,
        wire_sym: &str,
        end_sec: i64,
        n_bars: i64,
        base_px: f64,
        dir_sign: f64,
    ) -> f64 {
        let start_sec = end_sec - n_bars + 1;
        let mut px = base_px;
        for i in 0..n_bars {
            let sec = start_sec + i;
            let (base_ret_bp, vol) = if i < n_bars - 45 {
                (0.8 * ((i as f64) * 0.2).sin(), 3.0)
            } else if i < n_bars - 25 {
                (3.0, 5.0)
            } else if i < n_bars - 7 {
                (-2.5, 2.0)
            } else {
                (2.5, 280.0)
            };
            let ret_bp = dir_sign * base_ret_bp;
            let o = px;
            let mid = o * (1.0 + ret_bp * 1e-4);
            let sp = mid * 0.4e-4;
            let bid = mid - 0.5 * sp;
            let ask = mid + 0.5 * sp;
            let c = if i >= n_bars - 7 {
                if dir_sign >= 0.0 { ask } else { bid }
            } else {
                mid
            };
            let h = o.max(c).max(ask);
            let l = o.min(c).min(bid);
            px = c;
            sess.ingest_host_bar(
                wire_sym,
                sec * 1000,
                sec * 1000 + 250,
                o,
                h,
                l,
                c,
                vol,
            );
        }
        px
    }

    fn feed_single_continuation_bar(
        sess: &mut RuntimeSession,
        wire_sym: &str,
        sec: i64,
        prev_px: f64,
        dir_sign: f64,
    ) -> f64 {
        let o = prev_px;
        let mid = o * (1.0 + dir_sign * 1.5 * 1e-4);
        let sp = mid * 0.4e-4;
        let bid = mid - 0.5 * sp;
        let ask = mid + 0.5 * sp;
        let c = if dir_sign >= 0.0 { ask } else { bid };
        let h = o.max(c).max(ask);
        let l = o.min(c).min(bid);
        sess.ingest_host_bar(wire_sym, sec * 1000, sec * 1000 + 250, o, h, l, c, 280.0);
        c
    }

    #[test]
    fn entry_candidate_comparator_enforces_4_tier_tie_break_hierarchy() {
        let mk = |sym: Symbol, idx: usize, v: f64, edge: f64, z: f64| EntryCandidate {
            sym,
            whitelist_idx: idx,
            action_upper: "LONG".to_string(),
            entry_side: Side::Long,
            ref_px: 100.0,
            sl_bps: Some(25.0),
            reason: "test".to_string(),
            round_tag: "r1".to_string(),
            created_at_ms: 1_000,
            entry_meso_bar_ts_ms: Some(1_000),
            v_score: v,
            dir_edge_over_cost_bps: edge,
            aligned_z: z,
        };

        let mut cands = [
            mk(Symbol::BtcUsdt, 0, 0.20, 8.0, 0.40),
            mk(Symbol::EthUsdt, 1, 0.35, 6.0, 0.30),  // tie v_score=0.35, lower dir_edge
            mk(Symbol::SolUsdt, 2, 0.35, 11.0, 0.25), // tie v_score=0.35 & dir_edge=11.0, lower aligned_z
            mk(Symbol::XrpUsdt, 3, 0.35, 11.0, 0.60), // tie v_score=0.35 & dir_edge=11.0, higher aligned_z (idx 3)
            mk(Symbol::DogeUsdt, 4, 0.35, 11.0, 0.60), // exact 3-key tie with XRP, higher whitelist_idx (idx 4)
        ];
        cands.sort_by(cmp_entry_candidates);
        let ordered_syms: Vec<Symbol> = cands.iter().map(|c| c.sym).collect();
        assert_eq!(
            ordered_syms,
            vec![
                Symbol::XrpUsdt,
                Symbol::DogeUsdt,
                Symbol::SolUsdt,
                Symbol::EthUsdt,
                Symbol::BtcUsdt,
            ]
        );
    }

    #[tokio::test]
    async fn same_second_multi_symbol_v_score_ranking_and_loser_atomic_rollback() {
        let toml = r#"
[strategy]
policy_version = 5
cooldown_after_exit_sec = 10.0
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P", "XRPUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_micro_warmup_bars = 65
[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 2
min_edge_over_cost_bps = 1.0
"#;
        let mut sess = build_ready_test_session(toml).await;
        let now_ms = now_epoch_ms();
        let cur_sec = now_ms.div_euclid(1000) + 5;
        let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        // Seed all 4 Group A candidates in REVERSE `v_score` order relative to `trade_whitelist`:
        // whitelist index: BTC(0) < ETH(1) < SOL(2) < XRP(3),
        // but Meso z_edge & low toxicity give: v_score(XRP) > v_score(SOL) > v_score(ETH) > v_score(BTC).
        let specs = [
            ("BTC", "BTCUSDT.P", Symbol::BtcUsdt, 0.25_f32, 0.16_f32, 18.0_f32),
            ("ETH", "ETHUSDT.P", Symbol::EthUsdt, 0.70_f32, 0.10_f32, 22.0_f32),
            ("SOL", "SOLUSDT.P", Symbol::SolUsdt, 1.25_f32, 0.05_f32, 26.0_f32),
            ("XRP", "XRPUSDT.P", Symbol::XrpUsdt, 1.85_f32, 0.02_f32, 30.0_f32),
        ];
        let mut last_px = HashMap::new();
        for (base, wire, sym, z_val, p_tox, up_q50) in specs {
            sess.meso_store.set_packet(
                base,
                make_test_meso_v2_pkt(base, t_barrier_ms, z_val, p_tox),
            );
            sess.meso_store.set_v25_packet(
                base,
                make_test_meso_v25_pkt(base, t_barrier_ms, z_val, up_q50, 18.0),
            );
            let end_px = feed_breakout_1s_bars(&mut sess, wire, cur_sec, 180, 100.0, 1.0);
            last_px.insert(sym, end_px);
        }

        // Scan all 4 symbols in the SAME 1Hz evaluation pass with `max_open_positions = 2`.
        let intents = sess.evaluate_all_symbols();
        assert_eq!(
            intents.len(),
            2,
            "must emit exactly max_open_positions=2 intents, got {intents:?}"
        );

        let v_btc = sess.strategies[&Symbol::BtcUsdt].last_ridge_v.unwrap();
        let v_eth = sess.strategies[&Symbol::EthUsdt].last_ridge_v.unwrap();
        let v_sol = sess.strategies[&Symbol::SolUsdt].last_ridge_v.unwrap();
        let v_xrp = sess.strategies[&Symbol::XrpUsdt].last_ridge_v.unwrap();
        assert!(
            v_xrp > v_sol && v_sol > v_eth && v_eth > v_btc,
            "expected strict reverse v_score order XRP({v_xrp}) > SOL({v_sol}) > ETH({v_eth}) > BTC({v_btc})"
        );

        let emitted_symbols: Vec<String> = intents
            .iter()
            .map(|m| match m {
                PluginToHostMessage::Intent { symbol, action, .. } => {
                    assert_eq!(action, "LONG");
                    symbol.clone()
                }
                other => panic!("expected Intent, got {other:?}"),
            })
            .collect();
        assert_eq!(
            emitted_symbols,
            vec!["XRPUSDT.P".to_string(), "SOLUSDT.P".to_string()],
            "top-2 v_score symbols must win instead of fixed whitelist order BTC/ETH"
        );

        // Verify winners are registered in `PortfolioRiskManager::pending_entries`
        assert_eq!(sess.risk.pending_entries_count(), 2);
        assert!(sess.risk.get_pending_entry(Symbol::XrpUsdt).is_some());
        assert!(sess.risk.get_pending_entry(Symbol::SolUsdt).is_some());
        assert!(sess.risk.get_pending_entry(Symbol::EthUsdt).is_none());
        assert!(sess.risk.get_pending_entry(Symbol::BtcUsdt).is_none());

        // Verify outcompeted losers (ETH and BTC) had ALL optimistic state rolled back atomically
        for loser in [Symbol::EthUsdt, Symbol::BtcUsdt] {
            let st = &sess.strategies[&loser];
            assert!(
                st.pending_open_side().is_none(),
                "{loser} pending_open_side must be rolled back to None"
            );
            assert!(
                st.position_state.is_none(),
                "{loser} position_state must be rolled back to None"
            );
            assert!(
                st.v5_entry_px().is_none(),
                "{loser} v5_stepper must be rolled back to None"
            );
            assert!(!st.has_v5_close_pending());
            assert_eq!(
                st.cooldown_until_wall, 0.0,
                "{loser} rollback must NOT arm exit cooldown"
            );
            assert_eq!(
                st.same_dir_cooldown_until_wall.get("LONG").copied().unwrap_or(0.0),
                0.0,
                "{loser} rollback must NOT arm loss same-dir cooldown"
            );
            assert!(
                st.last_gate_reason.starts_with("BLOCK:V_SCORE_RANK_OUTCOMPETED"),
                "unexpected gate reason for {loser}: {}",
                st.last_gate_reason
            );
        }
        let grp_a_holders = sess.group_a_coord.active_symbols(Some(sess.virtual_mono_sec));
        assert_eq!(
            grp_a_holders,
            vec!["SOL".to_string(), "XRP".to_string()],
            "GroupAConcurrencyCoordinator must only hold winners SOL & XRP"
        );

        // Confirm fills on XRP & SOL, then close SOL -> releases 1 slot (`open_positions_count == 1`).
        let cfg_cl = sess.cfg.clone();
        for (wire, sym) in [("XRPUSDT.P", Symbol::XrpUsdt), ("SOLUSDT.P", Symbol::SolUsdt)] {
            let px = last_px[&sym];
            if let Ok(FillOutcome::EntryCalibrated {
                symbol: s,
                side,
                calibrated_entry_price,
                opened_at_ms,
                round_tag,
            }) = sess.risk.on_fill(wire, "BUY", px, 1.0, cur_sec * 1000, &cfg_cl)
            {
                let meso_ts = sess.current_meso_v25_bar_ts_ms(s);
                sess.risk.bind_open_position_meso_bar_ts(s, meso_ts);
                sess.apply_fill_calibration_to_strategy(
                    s,
                    side,
                    calibrated_entry_price,
                    opened_at_ms,
                    &round_tag,
                    cur_sec * 1000,
                );
            }
        }
        let (closed_sym, cleared) = sess
            .risk
            .on_position_closed("SOLUSDT.P", Some(last_px[&Symbol::SolUsdt]), cur_sec * 1000, &cfg_cl)
            .unwrap();
        assert!(cleared);
        let sol_meso_ts = sess.current_meso_v25_bar_ts_ms(closed_sym);
        sess.risk.record_exit_meso_bar_ts(closed_sym, sol_meso_ts);
        sess.clear_strategy_position(closed_sym, cur_sec * 1000);
        assert_eq!(sess.risk.open_positions_count(), 1);
        assert_eq!(sess.risk.available_entry_slots(&sess.cfg), 1);

        // Next second (`cur_sec + 1`): push 1 continuation bar for ETH, BTC, and recently-closed SOL.
        // SOL is blocked by `SAME_MESO_PACKET_REENTRY`; ETH (previously rolled back!) immediately
        // wins the single open slot cleanly without ghost state or cooldown, and BTC rolls back again!
        for (wire, sym) in [
            ("BTCUSDT.P", Symbol::BtcUsdt),
            ("ETHUSDT.P", Symbol::EthUsdt),
            ("SOLUSDT.P", Symbol::SolUsdt),
        ] {
            let p = feed_single_continuation_bar(&mut sess, wire, cur_sec + 1, last_px[&sym], 1.0);
            last_px.insert(sym, p);
        }
        let next_intents = sess.evaluate_all_symbols();
        assert_eq!(next_intents.len(), 1, "expected 1 intent on freed slot, got {next_intents:?}");
        match &next_intents[0] {
            PluginToHostMessage::Intent { symbol, action, .. } => {
                assert_eq!(symbol, "ETHUSDT.P");
                assert_eq!(action, "LONG");
            }
            other => panic!("expected ETH LONG intent on next second, got {other:?}"),
        }
        assert!(sess.strategies[&Symbol::BtcUsdt].pending_open_side().is_none());
        assert!(sess.strategies[&Symbol::BtcUsdt].position_state.is_none());
    }

    #[tokio::test]
    async fn directional_min_edge_over_cost_blocks_and_rolls_back_asymmetric_short() {
        let toml = r#"
[strategy]
policy_version = 5
directional_bias = "BOTH"
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_micro_warmup_bars = 65
[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 2
min_edge_over_cost_bps = 2.50
"#;
        let mut sess = build_ready_test_session(toml).await;
        let now_ms = now_epoch_ms();
        let start_sec = now_ms.div_euclid(1000) + 5;
        let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        // 1. Direct unit proof on `PortfolioRiskManager::check_directional_edge_over_cost`:
        //    SHORT with small `dn_q50[1] = 3.5` and huge `up_q50[1] = 36.0` MUST be rejected,
        //    even though pre-check `check_entry_allowed` saw `max(36.0, 3.5) = 36.0 >= 5.7`!
        let asym_short_pkt = make_test_meso_v25_pkt("BTC", t_barrier_ms, -0.08, 36.0, 3.5);
        assert_eq!(
            sess.risk.check_entry_allowed(
                Symbol::BtcUsdt,
                &sess.cfg,
                now_ms,
                Some(50),
                Some(95_000.0),
                Some(95_003.8),
                Some(&asym_short_pkt),
            ),
            EntryRiskVerdict::Allowed
        );
        let short_err = PortfolioRiskManager::check_directional_edge_over_cost(
            Symbol::BtcUsdt,
            Side::Short,
            &sess.cfg,
            Some(95_000.0),
            Some(95_003.8),
            Some(&asym_short_pkt),
        )
        .expect_err("SHORT must fail when dn_q50[1]=3.5 < req=5.70 even if up_q50[1]=36.0");
        assert!(
            short_err.contains("BLOCK:MIN_EDGE_OVER_COST(side=SHORT"),
            "unexpected error: {short_err}"
        );

        // 2. Full `RuntimeSession` neural proof for BOTH asymmetric `SHORT` and asymmetric `LONG`
        //    (verifying real `strat.on_tick` -> directional min_edge interception -> atomic rollback!):
        let mut short_v2_pkt = make_test_meso_v2_pkt("BTC", t_barrier_ms, -0.08, 0.005);
        short_v2_pkt.sigma_h = [10.0, 12.0, 15.0, 450.0];
        short_v2_pkt.p_liq50_1h = [0.005, 0.005];
        sess.meso_store.set_packet("BTC", short_v2_pkt);
        sess.meso_store.set_v25_packet("BTC", asym_short_pkt);

        let mut px = 95_000.0;
        let n_bars = 180_i64;
        for i in 0..n_bars {
            let sec = start_sec + i;
            let (ret_bp, vol) = if i < 135 {
                (0.8 * ((i as f64) * 0.2).sin(), 3.0)
            } else if i < 155 {
                (-3.5, 5.0)
            } else if i < 173 {
                (-2.0, 2.0)
            } else {
                (-4.5, 800.0)
            };
            let o = px;
            let mid = o * (1.0 + ret_bp * 1e-4);
            let sp = mid * 0.4e-4;
            let bid = mid - 0.5 * sp;
            let ask = mid + 0.5 * sp;
            let c = if i >= 135 { bid } else { mid };
            let h = o.max(c).max(ask);
            let l = if i == 135 {
                c * (1.0 - 235.0 * 1e-4)
            } else {
                o.min(c).min(bid)
            };
            px = c;
            sess.ingest_host_bar(
                "BTCUSDT.P",
                sec * 1000,
                sec * 1000 + 250,
                o,
                h,
                l,
                c,
                vol,
            );
        }
        let trigger_sec = start_sec + n_bars - 1;
        let blocked_intents = sess.evaluate_all_symbols();
        assert!(
            blocked_intents.is_empty(),
            "asymmetric SHORT must NEVER emit Intent while dn_q50[1]=3.5 < req: {blocked_intents:?}"
        );
        let saw_short_dir_block = sess.strategies[&Symbol::BtcUsdt]
            .last_gate_reason
            .contains("BLOCK:MIN_EDGE_OVER_COST(side=SHORT");
        assert!(
            saw_short_dir_block,
            "real MicroFM SHORT signal must hit directional min_edge guard; last p_s={:.4} p_l={:.4} gate={}",
            sess.strategies[&Symbol::BtcUsdt].last_p_short,
            sess.strategies[&Symbol::BtcUsdt].last_p_long,
            sess.strategies[&Symbol::BtcUsdt].last_gate_reason
        );
        assert_eq!(sess.risk.pending_entries_count(), 0);
        assert_eq!(sess.risk.open_positions_count(), 0);

        let st = &sess.strategies[&Symbol::BtcUsdt];
        assert!(st.pending_open_side().is_none(), "pending_open_side must be rolled back");
        assert!(st.position_state.is_none(), "position_state must be rolled back");
        assert!(st.v5_entry_px().is_none(), "v5_stepper must be rolled back");
        assert_eq!(st.cooldown_until_wall, 0.0);
        assert_eq!(
            st.same_dir_cooldown_until_wall.get("SHORT").copied().unwrap_or(0.0),
            0.0
        );
        assert_eq!(
            sess.group_a_coord.current_open_count(Some(sess.virtual_mono_sec)),
            0,
            "Group A slot must be rolled back on directional min_edge rejection"
        );

        // Once `dn_q50[1]` expands to `22.0 bps` (>= 5.7 bps), re-evaluating immediately fires `SHORT`
        // (proving zero lingering pending_open_side, position_state, v5_stepper, or false cooldown)!
        let _ = trigger_sec;
        sess.meso_store.set_v25_packet(
            "BTC",
            make_test_meso_v25_pkt("BTC", t_barrier_ms, -0.08, 36.0, 22.0),
        );
        let allowed_intents = sess.evaluate_all_symbols();
        assert_eq!(allowed_intents.len(), 1);
        match &allowed_intents[0] {
            PluginToHostMessage::Intent { symbol, action, .. } => {
                assert_eq!(symbol, "BTCUSDT.P");
                assert_eq!(action, "SHORT");
            }
            other => panic!("expected SHORT intent once dn_q50[1] suffices, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn post_exit_same_5m_meso_packet_reentry_blocked_until_new_packet_arrives() {
        let toml = r#"
[strategy]
policy_version = 5
cooldown_after_exit_sec = 5.0
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_micro_warmup_bars = 65
[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 2
min_edge_over_cost_bps = 1.0
"#;
        let mut sess = build_ready_test_session(toml).await;
        let now_ms = now_epoch_ms();
        let base_end_sec = now_ms.div_euclid(1000) + 5;
        let pkt1_ts_ms = (now_ms.div_euclid(FIVE_MIN_MS) - 1) * FIVE_MIN_MS;

        sess.meso_store.set_packet(
            "BTC",
            make_test_meso_v2_pkt("BTC", pkt1_ts_ms, 1.40, 0.03),
        );
        sess.meso_store.set_v25_packet(
            "BTC",
            make_test_meso_v25_pkt("BTC", pkt1_ts_ms, 1.40, 26.0, 18.0),
        );
        let mut px =
            feed_breakout_1s_bars(&mut sess, "BTCUSDT.P", base_end_sec, 180, 95_000.0, 1.0);

        // 1. Initial entry on `pkt1_ts_ms` succeeds
        let first_intents = sess.evaluate_all_symbols();
        assert_eq!(first_intents.len(), 1);
        let cfg_cl = sess.cfg.clone();
        sess.risk
            .on_fill("BTCUSDT.P", "BUY", px, 0.002, base_end_sec * 1000, &cfg_cl)
            .unwrap();
        sess.risk
            .bind_open_position_meso_bar_ts(Symbol::BtcUsdt, Some(pkt1_ts_ms));

        // 2. Close position via `ClosedByFill` (opposing SELL fill) at `base_end_sec + 2`
        let close_ts_ms = (base_end_sec + 2) * 1000;
        let fill_out = sess
            .risk
            .on_fill("BTCUSDT.P", "SELL", px * 1.001, 0.002, close_ts_ms, &cfg_cl)
            .unwrap();
        assert!(matches!(fill_out, FillOutcome::ClosedByFill { .. }));
        sess.risk
            .record_exit_meso_bar_ts(Symbol::BtcUsdt, Some(pkt1_ts_ms));
        sess.clear_strategy_position(Symbol::BtcUsdt, close_ts_ms);
        assert_eq!(
            sess.risk.last_exit_meso_bar_ts_ms(Symbol::BtcUsdt),
            Some(pkt1_ts_ms)
        );

        // 3. Advance +190 seconds (well past `cooldown_after_exit_sec = 5.0s`) with a fresh breakout
        //    setup while STILL on `pkt1_ts_ms` -> MUST be blocked with `BLOCK:SAME_MESO_PACKET_REENTRY`!
        let retry_end_sec = base_end_sec + 190;
        px = feed_breakout_1s_bars(&mut sess, "BTCUSDT.P", retry_end_sec, 180, px, 1.0);
        let reentry_intents = sess.evaluate_all_symbols();
        assert!(
            reentry_intents.is_empty(),
            "re-entry on the same 5m MesoV25Packet must be blocked past exit cooldown: {reentry_intents:?}"
        );
        let expected_block =
            format!("BLOCK:SAME_MESO_PACKET_REENTRY(pkt_ts={pkt1_ts_ms}<={pkt1_ts_ms})");
        assert_eq!(
            sess.strategies[&Symbol::BtcUsdt].last_gate_reason,
            expected_block
        );

        // 4. New 5m barrier packet arrives (`pkt2_ts_ms = pkt1_ts_ms + FIVE_MIN_MS`) -> immediately allowed!
        let pkt2_ts_ms = pkt1_ts_ms + FIVE_MIN_MS;
        sess.meso_store.set_packet(
            "BTC",
            make_test_meso_v2_pkt("BTC", pkt2_ts_ms, 1.40, 0.03),
        );
        sess.meso_store.set_v25_packet(
            "BTC",
            make_test_meso_v25_pkt("BTC", pkt2_ts_ms, 1.40, 26.0, 18.0),
        );
        let _ = feed_single_continuation_bar(&mut sess, "BTCUSDT.P", retry_end_sec + 1, px, 1.0);
        let resumed_intents = sess.evaluate_all_symbols();
        assert_eq!(
            resumed_intents.len(),
            1,
            "new 5m MesoV25Packet (`bar_close_ts_ms > last_exit_ts`) must immediately allow entry"
        );
    }

    #[test]
    fn embedded_pepe_1000x_symbol_array_universe_and_bitget_fallback_scale_parity() {
        // 1. Embedded single-file ShadowBundle (no external universe_omd72.json) maps PEPE -> 1000PEPEUSDT
        let bundles = load_verified_bundles(None).expect("load embedded bundles");
        assert_eq!(bundles.source_label, "embedded");
        let meta72 = &bundles.shadow_bundle.universe_meta_72;
        assert_eq!(meta72.len(), 72);
        let pepe_meta = meta72.get("PEPE").expect("PEPE present in universe_meta_72");
        assert_eq!(pepe_meta.binance_symbol, "1000PEPEUSDT");
        assert_eq!(pepe_meta.bitget_symbol, "PEPEUSDT");
        assert_eq!(pepe_meta.group, "A");
        for &sym in &SNIPED_72 {
            let m = meta72.get(sym).unwrap_or_else(|| panic!("missing {sym}"));
            assert_eq!(m.bitget_symbol, format!("{sym}USDT"));
            if sym == "PEPE" {
                assert_eq!(m.binance_symbol, "1000PEPEUSDT");
            } else {
                assert_eq!(m.binance_symbol, format!("{sym}USDT"));
            }
        }

        // 2. JSON Array `universe_omd72.json` structure (`"symbols": [ ... ]`) parses cleanly
        let array_json = json!({
            "total_symbols": 2,
            "symbols": [
                {
                    "index": 1,
                    "symbol": "BTC",
                    "group": "A",
                    "bitget_taker_fee_bps_per_side": 1.5,
                    "bitget_taker_fee_bps_roundtrip": 3.0,
                    "bitget": { "symbol": "BTCUSDT" },
                    "binance": { "symbol": "BTCUSDT" }
                },
                {
                    "index": 6,
                    "symbol": "PEPE",
                    "group": "A",
                    "bitget_taker_fee_bps_per_side": 1.5,
                    "bitget_taker_fee_bps_roundtrip": 3.0,
                    "bitget": { "symbol": "PEPEUSDT" },
                    "binance": { "symbol": "1000PEPEUSDT" }
                }
            ]
        });
        let parsed_arr = parse_universe_omd72_json(&array_json);
        assert_eq!(parsed_arr.len(), 2);
        assert_eq!(parsed_arr["PEPE"].binance_symbol, "1000PEPEUSDT");
        assert_eq!(parsed_arr["PEPE"].bitget_symbol, "PEPEUSDT");
        assert_eq!(parsed_arr["BTC"].binance_symbol, "BTCUSDT");

        // 3. `1000`-prefixed Bitget fallback scaling (`price * 1000`, `vol / 1000`, `quote_vol` invariant)
        assert_eq!(
            bitget_fallback_contract_multiplier("1000PEPEUSDT", "PEPEUSDT"),
            1000.0
        );
        assert_eq!(
            bitget_fallback_contract_multiplier("BTCUSDT", "BTCUSDT"),
            1.0
        );

        let ts_open = 1_798_800_000_000_i64;
        let bitget_pepe_body = json!({
            "code": "00000",
            "msg": "success",
            "data": [[
                ts_open.to_string(),
                "0.00000390",
                "0.00000398",
                "0.00000388",
                "0.00000395",
                "2400000000",
                "9456.12"
            ]]
        });
        let mut scaled = Raw1mCandles::default();
        let (_oldest, page_n) = append_bitget_1m_fallback_page(
            &bitget_pepe_body,
            ts_open,
            ts_open + 60_000,
            1000.0,
            &mut scaled,
        )
        .expect("parse Bitget PEPE fallback page");
        assert_eq!(page_n, 1);
        assert_eq!(scaled.len(), 1);
        assert!((scaled.open[0] - 0.00390).abs() < 1e-12);
        assert!((scaled.high[0] - 0.00398).abs() < 1e-12);
        assert!((scaled.low[0] - 0.00388).abs() < 1e-12);
        assert!((scaled.close[0] - 0.00395).abs() < 1e-12);
        assert!((scaled.volume[0] - 2_400_000.0).abs() < 1e-9);
        let qv = scaled.quote_volume.as_ref().unwrap()[0];
        assert!(
            (qv - 9456.12).abs() < 1e-9,
            "quote_volume (USDT) must remain completely unscaled, got {qv}"
        );
        let exp_buy_frac: f64 =
            (0.5_f64 + 0.38_f64 * ((0.00395 - 0.00390) / (0.00398 - 0.00388))).clamp(0.0, 1.0);
        let tbv = scaled.taker_buy_base_vol.as_ref().unwrap()[0];
        assert!((tbv - 2_400_000.0 * exp_buy_frac).abs() < 1e-6);

        // 4. Dynamic Binance klines `limit` & rate-limit / concurrency constants
        let one_min = 60_000_i64;
        assert_eq!(
            compute_binance_klines_limit(ts_open, ts_open + 4 * one_min),
            10,
            "5m incremental delta (5 bars) must clamp to limit=10 (Binance weight=1)"
        );
        assert_eq!(
            compute_binance_klines_limit(ts_open, ts_open + 120 * one_min),
            122
        );
        assert_eq!(
            compute_binance_klines_limit(ts_open, ts_open + 5_000 * one_min),
            1500
        );
        assert!((MESO_PUBLIC_RATE_LIMIT_PER_SEC - 24.0).abs() < 1e-12);
        assert_eq!(MESO_FETCH_CONCURRENCY, 12);
    }

    #[tokio::test]
    async fn notional_cap_constrains_avail_slots_and_max_entry_exit_meso_ts_is_recorded() {
        // 1. `max_open_positions = 3`, `default_order_notional_usdt = 150`, `max_total_notional_usdt = 250`
        //    -> `avail_slots == 1`; top-1 `v_score` wins while #2 and #3 roll back cleanly.
        let toml = r#"
[strategy]
policy_version = 5
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_micro_warmup_bars = 65
[risk]
default_order_notional_usdt = 150.0
max_position_notional_usdt = 200.0
max_total_notional_usdt = 250.0
max_open_positions = 3
min_edge_over_cost_bps = 1.0
"#;
        let mut sess = build_ready_test_session(toml).await;
        assert_eq!(sess.risk.available_entry_slots(&sess.cfg), 1);

        let now_ms = now_epoch_ms();
        let cur_sec = now_ms.div_euclid(1000) + 5;
        let pkt1_ts = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        for (base, wire, z_val, p_tox) in [
            ("BTC", "BTCUSDT.P", 0.30_f32, 0.14_f32),
            ("ETH", "ETHUSDT.P", 0.85_f32, 0.08_f32),
            ("SOL", "SOLUSDT.P", 1.50_f32, 0.03_f32),
        ] {
            sess.meso_store
                .set_packet(base, make_test_meso_v2_pkt(base, pkt1_ts, z_val, p_tox));
            sess.meso_store.set_v25_packet(
                base,
                make_test_meso_v25_pkt(base, pkt1_ts, z_val, 26.0, 18.0),
            );
            let _ = feed_breakout_1s_bars(&mut sess, wire, cur_sec, 180, 100.0, 1.0);
        }

        let intents = sess.evaluate_all_symbols();
        assert_eq!(intents.len(), 1);
        match &intents[0] {
            PluginToHostMessage::Intent { symbol, .. } => assert_eq!(symbol, "SOLUSDT.P"),
            other => panic!("expected SOLUSDT.P intent, got {other:?}"),
        }
        assert_eq!(sess.risk.pending_entries_count(), 1);
        for loser in [Symbol::BtcUsdt, Symbol::EthUsdt] {
            assert!(sess.strategies[&loser].pending_open_side().is_none());
            assert!(sess.strategies[&loser].position_state.is_none());
            assert!(sess.strategies[&loser].v5_entry_px().is_none());
        }

        // 2. Entry at `pkt1_ts`, hold across `pkt2_ts = pkt1_ts + 5m`, close at `pkt2_ts` ->
        //    `last_exit_meso_bar_ts_ms` MUST record `max(pkt1_ts, pkt2_ts) == pkt2_ts`.
        let cfg_cl = sess.cfg.clone();
        sess.risk
            .on_fill("SOLUSDT.P", "BUY", 100.5, 1.49, cur_sec * 1000, &cfg_cl)
            .unwrap();
        let pkt2_ts = pkt1_ts + FIVE_MIN_MS;
        sess.meso_store.set_v25_packet(
            "SOL",
            make_test_meso_v25_pkt("SOL", pkt2_ts, 1.50, 26.0, 18.0),
        );
        sess.risk
            .on_position_closed("SOLUSDT.P", Some(101.0), (cur_sec + 60) * 1000, &cfg_cl)
            .unwrap();
        let cur_sol_ts = sess.current_meso_v25_bar_ts_ms(Symbol::SolUsdt);
        sess.risk
            .record_exit_meso_bar_ts(Symbol::SolUsdt, cur_sol_ts);
        assert_eq!(
            sess.risk.last_exit_meso_bar_ts_ms(Symbol::SolUsdt),
            Some(pkt2_ts)
        );
    }

    #[tokio::test]
    async fn multi_symbol_host_feed_defers_flat_entry_to_v_score_scan_and_keeps_open_close_immediate()
    {
        let toml = r#"
[strategy]
policy_version = 5
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_micro_warmup_bars = 65
[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 1
min_edge_over_cost_bps = 1.0
"#;
        let mut sess = build_ready_test_session(toml).await;
        assert_eq!(sess.cfg.trade_whitelist.len(), 3);

        let now_ms = now_epoch_ms();
        let cur_sec = now_ms.div_euclid(1000) + 5;
        let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        let mut last_px = HashMap::new();
        // Push lower-scoring BTC FIRST, then ETH, then highest-scoring SOL via host feed events:
        // NONE of the 3 may jump the gun during `evaluate_on_host_feed_event`!
        for (base, wire, sym, z_val, p_tox) in [
            ("BTC", "BTCUSDT.P", Symbol::BtcUsdt, 0.30_f32, 0.14_f32),
            ("ETH", "ETHUSDT.P", Symbol::EthUsdt, 0.85_f32, 0.08_f32),
            ("SOL", "SOLUSDT.P", Symbol::SolUsdt, 1.55_f32, 0.02_f32),
        ] {
            sess.meso_store.set_packet(
                base,
                make_test_meso_v2_pkt(base, t_barrier_ms, z_val, p_tox),
            );
            sess.meso_store.set_v25_packet(
                base,
                make_test_meso_v25_pkt(base, t_barrier_ms, z_val, 26.0, 18.0),
            );
            let px = feed_breakout_1s_bars(&mut sess, wire, cur_sec, 180, 100.0, 1.0);
            last_px.insert(sym, px);
            assert!(
                sess.evaluate_on_host_feed_event(sym).is_none(),
                "multi-symbol host feed event MUST NOT emit flat entry directly for {sym}"
            );
        }
        assert_eq!(sess.risk.pending_entries_count(), 0);

        // Now `eval_interval` triggers `evaluate_all_symbols()` -> highest `v_score` SOL wins!
        let intents = sess.evaluate_all_symbols();
        assert_eq!(intents.len(), 1);
        match &intents[0] {
            PluginToHostMessage::Intent { symbol, action, .. } => {
                assert_eq!(symbol, "SOLUSDT.P");
                assert_eq!(action, "LONG");
            }
            other => panic!("expected SOLUSDT.P LONG winner, got {other:?}"),
        }

        // Fill SOLUSDT.P so it becomes an open position, then inject a -95 bps adverse tick ->
        // `evaluate_on_host_feed_event` MUST still emit protective `CLOSE` immediately!
        let sol_px = last_px[&Symbol::SolUsdt];
        let cfg_cl = sess.cfg.clone();
        if let Ok(FillOutcome::EntryCalibrated {
            symbol: s,
            side,
            calibrated_entry_price,
            opened_at_ms,
            round_tag,
        }) = sess
            .risk
            .on_fill("SOLUSDT.P", "BUY", sol_px, 1.0, cur_sec * 1000, &cfg_cl)
        {
            sess.apply_fill_calibration_to_strategy(
                s,
                side,
                calibrated_entry_price,
                opened_at_ms,
                &round_tag,
                cur_sec * 1000,
            );
        }
        let crash_px = sol_px * 0.9905;
        let _ = sess.ingest_host_tick(
            "SOLUSDT.P",
            (cur_sec + 2) * 1000,
            crash_px,
            crash_px - 0.01,
            crash_px + 0.01,
        );
        let close_msg = sess
            .evaluate_on_host_feed_event(Symbol::SolUsdt)
            .expect("open position protective CLOSE must fire immediately on host MarketTick");
        match close_msg {
            PluginToHostMessage::Intent {
                symbol,
                action,
                reason,
                ..
            } => {
                assert_eq!(symbol, "SOLUSDT.P");
                assert_eq!(action, "CLOSE");
                assert!(
                    reason.as_deref().unwrap_or("").contains("V25_SAFETY_SL"),
                    "expected V25_SAFETY_SL close reason, got {reason:?}"
                );
            }
            other => panic!("expected immediate CLOSE intent, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn audit_p1_p2_weight_limiter_missing_v25_packet_and_universe_guards() {
        // 1. P1-1 + P2-4: Binance klines 4-tier weight schedule & weighted PublicRateLimiter
        assert_eq!(binance_klines_request_weight(1), 1);
        assert_eq!(binance_klines_request_weight(10), 1);
        assert_eq!(binance_klines_request_weight(99), 1);
        assert_eq!(binance_klines_request_weight(100), 2);
        assert_eq!(binance_klines_request_weight(499), 2);
        assert_eq!(binance_klines_request_weight(500), 5);
        assert_eq!(binance_klines_request_weight(1000), 5);
        assert_eq!(binance_klines_request_weight(1001), 10);
        assert_eq!(binance_klines_request_weight(1500), 10);
        assert!((BITGET_CANDLES_FALLBACK_WEIGHT - 2.0).abs() < 1e-12);

        // `200 weight/sec` => `5ms / weight`: first `wait_weight(10.0)` returns immediately and
        // reserves `50ms`, so an immediate second `wait()` must sleep `>= 35ms`.
        let limiter = PublicRateLimiter::new(200.0);
        let t0 = Instant::now();
        limiter.wait_weight(10.0).await;
        assert!(t0.elapsed() < Duration::from_millis(20));
        limiter.wait().await;
        assert!(
            t0.elapsed() >= Duration::from_millis(35),
            "expected >=35ms elapsed after weight-10 reservation at 200 weight/s, got {:?}",
            t0.elapsed()
        );

        // 2. P2-1: `policy_version >= 5` missing `MesoV25Packet` fails closed (`BLOCK:MISSING_MESO_V25_PACKET`),
        //    while `policy_version < 5` preserves backward compatibility.
        let mut cfg_v5 = PluginConfig::parse_toml(
            "[strategy]\npolicy_version = 5\n[model]\n[feed]\ntrade_symbols = [\"BTCUSDT.P\"]\n[risk]\n",
        )
        .unwrap();
        let mut risk = PortfolioRiskManager::new();
        let now_ms = 1_798_800_000_000_i64;
        assert_eq!(
            risk.check_entry_allowed(
                Symbol::BtcUsdt,
                &cfg_v5,
                now_ms,
                Some(50),
                Some(95_000.0),
                Some(95_005.0),
                None,
            ),
            EntryRiskVerdict::Blocked("BLOCK:MISSING_MESO_V25_PACKET".to_string())
        );
        assert_eq!(
            PortfolioRiskManager::check_directional_edge_over_cost(
                Symbol::BtcUsdt,
                Side::Long,
                &cfg_v5,
                Some(95_000.0),
                Some(95_005.0),
                None,
            ),
            Err("BLOCK:MISSING_MESO_V25_PACKET".to_string())
        );

        cfg_v5.strategy.policy_version = 4;
        assert_eq!(
            risk.check_entry_allowed(
                Symbol::BtcUsdt,
                &cfg_v5,
                now_ms,
                Some(50),
                Some(95_000.0),
                Some(95_005.0),
                None,
            ),
            EntryRiskVerdict::Allowed
        );
        assert_eq!(
            PortfolioRiskManager::check_directional_edge_over_cost(
                Symbol::BtcUsdt,
                Side::Long,
                &cfg_v5,
                Some(95_000.0),
                Some(95_005.0),
                None,
            ),
            Ok(-1e9)
        );

        // 3. P2-7 & P2-8: Top-level universe object ignores metadata keys & supports 1e6 (`1000000` / `1M`)
        let flat_obj = json!({
            "version": "2.5.0",
            "generated_utc": "2027-01-02T00:00:00Z",
            "summary": { "total_symbols": 72 },
            "NOT_A_SYMBOL": { "group": "A" },
            "PEPE": { "group": "A" },
            "BTC": { "group": "A", "binance": { "symbol": "BTCUSDT" } }
        });
        let parsed = parse_universe_omd72_json(&flat_obj);
        assert_eq!(parsed.len(), 2);
        assert!(parsed.contains_key("BTC"));
        assert!(parsed.contains_key("PEPE"));
        assert_eq!(parsed["PEPE"].binance_symbol, "1000PEPEUSDT");

        assert_eq!(
            bitget_fallback_contract_multiplier("1000000MOGUSDT", "MOGUSDT"),
            1_000_000.0
        );
        assert_eq!(
            bitget_fallback_contract_multiplier("1MBABYDOGEUSDT", "BABYDOGEUSDT"),
            1_000_000.0
        );
    }
}
