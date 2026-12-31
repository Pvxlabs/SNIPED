//! Pure-Rust OMD-72 Dual-Track Strategy Contract (`Arm 5` Crypto + `Arm 2` RWA Hard-Align Mode 2).
//!
//! 100% parity with `run_mesomicro_v2_player.py` & `numpy_models_v2.py`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sniped_arena::{compute_smc_summary, ArenaTickPoint};

use crate::kernels::micro1hz::BarRow13;
use crate::models::{
    HighRRTrailingConfig, Micro1HzEval, ShadowBundle, ACTION_CLOSE, ACTION_HOLD, ACTION_LOCK,
    H2_PENULT_DIM, LC16_DIM, MESO_SUMMARY_8_DIM, NUM_ACTIONS,
};
use crate::universe::{
    base_sym_from_pair, is_group_a, is_group_c, normalize_sniped_pair, resolve_fee_group_and_bp,
    resolve_symbol_track, StrategyTrack, ACTOR_PREFIX, CLIENT_POLICY_VERSION,
    CLIENT_POLICY_VERSION_V5, GROUP_A_MAX_CONCURRENT, RUNTIME_ENGINE_NAME,
};
use crate::v25::stepper::{
    check_s3_exit_entry_permitted, is_valid_meso_v25_step_packet, MesoV25Packet,
    UnifiedV25PositionStepper,
};
use crate::v25::{
    Side, V25Bundle, V25Error, MAX_MESO_PACKET_AGE_SEC, MAX_QUOTE_GAP_SEC, P_WHIPSAW_ENTRY_MAX,
};

pub const T_MAX_V2_SEC: f64 = 180.0;
pub const LOCK_BUFFER_V2_ROE_PCT: f64 = 3.5;
pub const SL_HARD_CAP_MAX_BPS: f64 = 145.0;

pub const MAX_MESO_STALENESS_MS: i64 = 10 * 60_000; // 600s causal freshness cap
pub const COOLDOWN_AFTER_EXIT_SEC: f64 = 5.0;
pub const LOSS_SAME_DIR_COOLDOWN_SEC: f64 = 30.0;
pub const PENDING_OPEN_TIMEOUT_SEC: f64 = 5.0;
pub const V5_CLOSE_RETRY_COOLDOWN_SEC: f64 = 1.0;
pub const V5_CLOSE_FAIL_RETRY_MIN_SEC: f64 = 0.25;
pub const MAX_SPREAD_BPS: f64 = 4.5;
pub const MAX_VOL_15S_BPS: f64 = 60.0;
pub const BAR_BUFFER_CAP: usize = 360;
pub const MESO_HISTORY_BARS: usize = 10_800;
pub const ARM2_MIN_HOLD_QSOCKET_SEC: f64 = 30.0;

pub const GROUP_C_MAX_SPREAD_BPS: f64 = 8.0;
pub const GROUP_C_MAX_BBO_AGE_SEC: f64 = 15.0;
pub const GROUP_C_MIN_ACTIVE_BARS: usize = 3;
pub const GROUP_C_ACTIVITY_WINDOW_BARS: usize = 120;
pub const GROUP_C_MAX_LAST_TRADE_IDLE_SEC: f64 = 30.0;

// ---------------------------------------------------------------------------
// Live 1s Bar & MesoFM Packet Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LiveBar1s {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub flow: f64,
    pub timestamp: String,
    pub epoch_sec: i64,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub bid_qty: Option<f64>,
    pub ask_qty: Option<f64>,
}

impl LiveBar1s {
    pub fn from_tick_point(pt: &ArenaTickPoint, fallback_idx: usize) -> Self {
        let epoch_sec = parse_iso_to_epoch(&pt.timestamp)
            .map(|ep| ep.floor() as i64)
            .unwrap_or(fallback_idx as i64);
        Self {
            open: pt.open,
            high: pt.high,
            low: pt.low,
            close: pt.close,
            volume: pt.volume,
            flow: pt.flow,
            timestamp: pt.timestamp.clone(),
            epoch_sec,
            bid: pt.bid,
            ask: pt.ask,
            bid_qty: pt.bid_qty,
            ask_qty: pt.ask_qty,
        }
    }

    pub fn to_tick_point(&self) -> ArenaTickPoint {
        ArenaTickPoint {
            price: self.close,
            open: self.open,
            high: self.high,
            low: self.low,
            close: self.close,
            flow: self.flow,
            volume: self.volume,
            bid: self.bid,
            ask: self.ask,
            bid_qty: self.bid_qty,
            ask_qty: self.ask_qty,
            timestamp: self.timestamp.clone(),
        }
    }
}

pub fn parse_iso_to_epoch(raw: &str) -> Option<f64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    // Fast path for standard `YYYY-MM-DDTHH:MM:SSZ` (20-byte ASCII)
    let b = text.as_bytes();
    if b.len() == 20
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z'
    {
        if let (Some(y), Some(m), Some(d), Some(hh), Some(mm), Some(ss)) = (
            parse_digits_u32(&b[0..4]),
            parse_digits_u32(&b[5..7]),
            parse_digits_u32(&b[8..10]),
            parse_digits_u32(&b[11..13]),
            parse_digits_u32(&b[14..16]),
            parse_digits_u32(&b[17..19]),
        ) {
            if (1..=12).contains(&m) && (1..=31).contains(&d) && hh < 24 && mm < 60 && ss <= 60 {
                let y_i = i64::from(y) - i64::from(m <= 2);
                let era = y_i.div_euclid(400);
                let yoe = (y_i - era * 400) as u32;
                let m_adj = if m > 2 { m - 3 } else { m + 9 };
                let doy = (153 * m_adj + 2) / 5 + d - 1;
                let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
                let days = era * 146_097 + (doe as i64) - 719_468;
                let secs = days * 86_400 + i64::from(hh) * 3_600 + i64::from(mm) * 60 + i64::from(ss);
                return Some(secs as f64);
            }
        }
    }
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|dt| dt.with_timezone(&Utc).timestamp_micros() as f64 / 1_000_000.0)
}

#[inline]
fn parse_digits_u32(bytes: &[u8]) -> Option<u32> {
    let mut acc = 0u32;
    for &c in bytes {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + u32::from(c - b'0');
    }
    Some(acc)
}

pub fn bars_to_matrix(
    bars: &[LiveBar1s],
    subsec_extremes: Option<&HashMap<String, (f64, f64)>>,
) -> Vec<BarRow13> {
    let mut out = Vec::with_capacity(bars.len());
    for b in bars {
        let bid = b.bid.filter(|&v| v > 0.0).unwrap_or(0.0);
        let ask = b
            .ask
            .filter(|&v| bid > 0.0 && v >= bid)
            .unwrap_or(0.0);
        let bsz = b.bid_qty.filter(|&v| v >= 0.0).unwrap_or(0.0);
        let asz = b.ask_qty.filter(|&v| v >= 0.0).unwrap_or(0.0);
        let mut min_bid = bid;
        let mut max_ask = ask;
        if let Some(ext) = subsec_extremes {
            if let Some(&(eb, ea)) = ext.get(&b.timestamp) {
                if eb > 0.0 {
                    min_bid = if min_bid > 0.0 { min_bid.min(eb) } else { eb };
                }
                if ea > 0.0 {
                    max_ask = max_ask.max(ea);
                }
            }
        }
        out.push([
            b.epoch_sec as f64,
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume,
            b.flow,
            bid,
            ask,
            bsz,
            asz,
            min_bid,
            max_ask,
        ]);
    }
    out
}

#[derive(Debug, Clone)]
pub struct MesoLivePacket {
    pub symbol: String,
    pub bar_close_ts_ms: i64,
    pub computed_at_ms: i64,
    pub infer_ms: f64,
    pub z_meso: [f32; 64],
    pub z_regime: [f32; 16],
    pub z_edge_h: [f32; 4],
    pub mu_h: [f32; 4],
    pub sigma_h: [f32; 4],
    pub p_liq50_1h: [f32; 2],
    pub p_liq50_3h: [f32; 2],
    pub p_tox: [f32; 2],
    pub atr15_bps: f64,
}

impl MesoLivePacket {
    pub fn age_ms(&self, now_ms: i64) -> i64 {
        now_ms - self.bar_close_ts_ms
    }

    pub fn is_fresh(&self, now_ms: i64, max_staleness_ms: i64) -> bool {
        let age = self.age_ms(now_ms);
        (0..=max_staleness_ms).contains(&age)
    }
}

#[derive(Debug, Clone)]
pub struct MesoV25BarrierSnapshot {
    pub t_barrier_ms: i64,
    pub computed_at_ms: i64,
    pub active_symbols: usize,
    pub inactive_symbols: usize,
    pub packets: HashMap<String, Arc<MesoV25Packet>>,
}

#[derive(Debug, Default)]
struct MesoStoreInner {
    packets: HashMap<String, Arc<MesoLivePacket>>,
    v25_snapshot: Option<Arc<MesoV25BarrierSnapshot>>,
    cycles_completed: u64,
    last_cycle_utc: Option<String>,
    last_cycle_ms: f64,
    last_compute_only_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct MesoStateStore {
    inner: Arc<Mutex<MesoStoreInner>>,
}

impl MesoStateStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, base_sym: &str) -> Option<Arc<MesoLivePacket>> {
        self.inner.lock().packets.get(base_sym).cloned()
    }

    pub fn set_packet(&self, base_sym: &str, pkt: MesoLivePacket) {
        self.inner
            .lock()
            .packets
            .insert(base_sym.to_string(), Arc::new(pkt));
    }

    pub fn get_v25(&self, base_sym: &str) -> Option<Arc<MesoV25Packet>> {
        let guard = self.inner.lock();
        guard
            .v25_snapshot
            .as_ref()
            .and_then(|snap| snap.packets.get(base_sym).cloned())
    }

    pub fn v25_snapshot(&self) -> Option<Arc<MesoV25BarrierSnapshot>> {
        self.inner.lock().v25_snapshot.clone()
    }

    /// Test/single-symbol helper that inserts or updates one `MesoV25Packet` inside the current snapshot.
    pub fn set_v25_packet(&self, base_sym: &str, pkt: MesoV25Packet) {
        let mut guard = self.inner.lock();
        let mut packets = guard
            .v25_snapshot
            .as_ref()
            .map(|s| s.packets.clone())
            .unwrap_or_default();
        let t_barrier_ms = pkt.bar_close_ts_ms;
        packets.insert(base_sym.to_string(), Arc::new(pkt));
        let active = packets.len();
        guard.v25_snapshot = Some(Arc::new(MesoV25BarrierSnapshot {
            t_barrier_ms,
            computed_at_ms: t_barrier_ms,
            active_symbols: active,
            inactive_symbols: 0,
            packets,
        }));
    }

    /// Atomically replace the entire 72-symbol `MesoFM v2.5` barrier snapshot (plus companion
    /// `MesoFM v2` base packets) in a single lock acquisition so no reader ever observes a
    /// half-updated cross-sectional barrier.
    pub fn swap_v25_barrier_snapshot(
        &self,
        v2_pkts: HashMap<String, MesoLivePacket>,
        v25_snap: MesoV25BarrierSnapshot,
        cycle_ms: f64,
        compute_only_ms: f64,
        now_utc: String,
    ) {
        let mut guard = self.inner.lock();
        for (k, v) in v2_pkts {
            guard.packets.insert(k, Arc::new(v));
        }
        guard.v25_snapshot = Some(Arc::new(v25_snap));
        guard.cycles_completed += 1;
        guard.last_cycle_utc = Some(now_utc);
        guard.last_cycle_ms = cycle_ms;
        guard.last_compute_only_ms = compute_only_ms;
    }

    pub fn update_many(
        &self,
        pkts: HashMap<String, MesoLivePacket>,
        cycle_ms: f64,
        compute_only_ms: f64,
        now_utc: String,
    ) {
        let mut guard = self.inner.lock();
        for (k, v) in pkts {
            guard.packets.insert(k, Arc::new(v));
        }
        guard.cycles_completed += 1;
        guard.last_cycle_utc = Some(now_utc);
        guard.last_cycle_ms = cycle_ms;
        guard.last_compute_only_ms = compute_only_ms;
    }

    pub fn telemetry(&self, now_ms: i64) -> (usize, u64, Option<String>, f64, f64) {
        let guard = self.inner.lock();
        let fresh = guard
            .packets
            .values()
            .filter(|p| p.is_fresh(now_ms, MAX_MESO_STALENESS_MS))
            .count();
        (
            fresh,
            guard.cycles_completed,
            guard.last_cycle_utc.clone(),
            guard.last_cycle_ms,
            guard.last_compute_only_ms,
        )
    }

    /// Returns `(fresh_v25_count, active_in_snapshot, inactive_in_snapshot, t_barrier_ms)`.
    pub fn v25_telemetry(&self, now_ms: i64) -> (usize, usize, usize, Option<i64>) {
        let guard = self.inner.lock();
        let Some(snap) = &guard.v25_snapshot else {
            return (0, 0, 0, None);
        };
        let now_sec = (now_ms as f64) / 1000.0;
        let fresh = snap
            .packets
            .values()
            .filter(|p| is_valid_meso_v25_step_packet(Some(p.as_ref()), now_sec, MAX_MESO_PACKET_AGE_SEC))
            .count();
        (
            fresh,
            snap.active_symbols,
            snap.inactive_symbols,
            Some(snap.t_barrier_ms),
        )
    }
}

// ---------------------------------------------------------------------------
// Summary Vectors, Thresholds, & LC16 Builders
// ---------------------------------------------------------------------------

#[inline]
pub fn directional_risk_from_packets(
    p_liq50_1h: &[f32; 2],
    p_tox: &[f32; 2],
    side: f64,
) -> (f64, f64) {
    if side > 0.0 {
        (f64::from(p_liq50_1h[0]), f64::from(p_tox[1]))
    } else {
        (f64::from(p_liq50_1h[1]), f64::from(p_tox[0]))
    }
}

#[inline]
pub fn compute_meso_z_edge_scalar(z_edge_h: &[f32; 4], edge_mode: &str) -> f64 {
    match edge_mode {
        "180m_pure" => f64::from(z_edge_h[3]),
        _ => 0.35 * f64::from(z_edge_h[2]) + 0.65 * f64::from(z_edge_h[3]),
    }
}

pub fn build_meso8_summary_vector(
    z_edge_h: &[f32; 4],
    sigma_h: &[f32; 4],
    p_liq50_1h: &[f32; 2],
    p_tox: &[f32; 2],
    side: f64,
) -> [f32; MESO_SUMMARY_8_DIM] {
    let sd = if side >= 0.0 { 1.0 } else { -1.0 };
    let ze2 = f64::from(z_edge_h[2]);
    let ze3 = f64::from(z_edge_h[3]);
    let sg2 = f64::from(sigma_h[2]).max(5.0);
    let sg3 = f64::from(sigma_h[3]).max(5.0);
    let (p_liq_dir, p_tox_dir) = directional_risk_from_packets(p_liq50_1h, p_tox, sd);
    [
        (ze2 * 10.0).clamp(-4.0, 4.0) as f32,
        (ze3 * 10.0).clamp(-4.0, 4.0) as f32,
        (sd * ze2 * 10.0).clamp(-4.0, 4.0) as f32,
        (sd * ze3 * 10.0).clamp(-4.0, 4.0) as f32,
        (sg2 / 50.0).ln().clamp(-3.0, 3.0) as f32,
        (sg3 / 90.0).ln().clamp(-3.0, 3.0) as f32,
        (p_liq_dir / 0.15).clamp(0.0, 4.0) as f32,
        (p_tox_dir / 0.30).clamp(0.0, 4.0) as f32,
    ]
}

pub fn compute_physical_sl_roe_cap_pct(atr15_bps: f64, sl_cap_mode: &str) -> Option<f64> {
    match sl_cap_mode {
        "arena_100x_only" => None,
        "phys_2atr_cap" => {
            let eff_atr = atr15_bps.clamp(10.0, 100.0);
            let sl_bps = (2.0 * eff_atr).min(SL_HARD_CAP_MAX_BPS);
            Some(-sl_bps)
        }
        _ => None,
    }
}

pub fn resolve_trade_exit_thresholds_bps(
    atr15_bps_0: f64,
    rt_fee_bp: f64,
    cfg: &HighRRTrailingConfig,
) -> (f64, f64, f64, f64) {
    let eff_atr = atr15_bps_0.clamp(10.0, 100.0);
    let phys_cap_bps = (2.0 * eff_atr).min(SL_HARD_CAP_MAX_BPS);
    let (raw_sl, raw_act, raw_trail) = if cfg.scale_mode == "atr_scale" {
        (
            cfg.sl_param * eff_atr,
            cfg.act_param * eff_atr,
            cfg.trail_param * eff_atr,
        )
    } else {
        (cfg.sl_param, cfg.act_param, cfg.trail_param)
    };
    let sl_bps = raw_sl.max(rt_fee_bp + 3.0).min(phys_cap_bps);
    let act_bps = raw_act.max(cfg.be_floor_bp + 4.0).max(rt_fee_bp + 5.0);
    let trail_dist_bps = raw_trail.max(3.0);
    (eff_atr, sl_bps, act_bps, trail_dist_bps)
}

#[allow(clippy::too_many_arguments)]
pub fn build_live_arm2_lc16(
    side_int: i32,
    u_roe_100x_pct: f64,
    mfe_roe_100x_pct: f64,
    mae_roe_100x_pct: f64,
    remaining_sec: f64,
    hold_elapsed_sec: f64,
    stacks: usize,
    fee_bp: f64,
    fee_group: &str,
    curr_spread_bp: f64,
    entry_spread_bp: f64,
    t_max_sec: f64,
) -> [f32; LC16_DIM] {
    let side_val = if side_int >= 0 { 1.0 } else { -1.0 };
    let u_roe = (u_roe_100x_pct / 100.0).clamp(-1.2, 2.0);
    let mfe_roe = (0.0f64.max(mfe_roe_100x_pct).max(u_roe_100x_pct) / 100.0).clamp(0.0, 2.0);
    let mae_roe = (0.0f64.min(mae_roe_100x_pct).min(u_roe_100x_pct) / 100.0).clamp(-1.2, 0.0);
    let mfe_dd = (mfe_roe - u_roe).max(0.0).clamp(0.0, 2.0);
    let rem_frac = (remaining_sec / t_max_sec.max(1.0)).clamp(0.0, 1.0);
    let stk_norm = ((stacks.max(1) as f64) / 5.0).clamp(0.2, 1.0);
    let rt_fee_norm = ((2.0 * fee_bp) / 4.0).clamp(0.0, 2.5);
    let curr_sp_norm = (curr_spread_bp / 5.0).clamp(0.0, 2.5);
    let entry_sp_norm = (entry_spread_bp / 5.0).clamp(0.0, 2.5);
    let grp = fee_group.trim().to_ascii_uppercase();
    let is_a = if grp == "A" { 1.0 } else { 0.0 };
    let is_b = if grp == "B" { 1.0 } else { 0.0 };
    let is_c = if grp == "C" { 1.0 } else { 0.0 };
    let elapsed_frac = (hold_elapsed_sec / t_max_sec.max(1.0)).clamp(0.0, 2.0);
    let post_120s_decay = ((hold_elapsed_sec - 110.0).max(0.0) / 70.0).clamp(0.0, 1.5);
    let net_roe_after_fee = (u_roe - (fee_bp / 100.0)).clamp(-1.2, 2.0);
    [
        side_val as f32,
        u_roe as f32,
        mfe_roe as f32,
        mae_roe as f32,
        mfe_dd as f32,
        rem_frac as f32,
        stk_norm as f32,
        rt_fee_norm as f32,
        curr_sp_norm as f32,
        entry_sp_norm as f32,
        is_a as f32,
        is_b as f32,
        is_c as f32,
        elapsed_frac as f32,
        post_120s_decay as f32,
        net_roe_after_fee as f32,
    ]
}

// ---------------------------------------------------------------------------
// Group A (12 Crypto Majors) Cross-Symbol max_concurrent = 3 Coordinator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GroupACandidate {
    pub base_sym: String,
    pub aligned_z: f64,
    pub micro_edge: f64,
}

#[derive(Debug)]
struct GroupACoordInner {
    active_holders: HashSet<String>,
    pending_holders: HashMap<String, f64>,
    busy_until_sec: i64,
    peak_concurrent: usize,
    same_sec_intents: HashMap<String, (i64, f64, f64)>,
}

#[derive(Debug, Clone)]
pub struct GroupAConcurrencyCoordinator {
    pub max_concurrent: usize,
    inner: Arc<Mutex<GroupACoordInner>>,
}

impl Default for GroupAConcurrencyCoordinator {
    fn default() -> Self {
        Self::new(GROUP_A_MAX_CONCURRENT)
    }
}

impl GroupAConcurrencyCoordinator {
    pub const PENDING_TTL_SEC: f64 = 3.0;

    pub fn new(max_concurrent: usize) -> Self {
        Self {
            max_concurrent: max_concurrent.max(1),
            inner: Arc::new(Mutex::new(GroupACoordInner {
                active_holders: HashSet::new(),
                pending_holders: HashMap::new(),
                busy_until_sec: -1,
                peak_concurrent: 0,
                same_sec_intents: HashMap::new(),
            })),
        }
    }

    fn prune_expired(guard: &mut GroupACoordInner, now_mono: f64) {
        guard.pending_holders.retain(|sym, ts_m| {
            !guard.active_holders.contains(sym) && (now_mono - *ts_m) <= Self::PENDING_TTL_SEC
        });
    }

    fn occupied_set(guard: &mut GroupACoordInner, now_mono: Option<f64>) -> HashSet<String> {
        if let Some(nm) = now_mono {
            Self::prune_expired(guard, nm);
        }
        let mut set = guard.active_holders.clone();
        for k in guard.pending_holders.keys() {
            set.insert(k.clone());
        }
        set
    }

    fn cmp_rank(a: (f64, f64, &str), b: (f64, f64, &str)) -> std::cmp::Ordering {
        (-a.0)
            .total_cmp(&(-b.0))
            .then_with(|| (-a.1).total_cmp(&(-b.1)))
            .then_with(|| a.2.cmp(b.2))
    }

    pub fn current_open_count(&self, now_mono: Option<f64>) -> usize {
        let mut guard = self.inner.lock();
        Self::occupied_set(&mut guard, now_mono).len()
    }

    pub fn active_symbols(&self, now_mono: Option<f64>) -> Vec<String> {
        let mut guard = self.inner.lock();
        let mut list: Vec<String> = Self::occupied_set(&mut guard, now_mono).into_iter().collect();
        list.sort();
        list
    }

    pub fn active_symbol(&self, now_mono: Option<f64>) -> Option<String> {
        self.active_symbols(now_mono).into_iter().next()
    }

    pub fn peak_concurrent(&self) -> usize {
        self.inner.lock().peak_concurrent
    }

    pub fn register_candidate_intent(
        &self,
        base_sym: &str,
        bar_sec: i64,
        aligned_z: f64,
        micro_edge: f64,
    ) {
        if !is_group_a(base_sym) {
            return;
        }
        self.inner
            .lock()
            .same_sec_intents
            .insert(base_sym.to_string(), (bar_sec, aligned_z, micro_edge));
    }

    pub fn clear_candidate_intent(&self, base_sym: &str) {
        if !is_group_a(base_sym) {
            return;
        }
        self.inner.lock().same_sec_intents.remove(base_sym);
    }

    pub fn select_simultaneous_winner(
        &self,
        candidates: &[GroupACandidate],
        bar_sec: i64,
        now_mono: f64,
    ) -> (Option<String>, HashMap<String, String>) {
        let mut decisions = HashMap::new();
        let mut grp_a: Vec<&GroupACandidate> = candidates
            .iter()
            .filter(|c| is_group_a(&c.base_sym))
            .collect();
        if grp_a.is_empty() {
            return (None, decisions);
        }
        grp_a.sort_by(|a, b| {
            Self::cmp_rank(
                (a.aligned_z, a.micro_edge, a.base_sym.as_str()),
                (b.aligned_z, b.micro_edge, b.base_sym.as_str()),
            )
        });
        let mut guard = self.inner.lock();
        let occupied = Self::occupied_set(&mut guard, Some(now_mono));
        let mut slots = self.max_concurrent.saturating_sub(occupied.len());
        if bar_sec <= guard.busy_until_sec {
            slots = 0;
        }
        let mut winners = Vec::new();
        for cand in grp_a {
            if winners.len() < slots && !occupied.contains(&cand.base_sym) {
                guard.pending_holders.insert(cand.base_sym.clone(), now_mono);
                winners.push(cand.base_sym.clone());
                decisions.insert(
                    cand.base_sym.clone(),
                    "PASS:GROUP_A_SLOT_ACQUIRED".to_string(),
                );
            } else {
                decisions.insert(
                    cand.base_sym.clone(),
                    format!("SKIP:GROUP_A_MAX{}_BUSY", self.max_concurrent),
                );
            }
        }
        if let Some(first) = winners.first().cloned() {
            let occ_now = guard.active_holders.len()
                + guard
                    .pending_holders
                    .keys()
                    .filter(|k| !guard.active_holders.contains(*k))
                    .count();
            guard.peak_concurrent = guard.peak_concurrent.max(occ_now);
            (Some(first), decisions)
        } else {
            (None, decisions)
        }
    }

    pub fn try_acquire(
        &self,
        base_sym: &str,
        bar_sec: i64,
        aligned_z: f64,
        micro_edge: f64,
        now_mono: f64,
    ) -> (bool, String) {
        if !is_group_a(base_sym) {
            return (true, "PASS:NON_GROUP_A".to_string());
        }
        let mut guard = self.inner.lock();
        let occupied = Self::occupied_set(&mut guard, Some(now_mono));
        if occupied.contains(base_sym) {
            return (true, "PASS:GROUP_A_ALREADY_HOLDER".to_string());
        }
        if occupied.len() >= self.max_concurrent {
            let mut holders: Vec<&str> = occupied.iter().map(String::as_str).collect();
            holders.sort_unstable();
            return (
                false,
                format!(
                    "SKIP:GROUP_A_MAX{}_BUSY(holder={})",
                    self.max_concurrent,
                    holders.join(",")
                ),
            );
        }
        if bar_sec <= guard.busy_until_sec {
            return (
                false,
                format!(
                    "SKIP:GROUP_A_MAX{}_BUSY(boundary_sec={})",
                    self.max_concurrent, guard.busy_until_sec
                ),
            );
        }

        let mut superior: Vec<String> = guard
            .same_sec_intents
            .iter()
            .filter_map(|(other_sym, &(o_sec, o_z, o_m))| {
                if other_sym != base_sym
                    && !occupied.contains(other_sym)
                    && o_sec == bar_sec
                    && Self::cmp_rank(
                        (o_z, o_m, other_sym.as_str()),
                        (aligned_z, micro_edge, base_sym),
                    ) == std::cmp::Ordering::Less
                {
                    Some(other_sym.clone())
                } else {
                    None
                }
            })
            .collect();
        if occupied.len() + superior.len() >= self.max_concurrent && !superior.is_empty() {
            superior.sort();
            return (
                false,
                format!(
                    "SKIP:GROUP_A_MAX{}_TIEBREAK_YIELD(to={})",
                    self.max_concurrent, superior[0]
                ),
            );
        }

        guard
            .pending_holders
            .insert(base_sym.to_string(), now_mono);
        let occ_now = guard.active_holders.len()
            + guard
                .pending_holders
                .keys()
                .filter(|k| !guard.active_holders.contains(*k))
                .count();
        guard.peak_concurrent = guard.peak_concurrent.max(occ_now);
        (true, "PASS:GROUP_A_SLOT_ACQUIRED".to_string())
    }

    pub fn sync_observation(&self, base_sym: &str, is_open: bool, bar_sec: i64, now_mono: f64) {
        if !is_group_a(base_sym) {
            return;
        }
        let mut guard = self.inner.lock();
        Self::prune_expired(&mut guard, now_mono);
        if is_open {
            guard.active_holders.insert(base_sym.to_string());
            guard.pending_holders.remove(base_sym);
            let occ_now = guard.active_holders.len()
                + guard
                    .pending_holders
                    .keys()
                    .filter(|k| !guard.active_holders.contains(*k))
                    .count();
            guard.peak_concurrent = guard
                .peak_concurrent
                .max(occ_now.min(self.max_concurrent));
        } else {
            let was_present = guard.active_holders.remove(base_sym)
                | guard.pending_holders.remove(base_sym).is_some();
            if was_present {
                guard.busy_until_sec = guard.busy_until_sec.max(bar_sec);
            }
        }
    }

    pub fn release_on_exit(&self, base_sym: &str, exit_sec: i64) {
        if !is_group_a(base_sym) {
            return;
        }
        let mut guard = self.inner.lock();
        let was_held = guard.active_holders.remove(base_sym)
            | guard.pending_holders.remove(base_sym).is_some();
        if was_held {
            guard.busy_until_sec = guard.busy_until_sec.max(exit_sec);
        }
        guard.same_sec_intents.remove(base_sym);
    }

    pub fn rollback_rejected_open(&self, base_sym: &str) {
        if !is_group_a(base_sym) {
            return;
        }
        let mut guard = self.inner.lock();
        guard.pending_holders.remove(base_sym);
        guard.same_sec_intents.remove(base_sym);
    }
}

// ---------------------------------------------------------------------------
// Group C RWA Closed-Market / Thin-Book Liquidity Filter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct RwaLiquidityDiag {
    pub spread_bps: Option<f64>,
    pub last_trade_idle_sec: Option<f64>,
    pub last_quote_age_sec: Option<f64>,
    pub active_bars: usize,
    pub window_bars: usize,
}

pub fn evaluate_group_c_liquidity_filter(bars: &[LiveBar1s]) -> (bool, String, RwaLiquidityDiag) {
    let mut diag = RwaLiquidityDiag::default();
    let Some(last) = bars.last() else {
        return (false, "BLOCK:RWA_NO_BARS".to_string(), diag);
    };
    let bid = last.bid.unwrap_or(0.0);
    let ask = last.ask.unwrap_or(0.0);
    if bid <= 0.0 || ask < bid || ask <= 0.0 {
        return (false, "BLOCK:RWA_BBO_MISSING".to_string(), diag);
    }
    let mid = 0.5 * (bid + ask);
    let spread_bps = (ask - bid) / mid.max(1e-9) * 1e4;
    diag.spread_bps = Some((spread_bps * 1000.0).round() / 1000.0);
    if spread_bps > GROUP_C_MAX_SPREAD_BPS {
        return (
            false,
            format!("BLOCK:RWA_WIDE_SPREAD({spread_bps:.2}bp>{GROUP_C_MAX_SPREAD_BPS:.1}bp)"),
            diag,
        );
    }

    let win_len = bars.len().min(GROUP_C_ACTIVITY_WINDOW_BARS.max(1));
    let base_idx = bars.len() - win_len;
    let window = &bars[base_idx..];
    diag.window_bars = window.len();

    let mut active_bars = 0usize;
    let mut total_volume = 0.0f64;
    let mut last_trade_idle: Option<f64> = None;
    let mut last_quote_age: Option<f64> = None;

    for j in (0..window.len()).rev() {
        let b = &window[j];
        let age_sec = (window.len() - 1 - j) as f64;
        let vol = if b.volume.is_finite() && b.volume > 0.0 {
            b.volume
        } else {
            0.0
        };
        if vol > 0.0 {
            active_bars += 1;
            total_volume += vol;
            if last_trade_idle.is_none() {
                last_trade_idle = Some(age_sec);
            }
        }
        if last_quote_age.is_none() {
            if let (Some(cb), Some(ca)) = (b.bid, b.ask) {
                let prev = if j > 0 {
                    Some(&window[j - 1])
                } else if base_idx > 0 {
                    Some(&bars[base_idx - 1])
                } else {
                    None
                };
                if let Some(p) = prev {
                    if let (Some(pb), Some(pa)) = (p.bid, p.ask) {
                        if pb > 0.0
                            && pa >= pb
                            && cb > 0.0
                            && ca >= cb
                            && ((cb - pb).abs() > 1e-12 || (ca - pa).abs() > 1e-12)
                        {
                            last_quote_age = Some(age_sec);
                        }
                    }
                }
            }
        }
    }

    diag.active_bars = active_bars;
    diag.last_trade_idle_sec = last_trade_idle;
    diag.last_quote_age_sec = last_quote_age;

    if active_bars < GROUP_C_MIN_ACTIVE_BARS || total_volume <= 0.0 {
        return (
            false,
            format!(
                "BLOCK:RWA_INACTIVE_MARKET(active_bars={active_bars}<{GROUP_C_MIN_ACTIVE_BARS})"
            ),
            diag,
        );
    }
    let Some(idle) = last_trade_idle else {
        return (
            false,
            format!(
                "BLOCK:RWA_NO_RECENT_TRADES(idle=inf>{GROUP_C_MAX_LAST_TRADE_IDLE_SEC:.0}s)"
            ),
            diag,
        );
    };
    if idle > GROUP_C_MAX_LAST_TRADE_IDLE_SEC {
        return (
            false,
            format!(
                "BLOCK:RWA_NO_RECENT_TRADES(idle={idle:.1}s>{GROUP_C_MAX_LAST_TRADE_IDLE_SEC:.0}s)"
            ),
            diag,
        );
    }

    let bbo_age = match (last_trade_idle, last_quote_age) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    match bbo_age {
        Some(age) if age <= GROUP_C_MAX_BBO_AGE_SEC => (
            true,
            format!("PASS:RWA_LIQUID(active={active_bars},sp={spread_bps:.2}bp,idle={idle:.1}s)"),
            diag,
        ),
        Some(age) => (
            false,
            format!("BLOCK:RWA_STALE_BBO(age={age:.1}s>{GROUP_C_MAX_BBO_AGE_SEC:.0}s)"),
            diag,
        ),
        None => (
            false,
            format!("BLOCK:RWA_STALE_BBO(age=inf>{GROUP_C_MAX_BBO_AGE_SEC:.0}s)"),
            diag,
        ),
    }
}

// ---------------------------------------------------------------------------
// Dual-Track Entry Gate Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EntryGateDiag {
    pub meso_age_sec: Option<f64>,
    pub z_edge_60m: Option<f64>,
    pub z_edge_180m: Option<f64>,
    pub z_edge_blend: Option<f64>,
    pub sigma_60m_bps: Option<f64>,
    pub sigma_180m_bps: Option<f64>,
    pub p_liq50_1h_dir: Option<f64>,
    pub p_tox_dir: Option<f64>,
    pub atr15_bps: Option<f64>,
    pub ridge_v_usdt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_whipsaw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mae_q80_15m_bps: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_dual_track_entry_gate(
    track: StrategyTrack,
    side0: i32,
    bid0: f64,
    ask0: f64,
    probs0: &[f32; 3],
    h2_0: &[f32; H2_PENULT_DIM],
    fee_bp: f64,
    meso_pkt: Option<&MesoLivePacket>,
    now_ms: i64,
    bundle: &ShadowBundle,
    max_staleness_ms: i64,
) -> (bool, String, f64, EntryGateDiag) {
    let mut diag = EntryGateDiag::default();
    let Some(mpkt) = meso_pkt else {
        return (false, "BLOCK:MESO_MISSING".to_string(), -1e9, diag);
    };

    let age_ms = mpkt.age_ms(now_ms);
    diag.meso_age_sec = Some(((age_ms as f64) / 1000.0 * 1000.0).round() / 1000.0);
    if age_ms < 0 {
        return (
            false,
            "BLOCK:MESO_FUTURE_CAUSAL_GUARD".to_string(),
            -1e9,
            diag,
        );
    }

    let (p_liq_dir, p_tox_dir) =
        directional_risk_from_packets(&mpkt.p_liq50_1h, &mpkt.p_tox, f64::from(side0));
    let z_blend = compute_meso_z_edge_scalar(&mpkt.z_edge_h, "60m_180m_blend");
    let aligned_z = f64::from(side0) * z_blend;

    let mid0 = 0.5 * (bid0 + ask0);
    let sp0 = if bid0 > 0.0 && ask0 >= bid0 {
        (ask0 - bid0) / mid0.max(1e-9) * 1e4
    } else {
        0.0
    };
    let meso8_0 = build_meso8_summary_vector(
        &mpkt.z_edge_h,
        &mpkt.sigma_h,
        &mpkt.p_liq50_1h,
        &mpkt.p_tox,
        f64::from(side0),
    );
    let ridge_v = bundle
        .ridge_scorer
        .predict_one(h2_0, side0, probs0, fee_bp, sp0, &meso8_0);

    diag.z_edge_60m = Some(f64::from(mpkt.z_edge_h[2]));
    diag.z_edge_180m = Some(f64::from(mpkt.z_edge_h[3]));
    diag.z_edge_blend = Some(z_blend);
    diag.sigma_60m_bps = Some(f64::from(mpkt.sigma_h[2]));
    diag.sigma_180m_bps = Some(f64::from(mpkt.sigma_h[3]));
    diag.p_liq50_1h_dir = Some(p_liq_dir);
    diag.p_tox_dir = Some(p_tox_dir);
    diag.atr15_bps = Some(mpkt.atr15_bps);
    diag.ridge_v_usdt = Some(ridge_v);

    if age_ms > max_staleness_ms {
        return (
            false,
            format!("BLOCK:MESO_STALE_GT_10M({:.0}s)", (age_ms as f64) / 1000.0),
            aligned_z,
            diag,
        );
    }

    match track {
        StrategyTrack::Arm5HighRr => {
            let c5 = &bundle.high_rr_cfg;
            if p_liq_dir > c5.tau_liq {
                return (
                    false,
                    format!("BLOCK:LIQ50({p_liq_dir:.3}>{:.2})", c5.tau_liq),
                    aligned_z,
                    diag,
                );
            }
            if p_tox_dir > c5.tau_tox {
                return (
                    false,
                    format!("BLOCK:TOX({p_tox_dir:.3}>{:.2})", c5.tau_tox),
                    aligned_z,
                    diag,
                );
            }
            if aligned_z < c5.z_min {
                return (
                    false,
                    format!("BLOCK:ALIGN({aligned_z:+.4}<{:+.3})", c5.z_min),
                    aligned_z,
                    diag,
                );
            }
            if let Some(rtau) = c5.ridge_tau {
                if ridge_v < rtau {
                    return (
                        false,
                        format!("BLOCK:RIDGE({ridge_v:+.4}<{rtau:+.2})"),
                        aligned_z,
                        diag,
                    );
                }
            }
            (
                true,
                format!("PASS:ARM5_HIGH_RR(align={aligned_z:+.4},v={ridge_v:+.3})"),
                aligned_z,
                diag,
            )
        }
        StrategyTrack::Arm2HardMode2 | StrategyTrack::ArmS3ExitV25 => {
            let g2 = &bundle.arm2_gate_cfg;
            if p_liq_dir > g2.tau_liq {
                return (
                    false,
                    format!("BLOCK:LIQ50({p_liq_dir:.3}>{:.2})", g2.tau_liq),
                    aligned_z,
                    diag,
                );
            }
            if p_tox_dir > g2.tau_tox {
                return (
                    false,
                    format!("BLOCK:TOX({p_tox_dir:.3}>{:.2})", g2.tau_tox),
                    aligned_z,
                    diag,
                );
            }
            if aligned_z < g2.tau_align {
                return (
                    false,
                    format!("BLOCK:ALIGN({aligned_z:+.4}<{:+.3})", g2.tau_align),
                    aligned_z,
                    diag,
                );
            }
            if ridge_v < bundle.ridge_scorer.tau_v_usdt {
                return (
                    false,
                    format!(
                        "BLOCK:RIDGE({ridge_v:+.4}<{:+.2})",
                        bundle.ridge_scorer.tau_v_usdt
                    ),
                    aligned_z,
                    diag,
                );
            }
            (
                true,
                format!("PASS:ARM2_HARD_MODE2(align={aligned_z:+.4},v={ridge_v:+.3})"),
                aligned_z,
                diag,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Symbol Strategy State Machine (`MESOMICRO-V2-<SYM>`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ActionDecision {
    pub action: String,
    pub confidence: f64,
    pub reason: String,
    pub max_slippage_bps: f64,
}

impl ActionDecision {
    pub fn new(action: impl Into<String>, confidence: f64, reason: impl Into<String>) -> Self {
        let r = reason.into();
        let truncated: String = r.chars().take(110).collect();
        Self {
            action: action.into(),
            confidence,
            reason: truncated,
            max_slippage_bps: 12.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TickInput<'a> {
    pub round_id: &'a str,
    pub round_number: u32,
    pub symbol: &'a str,
    pub status: &'a str, // "RUNNING" | "WIN" | "LOSS"
    pub side: &'a str,   // "FLAT" | "LONG" | "SHORT"
    pub stacks: usize,
    pub mark_price: f64,
    pub effective_leverage: u32,
    pub taker_fee_rate: f64,
    pub remaining_seconds: f64,
    pub trailing_lock_armed: bool,
    pub lock_skill_ready: bool,
    pub net_pnl: Option<f64>,
    pub roe_pct: f64,
    pub vol_15s_bps: f64,
    pub is_compression_override: Option<bool>,
    pub seconds_since_last_close: f64,
    pub entry_event_epoch: Option<f64>,
    pub entry_price: Option<f64>,
    pub bars: &'a [LiveBar1s],
}

impl<'a> TickInput<'a> {
    #[inline]
    pub fn close_fee_roe_pct(&self) -> f64 {
        f64::from(self.effective_leverage.max(1)) * self.taker_fee_rate * 100.0
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DualTrackPositionState {
    pub track: StrategyTrack,
    pub side: String,
    pub side_int: i32,
    pub round_id: String,
    pub entry_mono: f64,
    pub entry_wall_sec: i64,
    pub entry_spread_bps: f64,
    pub entry_atr15_bps: f64,
    pub entry_z_meso: Option<f64>,
    pub entry_ridge_v: Option<f64>,
    pub entry_diag: EntryGateDiag,
    pub stacks: usize,
    pub max_stacks: usize,
    pub hold_elapsed_sec: f64,
    pub sl_bps: f64,
    pub act_bps: f64,
    pub trail_dist_bps: f64,
    pub be_floor_bp: f64,
    pub stall_sec: i64,
    pub stall_loss_bp: f64,
    pub stall_mfe_cap_bp: f64,
    pub max_hold_sec: i64,
    pub trail_armed: bool,
    pub stop_floor_bp: f64,
    pub hwm_pos_net_bp: f64,
    pub raw_peak_net_bp: f64,
    pub mae_pos_net_bp: f64,
    pub last_pos_net_bp: f64,
    pub hard_sl_roe_100x_pct: Option<f64>,
    pub mfe_roe_100x: f64,
    pub mae_roe_100x: f64,
    pub last_q_eval_bar_ts: String,
    pub last_q_values: Vec<f32>,
}

#[derive(Debug, Clone)]
struct V5ClosePendingState {
    side: String,
    round_id: String,
    end_reason: String,
    detail: String,
    trade_ret_bp: f64,
    last_sent_mono: f64,
    failed_ack: bool,
    attempts: u32,
}

pub struct MesoMicroV2Strategy {
    pub symbol: String,
    pub base_sym: String,
    pub actor_name: String,
    pub track: StrategyTrack,
    pub fee_group: &'static str,
    pub fee_bp: f64,
    pub rt_fee_bp: f64,

    pub bundle: Arc<ShadowBundle>,
    pub v5_bundle: Option<Arc<V25Bundle>>,
    pub meso_store: MesoStateStore,
    pub group_a_coord: GroupAConcurrencyCoordinator,
    pub min_warmup_bars: usize,

    pub p_th: f64,
    pub margin: f64,
    pub directional_bias: String,
    pub max_vol_bps: f64,
    pub auto_next_round: bool,
    pub policy_version: u32,
    min_policy_version: u32,

    pub subsec_extremes: HashMap<String, (f64, f64)>,
    cached_eval_key: Option<(usize, String)>,
    cached_micro_ev: Option<Micro1HzEval>,

    pub last_p_hold: f64,
    pub last_p_long: f64,
    pub last_p_short: f64,
    pub last_probs: [f32; 3],
    pub last_logits: [f32; 3],
    pub last_bbo_live: bool,
    pub last_spread_bps: f64,
    pub last_z_meso: Option<f64>,
    pub last_ridge_v: Option<f64>,
    pub last_p_whipsaw: Option<f64>,
    pub last_v5_safe_mode: bool,
    pub last_v5_arena_rem_sec: Option<f64>,
    pub last_meso_fresh: bool,
    pub last_meso_age_sec: Option<f64>,
    pub last_infer_ms: f64,
    pub last_infer_us: f64,
    pub last_gate_reason: String,
    pub last_liquidity_reason: String,

    pub position_state: Option<DualTrackPositionState>,
    v5_stepper: Option<UnifiedV25PositionStepper>,
    v5_entry_px_calibrated: bool,
    v5_close_pending: Option<V5ClosePendingState>,
    pub cooldown_until_wall: f64,
    pub same_dir_cooldown_until_wall: HashMap<String, f64>,
    pending_open_side: Option<String>,
    pending_open_since_mono: Option<f64>,

    last_exit_tag: Option<String>,
    last_exit_reason: String,
    last_exit_action: String,
    last_exit_side: String,
    last_exit_round_id: String,
    last_exit_mono: f64,
}

impl MesoMicroV2Strategy {
    pub fn new(
        symbol: &str,
        bundle: Arc<ShadowBundle>,
        meso_store: MesoStateStore,
        group_a_coord: GroupAConcurrencyCoordinator,
        min_warmup_bars: usize,
    ) -> Result<Self, String> {
        let norm = normalize_sniped_pair(symbol);
        let base_sym = base_sym_from_pair(&norm);
        let track = resolve_symbol_track(&norm)?;
        let (fee_group, fee_bp) = resolve_fee_group_and_bp(&base_sym);
        let p_th = bundle.micro_model.p_th_base;
        let margin = bundle.micro_model.margin_base;
        let mut cd_map = HashMap::new();
        cd_map.insert("LONG".to_string(), 0.0);
        cd_map.insert("SHORT".to_string(), 0.0);

        Ok(Self {
            actor_name: format!("{ACTOR_PREFIX}-{base_sym}"),
            symbol: norm,
            base_sym,
            track,
            fee_group,
            fee_bp,
            rt_fee_bp: 2.0 * fee_bp,
            bundle,
            v5_bundle: None,
            meso_store,
            group_a_coord,
            min_warmup_bars: min_warmup_bars.max(65),
            p_th,
            margin,
            directional_bias: "BOTH".to_string(),
            max_vol_bps: MAX_VOL_15S_BPS,
            auto_next_round: true,
            policy_version: CLIENT_POLICY_VERSION,
            min_policy_version: CLIENT_POLICY_VERSION,
            subsec_extremes: HashMap::new(),
            cached_eval_key: None,
            cached_micro_ev: None,
            last_p_hold: 0.0,
            last_p_long: 0.0,
            last_p_short: 0.0,
            last_probs: [0.0; 3],
            last_logits: [0.0; 3],
            last_bbo_live: false,
            last_spread_bps: 0.0,
            last_z_meso: None,
            last_ridge_v: None,
            last_p_whipsaw: None,
            last_v5_safe_mode: false,
            last_v5_arena_rem_sec: None,
            last_meso_fresh: false,
            last_meso_age_sec: None,
            last_infer_ms: 0.0,
            last_infer_us: 0.0,
            last_gate_reason: "INIT".to_string(),
            last_liquidity_reason: "INIT".to_string(),
            position_state: None,
            v5_stepper: None,
            v5_entry_px_calibrated: false,
            v5_close_pending: None,
            cooldown_until_wall: 0.0,
            same_dir_cooldown_until_wall: cd_map,
            pending_open_side: None,
            pending_open_since_mono: None,
            last_exit_tag: None,
            last_exit_reason: String::new(),
            last_exit_action: String::new(),
            last_exit_side: String::new(),
            last_exit_round_id: String::new(),
            last_exit_mono: 0.0,
        })
    }

    /// Construct a `policy_version = 5` (`MesoFM v2.5` + `Arm_S3_Exit`) strategy instance.
    /// Uses the frozen `V25Bundle` (`MesoV25LifecycleQSocket` + `p_whipsaw_entry_max = 0.124354`)
    /// with local virtual 60s shot-clock & proactive `max_hold_sec = 1800` enforcement.
    pub fn new_v5(
        symbol: &str,
        bundle: Arc<ShadowBundle>,
        v5_bundle: Arc<V25Bundle>,
        meso_store: MesoStateStore,
        group_a_coord: GroupAConcurrencyCoordinator,
        min_warmup_bars: usize,
    ) -> Result<Self, String> {
        let mut strat = Self::new(symbol, bundle, meso_store, group_a_coord, min_warmup_bars)?;
        strat.track = StrategyTrack::ArmS3ExitV25;
        strat.policy_version = CLIENT_POLICY_VERSION_V5;
        strat.min_policy_version = CLIENT_POLICY_VERSION_V5;
        strat.v5_bundle = Some(v5_bundle);
        Ok(strat)
    }

    pub fn is_v5(&self) -> bool {
        self.v5_bundle.is_some()
    }

    pub fn v5_entry_px(&self) -> Option<f64> {
        self.v5_stepper.as_ref().map(|s| s.entry_px)
    }

    pub fn is_v5_entry_px_calibrated(&self) -> bool {
        self.v5_entry_px_calibrated
    }

    pub fn has_v5_close_pending(&self) -> bool {
        self.v5_close_pending.is_some()
    }

    pub fn pending_open_side(&self) -> Option<&str> {
        self.pending_open_side.as_deref()
    }

    fn rollback_unconfirmed_open(&mut self) {
        self.pending_open_side = None;
        self.pending_open_since_mono = None;
        self.position_state = None;
        self.v5_stepper = None;
        self.v5_entry_px_calibrated = false;
        self.v5_close_pending = None;
        self.last_v5_safe_mode = false;
        self.last_v5_arena_rem_sec = None;
        self.group_a_coord.rollback_rejected_open(&self.base_sym);
    }

    pub fn on_policy(&mut self, policy_version: u32, directional_bias: &str, auto_next_round: bool) {
        self.policy_version = self.min_policy_version.max(policy_version);
        self.directional_bias = directional_bias.trim().to_ascii_uppercase();
        self.auto_next_round = auto_next_round;
    }

    pub fn on_act_result(&mut self, ok: bool, action: &str) {
        let act = action.trim().to_ascii_uppercase();
        if !ok {
            if (act == "LONG" || act == "SHORT") && self.pending_open_side.is_some() {
                self.rollback_unconfirmed_open();
            } else if act == "CLOSE" {
                if let Some(cp) = self.v5_close_pending.as_mut() {
                    cp.failed_ack = true;
                }
            }
            return;
        }
        if self.pending_open_side.is_some() && (act == "LONG" || act == "SHORT") {
            self.pending_open_side = None;
            self.pending_open_since_mono = None;
        }
    }

    pub fn compute_hud_indicators(&mut self, bars: &[LiveBar1s], now_wall: f64) -> Vec<(String, f64)> {
        let _ = self.refresh_signal_cache(bars, now_wall);
        let mut out = Vec::with_capacity(3);
        if let Some(zm) = self.last_z_meso.filter(|v| v.is_finite()) {
            out.push(("z_meso".to_string(), (zm * 100_000.0).round() / 100_000.0));
        }
        if let Some(rv) = self.last_ridge_v.filter(|v| v.is_finite()) {
            out.push(("ridge_v".to_string(), (rv * 10_000.0).round() / 10_000.0));
        }
        out.push(("track".to_string(), self.track.hud_code()));
        out
    }

    pub fn refresh_signal_cache(
        &mut self,
        bars: &[LiveBar1s],
        now_wall: f64,
    ) -> Option<Micro1HzEval> {
        let now_ms = (now_wall * 1000.0) as i64;
        let mpkt = self.meso_store.get(&self.base_sym);
        if self.v5_bundle.is_some() {
            let mp25 = self.meso_store.get_v25(&self.base_sym);
            if let Some(p25) = &mp25 {
                let age_ms = now_ms - p25.bar_close_ts_ms;
                self.last_meso_age_sec = Some(((age_ms as f64) / 10.0).round() / 100.0);
                self.last_meso_fresh = is_valid_meso_v25_step_packet(
                    Some(p25.as_ref()),
                    now_wall,
                    MAX_MESO_PACKET_AGE_SEC,
                );
                self.last_p_whipsaw = Some(f64::from(p25.p_whipsaw));
            } else {
                self.last_meso_age_sec = None;
                self.last_meso_fresh = false;
                self.last_p_whipsaw = None;
            }
            self.last_z_meso = mpkt
                .as_ref()
                .map(|p| compute_meso_z_edge_scalar(&p.z_edge_h, "60m_180m_blend"));
        } else if let Some(p) = &mpkt {
            let age_ms = p.age_ms(now_ms);
            self.last_meso_age_sec = Some(((age_ms as f64) / 10.0).round() / 100.0);
            self.last_meso_fresh = p.is_fresh(now_ms, MAX_MESO_STALENESS_MS);
            self.last_z_meso = Some(compute_meso_z_edge_scalar(&p.z_edge_h, "60m_180m_blend"));
        } else {
            self.last_meso_age_sec = None;
            self.last_meso_fresh = false;
            self.last_z_meso = None;
        }

        if bars.len() < 65 {
            self.cached_micro_ev = None;
            self.last_probs = [0.0; 3];
            self.last_logits = [0.0; 3];
            self.last_p_hold = 0.0;
            self.last_p_long = 0.0;
            self.last_p_short = 0.0;
            self.last_ridge_v = None;
            return None;
        }

        let last = &bars[bars.len() - 1];
        let key = (bars.len(), last.timestamp.clone());
        if self.cached_eval_key.as_ref() == Some(&key) {
            if let Some(mut ev) = self.cached_micro_ev.clone() {
                let cur_bid = last.bid.filter(|&v| v > 0.0).unwrap_or(0.0);
                let cur_ask = last
                    .ask
                    .filter(|&v| cur_bid > 0.0 && v >= cur_bid)
                    .unwrap_or(0.0);
                if cur_bid > 0.0 && cur_ask >= cur_bid {
                    ev.telem.bid = cur_bid;
                    ev.telem.ask = cur_ask;
                    ev.telem.spread_bps =
                        (cur_ask - cur_bid) / (0.5 * (cur_bid + cur_ask)).max(1e-9) * 1e4;
                    self.last_bbo_live = true;
                    self.last_spread_bps = ev.telem.spread_bps;
                } else {
                    self.last_bbo_live = false;
                }
                return Some(ev);
            }
        }

        let t0 = std::time::Instant::now();
        let mat = bars_to_matrix(bars, Some(&self.subsec_extremes));
        let ev = self.bundle.micro_model.infer_1hz(&mat);
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        self.last_infer_us = (elapsed_us * 100.0).round() / 100.0;
        self.last_infer_ms = ((elapsed_us / 1000.0) * 10_000.0).round() / 10_000.0;
        self.cached_eval_key = Some(key);
        self.cached_micro_ev = ev.clone();

        let Some(ev) = ev else {
            self.last_ridge_v = None;
            return None;
        };

        self.last_p_hold = f64::from(ev.probs[0]);
        self.last_p_long = f64::from(ev.probs[1]);
        self.last_p_short = f64::from(ev.probs[2]);
        self.last_probs = ev.probs;
        self.last_logits = ev.logits;
        self.last_bbo_live = ev.telem.bid > 0.0 && ev.telem.ask >= ev.telem.bid;
        self.last_spread_bps = ev.telem.spread_bps;

        if let Some(p) = &mpkt {
            let ref_side = if let Some(st) = &self.position_state {
                st.side_int
            } else if self.last_p_long >= self.last_p_short {
                1
            } else {
                -1
            };
            let meso8 = build_meso8_summary_vector(
                &p.z_edge_h,
                &p.sigma_h,
                &p.p_liq50_1h,
                &p.p_tox,
                f64::from(ref_side),
            );
            self.last_ridge_v = Some(self.bundle.ridge_scorer.predict_one(
                &ev.h2_penult,
                ref_side,
                &ev.probs,
                self.fee_bp,
                self.last_spread_bps,
                &meso8,
            ));
        } else {
            self.last_ridge_v = None;
        }
        Some(ev)
    }

    pub fn feature_snapshot_json(&self) -> serde_json::Value {
        serde_json::json!({
            "runtime_engine": RUNTIME_ENGINE_NAME,
            "track": self.track.as_str(),
            "track_hud_code": self.track.hud_code(),
            "p_hold": (self.last_p_hold * 1e6).round() / 1e6,
            "p_long": (self.last_p_long * 1e6).round() / 1e6,
            "p_short": (self.last_p_short * 1e6).round() / 1e6,
            "p_th": (self.p_th * 1e6).round() / 1e6,
            "margin": (self.margin * 1e6).round() / 1e6,
            "bbo_live": self.last_bbo_live,
            "spread_bps": (self.last_spread_bps * 1e3).round() / 1e3,
            "z_meso": self.last_z_meso.map(|v| (v * 1e6).round() / 1e6),
            "ridge_v": self.last_ridge_v.map(|v| (v * 1e6).round() / 1e6),
            "meso_fresh": self.last_meso_fresh,
            "meso_age_sec": self.last_meso_age_sec,
            "gate_reason": self.last_gate_reason,
            "liquidity_reason": self.last_liquidity_reason,
            "policy_version": self.policy_version,
            "position_state": self.position_state,
        })
    }

    pub fn logits_snapshot_json(&self) -> serde_json::Value {
        serde_json::json!({
            "logits": [self.last_logits[0], self.last_logits[1], self.last_logits[2]],
            "probs": [self.last_probs[0], self.last_probs[1], self.last_probs[2]],
            "p_th": (self.p_th * 1e6).round() / 1e6,
            "z_meso": self.last_z_meso.map(|v| (v * 1e6).round() / 1e6),
            "ridge_v": self.last_ridge_v.map(|v| (v * 1e6).round() / 1e6),
            "track": self.track.as_str(),
        })
    }

    pub fn consume_exit_tag(
        &mut self,
        round_id: &str,
        side: &str,
        now_mono: f64,
        max_age: f64,
    ) -> (Option<String>, String, String) {
        let Some(tag) = self.last_exit_tag.clone() else {
            return (None, String::new(), String::new());
        };
        let rid_ok = round_id.is_empty()
            || self.last_exit_round_id.is_empty()
            || round_id == self.last_exit_round_id;
        let side_ok = side == self.last_exit_side;
        let fresh = (now_mono - self.last_exit_mono) <= max_age;
        if !(rid_ok && side_ok && fresh) {
            return (None, String::new(), String::new());
        }
        let act = std::mem::take(&mut self.last_exit_action);
        let reason = std::mem::take(&mut self.last_exit_reason);
        self.last_exit_tag = None;
        self.last_exit_side.clear();
        self.last_exit_round_id.clear();
        self.last_exit_mono = 0.0;
        (Some(tag), act, reason)
    }

    fn arm_same_dir_loss_cooldown(&mut self, side: &str, exit_wall: f64) {
        let s_up = side.trim().to_ascii_uppercase();
        if s_up != "LONG" && s_up != "SHORT" {
            return;
        }
        let next_1m_wall = (((exit_wall.floor() as i64).div_euclid(60) + 1) * 60) as f64;
        let unblock_wall = (exit_wall + LOSS_SAME_DIR_COOLDOWN_SEC).max(next_1m_wall);
        let entry = self
            .same_dir_cooldown_until_wall
            .entry(s_up)
            .or_insert(0.0);
        if unblock_wall > *entry {
            *entry = unblock_wall;
        }
    }

    pub fn close_and_cleanup_local_state(&mut self, exit_wall: f64, ctx: Option<&TickInput<'_>>) {
        let mut eff_wall = exit_wall;
        if let Some(c) = ctx {
            if c.status == "RUNNING" && c.seconds_since_last_close > 0.0 && c.seconds_since_last_close < 3600.0 {
                eff_wall -= c.seconds_since_last_close;
            }
        }
        if let Some(st) = &self.position_state {
            let mut is_loss = st.last_pos_net_bp < 0.0;
            if let Some(c) = ctx {
                if c.status == "LOSS" || c.net_pnl.is_some_and(|p| p < 0.0) {
                    is_loss = true;
                }
            }
            if is_loss {
                let side_copy = st.side.clone();
                self.arm_same_dir_loss_cooldown(&side_copy, eff_wall);
            }
        }
        if self.position_state.is_some()
            || self.v5_stepper.is_some()
            || self.pending_open_side.is_some()
            || self.v5_close_pending.is_some()
        {
            self.position_state = None;
            self.v5_stepper = None;
            self.v5_entry_px_calibrated = false;
            self.v5_close_pending = None;
            self.last_v5_safe_mode = false;
            self.last_v5_arena_rem_sec = None;
            self.pending_open_side = None;
            self.pending_open_since_mono = None;
            self.cooldown_until_wall = eff_wall + COOLDOWN_AFTER_EXIT_SEC;
            self.group_a_coord
                .release_on_exit(&self.base_sym, eff_wall.floor() as i64);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_position_state(
        &mut self,
        ctx: &TickInput<'_>,
        side: &str,
        side_int: i32,
        spread_bps: f64,
        atr15_bps: f64,
        diag: EntryGateDiag,
        init_pos_net_bp: f64,
        entry_mono: f64,
        entry_wall_sec: i64,
    ) {
        let (_eff_atr, sl_bps, act_bps, trail_dist_bps) = resolve_trade_exit_thresholds_bps(
            atr15_bps,
            self.rt_fee_bp,
            &self.bundle.high_rr_cfg,
        );
        let c5 = &self.bundle.high_rr_cfg;
        let hard_sl_arm2 =
            compute_physical_sl_roe_cap_pct(atr15_bps, &self.bundle.arm2_gate_cfg.sl_cap_mode);
        let u_roe0 = init_pos_net_bp + self.fee_bp;
        let stacks = ctx.stacks.max(1);
        self.position_state = Some(DualTrackPositionState {
            track: self.track,
            side: side.to_string(),
            side_int,
            round_id: ctx.round_id.to_string(),
            entry_mono,
            entry_wall_sec,
            entry_spread_bps: spread_bps,
            entry_atr15_bps: atr15_bps,
            entry_z_meso: diag.z_edge_blend,
            entry_ridge_v: diag.ridge_v_usdt,
            entry_diag: diag,
            stacks,
            max_stacks: stacks,
            hold_elapsed_sec: 0.0,
            sl_bps,
            act_bps,
            trail_dist_bps,
            be_floor_bp: c5.be_floor_bp,
            stall_sec: c5.stall_sec,
            stall_loss_bp: c5.stall_loss_bp,
            stall_mfe_cap_bp: c5.stall_mfe_cap_bp,
            max_hold_sec: c5.max_hold_sec,
            trail_armed: false,
            stop_floor_bp: -sl_bps,
            hwm_pos_net_bp: init_pos_net_bp.max(0.0),
            raw_peak_net_bp: init_pos_net_bp.max(0.0),
            mae_pos_net_bp: init_pos_net_bp.min(0.0),
            last_pos_net_bp: init_pos_net_bp,
            hard_sl_roe_100x_pct: hard_sl_arm2,
            mfe_roe_100x: u_roe0.max(0.0),
            mae_roe_100x: u_roe0.min(0.0),
            last_q_eval_bar_ts: String::new(),
            last_q_values: Vec::new(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_exit(
        &mut self,
        ctx_side: &str,
        ctx_round_id: &str,
        action: &str,
        confidence: f64,
        tag: &str,
        detail: &str,
        pos_net_bp: f64,
        now_mono: f64,
        now_wall: f64,
    ) -> ActionDecision {
        let reason = format!("{tag} {detail}").trim().to_string();
        if action.eq_ignore_ascii_case("CLOSE") && pos_net_bp < 0.0 {
            self.arm_same_dir_loss_cooldown(ctx_side, now_wall);
        }
        self.last_exit_tag = Some(tag.to_string());
        self.last_exit_reason = reason.clone();
        self.last_exit_action = action.to_string();
        self.last_exit_side = ctx_side.to_string();
        self.last_exit_round_id = ctx_round_id.to_string();
        self.last_exit_mono = now_mono;
        tracing::info!("[{}] EXIT {tag} action={action} {detail}", self.actor_name);
        ActionDecision::new(action, confidence.clamp(0.50, 0.99), reason)
    }

    pub fn on_tick(&mut self, ctx: &TickInput<'_>, now_mono: f64, now_wall: f64) -> Option<ActionDecision> {
        let now_sec = now_wall.floor() as i64;
        let now_ms = (now_wall * 1000.0) as i64;

        // 1. Settled round -> release slot, enforce cooldown, auto-advance NEXT_ROUND
        if ctx.status == "WIN" || ctx.status == "LOSS" {
            self.close_and_cleanup_local_state(now_wall, Some(ctx));
            if self.auto_next_round {
                return Some(ActionDecision::new(
                    "NEXT_ROUND",
                    1.0,
                    "auto-advance settled round",
                ));
            }
            return None;
        }

        let is_open = ctx.side == "LONG" || ctx.side == "SHORT";
        if !is_open {
            if let Some(since_mono) = self.pending_open_since_mono {
                if (now_mono - since_mono) >= PENDING_OPEN_TIMEOUT_SEC {
                    tracing::warn!(
                        "[{}] pending open ({:?}) timed out after {:.2}s while still FLAT; rolling back local anchor",
                        self.actor_name,
                        self.pending_open_side,
                        now_mono - since_mono,
                    );
                    self.rollback_unconfirmed_open();
                }
            }
        }
        if is_open || self.pending_open_side.is_none() {
            self.group_a_coord
                .sync_observation(&self.base_sym, is_open, now_sec, now_mono);
        }
        if !is_open
            && (self.position_state.is_some()
                || self.v5_stepper.is_some()
                || self.v5_close_pending.is_some())
            && self.pending_open_side.is_none()
        {
            self.close_and_cleanup_local_state(now_wall, Some(ctx));
        }

        let ev = self.refresh_signal_cache(ctx.bars, now_wall);
        let mpkt = self.meso_store.get(&self.base_sym);
        let meso_fresh = mpkt
            .as_ref()
            .is_some_and(|p| p.is_fresh(now_ms, MAX_MESO_STALENESS_MS));
        let z_blend = mpkt
            .as_ref()
            .map(|p| compute_meso_z_edge_scalar(&p.z_edge_h, "60m_180m_blend"))
            .unwrap_or(0.0);

        // 2. Open Position Management
        if is_open {
            self.pending_open_side = None;
            self.pending_open_since_mono = None;
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            if self.v5_bundle.is_some() {
                return self.manage_open_position_v5(ctx, ev.as_ref(), now_mono, now_wall, now_sec);
            }
            return self.manage_open_position(
                ctx,
                ev.as_ref(),
                mpkt.as_deref(),
                meso_fresh,
                z_blend,
                now_mono,
                now_wall,
                now_sec,
            );
        }

        // 3. Flat State Entry Pipeline
        if self.pending_open_side.is_some() {
            return None;
        }
        if ctx.seconds_since_last_close < COOLDOWN_AFTER_EXIT_SEC
            || now_wall < self.cooldown_until_wall
        {
            return None;
        }
        let ev = ev?;
        if ctx.bars.len() < self.min_warmup_bars {
            return None;
        }

        if is_group_c(&self.base_sym) {
            let (liq_ok, liq_reason, _diag) = evaluate_group_c_liquidity_filter(ctx.bars);
            self.last_liquidity_reason = liq_reason.clone();
            if !liq_ok {
                self.last_gate_reason = liq_reason;
                self.group_a_coord.clear_candidate_intent(&self.base_sym);
                return None;
            }
        } else {
            self.last_liquidity_reason = "PASS:NON_RWA".to_string();
        }

        let bid_t = ev.telem.bid;
        let ask_t = ev.telem.ask;
        let sp_t = ev.telem.spread_bps;
        let v15_t = ev.telem.arena_vol15.max(ctx.vol_15s_bps);
        let r60_t = ev.telem.arena_range60;
        let pos60_t = ev.telem.arena_pos60;
        let min_span_bps = (4.0f64).max((self.fee_bp * 1e-4) * 20_000.0 * 2.5);

        if bid_t <= 0.0
            || ask_t < bid_t
            || sp_t < 0.0
            || sp_t > MAX_SPREAD_BPS
            || v15_t > self.max_vol_bps
            || r60_t < min_span_bps
        {
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            return None;
        }

        let p_l = self.last_p_long;
        let p_s = self.last_p_short;
        let diff = p_l - p_s;
        let can_long = self.directional_bias == "BOTH" || self.directional_bias == "LONG_ONLY";
        let can_short = self.directional_bias == "BOTH" || self.directional_bias == "SHORT_ONLY";
        let side0 = if can_long && pos60_t < 0.65 && p_l >= self.p_th && diff >= self.margin {
            1
        } else if can_short && pos60_t > 0.35 && p_s >= self.p_th && (-diff) >= self.margin {
            -1
        } else {
            0
        };
        if side0 == 0 {
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            return None;
        }

        // Exact SMC compression check (runs ONLY on the <1% of 1Hz ticks where side0 != 0!).
        let is_comp = match ctx.is_compression_override {
            Some(flag) => flag,
            None => {
                let tail_start = ctx.bars.len().saturating_sub(300);
                let tick_points: Vec<ArenaTickPoint> = ctx.bars[tail_start..]
                    .iter()
                    .map(LiveBar1s::to_tick_point)
                    .collect();
                let smc = compute_smc_summary(&tick_points, ctx.mark_price, ctx.taker_fee_rate);
                smc.is_compression || smc.price_zone.eq_ignore_ascii_case("COMPRESSION")
            }
        };
        if is_comp {
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            return None;
        }

        let cand_side = if side0 == 1 { "LONG" } else { "SHORT" };
        let same_dir_cd_until = self
            .same_dir_cooldown_until_wall
            .get(cand_side)
            .copied()
            .unwrap_or(0.0);
        if now_wall < same_dir_cd_until {
            self.last_gate_reason = format!(
                "BLOCK:SAME_DIR_LOSS_COOLDOWN({cand_side},rem={:.1}s)",
                same_dir_cd_until - now_wall
            );
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            return None;
        }

        // Branch: `policy_version = 5` (`Arm_S3_Exit` = Base v2 + Ridge + p_whipsaw <= 0.124354)
        if let Some(v5_bundle) = self.v5_bundle.clone() {
            let entry_side = match Side::try_from_i32(side0) {
                Ok(s) => s,
                Err(_) => {
                    self.last_gate_reason = "BLOCK:INVALID_SIDE".to_string();
                    self.group_a_coord.clear_candidate_intent(&self.base_sym);
                    return None;
                }
            };
            if !(bid_t.is_finite()
                && ask_t.is_finite()
                && sp_t.is_finite()
                && ev.probs.iter().all(|v| v.is_finite())
                && ev.h2_penult.iter().all(|v| v.is_finite()))
            {
                self.last_gate_reason = "BLOCK:NON_FINITE_ENTRY_INPUT".to_string();
                self.group_a_coord.clear_candidate_intent(&self.base_sym);
                return None;
            }
            let mp25 = self.meso_store.get_v25(&self.base_sym);
            let (permitted, aligned_z, s3_diag) = check_s3_exit_entry_permitted(
                &self.bundle.ridge_scorer,
                self.bundle.arm2_gate_cfg.tau_liq,
                self.bundle.arm2_gate_cfg.tau_tox,
                &ev.h2_penult,
                &ev.probs,
                entry_side,
                self.fee_bp,
                sp_t,
                mpkt.as_deref(),
                mp25.as_deref(),
                &v5_bundle.policy_cfg,
                Some(now_wall),
            );
            let gate_reason = s3_diag.base.reason.clone();
            self.last_gate_reason = gate_reason.clone();
            let (Some(mp25_ok), Some(mp2_ok)) = (mp25.filter(|_| permitted), mpkt) else {
                self.group_a_coord.clear_candidate_intent(&self.base_sym);
                return None;
            };
            let micro_edge = entry_side.sign_f64() * (p_l - p_s);
            if is_group_a(&self.base_sym) {
                self.group_a_coord.register_candidate_intent(
                    &self.base_sym,
                    now_sec,
                    aligned_z,
                    micro_edge,
                );
                let (got_slot, slot_reason) = self.group_a_coord.try_acquire(
                    &self.base_sym,
                    now_sec,
                    aligned_z,
                    micro_edge,
                    now_mono,
                );
                if !got_slot {
                    self.last_gate_reason = format!("{slot_reason}({gate_reason})");
                    return None;
                }
            }
            let atr0 = s3_diag.atr15_bps_0.unwrap_or(mp25_ok.atr15_bps);
            let mae0 = s3_diag.mae_q80_15m_0.unwrap_or_else(|| {
                f64::from(if entry_side.is_long() {
                    mp25_ok.dn_q80[1]
                } else {
                    mp25_ok.up_q80[1]
                })
            });
            let entry_bar_sec = ctx.bars.last().map(|b| b.epoch_sec).unwrap_or(now_sec);
            let stepper = match UnifiedV25PositionStepper::new(
                v5_bundle.lifecycle_q_socket.clone(),
                v5_bundle.policy_cfg.clone(),
                entry_side,
                entry_bar_sec,
                bid_t,
                ask_t,
                sp_t,
                self.fee_bp,
                atr0,
                mae0,
                MAX_QUOTE_GAP_SEC,
                Some(mp25_ok.as_ref()),
            ) {
                Ok(s) => s,
                Err(err) => {
                    self.last_gate_reason = format!("BLOCK:V25_STEPPER_INIT({err})");
                    self.group_a_coord.rollback_rejected_open(&self.base_sym);
                    return None;
                }
            };
            let diag = EntryGateDiag {
                meso_age_sec: Some(((now_ms - mp25_ok.bar_close_ts_ms) as f64) / 1000.0),
                z_edge_60m: Some(f64::from(mp2_ok.z_edge_h[2])),
                z_edge_180m: Some(f64::from(mp2_ok.z_edge_h[3])),
                z_edge_blend: Some(compute_meso_z_edge_scalar(
                    &mp2_ok.z_edge_h,
                    "60m_180m_blend",
                )),
                sigma_60m_bps: Some(f64::from(mp2_ok.sigma_h[2])),
                sigma_180m_bps: Some(f64::from(mp2_ok.sigma_h[3])),
                p_liq50_1h_dir: s3_diag.base.p_liq_dir,
                p_tox_dir: s3_diag.base.p_tox_dir,
                atr15_bps: Some(atr0),
                ridge_v_usdt: s3_diag.base.v_ridge,
                p_whipsaw: s3_diag.p_whipsaw,
                mae_q80_15m_bps: Some(mae0),
            };
            let p_dir = if entry_side.is_long() { p_l } else { p_s };
            let ridge_val = diag.ridge_v_usdt.unwrap_or(0.0);
            let p_whip = s3_diag.p_whipsaw.unwrap_or(0.0);
            self.pending_open_side = Some(cand_side.to_string());
            self.pending_open_since_mono = Some(now_mono);
            self.v5_entry_px_calibrated = false;
            self.v5_close_pending = None;
            self.begin_position_state(
                ctx,
                cand_side,
                entry_side.sign_i32(),
                sp_t,
                atr0,
                diag,
                -self.rt_fee_bp,
                now_mono,
                entry_bar_sec,
            );
            if let Some(st) = self.position_state.as_mut() {
                st.sl_bps = stepper.sl_cap_bps;
                st.stop_floor_bp = stepper.lock_floor_bp;
                st.max_hold_sec = v5_bundle.policy_cfg.max_hold_sec;
            }
            self.last_v5_safe_mode = false;
            self.last_v5_arena_rem_sec = Some(stepper.arena_rem_sec as f64);
            self.v5_stepper = Some(stepper);
            let reason = format!(
                "{} {cand_side} z={aligned_z:+.3} v={ridge_val:+.3} whip={p_whip:.4}<={P_WHIPSAW_ENTRY_MAX:.4} p={p_dir:.3}",
                self.track.as_str()
            );
            tracing::info!("[{}] ENTRY {reason} ({gate_reason})", self.actor_name);
            return Some(ActionDecision::new(
                cand_side,
                (p_dir * 2.5).clamp(0.55, 0.99),
                reason,
            ));
        }

        let (permitted, gate_reason, aligned_z, diag) = evaluate_dual_track_entry_gate(
            self.track,
            side0,
            bid_t,
            ask_t,
            &ev.probs,
            &ev.h2_penult,
            self.fee_bp,
            mpkt.as_deref(),
            now_ms,
            &self.bundle,
            MAX_MESO_STALENESS_MS,
        );
        self.last_gate_reason = gate_reason.clone();
        let Some(mpkt) = mpkt.filter(|_| permitted) else {
            self.group_a_coord.clear_candidate_intent(&self.base_sym);
            return None;
        };

        let micro_edge = f64::from(side0) * (p_l - p_s);
        if is_group_a(&self.base_sym) {
            self.group_a_coord.register_candidate_intent(
                &self.base_sym,
                now_sec,
                aligned_z,
                micro_edge,
            );
            let (got_slot, slot_reason) = self.group_a_coord.try_acquire(
                &self.base_sym,
                now_sec,
                aligned_z,
                micro_edge,
                now_mono,
            );
            if !got_slot {
                self.last_gate_reason = format!("{slot_reason}({gate_reason})");
                return None;
            }
        }

        let p_dir = if side0 == 1 { p_l } else { p_s };
        let ridge_val = diag.ridge_v_usdt.unwrap_or(0.0);
        self.pending_open_side = Some(cand_side.to_string());
        self.pending_open_since_mono = Some(now_mono);
        self.begin_position_state(
            ctx,
            cand_side,
            side0,
            sp_t,
            mpkt.atr15_bps,
            diag,
            -self.rt_fee_bp,
            now_mono,
            now_sec,
        );
        let reason = format!(
            "{} {cand_side} z={aligned_z:+.3} v={ridge_val:+.3} p={p_dir:.3} sp={sp_t:.2}bp",
            self.track.as_str()
        );
        tracing::info!("[{}] ENTRY {reason} ({gate_reason})", self.actor_name);
        Some(ActionDecision::new(
            cand_side,
            (p_dir * 2.5).clamp(0.55, 0.99),
            reason,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn manage_open_position(
        &mut self,
        ctx: &TickInput<'_>,
        ev: Option<&Micro1HzEval>,
        mpkt: Option<&MesoLivePacket>,
        meso_fresh: bool,
        z_blend: f64,
        now_mono: f64,
        now_wall: f64,
        now_sec: i64,
    ) -> Option<ActionDecision> {
        let side = ctx.side.to_ascii_uppercase();
        let side_int = if side == "LONG" { 1 } else { -1 };
        let rid = ctx.round_id;
        let eff_lev = ctx.effective_leverage.max(1);
        let lev_scale = f64::from(eff_lev) / 100.0;
        let net_roe_pct = ctx.roe_pct - ctx.close_fee_roe_pct();
        let pos_net_bp = net_roe_pct / lev_scale;
        let u_roe_100x_pct = pos_net_bp + self.fee_bp;
        let remaining = ctx.remaining_seconds.max(0.0);
        let cur_stacks = ctx.stacks.max(1);
        let curr_sp_bp = ev.map(|e| e.telem.spread_bps).unwrap_or(self.last_spread_bps);

        let needs_reinit = match &self.position_state {
            None => true,
            Some(st) => {
                st.side != side
                    || (!st.round_id.is_empty() && !rid.is_empty() && st.round_id != rid)
            }
        };
        if needs_reinit {
            let atr0 = mpkt.map(|p| p.atr15_bps).unwrap_or(25.0);
            // Seamless in-flight position takeover: recover elapsed hold seconds from entry event timestamp!
            let prior_hold = ctx
                .entry_event_epoch
                .map(|ep| (now_wall - ep).clamp(0.0, 3600.0))
                .unwrap_or(0.0);
            let entry_mono = now_mono - prior_hold;
            let entry_wall_sec = ctx
                .entry_event_epoch
                .map(|ep| ep.floor() as i64)
                .unwrap_or(now_sec);
            let diag = EntryGateDiag {
                z_edge_blend: mpkt.map(|_| z_blend),
                ridge_v_usdt: self.last_ridge_v,
                atr15_bps: Some(atr0),
                ..EntryGateDiag::default()
            };
            self.begin_position_state(
                ctx,
                &side,
                side_int,
                curr_sp_bp,
                atr0,
                diag,
                pos_net_bp,
                entry_mono,
                entry_wall_sec,
            );
        }

        let track = self.track;
        let fee_bp = self.fee_bp;
        let fee_group = self.fee_group;
        let rt_fee_bp = self.rt_fee_bp;

        let st = self.position_state.as_mut()?;
        if cur_stacks > st.stacks {
            let prev_k = st.stacks as f64;
            let new_k = cur_stacks as f64;
            let diluted_hwm =
                (prev_k * st.hwm_pos_net_bp - (new_k - prev_k) * rt_fee_bp) / new_k;
            st.hwm_pos_net_bp = pos_net_bp.max(diluted_hwm);
            st.stacks = cur_stacks;
            st.max_stacks = st.max_stacks.max(cur_stacks);
        } else {
            st.stacks = cur_stacks;
            st.max_stacks = st.max_stacks.max(cur_stacks);
        }

        st.hold_elapsed_sec = (now_mono - st.entry_mono).max(0.0);
        st.last_pos_net_bp = pos_net_bp;
        st.hwm_pos_net_bp = st.hwm_pos_net_bp.max(pos_net_bp);
        st.raw_peak_net_bp = st.raw_peak_net_bp.max(pos_net_bp);
        st.mae_pos_net_bp = st.mae_pos_net_bp.min(pos_net_bp);
        st.mfe_roe_100x = st.mfe_roe_100x.max(u_roe_100x_pct);
        st.mae_roe_100x = st.mae_roe_100x.min(u_roe_100x_pct);

        match track {
            StrategyTrack::Arm5HighRr => {
                // 1. Hard Stop-Loss (-22.0 bp)
                if pos_net_bp <= -st.sl_bps {
                    let detail = format!(
                        "net_bp={pos_net_bp:+.2} <= -{:.1}bp hold={:.1}s stacks={}",
                        st.sl_bps, st.hold_elapsed_sec, st.stacks
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.95,
                        "ARM5_FAST_SL",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }

                // 2. +50.0 bp Breakeven-Armed 22.0 bp Trailing Stop (+2.0 bp floor)
                if !st.trail_armed && st.hwm_pos_net_bp >= st.act_bps {
                    st.trail_armed = true;
                }
                if st.trail_armed {
                    st.stop_floor_bp = st.be_floor_bp.max(st.hwm_pos_net_bp - st.trail_dist_bps);
                    if pos_net_bp <= st.stop_floor_bp {
                        let detail = format!(
                            "net_bp={pos_net_bp:+.2} <= floor={:+.2}bp (hwm={:+.2}bp) hold={:.1}s",
                            st.stop_floor_bp, st.hwm_pos_net_bp, st.hold_elapsed_sec
                        );
                        return Some(self.emit_exit(
                            &side,
                            rid,
                            "CLOSE",
                            0.94,
                            "ARM5_TRAIL_STOP",
                            &detail,
                            pos_net_bp,
                            now_mono,
                            now_wall,
                        ));
                    }
                }

                // 3. 120s Stall Cut
                if !st.trail_armed
                    && st.stall_sec > 0
                    && st.hold_elapsed_sec >= (st.stall_sec as f64)
                    && st.raw_peak_net_bp < st.stall_mfe_cap_bp
                    && pos_net_bp <= -st.stall_loss_bp
                {
                    let detail = format!(
                        "hold={:.1}s>={}s net_bp={pos_net_bp:+.2}<=-{:.1}bp mfe={:+.2}<{:.1}bp",
                        st.hold_elapsed_sec,
                        st.stall_sec,
                        st.stall_loss_bp,
                        st.raw_peak_net_bp,
                        st.stall_mfe_cap_bp
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.90,
                        "ARM5_STALL_CUT",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }

                // 4. 1800s Max Hold Horizon
                if st.hold_elapsed_sec >= (st.max_hold_sec as f64) {
                    let detail = format!(
                        "hold={:.1}s>={}s net_bp={pos_net_bp:+.2}bp",
                        st.hold_elapsed_sec, st.max_hold_sec
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.92,
                        "ARM5_MAX_HOLD_1800S",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }
                None
            }
            StrategyTrack::Arm2HardMode2 | StrategyTrack::ArmS3ExitV25 => {
                // 1. Physical 2*ATR15 Hard Stop from t = 0.0s
                if let Some(cap) = st.hard_sl_roe_100x_pct {
                    if u_roe_100x_pct <= cap {
                        let detail = format!(
                            "u_roe100={u_roe_100x_pct:+.2}% <= {cap:+.1}% net_bp={pos_net_bp:+.2} hold={:.1}s",
                            st.hold_elapsed_sec
                        );
                        return Some(self.emit_exit(
                            &side,
                            rid,
                            "CLOSE",
                            0.95,
                            "ARM2_PHYS_2ATR_SL",
                            &detail,
                            pos_net_bp,
                            now_mono,
                            now_wall,
                        ));
                    }
                }

                // 2. 180s Hard Exit
                if st.hold_elapsed_sec >= T_MAX_V2_SEC {
                    let detail = format!(
                        "hold={:.1}s>={T_MAX_V2_SEC:.0}s net_bp={pos_net_bp:+.2}bp",
                        st.hold_elapsed_sec
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.93,
                        "ARM2_MAX_HOLD_180S",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }

                if mpkt.is_none() {
                    let detail = format!(
                        "meso packet unavailable hold={:.1}s net_bp={pos_net_bp:+.2}bp",
                        st.hold_elapsed_sec
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.88,
                        "ARM2_MESO_MISSING_CLOSE",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }

                if !meso_fresh {
                    let detail = format!(
                        "meso packet stale age>{}s hold={:.1}s net_bp={pos_net_bp:+.2}bp",
                        MAX_MESO_STALENESS_MS / 1000,
                        st.hold_elapsed_sec
                    );
                    return Some(self.emit_exit(
                        &side,
                        rid,
                        "CLOSE",
                        0.88,
                        "ARM2_MESO_STALE",
                        &detail,
                        pos_net_bp,
                        now_mono,
                        now_wall,
                    ));
                }

                // 3. True-lc16 LifecycleQSocketV2 gated at >= 30s min-hold
                let last_bar_ts = ctx
                    .bars
                    .last()
                    .map(|b| b.timestamp.as_str())
                    .unwrap_or("");
                let rem_to_180 = (T_MAX_V2_SEC - st.hold_elapsed_sec).max(0.0);
                let rem_horizon = rem_to_180.min(remaining);
                if let Some(ev) = ev {
                    if st.hold_elapsed_sec >= ARM2_MIN_HOLD_QSOCKET_SEC
                        && last_bar_ts != st.last_q_eval_bar_ts
                    {
                        st.last_q_eval_bar_ts = last_bar_ts.to_string();
                        let lc16 = build_live_arm2_lc16(
                            st.side_int,
                            u_roe_100x_pct,
                            st.mfe_roe_100x,
                            st.mae_roe_100x,
                            rem_horizon,
                            st.hold_elapsed_sec,
                            1,
                            fee_bp,
                            fee_group,
                            curr_sp_bp,
                            st.entry_spread_bps,
                            T_MAX_V2_SEC,
                        );
                        let qv = self
                            .bundle
                            .micro_q_socket_v2
                            .predict_one_from_h2(&ev.h2_penult, &lc16);
                        st.last_q_values = qv.to_vec();

                        let upnl_roe_100x = u_roe_100x_pct + fee_bp;
                        let can_hold = rem_horizon > 0.0;
                        let can_lock = ctx.lock_skill_ready
                            && !ctx.trailing_lock_armed
                            && pos_net_bp > 0.0
                            && (0.75 * upnl_roe_100x) >= (rt_fee_bp + LOCK_BUFFER_V2_ROE_PCT)
                            && rem_horizon > 3.0;
                        let vmask: [bool; NUM_ACTIONS] = [can_hold, true, false, can_lock, false];

                        let mut best_act = ACTION_HOLD;
                        let mut best_q = -1e30f64;
                        for a_idx in 0..NUM_ACTIONS {
                            if vmask[a_idx] && f64::from(qv[a_idx]) > best_q {
                                best_q = f64::from(qv[a_idx]);
                                best_act = a_idx;
                            }
                        }

                        if best_act == ACTION_CLOSE && can_hold {
                            let hold_s = st.hold_elapsed_sec;
                            let detail = format!(
                                "q_close={:+.3}>q_hold={:+.3} net_bp={pos_net_bp:+.2} hold={hold_s:.1}s",
                                qv[ACTION_CLOSE], qv[ACTION_HOLD]
                            );
                            return Some(self.emit_exit(
                                &side,
                                rid,
                                "CLOSE",
                                0.90,
                                "ARM2_QSOCKET_CLOSE",
                                &detail,
                                pos_net_bp,
                                now_mono,
                                now_wall,
                            ));
                        }
                        if best_act == ACTION_LOCK {
                            let hold_s = st.hold_elapsed_sec;
                            let detail = format!(
                                "q_lock={:+.3} net_bp={pos_net_bp:+.2} hold={hold_s:.1}s",
                                qv[ACTION_LOCK]
                            );
                            return Some(self.emit_exit(
                                &side,
                                rid,
                                "LOCK",
                                0.90,
                                "ARM2_QSOCKET_LOCK",
                                &detail,
                                pos_net_bp,
                                now_mono,
                                now_wall,
                            ));
                        }
                    }
                }
                None
            }
        }
    }

    /// `policy_version = 5` (`Arm_S3_Exit`) open-position manager powered by
    /// `UnifiedV25PositionStepper`:
    ///   - Maintains local virtual 60s shot-clock (`arena_rem_sec`) and local lock floor;
    ///     NEVER emits `EXTEND` or server `LOCK` actions on the wire.
    ///   - Proactively closes at strategy `max_hold_sec = 1800` and on `SAFE` mode virtual
    ///     `ARENA_EXPIRED` (`<= 60s`).
    ///   - Seamlessly takes over in-flight positions across hot restarts, entering `SAFE` mode
    ///     if `MesoV25Packet` is unavailable.
    fn manage_open_position_v5(
        &mut self,
        ctx: &TickInput<'_>,
        ev: Option<&Micro1HzEval>,
        now_mono: f64,
        now_wall: f64,
        now_sec: i64,
    ) -> Option<ActionDecision> {
        let v5_bundle = self.v5_bundle.clone()?;
        let side_str = ctx.side.to_ascii_uppercase();
        let side = match side_str.as_str() {
            "LONG" => Side::Long,
            "SHORT" => Side::Short,
            _ => return None,
        };
        let rid = ctx.round_id;
        let last_bar = ctx.bars.last();
        let bar_sec = last_bar.map(|b| b.epoch_sec).unwrap_or(now_sec);

        let fallback_px = if ctx.mark_price.is_finite() && ctx.mark_price > 0.0 {
            ctx.mark_price
        } else {
            last_bar
                .map(|b| b.close)
                .filter(|&p| p.is_finite() && p > 0.0)
                .unwrap_or(0.0)
        };
        let raw_bid = last_bar
            .and_then(|b| b.bid)
            .filter(|&v| v.is_finite() && v > 0.0)
            .or_else(|| ev.map(|e| e.telem.bid).filter(|&v| v.is_finite() && v > 0.0))
            .unwrap_or(fallback_px);
        let raw_ask = last_bar
            .and_then(|b| b.ask)
            .filter(|&v| v.is_finite() && v >= raw_bid && v > 0.0)
            .or_else(|| {
                ev.map(|e| e.telem.ask)
                    .filter(|&v| v.is_finite() && v >= raw_bid && v > 0.0)
            })
            .unwrap_or(raw_bid);
        let (min_bid_t, max_ask_t) = match last_bar
            .and_then(|b| self.subsec_extremes.get(&b.timestamp))
            .copied()
        {
            Some((eb, ea)) if eb.is_finite() && ea.is_finite() && eb > 0.0 && ea >= eb => {
                (raw_bid.min(eb), raw_ask.max(ea))
            }
            _ => (raw_bid, raw_ask),
        };
        let mid_t = 0.5 * (raw_bid + raw_ask);
        let spread_bp_t = if raw_bid > 0.0 && raw_ask >= raw_bid && mid_t > 0.0 {
            (raw_ask - raw_bid) / mid_t * 1e4
        } else {
            self.last_spread_bps.max(0.0)
        };

        let mp25 = self.meso_store.get_v25(&self.base_sym);

        if let Some(cp) = &self.v5_close_pending {
            let same_round = cp.round_id.is_empty() || rid.is_empty() || cp.round_id == rid;
            if cp.side != side_str || !same_round {
                self.v5_close_pending = None;
            }
        }

        // Hot-restart takeover or round/side transition
        let needs_init = match (&self.v5_stepper, &self.position_state) {
            (None, _) => true,
            (Some(st_v5), Some(st_pos)) => {
                st_v5.side != side
                    || (!st_pos.round_id.is_empty() && !rid.is_empty() && st_pos.round_id != rid)
            }
            (Some(st_v5), None) => st_v5.side != side,
        };
        if needs_init {
            self.v5_close_pending = None;
            let server_entry_px = ctx.entry_price.filter(|&p| p.is_finite() && p > 0.0);
            let entry_px = server_entry_px
                .unwrap_or(if side.is_long() { raw_ask } else { raw_bid });
            if !(entry_px.is_finite() && entry_px > 0.0) {
                return None;
            }
            let entry_sec = ctx
                .entry_event_epoch
                .map(|ep| ep.floor() as i64)
                .unwrap_or(bar_sec);
            let prior_hold = ((bar_sec - entry_sec).max(0) as f64).min(3600.0);
            let valid_mp25 = mp25.as_deref().filter(|p| {
                is_valid_meso_v25_step_packet(Some(p), now_wall, MAX_MESO_PACKET_AGE_SEC)
            });
            let atr0 = valid_mp25
                .map(|p| p.atr15_bps)
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(25.0);
            let mae0 = valid_mp25
                .map(|p| {
                    f64::from(if side.is_long() {
                        p.dn_q80[1]
                    } else {
                        p.up_q80[1]
                    })
                })
                .filter(|&v| v.is_finite() && v >= 0.0)
                .unwrap_or(20.0);

            let mut stepper = match UnifiedV25PositionStepper::new(
                v5_bundle.lifecycle_q_socket.clone(),
                v5_bundle.policy_cfg.clone(),
                side,
                entry_sec,
                entry_px,
                entry_px,
                spread_bp_t.max(0.0),
                self.fee_bp,
                atr0,
                mae0,
                MAX_QUOTE_GAP_SEC,
                valid_mp25,
            ) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!("[{}] v2.5 takeover init failed: {err}", self.actor_name);
                    return None;
                }
            };
            // On hot-restart takeover of an already-running trade, anchor `prev_sec` at `bar_sec - 1`
            // so the first post-restart tick runs normally without triggering a spurious FEED_GAP_END,
            // while `entry_sec` preserves exact `hold_sec` toward `max_hold_sec = 1800`.
            if entry_sec < bar_sec {
                stepper.prev_sec = bar_sec - 1;
            }
            let diag = EntryGateDiag {
                atr15_bps: Some(atr0),
                p_whipsaw: valid_mp25.map(|p| f64::from(p.p_whipsaw)),
                mae_q80_15m_bps: Some(mae0),
                ..EntryGateDiag::default()
            };
            self.begin_position_state(
                ctx,
                &side_str,
                side.sign_i32(),
                spread_bp_t,
                atr0,
                diag,
                -self.rt_fee_bp,
                now_mono - prior_hold,
                entry_sec,
            );
            if let Some(st) = self.position_state.as_mut() {
                st.sl_bps = stepper.sl_cap_bps;
                st.stop_floor_bp = stepper.lock_floor_bp;
                st.max_hold_sec = v5_bundle.policy_cfg.max_hold_sec;
            }
            self.v5_entry_px_calibrated = server_entry_px.is_some();
            self.v5_stepper = Some(stepper);
        } else if let Some(st_pos) = self.position_state.as_mut() {
            if st_pos.round_id.is_empty() && !rid.is_empty() {
                st_pos.round_id = rid.to_string();
            }
        }

        // P2-1: One-shot calibration of `stepper.entry_px` on first finite positive `ctx.entry_price`
        // confirmed by the server, aligning pre-fill client BBO anchor with exact server execution price
        // (and matching hot-restart takeover baseline `(bid0, ask0) = (fill_px, fill_px)`).
        if !self.v5_entry_px_calibrated {
            if let Some(fill_px) = ctx.entry_price.filter(|&p| p.is_finite() && p > 0.0) {
                if let Some(st_v5) = self.v5_stepper.as_mut() {
                    let prev_px = st_v5.entry_px;
                    st_v5.entry_px = fill_px;
                    if st_v5.action_counts == Default::default() {
                        st_v5.hwm_net_bp = 0.0;
                        st_v5.hwm_gross_bp = 0.0;
                        st_v5.mae_net_bp = -st_v5.rt_fee_bp;
                        st_v5.last_net_bp = -st_v5.rt_fee_bp;
                        st_v5.min_maint_headroom_usdt =
                            (st_v5.rem_margin - st_v5.open_fee) - st_v5.mmr_usdt;
                    }
                    if (fill_px - prev_px).abs() > 1e-12 {
                        tracing::debug!(
                            "[{}] calibrated v5 entry_px {:.6} -> {:.6}",
                            self.actor_name,
                            prev_px,
                            fill_px
                        );
                    }
                }
                self.v5_entry_px_calibrated = true;
            }
        }

        // P2-2: Latched `close_pending` retry loop when a previously emitted `CLOSE` was rejected
        // (`on_act_result(false, "CLOSE")`) or unacknowledged past `V5_CLOSE_RETRY_COOLDOWN_SEC`.
        if let Some((reason_tag, detail_str, ret_bp, attempt_no)) =
            self.v5_close_pending.as_mut().and_then(|cp| {
                let elapsed_since_send = now_mono - cp.last_sent_mono;
                let fail_ready = cp.failed_ack && elapsed_since_send >= V5_CLOSE_FAIL_RETRY_MIN_SEC;
                let cooldown_ready = elapsed_since_send >= V5_CLOSE_RETRY_COOLDOWN_SEC;
                if fail_ready || cooldown_ready {
                    cp.failed_ack = false;
                    cp.last_sent_mono = now_mono;
                    cp.attempts = cp.attempts.saturating_add(1);
                    Some((
                        cp.end_reason.clone(),
                        cp.detail.clone(),
                        cp.trade_ret_bp,
                        cp.attempts,
                    ))
                } else {
                    None
                }
            })
        {
            let retry_detail = format!("{detail_str} retry={}", attempt_no.saturating_sub(1));
            return Some(self.emit_exit(
                &side_str,
                rid,
                "CLOSE",
                0.95,
                &reason_tag,
                &retry_detail,
                ret_bp,
                now_mono,
                now_wall,
            ));
        }
        if self.v5_close_pending.is_some() {
            return None;
        }

        // Determine monotonic 1Hz evaluation timestamp (allow feed-gap watchdog if wall clock > 180s)
        let eval_sec = {
            let st_v5 = self.v5_stepper.as_ref()?;
            if bar_sec > st_v5.prev_sec {
                bar_sec
            } else if now_sec - st_v5.prev_sec > st_v5.max_quote_gap_sec {
                now_sec
            } else {
                // Same 1s bar still accumulating subsec_extremes; wait for next 1Hz step.
                return None;
            }
        };

        let (z_dir_raw_t, z_reg_t) = match ev {
            Some(e) if e.h2_penult.iter().all(|v| v.is_finite()) => {
                v5_bundle.lifecycle_q_socket.precompute_h2_one(&e.h2_penult)
            }
            _ => ([f32::NAN; 16], [f32::NAN; 16]),
        };

        let step_res = {
            let st_v5 = self.v5_stepper.as_mut()?;
            st_v5.step_1hz(
                eval_sec,
                raw_bid,
                raw_ask,
                min_bid_t,
                max_ask_t,
                spread_bp_t,
                &z_dir_raw_t,
                &z_reg_t,
                mp25.as_deref(),
            )
        };

        match step_res {
            Ok(Some(rec)) => {
                self.last_v5_safe_mode = rec.safe_mode_triggered;
                self.last_v5_arena_rem_sec = Some(0.0);
                if let Some(st) = self.position_state.as_mut() {
                    st.hold_elapsed_sec = rec.hold_sec.max(0) as f64;
                    st.last_pos_net_bp = rec.trade_ret_bp;
                    st.hwm_pos_net_bp = rec.mfe_net_roe_pct;
                    st.mae_pos_net_bp = rec.mae_roe_pct;
                    st.trail_armed = rec.trail_armed;
                }
                let detail = format!(
                    "net_bp={:+.2} hold={}s ext={} safe={} fb={}",
                    rec.trade_ret_bp,
                    rec.hold_sec,
                    rec.extend_count,
                    rec.safe_mode_triggered,
                    rec.meso_fallback_count,
                );
                self.v5_close_pending = Some(V5ClosePendingState {
                    side: side_str.clone(),
                    round_id: rid.to_string(),
                    end_reason: rec.end_reason.clone(),
                    detail: detail.clone(),
                    trade_ret_bp: rec.trade_ret_bp,
                    last_sent_mono: now_mono,
                    failed_ack: false,
                    attempts: 1,
                });
                Some(self.emit_exit(
                    &side_str,
                    rid,
                    "CLOSE",
                    0.95,
                    &rec.end_reason,
                    &detail,
                    rec.trade_ret_bp,
                    now_mono,
                    now_wall,
                ))
            }
            Ok(None) => {
                if let Some(st_v5) = &self.v5_stepper {
                    self.last_v5_safe_mode = st_v5.safe_mode_active;
                    self.last_v5_arena_rem_sec = Some(st_v5.arena_rem_sec as f64);
                    if let Some(st) = self.position_state.as_mut() {
                        st.hold_elapsed_sec = (eval_sec - st_v5.entry_sec).max(0) as f64;
                        st.last_pos_net_bp = st_v5.last_net_bp;
                        st.hwm_pos_net_bp = st_v5.hwm_net_bp;
                        st.raw_peak_net_bp = st_v5.hwm_net_bp;
                        st.mae_pos_net_bp = st_v5.mae_net_bp;
                        st.trail_armed = st_v5.lock_armed;
                        st.stop_floor_bp = st_v5.lock_floor_bp;
                        st.last_q_eval_bar_ts = last_bar
                            .map(|b| b.timestamp.clone())
                            .unwrap_or_default();
                        if let Some(qv) = st_v5.last_q_values {
                            st.last_q_values = qv.to_vec();
                        }
                    }
                }
                // Virtual EXTEND and local LOCK are handled strictly inside `UnifiedV25PositionStepper`;
                // never spam server with `EXTEND` or `LOCK`.
                None
            }
            Err(V25Error::NonMonotonicTimestamp { .. }) => None,
            Err(err) => {
                tracing::warn!(
                    "[{}] v2.5 step_1hz warning at t={eval_sec}: {err}",
                    self.actor_name
                );
                None
            }
        }
    }
}
