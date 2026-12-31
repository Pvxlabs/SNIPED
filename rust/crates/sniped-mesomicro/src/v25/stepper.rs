//! `MesoV25Packet` validity contracts, `Arm_S3_Exit` / `Arm_S3_Full` entry gates, and
//! verbatim 12-step `UnifiedV25PositionStepper` (`policy_version = 5`).

use serde::{Deserialize, Serialize};

use crate::models::RidgeScorer;
use crate::strategy::{
    build_meso8_summary_vector, compute_meso_z_edge_scalar, directional_risk_from_packets,
    MesoLivePacket,
};

use super::features::{build_lifecycle_lc_clean_16, build_meso_v25_envelope_12};
use super::models::{MesoV25EntryFiLMSocket, MesoV25LifecycleQSocket};
use super::{
    CouplingV25PolicyConfig, Side, V25Error, ACTION_CLOSE_V25, ACTION_EXTEND_V25, ACTION_HOLD_V25,
    ACTION_LOCK_V25, ARENA_SHOT_CLOCK_SEC, BASE_NOTIONAL_USDT, BITGET_50X_MMR_RATE,
    GATE_ENV_FLOOR_MAE_Q80_5M_BPS, GATE_ENV_FLOOR_MFE_Q50_15M_BPS, GATE_ENV_FLOOR_MFE_Q50_5M_BPS,
    GATE_ENV_FLOOR_MFE_Q80_15M_BPS, H2_DIM_V25, ISOLATED_50X_MARGIN_USDT, MAX_MESO_PACKET_AGE_SEC,
    MAX_QUOTE_GAP_SEC, MAX_WS_HEARTBEAT_GAP_SEC, N_RWA_GAP_V25, N_XSEC_FEAT_V25,
    P_WHIPSAW_ENTRY_MAX, SL_HARD_CAP_MAX_BPS, Z_MESO_DIM_V25, Z_REGIME_DIM_V25,
};

// ---------------------------------------------------------------------------
// MesoV25Packet & Validity Contracts (P1-1, P1-2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MesoV25Packet {
    pub symbol: String,
    pub bar_close_ts_ms: i64,
    pub computed_at_ms: i64,
    pub infer_ms: f64,
    pub atr15_bps: f64,
    pub z_meso: [f32; Z_MESO_DIM_V25],
    pub z_regime: [f32; Z_REGIME_DIM_V25],
    pub mu_ret_bps: [f32; 4],
    pub sigma_ret_bps: [f32; 4],
    pub z_edge_h: [f32; 4],
    pub up_q50: [f32; 4],
    pub up_q80: [f32; 4],
    pub dn_q50: [f32; 4],
    pub dn_q80: [f32; 4],
    pub p_liq50_1h: [f32; 2],
    pub p_tox: [f32; 2],
    pub p_whipsaw: f32,
    pub xsec10: [f32; N_XSEC_FEAT_V25],
    pub rwa_gap8: [f32; N_RWA_GAP_V25],
}

impl MesoV25Packet {
    #[inline]
    pub fn age_sec(&self, now_sec: f64) -> f64 {
        now_sec - (self.bar_close_ts_ms as f64) * 1e-3
    }

    #[inline]
    pub fn age_ms(&self, now_ms: i64) -> i64 {
        now_ms - self.bar_close_ts_ms
    }
}

fn check_common_step_fields(pkt: &MesoV25Packet) -> bool {
    if !pkt.z_edge_h.iter().all(|v| v.is_finite()) {
        return false;
    }
    for arr in [&pkt.up_q50, &pkt.up_q80, &pkt.dn_q50, &pkt.dn_q80] {
        if arr.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return false;
        }
    }
    if pkt
        .p_tox
        .iter()
        .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return false;
    }
    if !pkt.p_whipsaw.is_finite() || !(0.0..=1.0).contains(&pkt.p_whipsaw) {
        return false;
    }
    if !pkt.xsec10.iter().all(|v| v.is_finite()) || !pkt.rwa_gap8.iter().all(|v| v.is_finite()) {
        return false;
    }
    if !pkt.atr15_bps.is_finite() || pkt.atr15_bps <= 0.0 {
        return false;
    }
    if pkt
        .p_liq50_1h
        .iter()
        .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return false;
    }
    true
}

/// In-position MesoFM v2.5 packet validity contract (P1-2):
///   1. Causal freshness `0 <= now_sec - bar_close_ts_sec <= max_age_sec` (`600.0s`);
///   2. All step fields finite (`is_finite()`), quantiles `>= 0.0`, probs in `[0.0, 1.0]`, `atr15_bps > 0`.
pub fn is_valid_meso_v25_step_packet(
    pkt: Option<&MesoV25Packet>,
    now_sec: f64,
    max_age_sec: f64,
) -> bool {
    let Some(p) = pkt else {
        return false;
    };
    if !now_sec.is_finite() || !max_age_sec.is_finite() {
        return false;
    }
    let age_sec = p.age_sec(now_sec);
    if !age_sec.is_finite() || age_sec < -1e-6 || age_sec > max_age_sec {
        return false;
    }
    check_common_step_fields(p)
}

/// Entry-time MesoFM v2.5 packet validity contract (P1-1, P1-2).
pub fn is_valid_meso_v25_entry_packet(
    pkt: Option<&MesoV25Packet>,
    now_sec: Option<f64>,
    max_age_sec: f64,
    require_embed: bool,
) -> bool {
    let Some(p) = pkt else {
        return false;
    };
    if !check_common_step_fields(p) {
        return false;
    }
    if require_embed
        && (!p.z_meso.iter().all(|v| v.is_finite()) || !p.z_regime.iter().all(|v| v.is_finite()))
    {
        return false;
    }
    if let Some(ns) = now_sec {
        if !ns.is_finite() || !max_age_sec.is_finite() {
            return false;
        }
        let age_sec = p.age_sec(ns);
        if !age_sec.is_finite() || age_sec < -1e-6 || age_sec > max_age_sec {
            return false;
        }
    }
    true
}

/// Physical SL ceiling `SL_bps <= min(2.0 * clamp(atr15_bps, 10, 100), 145.0)` with explicit
/// `.is_finite()` & `> 0.0` guard BEFORE clamping (P1-1).
pub fn compute_physical_sl_cap_bps(atr15_bps: f64) -> Result<f64, V25Error> {
    if !atr15_bps.is_finite() || atr15_bps <= 0.0 {
        return Err(V25Error::NonFiniteInput(format!(
            "non-finite or non-positive atr15_bps={atr15_bps} in compute_physical_sl_cap_bps"
        )));
    }
    let eff_atr = atr15_bps.clamp(10.0, 100.0);
    Ok((2.0 * eff_atr).min(SL_HARD_CAP_MAX_BPS))
}

#[inline]
pub fn compute_aligned_z_v25(z_edge_h: &[f32; 4], side: Side) -> f64 {
    let z_blend = 0.25 * f64::from(z_edge_h[0])
        + 0.35 * f64::from(z_edge_h[1])
        + 0.25 * f64::from(z_edge_h[2])
        + 0.15 * f64::from(z_edge_h[3]);
    side.sign_f64() * z_blend
}

// ---------------------------------------------------------------------------
// Entry Gates: Base v2, `Arm_S3_Exit` (`p_whipsaw <= 0.124354`), and `Arm_S3_Full`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct BaseEntryCheckDiag {
    pub aligned_z: Option<f64>,
    pub v_ridge: Option<f64>,
    pub p_liq_dir: Option<f64>,
    pub p_tox_dir: Option<f64>,
    pub reason: String,
}

fn is_finite_base_v2_packet(pkt: &MesoLivePacket) -> bool {
    pkt.p_liq50_1h.iter().all(|v| v.is_finite())
        && pkt.p_tox.iter().all(|v| v.is_finite())
        && pkt.z_edge_h.iter().all(|v| v.is_finite())
        && pkt.sigma_h.iter().all(|v| v.is_finite())
        && pkt.atr15_bps.is_finite()
        && pkt.atr15_bps > 0.0
}

#[allow(clippy::too_many_arguments)]
pub fn check_base_entry_permitted_v2(
    ridge_scorer: &RidgeScorer,
    tau_liq_base: f64,
    tau_tox_base: f64,
    h2_0: &[f32; H2_DIM_V25],
    probs_0: &[f32; 3],
    side: Side,
    fee_bp: f64,
    spread_bp: f64,
    meso_v2_pkt: Option<&MesoLivePacket>,
) -> (bool, f64, BaseEntryCheckDiag) {
    let mut diag = BaseEntryCheckDiag::default();
    let Some(mp2) = meso_v2_pkt else {
        diag.reason = "BLOCK:MESO_V2_MISSING".to_string();
        return (false, -1e9, diag);
    };
    if !fee_bp.is_finite()
        || fee_bp < 0.0
        || !spread_bp.is_finite()
        || spread_bp < 0.0
        || !h2_0.iter().all(|v| v.is_finite())
        || !probs_0.iter().all(|v| v.is_finite())
        || !is_finite_base_v2_packet(mp2)
    {
        diag.reason = "BLOCK:NON_FINITE_BASE_ENTRY".to_string();
        return (false, -1e9, diag);
    }

    let (p_liq_dir, p_tox_dir) =
        directional_risk_from_packets(&mp2.p_liq50_1h, &mp2.p_tox, side.sign_f64());
    diag.p_liq_dir = Some(p_liq_dir);
    diag.p_tox_dir = Some(p_tox_dir);
    if !p_liq_dir.is_finite() || !p_tox_dir.is_finite() {
        diag.reason = "BLOCK:NON_FINITE_BASE_RISK".to_string();
        return (false, -1e9, diag);
    }
    if p_liq_dir > tau_liq_base {
        diag.reason = format!("BLOCK:LIQ50({p_liq_dir:.3}>{tau_liq_base:.2})");
        return (false, -1e9, diag);
    }
    if p_tox_dir > tau_tox_base {
        diag.reason = format!("BLOCK:TOX({p_tox_dir:.3}>{tau_tox_base:.2})");
        return (false, -1e9, diag);
    }

    let z_blend = compute_meso_z_edge_scalar(&mp2.z_edge_h, "60m_180m_blend");
    let aligned_z = side.sign_f64() * z_blend;
    diag.aligned_z = Some(aligned_z);
    if !aligned_z.is_finite() || aligned_z < 0.0 {
        diag.reason = format!("BLOCK:ALIGN({aligned_z:+.4}<+0.000)");
        return (false, -1e9, diag);
    }

    let meso8 = build_meso8_summary_vector(
        &mp2.z_edge_h,
        &mp2.sigma_h,
        &mp2.p_liq50_1h,
        &mp2.p_tox,
        side.sign_f64(),
    );
    let v_ridge =
        ridge_scorer.predict_one(h2_0, side.sign_i32(), probs_0, fee_bp, spread_bp, &meso8);
    diag.v_ridge = Some(v_ridge);
    if !v_ridge.is_finite() || v_ridge < ridge_scorer.tau_v_usdt {
        diag.reason = format!("BLOCK:RIDGE({v_ridge:+.4}<{:+.2})", ridge_scorer.tau_v_usdt);
        return (false, v_ridge, diag);
    }
    diag.reason = format!("PASS:BASE_V2_RIDGE(align={aligned_z:+.4},v={v_ridge:+.3})");
    (true, aligned_z, diag)
}

#[derive(Debug, Clone, Default)]
pub struct S3ExitEntryDiag {
    pub reject_reason: Option<String>,
    pub p_whipsaw: Option<f64>,
    pub p_whipsaw_entry_max: f64,
    pub mae_q80_15m_0: Option<f64>,
    pub atr15_bps_0: Option<f64>,
    pub base: BaseEntryCheckDiag,
}

/// `Arm_S3_Exit` (`policy_version = 5`) entry gate (`coupling_v2_5_engine.py:208-265`):
///   1. Validates finite & fresh (`<= 600s`) `MesoV25Packet` + `atr15_bps_0 > 0` + `mae_q80_15m_0 >= 0`;
///   2. Strictly rejects when `p_whipsaw > P_WHIPSAW_ENTRY_MAX` (`0.124354`, compile-time constant);
///   3. Delegates base directional + 19D Ridge entry gate to `check_base_entry_permitted_v2`.
#[allow(clippy::too_many_arguments)]
pub fn check_s3_exit_entry_permitted(
    ridge_scorer: &RidgeScorer,
    tau_liq_base: f64,
    tau_tox_base: f64,
    h2_0: &[f32; H2_DIM_V25],
    probs_0: &[f32; 3],
    side: Side,
    fee_bp: f64,
    spread_bp: f64,
    meso_v2_pkt: Option<&MesoLivePacket>,
    meso_v25_pkt: Option<&MesoV25Packet>,
    cfg: &CouplingV25PolicyConfig,
    now_sec: Option<f64>,
) -> (bool, f64, S3ExitEntryDiag) {
    let mut diag = S3ExitEntryDiag {
        p_whipsaw_entry_max: P_WHIPSAW_ENTRY_MAX,
        ..S3ExitEntryDiag::default()
    };

    if !is_valid_meso_v25_entry_packet(meso_v25_pkt, now_sec, MAX_MESO_PACKET_AGE_SEC, false) {
        diag.reject_reason = Some("INVALID_OR_STALE_MESO_V25_ENTRY".to_string());
        diag.base.reason = "BLOCK:INVALID_OR_STALE_MESO_V25_ENTRY".to_string();
        return (false, -1e9, diag);
    }
    let mp25 = meso_v25_pkt.unwrap();

    let atr0 = mp25.atr15_bps;
    let mae_q80_15m_0 = f64::from(if side.is_long() {
        mp25.dn_q80[1]
    } else {
        mp25.up_q80[1]
    });
    diag.atr15_bps_0 = Some(atr0);
    diag.mae_q80_15m_0 = Some(mae_q80_15m_0);
    if !atr0.is_finite() || atr0 <= 0.0 || !mae_q80_15m_0.is_finite() || mae_q80_15m_0 < 0.0 {
        diag.reject_reason = Some("NON_FINITE_ENTRY_ATR_OR_MAE".to_string());
        diag.base.reason = "BLOCK:NON_FINITE_ENTRY_ATR_OR_MAE".to_string();
        return (false, -1e9, diag);
    }

    // Strict comparison direction: `p_whipsaw > P_WHIPSAW_ENTRY_MAX` rejects!
    let p_whip = f64::from(mp25.p_whipsaw);
    let pw_max = P_WHIPSAW_ENTRY_MAX.min(cfg.p_whipsaw_entry_max);
    diag.p_whipsaw = Some(p_whip);
    diag.p_whipsaw_entry_max = pw_max;
    if !p_whip.is_finite() || p_whip > P_WHIPSAW_ENTRY_MAX || p_whip > cfg.p_whipsaw_entry_max {
        diag.reject_reason = Some("P_WHIPSAW_GUARD".to_string());
        diag.base.reason = format!("BLOCK:P_WHIPSAW_GUARD({p_whip:.6}>{P_WHIPSAW_ENTRY_MAX:.6})");
        return (false, -1e9, diag);
    }

    let (ok, prio, base_diag) = check_base_entry_permitted_v2(
        ridge_scorer,
        tau_liq_base,
        tau_tox_base,
        h2_0,
        probs_0,
        side,
        fee_bp,
        spread_bp,
        meso_v2_pkt,
    );
    diag.base = base_diag;
    if ok {
        diag.base.reason = format!(
            "PASS:ARM_S3_EXIT_V25(align={:+.4},v={:+.3},p_whip={p_whip:.4})",
            diag.base.aligned_z.unwrap_or(0.0),
            diag.base.v_ridge.unwrap_or(0.0),
        );
    }
    (ok, prio, diag)
}

#[derive(Debug, Clone, Default)]
pub struct V25EntryCheckDiag {
    pub reject_reason: Option<String>,
    pub v_entry_usdt: Option<f64>,
    pub aligned_z_v25: Option<f64>,
    pub p_whipsaw: Option<f64>,
    pub chasing_isolated_crowding: Option<f64>,
}

/// Full `EntryFiLM` entry gate (`coupling_v2_5_numpy_ref.py:1009-1066`).
#[allow(clippy::too_many_arguments)]
pub fn check_v25_entry_permitted(
    entry_socket: &MesoV25EntryFiLMSocket,
    h2_0: &[f32; H2_DIM_V25],
    probs_0: &[f32; 3],
    side: Side,
    fee_bp: f64,
    spread_bp: f64,
    meso_v25_pkt: Option<&MesoV25Packet>,
    cfg: &CouplingV25PolicyConfig,
    now_sec: Option<f64>,
) -> (bool, f64, V25EntryCheckDiag) {
    let mut diag = V25EntryCheckDiag::default();
    if !fee_bp.is_finite()
        || fee_bp < 0.0
        || !spread_bp.is_finite()
        || spread_bp < 0.0
        || !h2_0.iter().all(|v| v.is_finite())
        || !probs_0.iter().all(|v| v.is_finite())
        || !is_valid_meso_v25_entry_packet(meso_v25_pkt, now_sec, MAX_MESO_PACKET_AGE_SEC, true)
    {
        diag.reject_reason = Some("INVALID_OR_NONFINITE_MESO_PACKET".to_string());
        return (false, -1e9, diag);
    }
    let mp25 = meso_v25_pkt.unwrap();

    let atr0 = mp25.atr15_bps;
    let mae_q80_15m_0 = f64::from(if side.is_long() {
        mp25.dn_q80[1]
    } else {
        mp25.up_q80[1]
    });
    if !atr0.is_finite() || atr0 <= 0.0 || !mae_q80_15m_0.is_finite() || mae_q80_15m_0 < 0.0 {
        diag.reject_reason = Some("NON_FINITE_ENTRY_ATR_OR_MAE".to_string());
        return (false, -1e9, diag);
    }

    let p_liq_dir = f64::from(if side.is_long() {
        mp25.p_liq50_1h[0]
    } else {
        mp25.p_liq50_1h[1]
    });
    let p_tox_dir = f64::from(if side.is_long() {
        mp25.p_tox[1]
    } else {
        mp25.p_tox[0]
    });
    let p_whip = f64::from(mp25.p_whipsaw);
    diag.p_whipsaw = Some(p_whip);

    if p_liq_dir > cfg.tau_liq50_1h || p_tox_dir > cfg.tau_tox || p_whip > cfg.tau_whipsaw {
        diag.reject_reason = Some("RISK_THRESHOLD_EXCEEDED".to_string());
        return (false, -1e9, diag);
    }

    let aligned_z = compute_aligned_z_v25(&mp25.z_edge_h, side);
    diag.aligned_z_v25 = Some(aligned_z);
    if aligned_z < cfg.min_aligned_z_v25 {
        diag.reject_reason = Some("LOW_ALIGNED_Z_V25".to_string());
        return (false, -1e9, diag);
    }

    let Ok((v_score, _out, c24)) =
        entry_socket.score_candidate(h2_0, probs_0, side, fee_bp, spread_bp, mp25)
    else {
        diag.reject_reason = Some("ENTRY_FILM_SCORER_ERROR".to_string());
        return (false, -1e9, diag);
    };
    let chase = f64::from(c24[12]);
    diag.v_entry_usdt = Some(v_score);
    diag.chasing_isolated_crowding = Some(chase);
    if chase > cfg.max_isolated_chase_hazard {
        diag.reject_reason = Some("ISOLATED_CHASE_HAZARD".to_string());
        return (false, v_score, diag);
    }
    (v_score >= cfg.tau_entry_usdt, v_score, diag)
}

// ---------------------------------------------------------------------------
// UnifiedV25PositionStepper (Verbatim 12-Step State Machine)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct V25ActionCounts {
    pub hold: u64,
    pub close: u64,
    pub extend: u64,
    pub lock: u64,
    pub flip: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V25StepSettlement {
    pub exit_sec: i64,
    pub hold_sec: i64,
    pub net_pnl_usdt: f64,
    pub net_roe_pct: f64,
    pub trade_ret_bp: f64,
    pub mfe_roe_pct: f64,
    pub mfe_net_roe_pct: f64,
    pub mae_roe_pct: f64,
    pub mfe_giveback_roe_pct: f64,
    pub notional_usdt: f64,
    pub stacks: usize,
    pub fees_usdt: f64,
    pub sl_bps_used: f64,
    pub phys_cap_bps: f64,
    pub trail_armed: bool,
    pub extend_count: u64,
    pub min_maint_headroom_usdt: f64,
    pub meso_fallback_count: u64,
    pub safe_mode_ticks: u64,
    pub safe_mode_triggered: bool,
    pub round_action_counts: V25ActionCounts,
    pub end_reason: String,
}

#[derive(Debug, Clone)]
pub struct UnifiedV25PositionStepper {
    q_socket: MesoV25LifecycleQSocket,
    cfg: CouplingV25PolicyConfig,
    pub side: Side,
    pub entry_sec: i64,
    pub entry_px: f64,
    pub entry_spread_bp: f64,
    pub fee_bp: f64,
    pub rt_fee_bp: f64,
    pub fee_rate: f64,

    pub margin_usdt: f64,
    pub notional_usdt: f64,
    pub open_fee: f64,
    pub rem_margin: f64,
    pub mmr_usdt: f64,

    pub sl_cap_bps: f64,
    pub phys_cap_bps: f64,
    pub max_quote_gap_sec: i64,

    pub prev_sec: i64,
    pub prev_bid: f64,
    pub prev_ask: f64,

    pub hwm_net_bp: f64,
    pub hwm_gross_bp: f64,
    pub mae_net_bp: f64,
    pub last_net_bp: f64,
    pub lock_armed: bool,
    pub lock_floor_bp: f64,

    /// Local virtual 60s shot-clock countdown (`ARENA_SHOT_CLOCK_SEC = 60`).
    /// Renewed locally to `60` on virtual `EXTEND` (zero WS `EXTEND` spam);
    /// drains to `<= 0` in `SAFE` mode or `10..180s` silence -> emits `ARENA_EXPIRED` -> `CLOSE`.
    pub arena_rem_sec: i64,
    pub extend_count: u64,
    pub min_maint_headroom_usdt: f64,
    pub action_counts: V25ActionCounts,
    pub last_q_values: Option<[f32; 5]>,

    // P1-2 Meso packet fallback & SAFE mode state
    last_valid_meso_pkt: Option<MesoV25Packet>,
    last_valid_mfe_q50_15m: f64,
    last_valid_mfe_q80_15m: Option<f64>,
    pub meso_fallback_count: u64,
    pub safe_mode_active: bool,
    pub safe_mode_ticks: u64,
}

impl UnifiedV25PositionStepper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_socket: MesoV25LifecycleQSocket,
        cfg: CouplingV25PolicyConfig,
        side: Side,
        entry_sec: i64,
        bid0: f64,
        ask0: f64,
        spread_bp0: f64,
        fee_bp: f64,
        atr15_bps_0: f64,
        mae_q80_15m_0: f64,
        max_quote_gap_sec: i64,
        init_meso_v25_pkt: Option<&MesoV25Packet>,
    ) -> Result<Self, V25Error> {
        cfg.validate()?;
        let min_ext = MAX_WS_HEARTBEAT_GAP_SEC + 2;
        if !(min_ext <= cfg.extend_window_sec && cfg.extend_window_sec < ARENA_SHOT_CLOCK_SEC) {
            return Err(V25Error::InvalidConfig(format!(
                "invalid extend_window_sec={}",
                cfg.extend_window_sec
            )));
        }
        if !(bid0.is_finite() && ask0.is_finite() && bid0 > 0.0 && ask0 >= bid0) {
            return Err(V25Error::InvalidQuote(format!(
                "invalid initial BBO: bid0={bid0}, ask0={ask0}"
            )));
        }
        if !spread_bp0.is_finite() || spread_bp0 < 0.0 || !fee_bp.is_finite() || fee_bp < 0.0 {
            return Err(V25Error::NonFiniteInput(format!(
                "invalid spread_bp0={spread_bp0} or fee_bp={fee_bp}"
            )));
        }
        if !atr15_bps_0.is_finite() || atr15_bps_0 <= 0.0 {
            return Err(V25Error::NonFiniteInput(format!(
                "non-finite or non-positive atr15_bps_0={atr15_bps_0}"
            )));
        }
        if !mae_q80_15m_0.is_finite() || mae_q80_15m_0 < 0.0 {
            return Err(V25Error::NonFiniteInput(format!(
                "non-finite or negative mae_q80_15m_0={mae_q80_15m_0}"
            )));
        }

        let entry_px = if side.is_long() { ask0 } else { bid0 };
        let rt_fee_bp = 2.0 * fee_bp;
        let fee_rate = fee_bp * 1e-4;

        let margin_usdt = ISOLATED_50X_MARGIN_USDT;
        let notional_usdt = BASE_NOTIONAL_USDT;
        let open_fee = notional_usdt * fee_rate;
        let rem_margin = margin_usdt - open_fee;
        let mmr_usdt = BITGET_50X_MMR_RATE * notional_usdt;

        let phys_cap_bps = compute_physical_sl_cap_bps(atr15_bps_0)?;
        let env_sl_bps = (rt_fee_bp + 4.0)
            .max(cfg.min_sl_floor_bp)
            .max(cfg.k_mae_q80_hard_sl * mae_q80_15m_0);
        let sl_cap_bps = phys_cap_bps.min(env_sl_bps);
        if !sl_cap_bps.is_finite() || sl_cap_bps <= 0.0 {
            return Err(V25Error::NonFiniteInput(format!(
                "computed invalid sl_cap_bps={sl_cap_bps}"
            )));
        }

        let ex0 = if side.is_long() { bid0 } else { ask0 };
        let gross0_bp = ((ex0 - entry_px) / entry_px.max(1e-12)) * side.sign_f64() * 1e4;
        let upnl0 = notional_usdt * (gross0_bp * 1e-4);
        let cfee0 = (notional_usdt * (ex0 / entry_px.max(1e-12))).max(0.0) * fee_rate;
        let net0_bp = ((upnl0 - open_fee - cfee0) / notional_usdt) * 1e4;

        let lock_floor_bp = -sl_cap_bps;
        if !lock_floor_bp.is_finite() {
            return Err(V25Error::NonFiniteInput(format!(
                "computed non-finite lock_floor_bp={lock_floor_bp}"
            )));
        }

        let mut last_valid_meso_pkt = None;
        let mut last_valid_mfe_q50_15m = GATE_ENV_FLOOR_MFE_Q50_15M_BPS;
        let mut last_valid_mfe_q80_15m = None;
        if let Some(init_pkt) = init_meso_v25_pkt {
            if is_valid_meso_v25_step_packet(
                Some(init_pkt),
                entry_sec as f64,
                MAX_MESO_PACKET_AGE_SEC,
            ) {
                last_valid_meso_pkt = Some(init_pkt.clone());
                let q50 = f64::from(if side.is_long() {
                    init_pkt.up_q50[1]
                } else {
                    init_pkt.dn_q50[1]
                });
                let q80 = f64::from(if side.is_long() {
                    init_pkt.up_q80[1]
                } else {
                    init_pkt.dn_q80[1]
                });
                last_valid_mfe_q50_15m = q50.max(GATE_ENV_FLOOR_MFE_Q50_15M_BPS);
                last_valid_mfe_q80_15m = Some(q80.max(GATE_ENV_FLOOR_MFE_Q80_15M_BPS));
            }
        }

        Ok(Self {
            q_socket,
            cfg,
            side,
            entry_sec,
            entry_px,
            entry_spread_bp: spread_bp0,
            fee_bp,
            rt_fee_bp,
            fee_rate,
            margin_usdt,
            notional_usdt,
            open_fee,
            rem_margin,
            mmr_usdt,
            sl_cap_bps,
            phys_cap_bps,
            max_quote_gap_sec,
            prev_sec: entry_sec,
            prev_bid: bid0,
            prev_ask: ask0,
            hwm_net_bp: net0_bp.max(0.0),
            hwm_gross_bp: gross0_bp.max(0.0),
            mae_net_bp: net0_bp.min(0.0),
            last_net_bp: net0_bp,
            lock_armed: false,
            lock_floor_bp,
            arena_rem_sec: ARENA_SHOT_CLOCK_SEC,
            extend_count: 0,
            min_maint_headroom_usdt: (rem_margin + upnl0 - cfee0) - mmr_usdt,
            action_counts: V25ActionCounts::default(),
            last_q_values: None,
            last_valid_meso_pkt,
            last_valid_mfe_q50_15m,
            last_valid_mfe_q80_15m,
            meso_fallback_count: 0,
            safe_mode_active: false,
            safe_mode_ticks: 0,
        })
    }

    #[inline]
    pub fn q_socket(&self) -> &MesoV25LifecycleQSocket {
        &self.q_socket
    }

    #[inline]
    pub fn liquidation_ret_bp(&self) -> f64 {
        (-self.margin_usdt / self.notional_usdt.max(1e-12)) * 1e4
    }

    fn settle_at(&self, exit_sec: i64, bid_px: f64, ask_px: f64, reason: &str) -> V25StepSettlement {
        let ex_px = if self.side.is_long() { bid_px } else { ask_px };
        let upnl = self.notional_usdt
            * ((ex_px - self.entry_px) / self.entry_px.max(1e-12))
            * self.side.sign_f64();
        let cfee = (self.notional_usdt * (ex_px / self.entry_px.max(1e-12))).max(0.0) * self.fee_rate;
        let raw_net = upnl - self.open_fee - cfee;
        let (net_pnl, net_bp, final_reason) = if raw_net <= -self.margin_usdt {
            (
                -self.margin_usdt,
                self.liquidation_ret_bp(),
                "LIQUIDATED".to_string(),
            )
        } else {
            (raw_net, (raw_net / self.notional_usdt) * 1e4, reason.to_string())
        };
        let hwm = self.hwm_net_bp.max(net_bp);
        let mae = self.mae_net_bp.min(net_bp);
        V25StepSettlement {
            exit_sec,
            hold_sec: exit_sec - self.entry_sec,
            net_pnl_usdt: net_pnl,
            net_roe_pct: net_bp,
            trade_ret_bp: net_bp,
            mfe_roe_pct: hwm,
            mfe_net_roe_pct: hwm,
            mae_roe_pct: mae,
            mfe_giveback_roe_pct: (hwm - net_bp).max(0.0),
            notional_usdt: self.notional_usdt,
            stacks: 1,
            fees_usdt: self.open_fee + cfee,
            sl_bps_used: self.sl_cap_bps,
            phys_cap_bps: self.phys_cap_bps,
            trail_armed: self.lock_armed,
            extend_count: self.extend_count,
            min_maint_headroom_usdt: self.min_maint_headroom_usdt,
            meso_fallback_count: self.meso_fallback_count,
            safe_mode_ticks: self.safe_mode_ticks,
            safe_mode_triggered: self.safe_mode_active,
            round_action_counts: self.action_counts.clone(),
            end_reason: final_reason,
        }
    }

    /// Verbatim 12-step 1Hz causal position stepper matching `UnifiedV25PositionStepper.step_1hz`
    /// (`coupling_v2_5_numpy_ref.py:1235-1530`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_1hz(
        &mut self,
        t_sec: i64,
        bid_t: f64,
        ask_t: f64,
        min_bid_t: f64,
        max_ask_t: f64,
        spread_bp_t: f64,
        z_dir_raw_t: &[f32; 16],
        z_reg_t: &[f32; 16],
        meso_v25_pkt_t: Option<&MesoV25Packet>,
    ) -> Result<Option<V25StepSettlement>, V25Error> {
        // 0. Strict timestamp monotonicity check (P2-6: reject without draining arena_rem_sec)
        let dt = t_sec - self.prev_sec;
        if dt <= 0 {
            return Err(V25Error::NonMonotonicTimestamp {
                t_sec,
                prev_sec: self.prev_sec,
            });
        }

        if !(bid_t.is_finite()
            && ask_t.is_finite()
            && min_bid_t.is_finite()
            && max_ask_t.is_finite()
            && spread_bp_t.is_finite()
            && bid_t > 0.0
            && ask_t >= bid_t
            && min_bid_t > 0.0
            && max_ask_t >= min_bid_t
            && spread_bp_t >= 0.0)
        {
            return Err(V25Error::InvalidQuote(format!(
                "invalid quote at t_sec={t_sec}: bid={bid_t} ask={ask_t} min_bid={min_bid_t} max_ask={max_ask_t} spread_bp={spread_bp_t}"
            )));
        }

        // 1. Sub-second worst-price 50x isolated Bitget MMR liquidation check FIRST (even on gap ticks, P1-3)
        let worst_px = if self.side.is_long() {
            min_bid_t
        } else {
            max_ask_t
        };
        let upnl_w = self.notional_usdt
            * ((worst_px - self.entry_px) / self.entry_px.max(1e-12))
            * self.side.sign_f64();
        let cfee_w =
            (self.notional_usdt * (worst_px / self.entry_px.max(1e-12))).max(0.0) * self.fee_rate;
        let headroom = (self.rem_margin + upnl_w - cfee_w) - self.mmr_usdt;
        if headroom < self.min_maint_headroom_usdt {
            self.min_maint_headroom_usdt = headroom;
        }
        if headroom <= 0.0 {
            self.prev_sec = t_sec;
            self.prev_bid = bid_t;
            self.prev_ask = ask_t;
            let liq_ret_bp = self.liquidation_ret_bp();
            let mae_liq_bp = self.mae_net_bp.min(liq_ret_bp);
            return Ok(Some(V25StepSettlement {
                exit_sec: t_sec,
                hold_sec: t_sec - self.entry_sec,
                net_pnl_usdt: -self.margin_usdt,
                net_roe_pct: liq_ret_bp,
                trade_ret_bp: liq_ret_bp,
                mfe_roe_pct: self.hwm_net_bp,
                mfe_net_roe_pct: self.hwm_net_bp,
                mae_roe_pct: mae_liq_bp,
                mfe_giveback_roe_pct: (self.hwm_net_bp - liq_ret_bp).max(0.0),
                notional_usdt: self.notional_usdt,
                stacks: 1,
                fees_usdt: self.open_fee + cfee_w,
                sl_bps_used: self.sl_cap_bps,
                phys_cap_bps: self.phys_cap_bps,
                trail_armed: self.lock_armed,
                extend_count: self.extend_count,
                min_maint_headroom_usdt: self.min_maint_headroom_usdt,
                meso_fallback_count: self.meso_fallback_count,
                safe_mode_ticks: self.safe_mode_ticks,
                safe_mode_triggered: self.safe_mode_active,
                round_action_counts: self.action_counts.clone(),
                end_reason: "LIQUIDATED".to_string(),
            }));
        }

        // 2. Arrival-price Real-BBO mark-to-market at t_sec
        let ex_px = if self.side.is_long() { bid_t } else { ask_t };
        let gross_bp = ((ex_px - self.entry_px) / self.entry_px.max(1e-12)) * self.side.sign_f64() * 1e4;
        let upnl = self.notional_usdt * (gross_bp * 1e-4);
        let cfee =
            (self.notional_usdt * (ex_px / self.entry_px.max(1e-12))).max(0.0) * self.fee_rate;
        let net_pnl = upnl - self.open_fee - cfee;
        let net_bp = (net_pnl / self.notional_usdt) * 1e4;

        if net_bp > self.hwm_net_bp {
            self.hwm_net_bp = net_bp;
        }
        if gross_bp > self.hwm_gross_bp {
            self.hwm_gross_bp = gross_bp;
        }
        if net_bp < self.mae_net_bp {
            self.mae_net_bp = net_bp;
        }
        self.last_net_bp = net_bp;

        self.prev_sec = t_sec;
        self.prev_bid = bid_t;
        self.prev_ask = ask_t;
        let elapsed = t_sec - self.entry_sec;

        // 3. Hard Safety Stop-Loss BEFORE feed-gap settlement (P1-3)
        if net_bp <= -self.sl_cap_bps {
            return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, "V25_SAFETY_SL")));
        }

        // 4. Feed Disconnect 180s Watchdog settled at arriving `(t_sec, bid_t, ask_t)` (P1-3)
        if dt > self.max_quote_gap_sec {
            return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, "FEED_GAP_END")));
        }

        // 5. Virtual 60s Shot-Clock Expiration BEFORE Q-Socket or EXTEND (P1-4)
        let rem_after_dt = self.arena_rem_sec - dt;
        if rem_after_dt <= 0 {
            self.arena_rem_sec = 0;
            return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, "ARENA_EXPIRED")));
        }
        self.arena_rem_sec = rem_after_dt;

        // 6. Meso Packet Validity (`<= 600s` & finite) -> Last-Valid Fallback -> SAFE Mode (P1-2)
        let micro_ok = z_dir_raw_t.iter().all(|v| v.is_finite())
            && z_reg_t.iter().all(|v| v.is_finite());
        let now_sec_f = t_sec as f64;

        let active_pkt_owned: Option<MesoV25Packet>;
        let in_safe_mode: bool;
        if micro_ok
            && is_valid_meso_v25_step_packet(meso_v25_pkt_t, now_sec_f, MAX_MESO_PACKET_AGE_SEC)
        {
            let pkt = meso_v25_pkt_t.unwrap().clone();
            self.last_valid_meso_pkt = Some(pkt.clone());
            active_pkt_owned = Some(pkt);
            in_safe_mode = false;
        } else if micro_ok
            && is_valid_meso_v25_step_packet(
                self.last_valid_meso_pkt.as_ref(),
                now_sec_f,
                MAX_MESO_PACKET_AGE_SEC,
            )
        {
            self.meso_fallback_count += 1;
            active_pkt_owned = self.last_valid_meso_pkt.clone();
            in_safe_mode = false;
        } else {
            active_pkt_owned = None;
            in_safe_mode = true;
            self.safe_mode_active = true;
            self.safe_mode_ticks += 1;
        }

        // 7A. SAFE Mode: retain SL / LOCK / MAX_HOLD; skip Q-Socket and FORBID EXTEND
        if in_safe_mode {
            if !self.lock_armed {
                if let Some(q80_15) = self.last_valid_mfe_q80_15m {
                    let auto_lock_arm_bp =
                        (self.rt_fee_bp + 8.0).max(self.cfg.k_mfe_q80_auto_lock * q80_15);
                    if self.hwm_net_bp >= auto_lock_arm_bp {
                        self.lock_armed = true;
                    }
                }
            }
            if self.lock_armed {
                let giveback_allow_bp = ((1.0 - self.cfg.lock_retain_frac) * self.hwm_net_bp)
                    .max(0.45 * self.last_valid_mfe_q50_15m);
                self.lock_floor_bp = self
                    .lock_floor_bp
                    .max(self.rt_fee_bp + 1.5)
                    .max(self.hwm_net_bp - giveback_allow_bp);
                if net_bp <= self.lock_floor_bp {
                    return Ok(Some(self.settle_at(
                        t_sec,
                        bid_t,
                        ask_t,
                        "V25_QSOCKET_LOCK_FLOOR",
                    )));
                }
            }
            if elapsed >= self.cfg.max_hold_sec {
                return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, "V25_MAX_HOLD")));
            }
            self.action_counts.hold += 1;
            return Ok(None);
        }

        // 7B. Normal Mode: directional MesoFM v2.5 quantile envelopes with named GATE floors (P2-2)
        let active_pkt = active_pkt_owned.as_ref().unwrap();
        let is_long = self.side.is_long();
        let mfe_q50_5m = f64::from(if is_long {
            active_pkt.up_q50[0]
        } else {
            active_pkt.dn_q50[0]
        })
        .max(GATE_ENV_FLOOR_MFE_Q50_5M_BPS);
        let mfe_q50_15m = f64::from(if is_long {
            active_pkt.up_q50[1]
        } else {
            active_pkt.dn_q50[1]
        })
        .max(GATE_ENV_FLOOR_MFE_Q50_15M_BPS);
        let mfe_q80_15m = f64::from(if is_long {
            active_pkt.up_q80[1]
        } else {
            active_pkt.dn_q80[1]
        })
        .max(GATE_ENV_FLOOR_MFE_Q80_15M_BPS);
        let mae_q80_5m = f64::from(if is_long {
            active_pkt.dn_q80[0]
        } else {
            active_pkt.up_q80[0]
        })
        .max(GATE_ENV_FLOOR_MAE_Q80_5M_BPS);
        self.last_valid_mfe_q50_15m = mfe_q50_15m;
        self.last_valid_mfe_q80_15m = Some(mfe_q80_15m);

        // 8. Auto-arm dynamic profit lock once peak reaches MFE_q80_15m saturation
        let auto_lock_arm_bp =
            (self.rt_fee_bp + 8.0).max(self.cfg.k_mfe_q80_auto_lock * mfe_q80_15m);
        if !self.lock_armed && self.hwm_net_bp >= auto_lock_arm_bp {
            self.lock_armed = true;
        }

        // 9. Enforce dynamic envelope-breathing profit lock floor
        if self.lock_armed {
            let giveback_allow_bp = ((1.0 - self.cfg.lock_retain_frac) * self.hwm_net_bp)
                .max(0.45 * mfe_q50_15m);
            self.lock_floor_bp = self
                .lock_floor_bp
                .max(self.rt_fee_bp + 1.5)
                .max(self.hwm_net_bp - giveback_allow_bp);
            if net_bp <= self.lock_floor_bp {
                return Ok(Some(self.settle_at(
                    t_sec,
                    bid_t,
                    ask_t,
                    "V25_QSOCKET_LOCK_FLOOR",
                )));
            }
        }

        // 10. Proactive strategy-side Max Hold Horizon (`1800s`)
        if elapsed >= self.cfg.max_hold_sec {
            return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, "V25_MAX_HOLD")));
        }

        // 11. Unified Envelope-Gated CLOSE-Anchored Lifecycle Q-Socket Decision
        if elapsed >= self.cfg.min_hold_q_eval_sec {
            let lc_clean = build_lifecycle_lc_clean_16(
                self.side,
                net_bp,
                self.hwm_net_bp,
                self.mae_net_bp,
                elapsed as f64,
                self.cfg.max_hold_sec as f64,
                self.fee_bp,
                spread_bp_t,
                self.entry_spread_bp,
                1,
            )?;
            let meso_env = build_meso_v25_envelope_12(
                self.side,
                net_bp,
                self.hwm_net_bp,
                self.hwm_gross_bp,
                self.mae_net_bp,
                self.fee_bp,
                spread_bp_t,
                &active_pkt.z_edge_h,
                &active_pkt.up_q50,
                &active_pkt.up_q80,
                &active_pkt.dn_q50,
                &active_pkt.dn_q80,
                &active_pkt.p_tox,
                active_pkt.p_whipsaw,
                &active_pkt.xsec10,
                &active_pkt.rwa_gap8,
            )?;
            let qv = self
                .q_socket
                .predict_q_step(z_dir_raw_t, z_reg_t, &lc_clean, &meso_env)?;
            self.last_q_values = Some(qv);

            let profit_arm_bp =
                (self.rt_fee_bp + 4.5).max(self.cfg.k_mfe_q50_profit_gate * mfe_q50_15m);
            let profit_gate_ready =
                (self.hwm_net_bp >= profit_arm_bp) && (net_bp >= self.rt_fee_bp + 2.0);

            let adverse_env_bp =
                (self.rt_fee_bp + 5.0).max(self.cfg.k_mae_q80_5m_adverse_gate * mae_q80_5m);
            let adverse_env_breached = net_bp <= -adverse_env_bp;
            let stalled_impulse = (elapsed >= self.cfg.stall_eval_sec)
                && (self.hwm_net_bp < 4.0f64.max(0.40 * mfe_q50_5m))
                && (net_bp <= -(self.rt_fee_bp + 3.0));

            let can_lock =
                !self.lock_armed && profit_gate_ready && (net_bp >= self.cfg.lock_min_net_bp);
            let needs_extend = self.arena_rem_sec <= self.cfg.extend_window_sec;
            let q_cont = f64::from(if needs_extend {
                qv[ACTION_EXTEND_V25]
            } else {
                qv[ACTION_HOLD_V25]
            });
            let q_close = f64::from(qv[ACTION_CLOSE_V25]);
            let q_lock = if can_lock {
                f64::from(qv[ACTION_LOCK_V25])
            } else {
                -1e30
            };
            let q_margin = self.cfg.q_close_margin_usdt;

            if profit_gate_ready && (q_close >= q_cont.max(q_lock) + q_margin) {
                self.action_counts.close += 1;
                return Ok(Some(self.settle_at(
                    t_sec,
                    bid_t,
                    ask_t,
                    "V25_QSOCKET_PROFIT_CLOSE",
                )));
            }

            if (adverse_env_breached || stalled_impulse) && (q_close >= q_cont + q_margin) {
                self.action_counts.close += 1;
                let tag = if adverse_env_breached {
                    "V25_QSOCKET_ADVERSE_CUT"
                } else {
                    "V25_QSOCKET_STALL_CUT"
                };
                return Ok(Some(self.settle_at(t_sec, bid_t, ask_t, tag)));
            }

            if can_lock && (q_lock >= q_cont) {
                self.lock_armed = true;
                let gb_allow = ((1.0 - self.cfg.lock_retain_frac) * self.hwm_net_bp)
                    .max(0.45 * mfe_q50_15m);
                self.lock_floor_bp = self
                    .lock_floor_bp
                    .max(self.rt_fee_bp + 1.5)
                    .max(self.hwm_net_bp - gb_allow);
                self.action_counts.lock += 1;
            }
        }

        // 12. Local Virtual Zero-Fee 60s Shot-Clock Renewal (`EXTEND`, zero WS traffic)
        if self.arena_rem_sec <= self.cfg.extend_window_sec {
            self.arena_rem_sec = ARENA_SHOT_CLOCK_SEC;
            self.extend_count += 1;
            self.action_counts.extend += 1;
        } else {
            self.action_counts.hold += 1;
        }
        Ok(None)
    }

    pub fn force_close(&self, reason: &str) -> V25StepSettlement {
        self.settle_at(self.prev_sec, self.prev_bid, self.prev_ask, reason)
    }
}

/// Offline 1Hz trajectory simulator mirroring `simulate_unified_v25_qsocket_trade`
/// (`coupling_v2_5_engine.py:558-660`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_unified_v25_qsocket_trade(
    q_socket: &MesoV25LifecycleQSocket,
    cfg: &CouplingV25PolicyConfig,
    fee_bp: f64,
    side: Side,
    entry_sec: i64,
    act_sec: &[i64],
    act_bid: &[f64],
    act_ask: &[f64],
    act_min_bid: &[f64],
    act_max_ask: &[f64],
    act_spread_bp: &[f64],
    act_h2: &[[f32; H2_DIM_V25]],
    act_v25_idx: &[i64],
    pk_v25: &[MesoV25Packet],
    idx0_act: usize,
) -> Result<V25StepSettlement, V25Error> {
    let n_pkts = pk_v25.len();
    let i_v25_0 = act_v25_idx[idx0_act];
    if i_v25_0 < 0 || (i_v25_0 as usize) >= n_pkts {
        return Err(V25Error::InvalidConfig(format!(
            "out-of-bounds entry act_v25_idx={i_v25_0} (n_pkts={n_pkts})"
        )));
    }
    let mpkt_0 = &pk_v25[i_v25_0 as usize];
    let atr0 = mpkt_0.atr15_bps;
    let mae_q80_0 = f64::from(if side.is_long() {
        mpkt_0.dn_q80[1]
    } else {
        mpkt_0.up_q80[1]
    });

    let mut stepper = UnifiedV25PositionStepper::new(
        q_socket.clone(),
        cfg.clone(),
        side,
        entry_sec,
        act_bid[idx0_act],
        act_ask[idx0_act],
        act_spread_bp[idx0_act],
        fee_bp,
        atr0,
        mae_q80_0,
        MAX_QUOTE_GAP_SEC,
        Some(mpkt_0),
    )?;

    let lim_sec = entry_sec + cfg.max_hold_sec + 2;
    let lim_act = act_sec.partition_point(|&s| s <= lim_sec).min(act_sec.len());
    let slice_end = (idx0_act + 1).max(lim_act);
    let (z_dir_all, z_reg_all) = q_socket.precompute_episode_h2(&act_h2[idx0_act..slice_end]);

    for k in (idx0_act + 1)..lim_act {
        let rel = k - idx0_act;
        let m_idx = act_v25_idx[k];
        let mpkt_t = if m_idx >= 0 && (m_idx as usize) < n_pkts {
            Some(&pk_v25[m_idx as usize])
        } else {
            None
        };
        if let Some(res) = stepper.step_1hz(
            act_sec[k],
            act_bid[k],
            act_ask[k],
            act_min_bid[k],
            act_max_ask[k],
            act_spread_bp[k],
            &z_dir_all[rel],
            &z_reg_all[rel],
            mpkt_t,
        )? {
            return Ok(res);
        }
    }

    Ok(stepper.force_close("DAY_END"))
}
