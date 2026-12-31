//! Route B Stage 4 (`policy_version = 5`, `MesoFM v2.5` + `Arm_S3_Exit`) Mandatory Gates:
//!   - Startup Hard Verification (all 4 frozen artifacts, zero `debug_assert`, `p_whipsaw` strict
//!     direction `>`, `SNIPED_POLICY_VERSION=4|5` 1-second rollback);
//!   - **Gate A**: `MesoFM v2.5` features (`SMC+ClearAir`, `x_ctx 32D`, `x_regime 20D`, `rwa_gap8`,
//!     DST 2024..2028 + no-NYSE-holiday exactness, LOO `xsec10` + `0.0 ULP` self-poison invariance,
//!     72-symbol synchronized `t_barrier_ms` + timed-out `inactive` exclusion) and all 24 `MesoFMV25`
//!     output heads incl. `p_whipsaw` vs `PureNumpyMesoFMV25` (`<= 1e-6`);
//!   - **Gate B**: `MesoV25LifecycleQSocket` & `MesoV25EntryFiLMSocket` raw `<= 1e-6` parity vs
//!     `PureNumpyCouplingV25Bundle`, `CLOSE` anchor `0.0`, `lc16[10:13]` poison `0.0 ULP`, frozen
//!     prior immutability, plus complete Opus 5.5 boundary suite (entry/in-pos NaN, stale `>600s`
//!     fallback -> `SAFE` mode -> virtual `ARENA_EXPIRED` `<= 60s` -> live `v5` emits `CLOSE` with
//!     zero WS `EXTEND`, local virtual 60s renewal + proactive `max_hold_sec = 1800`, `FEED_GAP_END`
//!     priority `MMR Liq -> Arrival Mark -> SL -> FEED_GAP_END`, dynamic `liquidation_ret_bp`,
//!     non-monotonic `dt <= 0` rejection, strict `Side`, and floor separation);
//!   - **Gate C**: Full Rust replay of all 188 pure-model live trajectories from 196 PG settled rounds
//!     (`live_dec30_31_trajectories.pkl`), asserting exact `180` executed / `8` `p_whipsaw` blocked
//!     (incl. 4/4 US RTH open massacre trades `{8, 13, 14, 15}`), 180/180 `end_reason` & `hold_sec`
//!     match, and portfolio Net PnL vs Python (`+$34.835856` / `+$34.84`) within `<= 1e-4 USDT`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use sniped_mesomicro::kernels::regime::{prepare_1m_arrays, Raw1mCandles};
use sniped_mesomicro::meso_updater::{
    extract_symbol_v25_barrier_features, finalize_v25_barrier_snapshot, PreparedV25BarrierSymbol,
};
use sniped_mesomicro::models::{load_shadow_bundle, ShadowBundle};
use sniped_mesomicro::npz::NpzArchive;
use sniped_mesomicro::runtime::resolve_policy_version;
use sniped_mesomicro::strategy::{
    GroupAConcurrencyCoordinator, LiveBar1s, MesoLivePacket, MesoMicroV2Strategy, MesoStateStore,
    TickInput,
};
use sniped_mesomicro::universe::{
    StrategyTrack, CLIENT_POLICY_VERSION, CLIENT_POLICY_VERSION_V5,
};
use sniped_mesomicro::v25::features::{
    america_new_york_utcoffset_sec_v25, build_entry_film_cond_24, build_lifecycle_lc_clean_16,
    build_meso_v25_envelope_12, compute_loo_cross_sectional_features_10,
    compute_rwa_session_gap_features_8, SymXsecCausalSeries,
};
use sniped_mesomicro::v25::stepper::{
    check_s3_exit_entry_permitted, is_valid_meso_v25_entry_packet,
    simulate_unified_v25_qsocket_trade, MesoV25Packet, UnifiedV25PositionStepper,
};
use sniped_mesomicro::v25::{
    load_v25_bundle, Side, V25Bundle, V25Error, ACTION_CLOSE_V25, FEAT_ENV_FLOOR_MAE_Q80_15M_BPS,
    FEAT_ENV_FLOOR_MAE_Q80_5M_BPS, FEAT_ENV_FLOOR_MFE_Q50_15M_BPS, FEAT_ENV_FLOOR_MFE_Q80_15M_BPS,
    GATE_ENV_FLOOR_MAE_Q80_5M_BPS, GATE_ENV_FLOOR_MFE_Q50_15M_BPS, GATE_ENV_FLOOR_MFE_Q50_5M_BPS,
    GATE_ENV_FLOOR_MFE_Q80_15M_BPS, H2_DIM_V25, MAX_MESO_PACKET_AGE_SEC, MAX_QUOTE_GAP_SEC,
    N_REGIME_FEAT_V25, P_WHIPSAW_ENTRY_MAX,
};

const REF_PLAYER_DIR: &str = "/work/dev/orion-mesofm/sniped_v2_player";
const MESO_V25_FROZEN_NPZ: &str = "/work/dev/orion-mesofm/mesofm_v2_5/mesofm_v2_5_frozen.npz";
const COUPLING_V25_FROZEN_NPZ: &str =
    "/work/dev/orion-mesofm/coupling_v2_5/coupling_v2_5_frozen.npz";
const COUPLING_V25_MANIFEST_JSON: &str =
    "/work/dev/orion-mesofm/coupling_v2_5/coupling_v2_5_manifest.json";
const WHIPSAW_CALIBRATION_JSON: &str =
    "/work/dev/orion-mesofm/coupling_v2_5/sep2026_p_whipsaw_calibration.json";
const LIVE_TRAJ_PKL: &str =
    "/work/dev/orion-mesofm/coupling_v2_5/cache/live_dec30_31_trajectories.pkl";
const ORION_PYTHON_BIN: &str = "/work/dev/orion-mesofm/.venv/bin/python";

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("v25_gate_a_b_parity_fixture.npz")
}

fn load_real_v4_bundle() -> Arc<ShadowBundle> {
    let dir = Path::new(REF_PLAYER_DIR);
    Arc::new(
        load_shadow_bundle(
            &dir.join("shadow_v2_models_frozen.npz"),
            Some(&dir.join("shadow_v2_bundle_manifest.json")),
            Some(&dir.join("meso_universe_omd72.json")),
        )
        .expect("load frozen v4 ShadowBundle"),
    )
}

fn load_real_v25_bundle() -> Arc<V25Bundle> {
    Arc::new(
        load_v25_bundle(
            Path::new(MESO_V25_FROZEN_NPZ),
            Path::new(COUPLING_V25_FROZEN_NPZ),
            Path::new(COUPLING_V25_MANIFEST_JSON),
            Path::new(WHIPSAW_CALIBRATION_JSON),
        )
        .expect("load frozen v2.5 V25Bundle"),
    )
}

struct TempPathGuard(PathBuf);

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if self.0.is_dir() {
            let _ = fs::remove_dir_all(&self.0);
        } else if self.0.exists() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0f64, f64::max)
}

fn max_norm_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs() / f64::from(y).abs().max(1.0))
        .fold(0.0f64, f64::max)
}

fn make_synthetic_1hz_bars(start_sec: i64, n: usize, base_px: f64, spread_bps: f64) -> Vec<LiveBar1s> {
    let mut bars = Vec::with_capacity(n);
    for i in 0..n {
        let ep = start_sec + i as i64;
        let px = base_px * (1.0 + 0.0001 * ((i as f64) * 0.17).sin());
        let half = px * (spread_bps * 0.5 * 1e-4);
        let dt = chrono::DateTime::<chrono::Utc>::from_timestamp(ep, 0)
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
        bars.push(LiveBar1s {
            open: px,
            high: px + half * 1.5,
            low: px - half * 1.5,
            close: px,
            volume: 25.0,
            flow: 4.0,
            timestamp: dt,
            epoch_sec: ep,
            bid: Some(px - half),
            ask: Some(px + half),
            bid_qty: Some(5.0),
            ask_qty: Some(5.0),
        });
    }
    bars
}

fn make_valid_v25_pkt(sym: &str, bar_close_ts_ms: i64, p_whipsaw: f32) -> MesoV25Packet {
    MesoV25Packet {
        symbol: sym.to_string(),
        bar_close_ts_ms,
        computed_at_ms: bar_close_ts_ms,
        infer_ms: 0.25,
        atr15_bps: 22.0,
        z_meso: [0.05; 64],
        z_regime: [0.02; 16],
        mu_ret_bps: [2.0, 6.0, 10.0, 15.0],
        sigma_ret_bps: [14.0, 22.0, 32.0, 48.0],
        z_edge_h: [0.15, 0.28, 0.32, 0.35],
        up_q50: [10.0, 22.0, 32.0, 48.0],
        up_q80: [18.0, 40.0, 58.0, 82.0],
        dn_q50: [9.0, 18.0, 28.0, 42.0],
        dn_q80: [16.0, 30.0, 46.0, 68.0],
        p_liq50_1h: [0.04, 0.05],
        p_tox: [0.08, 0.09],
        p_whipsaw,
        xsec10: [0.0; 10],
        rwa_gap8: [0.0; 8],
    }
}

fn make_valid_v2_pkt(sym: &str, bar_close_ts_ms: i64) -> MesoLivePacket {
    MesoLivePacket {
        symbol: sym.to_string(),
        bar_close_ts_ms,
        computed_at_ms: bar_close_ts_ms,
        infer_ms: 0.2,
        z_meso: [0.0; 64],
        z_regime: [0.0; 16],
        z_edge_h: [0.20, 0.25, 0.35, 0.45],
        mu_h: [5.0, 10.0, 20.0, 35.0],
        sigma_h: [15.0, 25.0, 40.0, 65.0],
        p_liq50_1h: [0.03, 0.03],
        p_liq50_3h: [0.05, 0.05],
        p_tox: [0.06, 0.06],
        atr15_bps: 22.0,
    }
}

// ============================================================================
// 0. Startup Hard Verification (All 4 Artifacts), Strict `>` & v4 Rollback
// ============================================================================

#[test]
fn test_v25_startup_hard_verification_and_v4_rollback() {
    let v4_bundle = load_real_v4_bundle();
    let v25_bundle = load_real_v25_bundle();

    assert!((P_WHIPSAW_ENTRY_MAX - 0.124354).abs() < 1e-12);
    assert_eq!(
        v25_bundle.lifecycle_q_socket.non_close_mask(),
        [1.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32]
    );
    assert!(v25_bundle.lifecycle_q_socket.is_frozen());
    let mut cloned_q = v25_bundle.lifecycle_q_socket.clone();
    assert!(matches!(
        cloned_q.set_action_prior([0.0; 5]),
        Err(V25Error::FrozenImmutable(_))
    ));

    // Create temp copy of all 4 artifacts and verify hard `Err` on tampering each one
    let tmp_dir = std::env::temp_dir().join(format!(
        "sniped_v25_startup_verify_{}",
        std::process::id()
    ));
    let _guard = TempPathGuard(tmp_dir.clone());
    fs::create_dir_all(&tmp_dir).unwrap();

    let p_meso = tmp_dir.join("mesofm_v2_5_frozen.npz");
    let p_coup = tmp_dir.join("coupling_v2_5_frozen.npz");
    let p_man = tmp_dir.join("coupling_v2_5_manifest.json");
    let p_cal = tmp_dir.join("sep2026_p_whipsaw_calibration.json");
    fs::copy(MESO_V25_FROZEN_NPZ, &p_meso).unwrap();
    fs::copy(COUPLING_V25_FROZEN_NPZ, &p_coup).unwrap();
    fs::copy(COUPLING_V25_MANIFEST_JSON, &p_man).unwrap();
    fs::copy(WHIPSAW_CALIBRATION_JSON, &p_cal).unwrap();
    assert!(load_v25_bundle(&p_meso, &p_coup, &p_man, &p_cal).is_ok());

    // 1. Corrupt 1 byte of `mesofm_v2_5_frozen.npz` -> hard Err(ArtifactHashMismatch)
    {
        let p_bad = tmp_dir.join("meso_bad.npz");
        let mut raw = fs::read(&p_meso).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&p_bad, raw).unwrap();
        let res = load_v25_bundle(&p_bad, &p_coup, &p_man, &p_cal);
        assert!(
            matches!(res, Err(V25Error::ArtifactHashMismatch { .. })),
            "expected ArtifactHashMismatch for corrupted meso npz, got {res:?}"
        );
    }

    // 2. Corrupt 1 byte of `coupling_v2_5_frozen.npz` -> hard Err(ArtifactHashMismatch)
    {
        let p_bad = tmp_dir.join("coup_bad.npz");
        let mut raw = fs::read(&p_coup).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&p_bad, raw).unwrap();
        let res = load_v25_bundle(&p_meso, &p_bad, &p_man, &p_cal);
        assert!(
            matches!(res, Err(V25Error::ArtifactHashMismatch { .. })),
            "expected ArtifactHashMismatch for corrupted coupling npz, got {res:?}"
        );
    }

    // 3. Tamper `p_whipsaw_entry_max` in `coupling_v2_5_manifest.json` -> hard Err
    {
        let p_bad = tmp_dir.join("manifest_bad.json");
        let mut v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&p_man).unwrap()).unwrap();
        v["locked_policy_config"]["p_whipsaw_entry_max"] = serde_json::json!(0.25);
        fs::write(&p_bad, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let res = load_v25_bundle(&p_meso, &p_coup, &p_bad, &p_cal);
        assert!(
            matches!(res, Err(V25Error::ManifestMismatch(_))),
            "expected ManifestMismatch for tampered manifest p_whipsaw_entry_max, got {res:?}"
        );
    }

    // 4. Tamper `locked_p_whipsaw_entry_max` in `sep2026_p_whipsaw_calibration.json` -> hard Err
    {
        let p_bad = tmp_dir.join("calib_bad.json");
        let mut v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&p_cal).unwrap()).unwrap();
        v["locked_p_whipsaw_entry_max"] = serde_json::json!(0.15);
        fs::write(&p_bad, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let res = load_v25_bundle(&p_meso, &p_coup, &p_man, &p_bad);
        assert!(
            matches!(res, Err(V25Error::CalibrationMismatch(_))),
            "expected CalibrationMismatch for tampered calibration json, got {res:?}"
        );
    }

    // 5. Strict `p_whipsaw > P_WHIPSAW_ENTRY_MAX` rejection boundary
    let now_sec = 1_798_642_800.0;
    let now_ms = (now_sec * 1000.0) as i64;
    let mp2 = make_valid_v2_pkt("BTC", now_ms);
    let h2_zero = [0.0f32; H2_DIM_V25];
    let probs = [0.05f32, 0.90f32, 0.05f32];
    // Exactly at threshold (0.124354f32 <= 0.124354f64): NOT blocked by P_WHIPSAW_GUARD
    let mp25_at = make_valid_v25_pkt("BTC", now_ms, 0.124354f32);
    let (_, _, diag_at) = check_s3_exit_entry_permitted(
        &v4_bundle.ridge_scorer,
        0.20,
        0.35,
        &h2_zero,
        &probs,
        Side::Long,
        1.5,
        1.0,
        Some(&mp2),
        Some(&mp25_at),
        &v25_bundle.policy_cfg,
        Some(now_sec),
    );
    assert_ne!(
        diag_at.reject_reason.as_deref(),
        Some("P_WHIPSAW_GUARD"),
        "p_whipsaw == 0.124354f32 must NOT trigger P_WHIPSAW_GUARD"
    );

    // Strictly above threshold (`0.1243542f32 > 0.124354f64`): MUST reject with P_WHIPSAW_GUARD
    let mp25_above = make_valid_v25_pkt("BTC", now_ms, 0.1243542f32);
    let (ok_above, _, diag_above) = check_s3_exit_entry_permitted(
        &v4_bundle.ridge_scorer,
        0.20,
        0.35,
        &h2_zero,
        &probs,
        Side::Long,
        1.5,
        1.0,
        Some(&mp2),
        Some(&mp25_above),
        &v25_bundle.policy_cfg,
        Some(now_sec),
    );
    assert!(!ok_above);
    assert_eq!(diag_above.reject_reason.as_deref(), Some("P_WHIPSAW_GUARD"));

    // 6. `SNIPED_POLICY_VERSION` resolution & v4 rollback coexistence
    let env_v4 = tmp_dir.join("rollback_v4.env");
    fs::write(&env_v4, "SNIPED_POLICY_VERSION=4\n").unwrap();
    assert_eq!(resolve_policy_version(Some(4), &env_v4).unwrap(), 4);
    assert_eq!(resolve_policy_version(Some(5), &env_v4).unwrap(), 5);
    assert!(resolve_policy_version(Some(3), &env_v4).is_err());
    assert!(resolve_policy_version(Some(6), &env_v4).is_err());

    let store = MesoStateStore::new();
    let coord = GroupAConcurrencyCoordinator::default();
    let s_v4 =
        MesoMicroV2Strategy::new("BTC-USDT", v4_bundle.clone(), store.clone(), coord.clone(), 65)
            .unwrap();
    assert_eq!(s_v4.policy_version, CLIENT_POLICY_VERSION);
    assert_eq!(s_v4.track, StrategyTrack::Arm5HighRr);
    assert!(!s_v4.is_v5());

    let s_v5 = MesoMicroV2Strategy::new_v5(
        "BTC-USDT",
        v4_bundle,
        v25_bundle,
        store,
        coord,
        65,
    )
    .unwrap();
    assert_eq!(s_v5.policy_version, CLIENT_POLICY_VERSION_V5);
    assert_eq!(s_v5.track, StrategyTrack::ArmS3ExitV25);
    assert!(s_v5.is_v5());
}

// ============================================================================
// Gate A: MesoFM v2.5 Features (`SMC+ClearAir`, `x_ctx`, `x_regime`, `rwa_gap8`,
//         LOO `xsec10`, 72-Symbol Barrier) & Backbone Heads vs Python `<= 1e-6`
// ============================================================================

#[test]
fn gate_a_mesofm_v25_features_xsec10_rwa_gap8_and_backbone_parity_le_1e6() {
    let fix_path = fixture_path();
    assert!(
        fix_path.is_file(),
        "Missing Gate A/B fixture: {}",
        fix_path.display()
    );
    let z = NpzArchive::load(&fix_path).expect("load Gate A/B fixture");
    let v4_bundle = load_real_v4_bundle();
    let v25_bundle = load_real_v25_bundle();
    let m25 = &v25_bundle.meso_v25_model;

    let syms8 = ["BTC", "ETH", "SOL", "NEAR", "NVDA", "SPY", "SQQQ", "XAU"];
    let eval_grid = z.get_i64("ga_eval_grid_ms").unwrap().1;
    let fee_rts = z.get_f64("ga_fee_rt_bps").unwrap().1;
    assert_eq!(eval_grid.len(), 4);

    // 1. DST (2024..2028) & No-NYSE-Holiday exactness
    let dst_secs = z.get_i64("ga_dst_secs").unwrap().1;
    let dst_offs_ref = z.get_i64("ga_dst_offsets_sec").unwrap().1;
    for (&sec, &exp_off) in dst_secs.iter().zip(dst_offs_ref.iter()) {
        let got_off = america_new_york_utcoffset_sec_v25(sec);
        assert_eq!(
            got_off, exp_off,
            "NY UTC offset mismatch at epoch_sec={sec}: got {got_off} != {exp_off}"
        );
    }
    let xmas_raw = Raw1mCandles {
        open_time_ms: z.get_i64("ga_xmas_raw__open_time_ms").unwrap().1.to_vec(),
        open: z.get_f64("ga_xmas_raw__open").unwrap().1.to_vec(),
        high: z.get_f64("ga_xmas_raw__high").unwrap().1.to_vec(),
        low: z.get_f64("ga_xmas_raw__low").unwrap().1.to_vec(),
        close: z.get_f64("ga_xmas_raw__close").unwrap().1.to_vec(),
        volume: z.get_f64("ga_xmas_raw__volume").unwrap().1.to_vec(),
        quote_volume: Some(z.get_f64("ga_xmas_raw__quote_volume").unwrap().1.to_vec()),
        taker_buy_base_vol: Some(
            z.get_f64("ga_xmas_raw__taker_buy_base_vol")
                .unwrap()
                .1
                .to_vec(),
        ),
        trade_count: Some(z.get_i64("ga_xmas_raw__trade_count").unwrap().1.to_vec()),
    };
    let b1_xmas = prepare_1m_arrays(&xmas_raw, 5);
    let xmas_td = z.get_i64("ga_xmas_td_ms").unwrap().1;
    let xmas_i1: Vec<usize> = z
        .get_i64("ga_xmas_i1")
        .unwrap()
        .1
        .iter()
        .map(|&v| v as usize)
        .collect();
    let xmas_ref = z.get_f32("ga_xmas_rwa_gap8").unwrap().1;
    let xmas_got = compute_rwa_session_gap_features_8(xmas_td, &xmas_i1, &b1_xmas).unwrap();
    let xmas_flat: Vec<f32> = xmas_got.iter().flatten().copied().collect();
    let err_xmas_gap8 = max_abs_diff_f32(&xmas_flat, xmas_ref);
    assert!(
        err_xmas_gap8 <= 1e-6,
        "Christmas weekday (no NYSE holiday) rwa_gap8 mismatch: {err_xmas_gap8:.3e}"
    );
    // Explicitly confirm Dec 25 14:30 UTC (`xmas_got[0]`) has `rth_open_prox = 1.0` and
    // Dec 25 14:35 UTC (`xmas_got[1]`) has `exp(-5/30) > 0.84` (no NYSE holiday calendar!)
    assert!(
        (xmas_got[0][2] - 1.0f32).abs() <= 1e-6,
        "Dec-25 weekday 14:30Z must have rth_open_prox=1.0 (no holiday calendar), got {}",
        xmas_got[0][2]
    );
    assert!(
        (xmas_got[1][2] - (-5.0f32 / 30.0f32).exp()).abs() <= 1e-6,
        "Dec-25 weekday 14:35Z must have rth_open_prox=exp(-5/30), got {}",
        xmas_got[1][2]
    );

    // 2. End-to-end 8-symbol Crypto + RWA feature extraction + LOO xsec10 + MesoFMV25 forward
    let mut max_err_smc = 0.0f64;
    let mut max_err_xctx = 0.0f64;
    let mut max_err_xreg20 = 0.0f64;
    let mut max_err_rwa_gap8 = 0.0f64;
    let mut max_err_xsec10 = 0.0f64;
    let mut max_err_prob_edge = 0.0f64;
    let mut max_err_z_emb = 0.0f64;
    let mut max_err_p_whipsaw = 0.0f64;
    let mut max_norm_all_heads = 0.0f64;

    // Load 8 symbols' raw 1m candles once
    let mut raws8: Vec<Raw1mCandles> = Vec::with_capacity(syms8.len());
    for sym in &syms8 {
        raws8.push(Raw1mCandles {
            open_time_ms: z
                .get_i64(&format!("ga_raw__{sym}__open_time_ms"))
                .unwrap()
                .1
                .to_vec(),
            open: z.get_f64(&format!("ga_raw__{sym}__open")).unwrap().1.to_vec(),
            high: z.get_f64(&format!("ga_raw__{sym}__high")).unwrap().1.to_vec(),
            low: z.get_f64(&format!("ga_raw__{sym}__low")).unwrap().1.to_vec(),
            close: z
                .get_f64(&format!("ga_raw__{sym}__close"))
                .unwrap()
                .1
                .to_vec(),
            volume: z
                .get_f64(&format!("ga_raw__{sym}__volume"))
                .unwrap()
                .1
                .to_vec(),
            quote_volume: Some(
                z.get_f64(&format!("ga_raw__{sym}__quote_volume"))
                    .unwrap()
                    .1
                    .to_vec(),
            ),
            taker_buy_base_vol: Some(
                z.get_f64(&format!("ga_raw__{sym}__taker_buy_base_vol"))
                    .unwrap()
                    .1
                    .to_vec(),
            ),
            trade_count: Some(
                z.get_i64(&format!("ga_raw__{sym}__trade_count"))
                    .unwrap()
                    .1
                    .to_vec(),
            ),
        });
    }

    for (k, &td_ms) in eval_grid.iter().enumerate() {
        let mut preps: Vec<PreparedV25BarrierSymbol> = Vec::with_capacity(syms8.len());
        let mut xsec_in_k: Vec<SymXsecCausalSeries> = Vec::with_capacity(syms8.len());

        for (si, sym) in syms8.iter().enumerate() {
            let (prep, xsec_s) = extract_symbol_v25_barrier_features(
                &raws8[si],
                sym,
                fee_rts[si],
                td_ms,
                m25.enc_1m.seq_len,
                m25.enc_3m.seq_len,
                m25.enc_5m.seq_len,
                m25.enc_15m.seq_len,
            )
            .unwrap_or_else(|| panic!("extract_symbol_v25_barrier_features failed for {sym} @ {td_ms}"));

            let ref_x1 = z.get_f32(&format!("ga_ref__{sym}__x1")).unwrap().1;
            let ref_x3 = z.get_f32(&format!("ga_ref__{sym}__x3")).unwrap().1;
            let ref_x5 = z.get_f32(&format!("ga_ref__{sym}__x5")).unwrap().1;
            let ref_x15 = z.get_f32(&format!("ga_ref__{sym}__x15")).unwrap().1;
            let ref_xctx = z.get_f32(&format!("ga_ref__{sym}__x_ctx")).unwrap().1;
            let ref_xreg20 = z.get_f32(&format!("ga_ref__{sym}__x_reg20")).unwrap().1;
            let ref_gap8 = z.get_f32(&format!("ga_ref__{sym}__rwa_gap8")).unwrap().1;

            max_err_smc = max_err_smc
                .max(max_abs_diff_f32(&prep.x1, &ref_x1[k * 510..(k + 1) * 510]))
                .max(max_abs_diff_f32(&prep.x3, &ref_x3[k * 340..(k + 1) * 340]))
                .max(max_abs_diff_f32(&prep.x5, &ref_x5[k * 408..(k + 1) * 408]))
                .max(max_abs_diff_f32(&prep.x15, &ref_x15[k * 816..(k + 1) * 816]));
            max_err_xctx =
                max_err_xctx.max(max_abs_diff_f32(&prep.x_ctx, &ref_xctx[k * 32..(k + 1) * 32]));
            max_err_xreg20 = max_err_xreg20.max(max_abs_diff_f32(
                &prep.x_regime_20,
                &ref_xreg20[k * 20..(k + 1) * 20],
            ));
            max_err_rwa_gap8 = max_err_rwa_gap8.max(max_abs_diff_f32(
                &prep.rwa_gap8,
                &ref_gap8[k * 8..(k + 1) * 8],
            ));

            preps.push(prep);
            xsec_in_k.push(xsec_s);
        }

        let xsec10_k = compute_loo_cross_sectional_features_10(&[td_ms], &xsec_in_k);
        for (si, sym) in syms8.iter().enumerate() {
            let ref_xs = z.get_f32(&format!("ga_ref__{sym}__xsec10")).unwrap().1;
            let got_xs = xsec10_k[si][0];
            max_err_xsec10 =
                max_err_xsec10.max(max_abs_diff_f32(&got_xs, &ref_xs[k * 10..(k + 1) * 10]));

            let mut x_reg28 = [0.0f32; N_REGIME_FEAT_V25];
            x_reg28[0..20].copy_from_slice(&preps[si].x_regime_20);
            x_reg28[20..28].copy_from_slice(&preps[si].rwa_gap8);

            let out = m25.forward_one(
                &preps[si].x1,
                &preps[si].x3,
                &preps[si].x5,
                &preps[si].x15,
                &preps[si].x_ctx,
                &x_reg28,
                &got_xs,
            );

            let get_slice = |key: &str, dim: usize| -> &[f32] {
                let s = z.get_f32(&format!("ga_out__{sym}__{key}")).unwrap().1;
                &s[k * dim..(k + 1) * dim]
            };

            let e_zr = max_abs_diff_f32(&out.z_regime, get_slice("z_regime", 16));
            let e_zm = max_abs_diff_f32(&out.z_meso, get_slice("z_meso", 64));
            let e_ze = max_abs_diff_f32(&out.z_edge_h, get_slice("z_edge_h", 4));
            let liq_flat: Vec<f32> = out.pred_liq_logits.iter().flatten().copied().collect();
            let e_pl50 = max_abs_diff_f32(&out.p_liq50_1h, get_slice("p_liq50_1h", 2));
            let e_pl100 = max_abs_diff_f32(&out.p_liq100_1h, get_slice("p_liq100_1h", 2));
            let e_pt = max_abs_diff_f32(&out.p_tox, get_slice("p_tox", 2));
            let e_pw = max_abs_diff_f32(&[out.p_whipsaw], get_slice("p_whipsaw", 1));

            max_err_p_whipsaw = max_err_p_whipsaw.max(e_pw);
            max_err_z_emb = max_err_z_emb.max(e_zr).max(e_zm);
            max_err_prob_edge = max_err_prob_edge
                .max(e_ze)
                .max(e_pl50)
                .max(e_pl100)
                .max(e_pt)
                .max(e_pw);

            max_norm_all_heads = max_norm_all_heads
                .max(max_norm_diff_f32(&out.z_regime, get_slice("z_regime", 16)))
                .max(max_norm_diff_f32(&out.z_meso, get_slice("z_meso", 64)))
                .max(max_norm_diff_f32(&out.mu_ret_bps, get_slice("mu_ret_bps", 4)))
                .max(max_norm_diff_f32(&out.sigma_ret_bps, get_slice("sigma_ret_bps", 4)))
                .max(max_norm_diff_f32(&out.z_edge_h, get_slice("z_edge_h", 4)))
                .max(max_norm_diff_f32(&out.up_q50_bps, get_slice("up_q50_bps", 4)))
                .max(max_norm_diff_f32(&out.up_q80_bps, get_slice("up_q80_bps", 4)))
                .max(max_norm_diff_f32(&out.dn_q50_bps, get_slice("dn_q50_bps", 4)))
                .max(max_norm_diff_f32(&out.dn_q80_bps, get_slice("dn_q80_bps", 4)))
                .max(max_norm_diff_f32(&liq_flat, get_slice("pred_liq_logits", 16)))
                .max(max_norm_diff_f32(&out.pred_toxic_logits, get_slice("pred_toxic_logits", 2)))
                .max(max_norm_diff_f32(&[out.pred_whipsaw_logit], get_slice("pred_whipsaw_logit", 1)))
                .max(max_norm_diff_f32(&out.p_liq50_1h, get_slice("p_liq50_1h", 2)))
                .max(max_norm_diff_f32(&out.p_liq100_1h, get_slice("p_liq100_1h", 2)))
                .max(max_norm_diff_f32(&out.p_tox, get_slice("p_tox", 2)))
                .max(max_norm_diff_f32(&[out.p_whipsaw], get_slice("p_whipsaw", 1)));
        }
    }

    // 3. 72-Symbol single-`t_barrier_ms` LOO xsec10 parity + 0.0 ULP self-poisoning + timeout inactive
    let t_b72 = z.get_i64("ga_b72_t_barrier_ms").unwrap().1[0];
    let r15 = z.get_f32("ga_b72_ret15_z").unwrap().1;
    let r60 = z.get_f32("ga_b72_ret60_z").unwrap().1;
    let a15 = z.get_u8("ga_b72_active_15m").unwrap().1;
    let a60 = z.get_u8("ga_b72_active_60m").unwrap().1;
    let wc24 = z.get_f32("ga_b72_w_cont24").unwrap().1;
    let wnc = z.get_f32("ga_b72_w_noncont").unwrap().1;
    let wliq = z.get_f32("ga_b72_w_liq").unwrap().1;
    let b72_ref_all = z.get_f32("ga_b72_xsec10_all").unwrap().1;
    let b72_ref_to = z.get_f32("ga_b72_xsec10_timeout").unwrap().1;
    let timeout_idxs = z.get_i64("ga_b72_timeout_idxs").unwrap().1;

    let mut sym_in_72: Vec<SymXsecCausalSeries> = (0..72)
        .map(|i| SymXsecCausalSeries {
            t_dec_ms: vec![t_b72],
            ret15_z: vec![r15[i]],
            ret60_z: vec![r60[i]],
            active_15m: vec![a15[i] != 0],
            active_60m: vec![a60[i] != 0],
            w_cont24: vec![wc24[i]],
            w_noncont: vec![wnc[i]],
            w_liq: vec![wliq[i]],
        })
        .collect();
    let got_72_all = compute_loo_cross_sectional_features_10(&[t_b72], &sym_in_72);
    let got_72_all_flat: Vec<f32> = got_72_all.iter().flat_map(|v| v[0]).collect();
    let err_b72_all = max_abs_diff_f32(&got_72_all_flat, b72_ref_all);

    // 0.0 ULP LOO self-poison invariance on symbol 0:
    //   - Channels 0..9 (`c0..c8`) are pure peer-only LOO aggregates -> exact 0.0 ULP invariance;
    //   - Channel 9 (`c9 = clamp(r15[i] - loo_med15[i], -8, 8)`) reflects symbol 0's own r15 against
    //     the 0.0-ULP-invariant peer median `loo_med15[0]`.
    let mut poisoned = sym_in_72.clone();
    poisoned[0].ret15_z[0] = 9999.0;
    poisoned[0].ret60_z[0] = -9999.0;
    poisoned[0].w_liq[0] = 1e6;
    let got_poisoned = compute_loo_cross_sectional_features_10(&[t_b72], &poisoned);
    for c in 0..9 {
        assert_eq!(
            got_poisoned[0][0][c].to_bits(),
            got_72_all[0][0][c].to_bits(),
            "LOO self-leakage detected at xsec10[{c}]"
        );
    }
    assert_eq!(got_poisoned[0][0][9], 8.0f32);
    let mut shifted = sym_in_72.clone();
    shifted[0].ret15_z[0] += 0.5f32;
    let got_shifted = compute_loo_cross_sectional_features_10(&[t_b72], &shifted);
    let implied_med_orig = sym_in_72[0].ret15_z[0] - got_72_all[0][0][9];
    let implied_med_shift = shifted[0].ret15_z[0] - got_shifted[0][0][9];
    assert!(
        (implied_med_orig - implied_med_shift).abs() <= 1e-6,
        "LOO peer median drifted when symbol 0 shifted: {implied_med_orig} vs {implied_med_shift}"
    );

    // 3 timed-out symbols replaced with `SymXsecCausalSeries::inactive_at(t_b72)`
    for &ti in timeout_idxs {
        sym_in_72[ti as usize] = SymXsecCausalSeries::inactive_at(t_b72);
    }
    let got_72_to = compute_loo_cross_sectional_features_10(&[t_b72], &sym_in_72);
    let got_72_to_flat: Vec<f32> = got_72_to.iter().flat_map(|v| v[0]).collect();
    let err_b72_to = max_abs_diff_f32(&got_72_to_flat, b72_ref_to);

    // Verify `finalize_v25_barrier_snapshot` + atomic `MesoStateStore::swap_v25_barrier_snapshot`
    // excludes timed-out symbols cleanly (never reuses stale bars).
    let target_syms: Vec<String> = syms8.iter().map(|s| s.to_string()).collect();
    let td_last = *eval_grid.last().unwrap();
    let mut prep_map = HashMap::new();
    let mut xsec_map = HashMap::new();
    for (si, sym) in syms8.iter().enumerate() {
        if *sym == "NEAR" {
            // Simulate >15s timeout on NEAR: mark inactive and omit from prepared_active
            xsec_map.insert(sym.to_string(), SymXsecCausalSeries::inactive_at(td_last));
            continue;
        }
        let (prep, xs) = extract_symbol_v25_barrier_features(
            &raws8[si],
            sym,
            fee_rts[si],
            td_last,
            m25.enc_1m.seq_len,
            m25.enc_3m.seq_len,
            m25.enc_5m.seq_len,
            m25.enc_15m.seq_len,
        )
        .unwrap();
        prep_map.insert(sym.to_string(), prep);
        xsec_map.insert(sym.to_string(), xs);
    }
    let (v2_pkts, v25_snap) = finalize_v25_barrier_snapshot(
        &v4_bundle.meso_model,
        m25,
        td_last,
        &target_syms,
        &prep_map,
        &xsec_map,
    )
    .unwrap();
    assert_eq!(v25_snap.active_symbols, 7);
    assert_eq!(v25_snap.inactive_symbols, 1);
    assert!(!v25_snap.packets.contains_key("NEAR"));
    let store = MesoStateStore::new();
    store.swap_v25_barrier_snapshot(v2_pkts, v25_snap, 1.0, 1.0, "2026-12-30T15:00:00Z".into());
    assert!(store.get_v25("BTC").is_some());
    assert!(store.get_v25("NVDA").is_some());
    assert!(store.get_v25("NEAR").is_none());

    println!(
        "[GATE A] max_abs: smc={max_err_smc:.3e} x_ctx={max_err_xctx:.3e} x_reg20={max_err_xreg20:.3e} \
         rwa_gap8={max_err_rwa_gap8:.3e} xsec10={max_err_xsec10:.3e} xsec72_all={err_b72_all:.3e} \
         xsec72_to={err_b72_to:.3e} prob_edge_abs={max_err_prob_edge:.3e} z_reg_meso_abs={max_err_z_emb:.3e} \
         p_whipsaw={max_err_p_whipsaw:.3e} all24_norm={max_norm_all_heads:.3e}"
    );

    assert!(max_err_smc <= 1e-6, "Gate A SMC+ClearAir err {max_err_smc:.3e} > 1e-6");
    assert!(max_err_xctx <= 1e-6, "Gate A x_ctx err {max_err_xctx:.3e} > 1e-6");
    assert!(max_err_xreg20 <= 1e-6, "Gate A x_regime 20D err {max_err_xreg20:.3e} > 1e-6");
    assert!(max_err_rwa_gap8 <= 1e-6, "Gate A rwa_gap8 err {max_err_rwa_gap8:.3e} > 1e-6");
    assert!(max_err_xsec10 <= 1e-6, "Gate A xsec10 err {max_err_xsec10:.3e} > 1e-6");
    assert!(err_b72_all <= 1e-6, "Gate A 72-sym barrier err {err_b72_all:.3e} > 1e-6");
    assert!(err_b72_to <= 1e-6, "Gate A 72-sym timeout err {err_b72_to:.3e} > 1e-6");
    assert!(max_err_prob_edge <= 1e-6, "Gate A prob/z_edge err {max_err_prob_edge:.3e} > 1e-6");
    assert!(max_err_p_whipsaw <= 1e-6, "Gate A p_whipsaw err {max_err_p_whipsaw:.3e} > 1e-6");
    assert!(max_norm_all_heads <= 1e-6, "Gate A all-24 norm err {max_norm_all_heads:.3e} > 1e-6");
}

// ============================================================================
// Gate B: Lifecycle Q-Socket & EntryFiLM `<= 1e-6` + Full Opus 5.5 Boundary Suite
// ============================================================================

#[test]
fn gate_b_lifecycle_q_socket_and_stepper_boundary_contracts_le_1e6() {
    let z = NpzArchive::load(&fixture_path()).expect("load Gate A/B fixture");
    let v4_bundle = load_real_v4_bundle();
    let v25_bundle = load_real_v25_bundle();

    let h2_all = z.get_f32("gb_h2").unwrap().1;
    let probs_all = z.get_f32("gb_probs").unwrap().1;
    let side_all = z.get_i64("gb_side").unwrap().1;
    let fee_all = z.get_f64("gb_fee_bp").unwrap().1;
    let sp_all = z.get_f64("gb_spread_bp").unwrap().1;
    let esp_all = z.get_f64("gb_entry_spread_bp").unwrap().1;
    let net_all = z.get_f64("gb_net_ret_bp").unwrap().1;
    let mfe_net_all = z.get_f64("gb_mfe_net_bp").unwrap().1;
    let mfe_gross_all = z.get_f64("gb_mfe_gross_bp").unwrap().1;
    let mae_net_all = z.get_f64("gb_mae_net_bp").unwrap().1;
    let hold_all = z.get_f64("gb_hold_sec").unwrap().1;
    let max_hold_all = z.get_f64("gb_max_hold_sec").unwrap().1;
    let zm_all = z.get_f32("gb_z_meso").unwrap().1;
    let zr_all = z.get_f32("gb_z_regime").unwrap().1;
    let ze_all = z.get_f32("gb_z_edge_h").unwrap().1;
    let u50_all = z.get_f32("gb_up_q50").unwrap().1;
    let u80_all = z.get_f32("gb_up_q80").unwrap().1;
    let d50_all = z.get_f32("gb_dn_q50").unwrap().1;
    let d80_all = z.get_f32("gb_dn_q80").unwrap().1;
    let pl_all = z.get_f32("gb_p_liq50_1h").unwrap().1;
    let pt_all = z.get_f32("gb_p_tox").unwrap().1;
    let pw_all = z.get_f32("gb_p_whipsaw").unwrap().1;
    let xs_all = z.get_f32("gb_xsec10").unwrap().1;
    let rg_all = z.get_f32("gb_rwa_gap8").unwrap().1;
    let atr_all = z.get_f64("gb_atr15_bps").unwrap().1;

    let lc16_ref = z.get_f32("gb_lc16_ref").unwrap().1;
    let env12_ref = z.get_f32("gb_env12_ref").unwrap().1;
    let q5_ref = z.get_f32("gb_q5_ref").unwrap().1;
    let econd24_ref = z.get_f32("gb_econd24_ref").unwrap().1;
    let ventry_ref = z.get_f32("gb_ventry_ref").unwrap().1;

    let n = side_all.len();
    assert_eq!(n, 64);

    let mut max_err_lc16 = 0.0f64;
    let mut max_err_env12 = 0.0f64;
    let mut max_err_q5_abs = 0.0f64;
    let mut max_err_q5_real32_abs = 0.0f64;
    let mut max_err_q5_norm = 0.0f64;
    let mut max_err_econd24 = 0.0f64;
    let mut max_err_ventry = 0.0f64;

    for i in 0..n {
        let side = Side::try_from_i32(side_all[i] as i32).unwrap();
        let h2: [f32; 64] = h2_all[i * 64..(i + 1) * 64].try_into().unwrap();
        let probs: [f32; 3] = probs_all[i * 3..(i + 1) * 3].try_into().unwrap();
        let z_meso: [f32; 64] = zm_all[i * 64..(i + 1) * 64].try_into().unwrap();
        let z_regime: [f32; 16] = zr_all[i * 16..(i + 1) * 16].try_into().unwrap();
        let z_edge_h: [f32; 4] = ze_all[i * 4..(i + 1) * 4].try_into().unwrap();
        let up_q50: [f32; 4] = u50_all[i * 4..(i + 1) * 4].try_into().unwrap();
        let up_q80: [f32; 4] = u80_all[i * 4..(i + 1) * 4].try_into().unwrap();
        let dn_q50: [f32; 4] = d50_all[i * 4..(i + 1) * 4].try_into().unwrap();
        let dn_q80: [f32; 4] = d80_all[i * 4..(i + 1) * 4].try_into().unwrap();
        let p_liq50_1h: [f32; 2] = pl_all[i * 2..(i + 1) * 2].try_into().unwrap();
        let p_tox: [f32; 2] = pt_all[i * 2..(i + 1) * 2].try_into().unwrap();
        let xsec10: [f32; 10] = xs_all[i * 10..(i + 1) * 10].try_into().unwrap();
        let rwa_gap8: [f32; 8] = rg_all[i * 8..(i + 1) * 8].try_into().unwrap();

        let lc16 = build_lifecycle_lc_clean_16(
            side,
            net_all[i],
            mfe_net_all[i],
            mae_net_all[i],
            hold_all[i],
            max_hold_all[i],
            fee_all[i],
            sp_all[i],
            esp_all[i],
            1,
        )
        .unwrap();
        assert_eq!([lc16[10], lc16[11], lc16[12]], [0.0f32; 3]);
        max_err_lc16 =
            max_err_lc16.max(max_abs_diff_f32(&lc16, &lc16_ref[i * 16..(i + 1) * 16]));

        let env12 = build_meso_v25_envelope_12(
            side,
            net_all[i],
            mfe_net_all[i],
            mfe_gross_all[i],
            mae_net_all[i],
            fee_all[i],
            sp_all[i],
            &z_edge_h,
            &up_q50,
            &up_q80,
            &dn_q50,
            &dn_q80,
            &p_tox,
            pw_all[i],
            &xsec10,
            &rwa_gap8,
        )
        .unwrap();
        max_err_env12 =
            max_err_env12.max(max_abs_diff_f32(&env12, &env12_ref[i * 12..(i + 1) * 12]));

        let q5 = v25_bundle
            .lifecycle_q_socket
            .forward_one(&h2, &lc16, &env12)
            .unwrap();
        let q5_slice = &q5_ref[i * 5..(i + 1) * 5];
        let q5_abs = max_abs_diff_f32(&q5, q5_slice);
        let q5_norm = max_norm_diff_f32(&q5, q5_slice);
        max_err_q5_abs = max_err_q5_abs.max(q5_abs);
        max_err_q5_norm = max_err_q5_norm.max(q5_norm);
        if i < 32 {
            max_err_q5_real32_abs = max_err_q5_real32_abs.max(q5_abs);
        }

        // Verify exact CLOSE anchor (`non_close_mask[1] == 0.0`)
        let expected_close_q = lc16[15] * 10.0f32;
        assert!(
            (q5[ACTION_CLOSE_V25] - expected_close_q).abs() <= 1e-6,
            "CLOSE anchor mismatch at i={i}"
        );

        // Verify 0.0 ULP group-ID poison invariance on `lc16[10..13]`
        if i == 0 {
            let mut lc_poison = lc16;
            lc_poison[10] = 1e6;
            lc_poison[11] = -1e6;
            lc_poison[12] = 999.0;
            let q5_p = v25_bundle
                .lifecycle_q_socket
                .forward_one(&h2, &lc_poison, &env12)
                .unwrap();
            for a in 0..5 {
                assert_eq!(
                    q5[a].to_bits(),
                    q5_p[a].to_bits(),
                    "lc16[10..13] group-ID poison leaked into Q[{a}]"
                );
            }
        }

        let econd24 = build_entry_film_cond_24(
            &z_edge_h,
            &up_q50,
            &up_q80,
            &dn_q50,
            &dn_q80,
            &xsec10,
            &rwa_gap8,
            pw_all[i],
            &p_liq50_1h,
            &p_tox,
            fee_all[i],
            sp_all[i],
            side,
        )
        .unwrap();
        max_err_econd24 = max_err_econd24.max(max_abs_diff_f32(
            &econd24,
            &econd24_ref[i * 24..(i + 1) * 24],
        ));

        let pkt = MesoV25Packet {
            symbol: "TEST".to_string(),
            bar_close_ts_ms: 0,
            computed_at_ms: 0,
            infer_ms: 0.0,
            atr15_bps: atr_all[i],
            z_meso,
            z_regime,
            mu_ret_bps: [0.0; 4],
            sigma_ret_bps: [10.0; 4],
            z_edge_h,
            up_q50,
            up_q80,
            dn_q50,
            dn_q80,
            p_liq50_1h,
            p_tox,
            p_whipsaw: pw_all[i],
            xsec10,
            rwa_gap8,
        };
        let (v_entry, _, _) = v25_bundle
            .entry_film_socket
            .score_candidate(&h2, &probs, side, fee_all[i], sp_all[i], &pkt)
            .unwrap();
        max_err_ventry = max_err_ventry.max((v_entry - f64::from(ventry_ref[i])).abs());
    }

    println!(
        "[GATE B] max_abs: lc16={max_err_lc16:.3e} env12={max_err_env12:.3e} \
         q5_real32_abs={max_err_q5_real32_abs:.3e} q5_all64_abs={max_err_q5_abs:.3e} \
         q5_all64_norm={max_err_q5_norm:.3e} entry_cond24={max_err_econd24:.3e} v_entry={max_err_ventry:.3e}"
    );
    assert!(max_err_lc16 <= 1e-6);
    assert!(max_err_env12 <= 1e-6);
    assert!(max_err_q5_real32_abs <= 1e-6);
    assert!(max_err_q5_norm <= 1e-6);
    assert!(max_err_econd24 <= 1e-6);
    assert!(max_err_ventry <= 1e-6);

    // ------------------------------------------------------------------------
    // Boundary Contract Suite (Opus 5.5 Red Lines #1 & #2)
    // ------------------------------------------------------------------------

    // B1: Strict `Side` enum (zero rejected) & separate floor constants (4 vs 10)
    assert!(matches!(Side::try_from_i32(0), Err(V25Error::InvalidSide(_))));
    assert!(matches!(Side::try_from_f32(0.0), Err(V25Error::InvalidSide(_))));
    assert!(matches!(
        Side::try_from_f32(f32::NAN),
        Err(V25Error::InvalidSide(_))
    ));
    assert_eq!(
        (
            FEAT_ENV_FLOOR_MFE_Q50_15M_BPS,
            FEAT_ENV_FLOOR_MFE_Q80_15M_BPS,
            FEAT_ENV_FLOOR_MAE_Q80_5M_BPS,
            FEAT_ENV_FLOOR_MAE_Q80_15M_BPS,
        ),
        (4.0, 6.0, 4.0, 6.0)
    );
    assert_eq!(
        (
            GATE_ENV_FLOOR_MFE_Q50_5M_BPS,
            GATE_ENV_FLOOR_MFE_Q50_15M_BPS,
            GATE_ENV_FLOOR_MFE_Q80_15M_BPS,
            GATE_ENV_FLOOR_MAE_Q80_5M_BPS,
        ),
        (4.0, 6.0, 10.0, 6.0)
    );

    // B2: Entry NaN / Inf / Stale (>600s) / Future (<0s) rejection
    let t0_sec: i64 = 1_798_642_800;
    let t0_ms = t0_sec * 1000;
    let mut nan_pkt = make_valid_v25_pkt("BTC", t0_ms, 0.05);
    nan_pkt.p_whipsaw = f32::NAN;
    assert!(!is_valid_meso_v25_entry_packet(
        Some(&nan_pkt),
        Some(t0_sec as f64),
        MAX_MESO_PACKET_AGE_SEC,
        false
    ));
    let mut inf_pkt = make_valid_v25_pkt("BTC", t0_ms, 0.05);
    inf_pkt.z_edge_h[2] = f32::INFINITY;
    assert!(!is_valid_meso_v25_entry_packet(
        Some(&inf_pkt),
        Some(t0_sec as f64),
        MAX_MESO_PACKET_AGE_SEC,
        false
    ));
    let stale_pkt = make_valid_v25_pkt("BTC", t0_ms - 601_000, 0.05);
    assert!(!is_valid_meso_v25_entry_packet(
        Some(&stale_pkt),
        Some(t0_sec as f64),
        MAX_MESO_PACKET_AGE_SEC,
        false
    ));
    let future_pkt = make_valid_v25_pkt("BTC", t0_ms + 5_000, 0.05);
    assert!(!is_valid_meso_v25_entry_packet(
        Some(&future_pkt),
        Some(t0_sec as f64),
        MAX_MESO_PACKET_AGE_SEC,
        false
    ));

    // B3: In-position NaN fallback (<=600s) -> SAFE mode (>600s) -> Virtual ARENA_EXPIRED <= 60s
    let init_pkt = make_valid_v25_pkt("BTC", t0_ms, 0.05);
    let (zd0, zr0) = v25_bundle
        .lifecycle_q_socket
        .precompute_h2_one(&[0.0f32; 64]);
    let mut stp = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        v25_bundle.policy_cfg.clone(),
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&init_pkt),
    )
    .unwrap();
    // Non-monotonic dt <= 0 rejected without draining arena_rem_sec
    assert_eq!(stp.arena_rem_sec, 60);
    assert!(matches!(
        stp.step_1hz(t0_sec, 100.0, 100.02, 100.0, 100.02, 2.0, &zd0, &zr0, Some(&init_pkt)),
        Err(V25Error::NonMonotonicTimestamp { .. })
    ));
    assert_eq!(stp.arena_rem_sec, 60);

    // Step 1..10 with NaN packet while cached `init_pkt` is still <= 600s old -> fallback works, NOT safe_mode
    for dt in 1..=10 {
        let res = stp
            .step_1hz(
                t0_sec + dt,
                100.05,
                100.07,
                100.05,
                100.07,
                2.0,
                &zd0,
                &zr0,
                Some(&nan_pkt),
            )
            .unwrap();
        assert!(res.is_none());
    }
    assert_eq!(stp.meso_fallback_count, 10);
    assert!(!stp.safe_mode_active);

    // Now test SAFE mode when NO valid Meso packet exists (`init_meso_v25_pkt = None`):
    // Must expire via `ARENA_EXPIRED` in <= 60s and never call virtual EXTEND.
    let mut stp_safe = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        v25_bundle.policy_cfg.clone(),
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        None,
    )
    .unwrap();
    let mut settled_safe = None;
    for dt in 1..=65 {
        if let Some(rec) = stp_safe
            .step_1hz(
                t0_sec + dt,
                100.04,
                100.06,
                100.04,
                100.06,
                2.0,
                &zd0,
                &zr0,
                None,
            )
            .unwrap()
        {
            settled_safe = Some(rec);
            break;
        }
    }
    let rec_safe = settled_safe.expect("SAFE mode must expire in <= 60s");
    assert_eq!(rec_safe.end_reason, "ARENA_EXPIRED");
    assert!(rec_safe.hold_sec <= 60);
    assert!(rec_safe.safe_mode_triggered);
    assert_eq!(rec_safe.extend_count, 0);

    // B4: Live `MesoMicroV2Strategy::new_v5` hot-restart SAFE takeover -> emits `CLOSE` in <= 60s
    //     with ZERO `EXTEND` or `LOCK` frames ever emitted!
    let store_safe = MesoStateStore::new();
    let mut strat_safe = MesoMicroV2Strategy::new_v5(
        "BTC-USDT",
        v4_bundle.clone(),
        v25_bundle.clone(),
        store_safe,
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    let mut base_bars = make_synthetic_1hz_bars(t0_sec - 70, 71, 100.0, 2.0);
    let mut closed_reason = None;
    for step in 1..=65 {
        let ep = t0_sec + step;
        let dt_str = chrono::DateTime::<chrono::Utc>::from_timestamp(ep, 0)
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
        base_bars.push(LiveBar1s {
            open: 100.05,
            high: 100.07,
            low: 100.04,
            close: 100.05,
            volume: 20.0,
            flow: 2.0,
            timestamp: dt_str,
            epoch_sec: ep,
            bid: Some(100.04),
            ask: Some(100.06),
            bid_qty: Some(5.0),
            ask_qty: Some(5.0),
        });
        let tick = TickInput {
            round_id: "rnd-safe-v5",
            round_number: 1,
            symbol: "BTC-USDT",
            status: "RUNNING",
            side: "LONG",
            stacks: 1,
            mark_price: 100.05,
            effective_leverage: 50,
            taker_fee_rate: 0.00015,
            remaining_seconds: 3500.0, // server no longer has 60s forced close
            trailing_lock_armed: false,
            lock_skill_ready: true,
            net_pnl: Some(0.05),
            roe_pct: 0.5,
            vol_15s_bps: 4.0,
            is_compression_override: Some(false),
            seconds_since_last_close: 999.0,
            entry_event_epoch: Some(t0_sec as f64),
            entry_price: Some(100.02),
            bars: &base_bars,
        };
        if let Some(dec) = strat_safe.on_tick(&tick, step as f64, ep as f64) {
            assert_ne!(dec.action, "EXTEND", "v5 must NEVER emit WS EXTEND");
            assert_ne!(dec.action, "LOCK", "v5 must NEVER emit server LOCK");
            assert_eq!(dec.action, "CLOSE");
            closed_reason = Some((step, dec.reason));
            break;
        }
    }
    let (close_step, close_reason) =
        closed_reason.expect("v5 SAFE mode must actively emit CLOSE within <= 60s");
    assert!(close_step <= 60, "expected CLOSE <= 60s, got {close_step}s");
    assert!(
        close_reason.starts_with("ARENA_EXPIRED"),
        "expected ARENA_EXPIRED close reason, got {close_reason}"
    );

    // B5: Local virtual 60s renewal + proactive `max_hold_sec = 1800` (with zero WS EXTEND)
    let mut cfg_max_hold = v25_bundle.policy_cfg.clone();
    // Raise Q-close threshold artificially so position holds all the way to 1800s exercising ~30+ virtual EXTENDs
    cfg_max_hold.q_close_margin_usdt = 1e6;
    cfg_max_hold.k_mfe_q80_auto_lock = 1e6;
    let mut stp_1800 = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        cfg_max_hold,
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&init_pkt),
    )
    .unwrap();
    let mut res_1800 = None;
    for dt in 1..=1805 {
        let fresh_pkt = make_valid_v25_pkt("BTC", (t0_sec + dt) * 1000, 0.05);
        if let Some(rec) = stp_1800
            .step_1hz(
                t0_sec + dt,
                100.08,
                100.10,
                100.08,
                100.10,
                2.0,
                &zd0,
                &zr0,
                Some(&fresh_pkt),
            )
            .unwrap()
        {
            res_1800 = Some(rec);
            break;
        }
    }
    let rec_1800 = res_1800.expect("must proactively close at max_hold_sec=1800");
    assert_eq!(rec_1800.end_reason, "V25_MAX_HOLD");
    assert_eq!(rec_1800.hold_sec, 1800);
    assert!(
        rec_1800.extend_count >= 30,
        "expected >= 30 local virtual EXTENDs over 1800s, got {}",
        rec_1800.extend_count
    );

    // B6: `FEED_GAP_END` 180s watchdog & strict priority (MMR Liq -> Arrival Mark -> SL -> FEED_GAP_END at arrival price)
    // Case 6a: Benign arrival price after dt=185s -> FEED_GAP_END at ARRIVAL price (100.20, NOT pre-gap 100.0)
    let mut stp_gap = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        v25_bundle.policy_cfg.clone(),
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&init_pkt),
    )
    .unwrap();
    let rec_gap = stp_gap
        .step_1hz(
            t0_sec + 185,
            100.20,
            100.22,
            100.20,
            100.22,
            2.0,
            &zd0,
            &zr0,
            Some(&init_pkt),
        )
        .unwrap()
        .expect("dt=185s must trigger FEED_GAP_END");
    assert_eq!(rec_gap.end_reason, "FEED_GAP_END");
    assert!(
        rec_gap.net_pnl_usdt > 0.5,
        "FEED_GAP_END must settle at arrival price (100.20), got net_pnl={}",
        rec_gap.net_pnl_usdt
    );

    // Case 6b: SL-breaching arrival price after dt=185s -> V25_SAFETY_SL beats FEED_GAP_END
    let mut stp_gap_sl = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        v25_bundle.policy_cfg.clone(),
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&init_pkt),
    )
    .unwrap();
    let rec_gap_sl = stp_gap_sl
        .step_1hz(
            t0_sec + 185,
            99.30, // -70bp < -SL cap (~-36bp)
            99.32,
            99.30,
            99.32,
            2.0,
            &zd0,
            &zr0,
            Some(&init_pkt),
        )
        .unwrap()
        .expect("SL must fire on gap tick");
    assert_eq!(rec_gap_sl.end_reason, "V25_SAFETY_SL");

    // Case 6c: Sub-second worst-price MMR breach after dt=185s -> LIQUIDATED beats SL & FEED_GAP_END
    //          plus verify dynamic `liquidation_ret_bp()` (-250bp when margin_usdt = 12.5)
    let mut stp_liq = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        v25_bundle.policy_cfg.clone(),
        Side::Long,
        t0_sec,
        100.0,
        100.02,
        2.0,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&init_pkt),
    )
    .unwrap();
    stp_liq.margin_usdt = 25.0; // dynamic margin test ($25 on $1000 notional -> -250.0 bp)
    assert!((stp_liq.liquidation_ret_bp() - (-250.0)).abs() < 1e-9);
    let rec_liq = stp_liq
        .step_1hz(
            t0_sec + 185,
            100.05,
            100.07,
            97.50, // intrabar worst bid blows through MMR!
            100.07,
            2.0,
            &zd0,
            &zr0,
            Some(&init_pkt),
        )
        .unwrap()
        .expect("MMR liquidation must fire FIRST");
    assert_eq!(rec_liq.end_reason, "LIQUIDATED");
    assert!((rec_liq.trade_ret_bp - (-250.0)).abs() < 1e-9);
    assert!((rec_liq.net_pnl_usdt - (-25.0)).abs() < 1e-9);
}

// ============================================================================
// Gate C: Live 196-Round / 188 Pure-Model Trajectory Exact Replay Parity
// ============================================================================

#[test]
fn gate_c_live_188_pure_model_trajectories_exact_replay_parity() {
    assert!(
        Path::new(LIVE_TRAJ_PKL).is_file(),
        "Missing live trajectories pickle: {LIVE_TRAJ_PKL}"
    );
    let v25_bundle = load_real_v25_bundle();

    // Extract deduplicated 188 pure-model trajectories + Python reference replay to a temp `.npz`
    // (strictly read-only on `/work/dev/orion-mesofm`, `-B` + `PYTHONDONTWRITEBYTECODE=1`).
    let tmp_npz = std::env::temp_dir().join(format!(
        "sniped_v25_gate_c_188_{}.npz",
        std::process::id()
    ));
    let _guard = TempPathGuard(tmp_npz.clone());

    let py_script = r#"
import pickle, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
MESO_ROOT = Path("/work/dev/orion-mesofm")
for p in [str(MESO_ROOT / "coupling_v2_5"), str(MESO_ROOT / "diag_probe_200r"), str(MESO_ROOT / "coupling_v1"), str(MESO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from coupling_v2_5_engine import simulate_unified_v25_qsocket_trade
from coupling_v2_5_numpy_ref import (
    MAX_MESO_PACKET_AGE_SEC,
    PureNumpyCouplingV25Bundle,
    is_valid_meso_v25_entry_packet,
)

pkl_path = Path(sys.argv[1])
coup_npz = Path(sys.argv[2])
out_npz = Path(sys.argv[3])

bundle = PureNumpyCouplingV25Bundle.from_npz(coup_npz)
with pkl_path.open("rb") as fh:
    live_trajs = pickle.load(fh)["trajectories"]

pg_rows_by_round = {}
for tr in live_trajs:
    if tr["pg_matched"]:
        key = (str(tr["symbol"]), int(tr["round_number"]))
        pg_rows_by_round.setdefault(key, []).append(tr)

pg_settled = []
for _k, rows in sorted(pg_rows_by_round.items(), key=lambda kv: kv[1][-1]["entry_ts"]):
    pg_settled.append(sorted(rows, key=lambda r: int(r["sqlite_id"]))[-1])

pure_rounds = [r for r in pg_settled if r["is_pure_model"]]
assert len(pg_settled) == 196, len(pg_settled)
assert len(pure_rounds) == 188, len(pure_rounds)

n_r = len(pure_rounds)
sqlite_ids = np.zeros(n_r, dtype=np.int64)
sides = np.zeros(n_r, dtype=np.int64)
fee_bps = np.zeros(n_r, dtype=np.float64)
entry_secs = np.zeros(n_r, dtype=np.int64)
step_offsets = np.zeros(n_r + 1, dtype=np.int64)
pkt_offsets = np.zeros(n_r + 1, dtype=np.int64)

py_blocked = np.zeros(n_r, dtype=np.uint8)
py_hold_sec = np.zeros(n_r, dtype=np.int64)
py_net_pnl = np.zeros(n_r, dtype=np.float64)
py_reasons = []

all_sec, all_bid, all_ask, all_mb, all_ma, all_sp, all_h2, all_vidx = [], [], [], [], [], [], [], []
pk_ts, pk_atr, pk_ze, pk_u50, pk_u80, pk_d50, pk_d80, pk_pl, pk_pt, pk_pw, pk_xs, pk_rg = (
    [], [], [], [], [], [], [], [], [], [], [], []
)

for idx, tr in enumerate(pure_rounds):
    sqlite_ids[idx] = int(tr["sqlite_id"])
    side = int(tr["side_num"])
    fee_bp = float(tr["fee_bp"])
    e_sec = int(tr["sec"][0])
    sides[idx] = side
    fee_bps[idx] = fee_bp
    entry_secs[idx] = e_sec

    mp25_0 = {k: tr["v25"][k][0] for k in tr["v25"].keys()}
    entry_ok = is_valid_meso_v25_entry_packet(mp25_0, now_sec=e_sec, max_age_sec=MAX_MESO_PACKET_AGE_SEC, require_embed=False)
    blocked = (not entry_ok) or (float(mp25_0["p_whipsaw"]) > float(bundle.policy_cfg.p_whipsaw_entry_max))
    py_blocked[idx] = 1 if blocked else 0

    local_idx = np.arange(len(tr["sec"]), dtype=np.int32)
    sim = simulate_unified_v25_qsocket_trade(
        q_socket=bundle.lifecycle_q_socket,
        cfg=bundle.policy_cfg,
        fee_bp=fee_bp,
        side=side,
        entry_sec=e_sec,
        act_sec=tr["sec"],
        act_bid=tr["bid"],
        act_ask=tr["ask"],
        act_min_bid=tr["min_bid"],
        act_max_ask=tr["max_ask"],
        act_spread_bp=tr["spread_bp"],
        act_h2=tr["h2_penult"],
        act_v25_idx=local_idx,
        pk_v25=tr["v25"],
        idx0_act=0,
    )
    py_hold_sec[idx] = int(sim["hold_sec"])
    py_net_pnl[idx] = float(sim["net_pnl_usdt"])
    py_reasons.append(str(sim["end_reason"]))

    # Deduplicate consecutive identical 5m v25 packets inside each trajectory
    v25 = tr["v25"]
    ts_arr = np.asarray(v25["t_dec_ms"], dtype=np.int64)
    uniq_pos = [0]
    mapped_idx = np.zeros(len(ts_arr), dtype=np.int64)
    cur_u = 0
    for j in range(1, len(ts_arr)):
        if ts_arr[j] != ts_arr[j - 1]:
            uniq_pos.append(j)
            cur_u += 1
        mapped_idx[j] = cur_u
    up = np.asarray(uniq_pos, dtype=np.int64)

    all_sec.append(np.asarray(tr["sec"], dtype=np.int64))
    all_bid.append(np.asarray(tr["bid"], dtype=np.float64))
    all_ask.append(np.asarray(tr["ask"], dtype=np.float64))
    all_mb.append(np.asarray(tr["min_bid"], dtype=np.float64))
    all_ma.append(np.asarray(tr["max_ask"], dtype=np.float64))
    all_sp.append(np.asarray(tr["spread_bp"], dtype=np.float64))
    all_h2.append(np.asarray(tr["h2_penult"], dtype=np.float32))
    all_vidx.append(mapped_idx)

    pk_ts.append(ts_arr[up])
    pk_atr.append(np.asarray(v25["atr15_bps"], dtype=np.float64)[up])
    pk_ze.append(np.asarray(v25["z_edge_h"], dtype=np.float32)[up])
    pk_u50.append(np.asarray(v25["up_q50"], dtype=np.float32)[up])
    pk_u80.append(np.asarray(v25["up_q80"], dtype=np.float32)[up])
    pk_d50.append(np.asarray(v25["dn_q50"], dtype=np.float32)[up])
    pk_d80.append(np.asarray(v25["dn_q80"], dtype=np.float32)[up])
    pk_pl.append(np.asarray(v25["p_liq50_1h"], dtype=np.float32)[up])
    pk_pt.append(np.asarray(v25["p_tox"], dtype=np.float32)[up])
    pk_pw.append(np.asarray(v25["p_whipsaw"], dtype=np.float32)[up])
    pk_xs.append(np.asarray(v25["xsec10"], dtype=np.float32)[up])
    pk_rg.append(np.asarray(v25["rwa_gap8"], dtype=np.float32)[up])

    step_offsets[idx + 1] = step_offsets[idx] + len(tr["sec"])
    pkt_offsets[idx + 1] = pkt_offsets[idx] + len(up)

np.savez(
    out_npz,
    sqlite_ids=sqlite_ids,
    sides=sides,
    fee_bps=fee_bps,
    entry_secs=entry_secs,
    step_offsets=step_offsets,
    pkt_offsets=pkt_offsets,
    py_blocked=py_blocked,
    py_hold_sec=py_hold_sec,
    py_net_pnl=py_net_pnl,
    py_reasons_json=np.array("\n".join(py_reasons)),
    sec=np.concatenate(all_sec),
    bid=np.concatenate(all_bid),
    ask=np.concatenate(all_ask),
    min_bid=np.concatenate(all_mb),
    max_ask=np.concatenate(all_ma),
    spread_bp=np.concatenate(all_sp),
    h2=np.concatenate(all_h2, axis=0),
    v25_idx=np.concatenate(all_vidx),
    pk_ts=np.concatenate(pk_ts),
    pk_atr=np.concatenate(pk_atr),
    pk_ze=np.concatenate(pk_ze, axis=0),
    pk_u50=np.concatenate(pk_u50, axis=0),
    pk_u80=np.concatenate(pk_u80, axis=0),
    pk_d50=np.concatenate(pk_d50, axis=0),
    pk_d80=np.concatenate(pk_d80, axis=0),
    pk_pl=np.concatenate(pk_pl, axis=0),
    pk_pt=np.concatenate(pk_pt, axis=0),
    pk_pw=np.concatenate(pk_pw),
    pk_xs=np.concatenate(pk_xs, axis=0),
    pk_rg=np.concatenate(pk_rg, axis=0),
)
"#;

    let status = Command::new(ORION_PYTHON_BIN)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args([
            "-B",
            "-c",
            py_script,
            LIVE_TRAJ_PKL,
            COUPLING_V25_FROZEN_NPZ,
            tmp_npz.to_str().unwrap(),
        ])
        .status()
        .expect("spawn python -B to export deduplicated Gate C trajectories");
    assert!(status.success(), "Gate C python exporter failed: {status}");

    let z = NpzArchive::load(&tmp_npz).expect("load Gate C npz");
    let sqlite_ids = z.get_i64("sqlite_ids").unwrap().1;
    let sides = z.get_i64("sides").unwrap().1;
    let fee_bps = z.get_f64("fee_bps").unwrap().1;
    let entry_secs = z.get_i64("entry_secs").unwrap().1;
    let step_offsets = z.get_i64("step_offsets").unwrap().1;
    let pkt_offsets = z.get_i64("pkt_offsets").unwrap().1;
    let py_blocked = z.get_u8("py_blocked").unwrap().1;
    let py_hold_sec = z.get_i64("py_hold_sec").unwrap().1;
    let py_net_pnl = z.get_f64("py_net_pnl").unwrap().1;
    let py_reasons: Vec<&str> = z.get_str("py_reasons_json").unwrap().lines().collect();

    let all_sec = z.get_i64("sec").unwrap().1;
    let all_bid = z.get_f64("bid").unwrap().1;
    let all_ask = z.get_f64("ask").unwrap().1;
    let all_mb = z.get_f64("min_bid").unwrap().1;
    let all_ma = z.get_f64("max_ask").unwrap().1;
    let all_sp = z.get_f64("spread_bp").unwrap().1;
    let all_h2 = z.get_f32("h2").unwrap().1;
    let all_vidx = z.get_i64("v25_idx").unwrap().1;

    let pk_ts = z.get_i64("pk_ts").unwrap().1;
    let pk_atr = z.get_f64("pk_atr").unwrap().1;
    let pk_ze = z.get_f32("pk_ze").unwrap().1;
    let pk_u50 = z.get_f32("pk_u50").unwrap().1;
    let pk_u80 = z.get_f32("pk_u80").unwrap().1;
    let pk_d50 = z.get_f32("pk_d50").unwrap().1;
    let pk_d80 = z.get_f32("pk_d80").unwrap().1;
    let pk_pl = z.get_f32("pk_pl").unwrap().1;
    let pk_pt = z.get_f32("pk_pt").unwrap().1;
    let pk_pw = z.get_f32("pk_pw").unwrap().1;
    let pk_xs = z.get_f32("pk_xs").unwrap().1;
    let pk_rg = z.get_f32("pk_rg").unwrap().1;

    assert_eq!(sqlite_ids.len(), 188);
    assert_eq!(py_reasons.len(), 188);

    let mut executed_count = 0usize;
    let mut blocked_ids = BTreeSet::new();
    let mut reason_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut rust_total_pnl_exact = 0.0f64;
    let mut py_total_pnl_exact = 0.0f64;
    let mut rust_total_pnl_r4 = 0.0f64;
    let mut py_total_pnl_r4 = 0.0f64;
    let mut max_per_trade_pnl_err = 0.0f64;

    for r in 0..188 {
        let s0 = step_offsets[r] as usize;
        let s1 = step_offsets[r + 1] as usize;
        let p0 = pkt_offsets[r] as usize;
        let p1 = pkt_offsets[r + 1] as usize;

        let mut pkts = Vec::with_capacity(p1 - p0);
        for pi in p0..p1 {
            pkts.push(MesoV25Packet {
                symbol: format!("R{r}"),
                bar_close_ts_ms: pk_ts[pi],
                computed_at_ms: pk_ts[pi],
                infer_ms: 0.0,
                atr15_bps: pk_atr[pi],
                z_meso: [0.0; 64],
                z_regime: [0.0; 16],
                mu_ret_bps: [0.0; 4],
                sigma_ret_bps: [10.0; 4],
                z_edge_h: pk_ze[pi * 4..(pi + 1) * 4].try_into().unwrap(),
                up_q50: pk_u50[pi * 4..(pi + 1) * 4].try_into().unwrap(),
                up_q80: pk_u80[pi * 4..(pi + 1) * 4].try_into().unwrap(),
                dn_q50: pk_d50[pi * 4..(pi + 1) * 4].try_into().unwrap(),
                dn_q80: pk_d80[pi * 4..(pi + 1) * 4].try_into().unwrap(),
                p_liq50_1h: pk_pl[pi * 2..(pi + 1) * 2].try_into().unwrap(),
                p_tox: pk_pt[pi * 2..(pi + 1) * 2].try_into().unwrap(),
                p_whipsaw: pk_pw[pi],
                xsec10: pk_xs[pi * 10..(pi + 1) * 10].try_into().unwrap(),
                rwa_gap8: pk_rg[pi * 8..(pi + 1) * 8].try_into().unwrap(),
            });
        }

        let e_sec = entry_secs[r];
        let entry_pkt = &pkts[all_vidx[s0] as usize];
        let entry_valid = is_valid_meso_v25_entry_packet(
            Some(entry_pkt),
            Some(e_sec as f64),
            MAX_MESO_PACKET_AGE_SEC,
            false,
        );
        let rust_blocked = !entry_valid || f64::from(entry_pkt.p_whipsaw) > P_WHIPSAW_ENTRY_MAX;
        assert_eq!(
            rust_blocked,
            py_blocked[r] != 0,
            "p_whipsaw block mismatch on sqlite_id={}",
            sqlite_ids[r]
        );
        if rust_blocked {
            blocked_ids.insert(sqlite_ids[r]);
            continue;
        }

        let h2_rows: Vec<[f32; 64]> = (s0..s1)
            .map(|k| all_h2[k * 64..(k + 1) * 64].try_into().unwrap())
            .collect();
        let side = Side::try_from_i32(sides[r] as i32).unwrap();
        let sim = simulate_unified_v25_qsocket_trade(
            &v25_bundle.lifecycle_q_socket,
            &v25_bundle.policy_cfg,
            fee_bps[r],
            side,
            e_sec,
            &all_sec[s0..s1],
            &all_bid[s0..s1],
            &all_ask[s0..s1],
            &all_mb[s0..s1],
            &all_ma[s0..s1],
            &all_sp[s0..s1],
            &h2_rows,
            &all_vidx[s0..s1],
            &pkts,
            0,
        )
        .unwrap_or_else(|e| panic!("Rust replay failed on sqlite_id={}: {e}", sqlite_ids[r]));

        assert_eq!(
            sim.end_reason, py_reasons[r],
            "end_reason mismatch on sqlite_id={}",
            sqlite_ids[r]
        );
        assert_eq!(
            sim.hold_sec, py_hold_sec[r],
            "hold_sec mismatch on sqlite_id={}",
            sqlite_ids[r]
        );
        let trade_err = (sim.net_pnl_usdt - py_net_pnl[r]).abs();
        max_per_trade_pnl_err = max_per_trade_pnl_err.max(trade_err);
        assert!(
            trade_err <= 1e-5,
            "per-trade PnL mismatch on sqlite_id={}: rust={} py={} err={trade_err:.3e}",
            sqlite_ids[r],
            sim.net_pnl_usdt,
            py_net_pnl[r]
        );

        executed_count += 1;
        *reason_counts.entry(sim.end_reason).or_insert(0) += 1;
        rust_total_pnl_exact += sim.net_pnl_usdt;
        py_total_pnl_exact += py_net_pnl[r];
        rust_total_pnl_r4 += (sim.net_pnl_usdt * 10_000.0).round() / 10_000.0;
        py_total_pnl_r4 += (py_net_pnl[r] * 10_000.0).round() / 10_000.0;
    }

    let expected_blocked: BTreeSet<i64> = [8, 9, 12, 13, 14, 15, 152, 162].into_iter().collect();
    let us_rth_massacre_4: [i64; 4] = [8, 13, 14, 15];
    assert_eq!(executed_count, 180, "expected 180 executed trades");
    assert_eq!(blocked_ids.len(), 8, "expected 8 p_whipsaw blocked trades");
    assert_eq!(blocked_ids, expected_blocked, "blocked sqlite_ids mismatch");
    for id in us_rth_massacre_4 {
        assert!(
            blocked_ids.contains(&id),
            "US RTH open massacre trade sqlite_id={id} must be blocked"
        );
    }

    let mut expected_reasons = BTreeMap::new();
    expected_reasons.insert("ARENA_EXPIRED".to_string(), 1usize);
    expected_reasons.insert("V25_QSOCKET_ADVERSE_CUT".to_string(), 54usize);
    expected_reasons.insert("V25_QSOCKET_LOCK_FLOOR".to_string(), 13usize);
    expected_reasons.insert("V25_QSOCKET_PROFIT_CLOSE".to_string(), 74usize);
    expected_reasons.insert("V25_QSOCKET_STALL_CUT".to_string(), 36usize);
    expected_reasons.insert("V25_SAFETY_SL".to_string(), 2usize);
    assert_eq!(reason_counts, expected_reasons);

    let total_err_exact = (rust_total_pnl_exact - py_total_pnl_exact).abs();
    let total_err_r4 = (rust_total_pnl_r4 - py_total_pnl_r4).abs();
    let headline_2dp = (rust_total_pnl_exact * 100.0).round() / 100.0;

    println!(
        "[GATE C] 188 pure-model -> {executed_count} executed / {} blocked (4/4 US RTH massacre), \
         rust_exact={rust_total_pnl_exact:+.8}U py_exact={py_total_pnl_exact:+.8}U \
         total_err={total_err_exact:.3e}U max_trade_err={max_per_trade_pnl_err:.3e}U \
         headline=${headline_2dp:+.2} reasons={reason_counts:?}",
        blocked_ids.len()
    );

    assert!(
        total_err_exact <= 1e-4,
        "Gate C total Net PnL error {total_err_exact:.3e} > 1e-4 USDT"
    );
    assert!(
        total_err_r4 <= 1e-4,
        "Gate C 4dp rounded Net PnL error {total_err_r4:.3e} > 1e-4 USDT"
    );
    assert!((headline_2dp - 34.84).abs() < 1e-9);
}

// ============================================================================
// Release-Mode 1Hz Single-Symbol Latency Benchmark (Run with `--release --ignored`)
// ============================================================================

#[test]
#[ignore = "run explicitly in --release mode for latency telemetry"]
fn release_1hz_single_symbol_latency_benchmark() {
    use sniped_mesomicro::runtime::read_proc_rss_mb;
    use sniped_mesomicro::strategy::bars_to_matrix;
    use std::time::Instant;

    let v4_bundle = load_real_v4_bundle();
    let v25_bundle = load_real_v25_bundle();

    let t0_sec: i64 = 1_798_642_800;
    let bars = make_synthetic_1hz_bars(t0_sec - 360, 360, 95_000.0, 1.5);
    let mat = bars_to_matrix(&bars, None);
    let ev = v4_bundle.micro_model.infer_1hz(&mat).unwrap();
    let mp25 = make_valid_v25_pkt("BTC", t0_sec * 1000, 0.04);

    let mut cfg_hold = v25_bundle.policy_cfg.clone();
    cfg_hold.q_close_margin_usdt = 1e6;
    cfg_hold.k_mfe_q80_auto_lock = 1e6;
    cfg_hold.max_hold_sec = 100_000;

    // Warmup
    for _ in 0..200 {
        let _ = std::hint::black_box(v4_bundle.micro_model.infer_1hz(&mat));
        let (zd, zr) = v25_bundle.lifecycle_q_socket.precompute_h2_one(&ev.h2_penult);
        let _ = std::hint::black_box((zd, zr));
    }

    // 1. Pure v2.5 Q-Socket + Stepper 1Hz tick latency (10,000 iterations)
    const N_Q: usize = 10_000;
    let mut stepper = UnifiedV25PositionStepper::new(
        v25_bundle.lifecycle_q_socket.clone(),
        cfg_hold,
        Side::Long,
        t0_sec,
        95_000.0,
        95_014.25,
        1.5,
        1.5,
        22.0,
        30.0,
        MAX_QUOTE_GAP_SEC,
        Some(&mp25),
    )
    .unwrap();
    let mut q_us = Vec::with_capacity(N_Q);
    for k in 1..=N_Q {
        let ts = t0_sec + k as i64;
        let fresh = make_valid_v25_pkt("BTC", ts * 1000, 0.04);
        let t_s = Instant::now();
        let (zd, zr) = v25_bundle
            .lifecycle_q_socket
            .precompute_h2_one(std::hint::black_box(&ev.h2_penult));
        let res = stepper
            .step_1hz(
                ts,
                95_020.0,
                95_034.25,
                95_018.0,
                95_036.0,
                1.5,
                &zd,
                &zr,
                Some(&fresh),
            )
            .unwrap();
        let _ = std::hint::black_box(res);
        q_us.push(t_s.elapsed().as_secs_f64() * 1e6);
    }
    q_us.sort_by(|a, b| a.total_cmp(b));
    let q_mean = q_us.iter().sum::<f64>() / (N_Q as f64);
    let q_p50 = q_us[N_Q / 2];
    let q_p99 = q_us[(N_Q * 99) / 100];
    let q_max = *q_us.last().unwrap();

    // 2. Full end-to-end 1Hz single-symbol latency (bars_to_matrix + MicroFM infer_1hz + Q-Socket + Stepper)
    const N_E2E: usize = 2_000;
    let mut e2e_us = Vec::with_capacity(N_E2E);
    for k in (N_Q + 1)..=(N_Q + N_E2E) {
        let ts = t0_sec + k as i64;
        let fresh = make_valid_v25_pkt("BTC", ts * 1000, 0.04);
        let t_s = Instant::now();
        let m = bars_to_matrix(std::hint::black_box(&bars), None);
        let e = v4_bundle.micro_model.infer_1hz(&m).unwrap();
        let (zd, zr) = v25_bundle.lifecycle_q_socket.precompute_h2_one(&e.h2_penult);
        let res = stepper
            .step_1hz(
                ts,
                95_020.0,
                95_034.25,
                95_018.0,
                95_036.0,
                1.5,
                &zd,
                &zr,
                Some(&fresh),
            )
            .unwrap();
        let _ = std::hint::black_box(res);
        e2e_us.push(t_s.elapsed().as_secs_f64() * 1e6);
    }
    e2e_us.sort_by(|a, b| a.total_cmp(b));
    let e2e_mean = e2e_us.iter().sum::<f64>() / (N_E2E as f64);
    let e2e_p50 = e2e_us[N_E2E / 2];
    let e2e_p99 = e2e_us[(N_E2E * 99) / 100];
    let e2e_max = *e2e_us.last().unwrap();
    let (rss_mb, hwm_mb) = read_proc_rss_mb();

    println!(
        "[BENCH 1Hz Q-Socket+Stepper (n={N_Q})] mean={q_mean:.2}us p50={q_p50:.2}us p99={q_p99:.2}us max={q_max:.2}us"
    );
    println!(
        "[BENCH 1Hz Full E2E (MicroFM+Q-Socket+Stepper, n={N_E2E})] mean={e2e_mean:.2}us p50={e2e_p50:.2}us p99={e2e_p99:.2}us max={e2e_max:.2}us rss={rss_mb:.2}MB hwm={hwm_mb:.2}MB"
    );
}

// ============================================================================
// Stage A P2 Live Execution Resilience Suite (P2-1, P2-2, P2-4, P2-5)
// ============================================================================

fn make_entry_ready_1hz_bars(start_sec: i64, n: usize, base_px: f64, spread_bps: f64) -> Vec<LiveBar1s> {
    let mut bars = Vec::with_capacity(n);
    for i in 0..n {
        let ep = start_sec + i as i64;
        // Construct ~12bp 60s range with latest price positioned in lower half (`pos60_t < 0.65`)
        // so flat entry filters (`r60_t >= min_span_bps`, `pos60_t < 0.65`, `v15_t <= max_vol_bps`) pass cleanly.
        let wave = if i + 30 < n {
            0.0006 * (((i as f64) * 0.21).sin())
        } else {
            // Smooth mild pullback into lower-mid range over final 30s (low 15s vol, pos60 ~ 0.30)
            let k = (i + 30 - n) as f64;
            0.0006 - (k / 30.0) * 0.0008
        };
        let px = base_px * (1.0 + wave);
        let half = px * (spread_bps * 0.5 * 1e-4);
        let dt = chrono::DateTime::<chrono::Utc>::from_timestamp(ep, 0)
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
        bars.push(LiveBar1s {
            open: px,
            high: px + half * 1.2,
            low: px - half * 1.2,
            close: px,
            volume: 30.0,
            flow: 6.0,
            timestamp: dt,
            epoch_sec: ep,
            bid: Some(px - half),
            ask: Some(px + half),
            bid_qty: Some(8.0),
            ask_qty: Some(8.0),
        });
    }
    bars
}

#[test]
fn p2_1_2_4_v5_entry_reentry_guard_fill_calibration_and_close_pending_retry() {
    use sniped_mesomicro::strategy::{
        PENDING_OPEN_TIMEOUT_SEC, V5_CLOSE_FAIL_RETRY_MIN_SEC, V5_CLOSE_RETRY_COOLDOWN_SEC,
    };

    let mut v4_clone = (*load_real_v4_bundle()).clone();
    // Relax Ridge threshold in isolated test clone so synthetic 1Hz bars deterministically fire entry
    v4_clone.ridge_scorer.tau_v_usdt = -100.0;
    let v4_bundle = Arc::new(v4_clone);
    let v25_bundle = load_real_v25_bundle();

    let t0_sec: i64 = 1_798_650_000;
    let t0_ms = t0_sec * 1000;
    let store = MesoStateStore::new();
    store.set_packet("BTC", make_valid_v2_pkt("BTC", t0_ms));
    store.set_v25_packet("BTC", make_valid_v25_pkt("BTC", t0_ms, 0.04));

    let coord = GroupAConcurrencyCoordinator::default();
    let mut strat = MesoMicroV2Strategy::new_v5(
        "BTC-USDT",
        v4_bundle.clone(),
        v25_bundle.clone(),
        store.clone(),
        coord.clone(),
        65,
    )
    .unwrap();
    strat.p_th = 0.0;
    strat.margin = -1.0;
    strat.directional_bias = "LONG_ONLY".to_string();

    let bars0 = make_entry_ready_1hz_bars(t0_sec - 119, 120, 100.0, 1.5);
    let prefill_ask = bars0.last().unwrap().ask.unwrap();

    fn mk_tick<'a>(
        side: &'a str,
        status: &'a str,
        entry_px: Option<f64>,
        entry_ep: Option<f64>,
        bars: &'a [LiveBar1s],
    ) -> TickInput<'a> {
        TickInput {
            round_id: "rnd-p2-resilience",
            round_number: 1,
            symbol: "BTC-USDT",
            status,
            side,
            stacks: if side == "FLAT" { 0 } else { 1 },
            mark_price: bars.last().map(|b| b.close).unwrap_or(100.0),
            effective_leverage: 50,
            taker_fee_rate: 0.00015,
            remaining_seconds: 3590.0,
            trailing_lock_armed: false,
            lock_skill_ready: true,
            net_pnl: None,
            roe_pct: 0.0,
            vol_15s_bps: 3.0,
            is_compression_override: Some(false),
            seconds_since_last_close: 999.0,
            entry_event_epoch: entry_ep,
            entry_price: entry_px,
            bars,
        }
    }

    // ------------------------------------------------------------------------
    // P2-4: Anti-reentry guard + `on_act_result(false)` rollback + timeout anti-deadlock
    // ------------------------------------------------------------------------
    let dec_open = strat
        .on_tick(&mk_tick("FLAT", "RUNNING", None, None, &bars0), 10.0, t0_sec as f64)
        .expect("expected deterministic LONG entry");
    assert_eq!(dec_open.action, "LONG");
    assert_eq!(strat.pending_open_side(), Some("LONG"));
    assert!(!strat.is_v5_entry_px_calibrated());
    assert!((strat.v5_entry_px().unwrap() - prefill_ask).abs() < 1e-9);
    assert_eq!(coord.current_open_count(Some(10.0)), 1);

    // Server echo slower than 0.25s: another FLAT tick arrives at +0.35s with shifted ask price;
    // must return None immediately and preserve original stepper anchor + Group A slot!
    let mut bars_shifted = bars0.clone();
    {
        let last = bars_shifted.last_mut().unwrap();
        last.bid = Some(prefill_ask + 0.20);
        last.ask = Some(prefill_ask + 0.22);
    }
    assert!(
        strat
            .on_tick(
                &mk_tick("FLAT", "RUNNING", None, None, &bars_shifted),
                10.35,
                t0_sec as f64 + 0.35
            )
            .is_none(),
        "P2-4 must block duplicate open while pending_open_side is latched"
    );
    assert!((strat.v5_entry_px().unwrap() - prefill_ask).abs() < 1e-9);
    assert_eq!(coord.current_open_count(Some(10.35)), 1);

    // Server rejects open -> `on_act_result(false, "LONG")` immediately clears pending lock & Group A slot
    strat.on_act_result(false, "LONG");
    assert_eq!(strat.pending_open_side(), None);
    assert_eq!(strat.v5_entry_px(), None);
    assert_eq!(coord.current_open_count(Some(10.40)), 0);

    // Re-enter at t_mono=12.0, then simulate lost WS frame (no act_result, stays FLAT > PENDING_OPEN_TIMEOUT_SEC):
    // must roll back cleanly without deadlocking or arming false loss cooldown, and re-open!
    let dec_reopen = strat
        .on_tick(&mk_tick("FLAT", "RUNNING", None, None, &bars0), 12.0, t0_sec as f64 + 1.0)
        .expect("must re-open after rejected open rollback");
    assert_eq!(dec_reopen.action, "LONG");
    assert_eq!(strat.pending_open_side(), Some("LONG"));

    let timeout_mono = 12.0 + PENDING_OPEN_TIMEOUT_SEC + 0.05;
    let dec_after_timeout = strat
        .on_tick(
            &mk_tick("FLAT", "RUNNING", None, None, &bars0),
            timeout_mono,
            t0_sec as f64 + 2.0,
        )
        .expect("timed-out unconfirmed open must roll back without false cooldown and allow fresh entry");
    assert_eq!(dec_after_timeout.action, "LONG");
    assert_eq!(strat.same_dir_cooldown_until_wall["LONG"], 0.0);

    // ------------------------------------------------------------------------
    // P2-1: One-shot `ctx.entry_price` fill calibration & hot-restart takeover consistency
    // ------------------------------------------------------------------------
    let actual_fill_px = prefill_ask + 0.15; // +15bp adverse fill slippage on server
    strat.on_act_result(true, "LONG");
    assert_eq!(strat.pending_open_side(), None);

    // Sub-second open confirmation tick in same second `t0_sec` calibrates `entry_px` once immediately
    assert!(strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars0),
            timeout_mono + 0.10,
            t0_sec as f64 + 2.1,
        )
        .is_none());
    assert!(strat.is_v5_entry_px_calibrated());
    assert!((strat.v5_entry_px().unwrap() - actual_fill_px).abs() < 1e-12);

    // Subsequent tick at `t0_sec + 1` with mutated `entry_price` must NOT overwrite calibrated `entry_px`!
    let mut bars1 = bars0.clone();
    let ep1 = t0_sec + 1;
    let dt1 = chrono::DateTime::<chrono::Utc>::from_timestamp(ep1, 0)
        .unwrap()
        .format("%Y-%m-%dT%H:%M:%SZ")
        .to_string();
    bars1.push(LiveBar1s {
        open: actual_fill_px + 0.02,
        high: actual_fill_px + 0.04,
        low: actual_fill_px + 0.01,
        close: actual_fill_px + 0.02,
        volume: 20.0,
        flow: 2.0,
        timestamp: dt1,
        epoch_sec: ep1,
        bid: Some(actual_fill_px + 0.01),
        ask: Some(actual_fill_px + 0.03),
        bid_qty: Some(5.0),
        ask_qty: Some(5.0),
    });
    assert!(strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px + 9.99), Some(t0_sec as f64), &bars1),
            timeout_mono + 1.0,
            ep1 as f64,
        )
        .is_none());
    assert!(
        (strat.v5_entry_px().unwrap() - actual_fill_px).abs() < 1e-12,
        "P2-1 calibration must be strictly one-shot"
    );

    // Verify exact parity between live P2-1 calibrated path and hot-restart takeover path
    let mut strat_takeover = MesoMicroV2Strategy::new_v5(
        "BTC-USDT",
        v4_bundle,
        v25_bundle,
        store.clone(),
        GroupAConcurrencyCoordinator::default(),
        65,
    )
    .unwrap();
    assert!(strat_takeover
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars1),
            timeout_mono + 1.0,
            ep1 as f64,
        )
        .is_none());
    assert!(strat_takeover.is_v5_entry_px_calibrated());
    assert!((strat_takeover.v5_entry_px().unwrap() - strat.v5_entry_px().unwrap()).abs() < 1e-12);
    let net_live = strat.position_state.as_ref().unwrap().last_pos_net_bp;
    let net_takeover = strat_takeover.position_state.as_ref().unwrap().last_pos_net_bp;
    assert!(
        (net_live - net_takeover).abs() < 1e-12,
        "live calibrated net_bp ({net_live}) must match takeover ({net_takeover})"
    );

    // ------------------------------------------------------------------------
    // P2-2: `v5_close_pending` latch, `on_act_result(false, "CLOSE")` & cooldown retry, flat cleanup
    // ------------------------------------------------------------------------
    let mut bars2 = bars1.clone();
    let ep2 = t0_sec + 2;
    let dt2 = chrono::DateTime::<chrono::Utc>::from_timestamp(ep2, 0)
        .unwrap()
        .format("%Y-%m-%dT%H:%M:%SZ")
        .to_string();
    // Sharp drop (-90bp < -SL cap) triggers CLOSE and latches `v5_close_pending`
    let crash_bid = actual_fill_px * (1.0 - 0.0090);
    bars2.push(LiveBar1s {
        open: crash_bid,
        high: crash_bid + 0.02,
        low: crash_bid,
        close: crash_bid,
        volume: 50.0,
        flow: -20.0,
        timestamp: dt2,
        epoch_sec: ep2,
        bid: Some(crash_bid),
        ask: Some(crash_bid + 0.02),
        bid_qty: Some(5.0),
        ask_qty: Some(5.0),
    });
    let close_t0 = 100.0;
    let dec_close1 = strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars2),
            close_t0,
            ep2 as f64,
        )
        .expect("SL breach must emit initial CLOSE");
    assert_eq!(dec_close1.action, "CLOSE");
    assert!(dec_close1.reason.starts_with("V25_SAFETY_SL"));
    assert!(strat.has_v5_close_pending());

    // Now price bounces all the way back to `actual_fill_px + 0.05` on `t0_sec + 3` while server
    // STILL reports `side = "LONG"` (e.g. initial CLOSE was dropped/rejected):
    let mut bars3 = bars2.clone();
    let ep3 = t0_sec + 3;
    let dt3 = chrono::DateTime::<chrono::Utc>::from_timestamp(ep3, 0)
        .unwrap()
        .format("%Y-%m-%dT%H:%M:%SZ")
        .to_string();
    bars3.push(LiveBar1s {
        open: actual_fill_px + 0.05,
        high: actual_fill_px + 0.07,
        low: actual_fill_px + 0.04,
        close: actual_fill_px + 0.05,
        volume: 20.0,
        flow: 5.0,
        timestamp: dt3,
        epoch_sec: ep3,
        bid: Some(actual_fill_px + 0.05),
        ask: Some(actual_fill_px + 0.07),
        bid_qty: Some(5.0),
        ask_qty: Some(5.0),
    });

    // Within cooldown (`+0.15s < 1.0s`, no failed ack): must NOT spam duplicate CLOSE
    assert!(strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars3),
            close_t0 + 0.15,
            ep3 as f64,
        )
        .is_none());

    // Explicit `on_act_result(false, "CLOSE")` arms fast retry once `V5_CLOSE_FAIL_RETRY_MIN_SEC` elapses
    strat.on_act_result(false, "CLOSE");
    let retry1_mono = close_t0 + V5_CLOSE_FAIL_RETRY_MIN_SEC + 0.05;
    let dec_retry1 = strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars3),
            retry1_mono,
            ep3 as f64 + 0.3,
        )
        .expect("rejected CLOSE must retry even after price bounced");
    assert_eq!(dec_retry1.action, "CLOSE");
    assert!(dec_retry1.reason.starts_with("V25_SAFETY_SL"));
    assert!(dec_retry1.reason.contains("retry=1"));

    // Without further `on_act_result(false)`, stays quiet before `V5_CLOSE_RETRY_COOLDOWN_SEC`,
    // then retries automatically once `V5_CLOSE_RETRY_COOLDOWN_SEC` elapses!
    assert!(strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars3),
            retry1_mono + 0.40,
            ep3 as f64 + 0.7,
        )
        .is_none());
    let retry2_mono = retry1_mono + V5_CLOSE_RETRY_COOLDOWN_SEC + 0.05;
    let dec_retry2 = strat
        .on_tick(
            &mk_tick("LONG", "RUNNING", Some(actual_fill_px), Some(t0_sec as f64), &bars3),
            retry2_mono,
            ep3 as f64 + 1.4,
        )
        .expect("unacknowledged CLOSE past retry cooldown must re-emit CLOSE");
    assert_eq!(dec_retry2.action, "CLOSE");
    assert!(dec_retry2.reason.contains("retry=2"));

    // Position finally closes on server (`FLAT` / `LOSS`) -> `v5_close_pending` and stepper reset cleanly
    let dec_settled = strat
        .on_tick(
            &mk_tick("FLAT", "LOSS", None, None, &bars3),
            retry2_mono + 0.2,
            ep3 as f64 + 1.6,
        )
        .expect("settled round auto-advances NEXT_ROUND");
    assert_eq!(dec_settled.action, "NEXT_ROUND");
    assert!(!strat.has_v5_close_pending());
    assert_eq!(strat.v5_entry_px(), None);
    assert!(!strat.is_v5_entry_px_calibrated());
}

#[tokio::test]
async fn p2_5_v25_barrier_ignores_inactive_stale_v2_and_saves_tail_only_on_new_delta() {
    use sniped_mesomicro::kernels::regime::{FIVE_MIN_MS, ONE_MIN_MS};
    use sniped_mesomicro::meso_updater::CausalMeso5mUpdater;
    use sniped_mesomicro::npz::{write_compressed_npz_1d_atomic, NpyWriteSlice};
    use sniped_mesomicro::runtime::should_refresh_v25_barrier;
    use sniped_mesomicro::strategy::MesoV25BarrierSnapshot;
    use std::os::unix::fs::MetadataExt;

    // 1. Verify `should_refresh_v25_barrier` uses `v25_snapshot.t_barrier_ms` (and +2.5s grace),
    //    never re-triggering every 12s when an inactive RWA symbol holds a stale legacy v2 packet.
    let cur_5m: i64 = 1_798_650_000_000; // exact 5m boundary
    let store = MesoStateStore::new();
    // Insert a stale legacy v2 packet for an inactive RWA symbol ("NVDA") from 2 hours ago
    store.set_packet("NVDA", make_valid_v2_pkt("NVDA", cur_5m - 7_200_000));
    let mut v2_active = HashMap::new();
    v2_active.insert("BTC".to_string(), make_valid_v2_pkt("BTC", cur_5m));
    let mut v25_active = HashMap::new();
    v25_active.insert(
        "BTC".to_string(),
        Arc::new(make_valid_v25_pkt("BTC", cur_5m, 0.05)),
    );
    store.swap_v25_barrier_snapshot(
        v2_active,
        MesoV25BarrierSnapshot {
            t_barrier_ms: cur_5m,
            computed_at_ms: cur_5m + 3_000,
            active_symbols: 1,
            inactive_symbols: 1,
            packets: v25_active,
        },
        10.0,
        5.0,
        "2026-12-31T17:00:03Z".to_string(),
    );
    // Confirm NVDA still has stale v2 packet (< cur_5m), yet v25 barrier is already at `cur_5m`
    assert!(store.get("NVDA").unwrap().bar_close_ts_ms < cur_5m);
    let snap = store.v25_snapshot();
    assert!(
        !should_refresh_v25_barrier(cur_5m + 15_000, cur_5m, cur_5m, snap.as_deref()),
        "P2-5 must NOT re-run 5m barrier when v25_snapshot.t_barrier_ms == cur_5m despite inactive symbols"
    );

    // Next 5m bucket: false before +2.5s grace, true at/after +2.5s grace
    let next_5m = cur_5m + FIVE_MIN_MS;
    assert!(!should_refresh_v25_barrier(
        next_5m + 1_500,
        next_5m,
        cur_5m,
        snap.as_deref()
    ));
    assert!(should_refresh_v25_barrier(
        next_5m + 2_500,
        next_5m,
        cur_5m,
        snap.as_deref()
    ));

    // 2. Verify `refresh_5m_v25_barrier` skips `save_tail_atomic` when no new delta arrived
    let tmp_dir = std::env::temp_dir().join(format!(
        "sniped_p2_5_tail_noop_{}",
        std::process::id()
    ));
    let _guard = TempPathGuard(tmp_dir.clone());
    let seed_path = tmp_dir.join("seed_empty.npz");
    let tail_dir = tmp_dir.join("tail");
    fs::create_dir_all(&tail_dir).unwrap();

    // Build 600 synthetic 1m bars for BTC ending right at `cur_5m` so `start_open > cutoff - 1m` (0 delta)
    let n_bars = 600usize;
    let first_open = cur_5m - (n_bars as i64) * ONE_MIN_MS;
    let mut open_ts = Vec::with_capacity(n_bars);
    let mut o = Vec::with_capacity(n_bars);
    let mut h = Vec::with_capacity(n_bars);
    let mut l = Vec::with_capacity(n_bars);
    let mut c = Vec::with_capacity(n_bars);
    let mut v = Vec::with_capacity(n_bars);
    let mut qv = Vec::with_capacity(n_bars);
    let mut tbv = Vec::with_capacity(n_bars);
    let mut tc = Vec::with_capacity(n_bars);
    for i in 0..n_bars {
        let px = 95_000.0 + (i as f64) * 1.5;
        open_ts.push(first_open + (i as i64) * ONE_MIN_MS);
        o.push(px);
        h.push(px + 10.0);
        l.push(px - 10.0);
        c.push(px + 2.0);
        v.push(12.0);
        qv.push(12.0 * px);
        tbv.push(6.5);
        tc.push(150);
    }
    let btc_tail_path = tail_dir.join("BTC.npz");
    write_compressed_npz_1d_atomic(
        &btc_tail_path,
        &[
            ("open_time_ms", NpyWriteSlice::I64(&open_ts)),
            ("open", NpyWriteSlice::F64(&o)),
            ("high", NpyWriteSlice::F64(&h)),
            ("low", NpyWriteSlice::F64(&l)),
            ("close", NpyWriteSlice::F64(&c)),
            ("volume", NpyWriteSlice::F64(&v)),
            ("quote_volume", NpyWriteSlice::F64(&qv)),
            ("taker_buy_base_vol", NpyWriteSlice::F64(&tbv)),
            ("trade_count", NpyWriteSlice::I64(&tc)),
        ],
    )
    .unwrap();

    let v4_bundle = load_real_v4_bundle();
    let v25_bundle = load_real_v25_bundle();
    let updater = Arc::new(
        CausalMeso5mUpdater::new_with_v25(v4_bundle, v25_bundle, seed_path, tail_dir).unwrap(),
    );
    let syms = vec!["BTC".to_string()];
    let _ = updater
        .warmup_all_v25_barrier(&syms, Some(cur_5m), false)
        .await
        .unwrap();

    let ino_before = fs::metadata(&btc_tail_path).unwrap().ino();
    let (_, snap_refreshed, _, _) = updater
        .refresh_5m_v25_barrier(&syms, Some(cur_5m))
        .await
        .unwrap();
    assert_eq!(snap_refreshed.t_barrier_ms, cur_5m);
    assert_eq!(snap_refreshed.active_symbols, 1);
    let ino_after = fs::metadata(&btc_tail_path).unwrap().ino();
    assert_eq!(
        ino_before, ino_after,
        "P2-5 must NOT rewrite tail .npz via atomic rename when symbol received no new delta"
    );
}
