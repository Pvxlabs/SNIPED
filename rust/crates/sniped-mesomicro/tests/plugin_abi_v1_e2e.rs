//! End-to-end verification suite for `orion-mesomicro-plugin` (`orion.plugin.v1`):
//!   1. `--describe` CLI probe in stripped environment, JSON schema validation, and 5-model SHA-256 verification.
//!   2. Embedded `include_bytes!` & external `[model].bundle_dir` SHA-256 fail-closed tamper tests across all 5 files.
//!   3. 4-section `config.toml` (`[strategy]`, `[model]`, `[feed]`, `[risk]`) strict validation, Bitget fee-tier/cost
//!      guardrails, notional caps, intraday drawdown circuit breaker, and `stale_feed_ms` feed protection.
//!   4. Full spawned-binary `stdio` NDJSON lifecycle (`Init` -> pre-warmup `Heartbeat(false)` -> warmup completion
//!      `Ready` + `Heartbeat(true)` -> real neural `Intent` trigger -> `Fill` single-shot `entry_px` calibration ->
//!      `PositionClosed` anti-ghost-position zeroing -> `ReloadConfig` in-place hot reload -> `Drain` graceful exit),
//!      plus open-position `Drain` deferral until `PositionClosed`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use sniped_core::Symbol;
use sniped_mesomicro::kernels::regime::{FIVE_MIN_MS, ONE_MIN_MS, Raw1mCandles};
use sniped_mesomicro::meso_updater::{
    MESO_FETCH_CONCURRENCY, MESO_PUBLIC_RATE_LIMIT_PER_SEC, append_bitget_1m_fallback_page,
    binance_klines_request_weight, bitget_fallback_contract_multiplier,
    compute_binance_klines_limit, now_epoch_ms,
};
use sniped_mesomicro::models::{load_shadow_bundle, parse_universe_omd72_json};
use sniped_mesomicro::npz::{NpyWriteSlice, write_compressed_npz_1d_atomic};
use sniped_mesomicro::plugin_abi::{
    ABI_VERSION_V1, DEFAULT_CONFIG_TOML, EXPECTED_COUPLING_V25_MANIFEST_SHA256,
    EXPECTED_COUPLING_V25_NPZ_SHA256, EXPECTED_MESOFM_V25_NPZ_SHA256,
    EXPECTED_MICROFM_V04_R2_SHADOW_NPZ_SHA256, EXPECTED_SEP2026_CALIBRATION_SHA256,
    EntryRiskVerdict, FeedProviderKind, HostToPluginMessage, PLUGIN_NAME, PluginConfig,
    PluginManifestV1, PluginPositionSnapshot, PluginRuntimeKind, PluginToHostMessage,
    PortfolioRiskManager, encode_ndjson_line, load_verified_bundles, verify_embedded_assets,
};
use sniped_mesomicro::v25::stepper::MesoV25Packet;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "orion-mesomicro-plugin-test-{tag}-{}-{}",
            std::process::id(),
            Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&p).expect("create temp test dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn plugin_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_orion-mesomicro-plugin"))
}

fn frozen_assets_src_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join("frozen_v25")
}

/// Writes a clean causal 1m history `.npz` (`n_bars` ending strictly at `t_barrier_ms`)
/// into `tail_dir/<SYM>.npz` so offline `CausalMeso5mUpdater::warmup_all_v25_barrier` computes
/// a real synchronized `MesoFMV25` + `LOO xsec10` + `MesoFMV2Step4` barrier snapshot.
fn seed_offline_1m_tail_symbol(
    tail_dir: &Path,
    sym: &str,
    t_barrier_ms: i64,
    n_bars: usize,
    base_px: f64,
    drift_per_bar_bps: f64,
) {
    let first_open_ms = t_barrier_ms - (n_bars as i64) * ONE_MIN_MS;
    let mut open_time_ms = Vec::with_capacity(n_bars);
    let mut open = Vec::with_capacity(n_bars);
    let mut high = Vec::with_capacity(n_bars);
    let mut low = Vec::with_capacity(n_bars);
    let mut close = Vec::with_capacity(n_bars);
    let mut volume = Vec::with_capacity(n_bars);
    let mut quote_volume = Vec::with_capacity(n_bars);
    let mut taker_buy_base_vol = Vec::with_capacity(n_bars);
    let mut trade_count = Vec::with_capacity(n_bars);

    let mut px = base_px;
    for i in 0..n_bars {
        let ts = first_open_ms + (i as i64) * ONE_MIN_MS;
        let regime_r = if i + 120 < n_bars {
            drift_per_bar_bps
        } else if i + 20 < n_bars {
            -0.8
        } else {
            -1.8
        };
        let wave = 0.8 * ((i as f64) * 0.11).sin();
        let ret = (regime_r + wave) * 1e-4;
        let o = px;
        let c = (o * (1.0 + ret)).max(1.0);
        let span = c * 0.0003;
        let h = o.max(c) + span;
        let l = (o.min(c) - span * 0.8).max(0.5);
        let v = if i + 20 >= n_bars { 450.0 } else { 120.0 };
        let qv = v * c;
        let buy_frac = if c >= o { 0.85 } else { 0.20 };
        open_time_ms.push(ts);
        open.push(o);
        high.push(h);
        low.push(l);
        close.push(c);
        volume.push(v);
        quote_volume.push(qv);
        taker_buy_base_vol.push(v * buy_frac);
        trade_count.push(400);
        px = c;
    }

    let out_path = tail_dir.join(format!("{sym}.npz"));
    let items = [
        ("open_time_ms", NpyWriteSlice::I64(&open_time_ms)),
        ("open", NpyWriteSlice::F64(&open)),
        ("high", NpyWriteSlice::F64(&high)),
        ("low", NpyWriteSlice::F64(&low)),
        ("close", NpyWriteSlice::F64(&close)),
        ("volume", NpyWriteSlice::F64(&volume)),
        ("quote_volume", NpyWriteSlice::F64(&quote_volume)),
        (
            "taker_buy_base_vol",
            NpyWriteSlice::F64(&taker_buy_base_vol),
        ),
        ("trade_count", NpyWriteSlice::I64(&trade_count)),
    ];
    write_compressed_npz_1d_atomic(&out_path, &items).expect("write offline 1m tail npz");
}

#[tokio::test]
async fn describe_cli_probe_returns_valid_abi_v1_manifest_and_5_verified_models() {
    let bin = plugin_bin_path();
    assert!(bin.is_file(), "missing binary {}", bin.display());

    let safe_path = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_string());
    let output = Command::new(&bin)
        .arg("--describe")
        .env_clear()
        .env("PATH", safe_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .expect("spawn --describe");

    assert!(
        output.status.success(),
        "--describe exited non-zero: {:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "--describe should keep stderr clean on success"
    );

    let stdout_str = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert_eq!(
        stdout_str.lines().count(),
        1,
        "--describe must emit a single pure JSON line on stdout"
    );

    let manifest: PluginManifestV1 =
        serde_json::from_str(stdout_str.trim()).expect("parse PluginManifestV1");
    assert_eq!(manifest.abi_version, ABI_VERSION_V1);
    assert_eq!(manifest.name, PLUGIN_NAME);
    assert_eq!(manifest.runtime, PluginRuntimeKind::NativeBinary);
    assert_eq!(manifest.feed_provider, FeedProviderKind::PluginInternal);
    assert!(manifest.capabilities.hot_reload_config);
    assert!(manifest.capabilities.graceful_drain);
    assert!(manifest.capabilities.state_handoff);

    assert_eq!(manifest.embedded_models.len(), 5);
    let expected = [
        (
            "mesofm_v2_5_frozen.npz",
            EXPECTED_MESOFM_V25_NPZ_SHA256,
            896_032u64,
        ),
        (
            "coupling_v2_5_frozen.npz",
            EXPECTED_COUPLING_V25_NPZ_SHA256,
            77_768u64,
        ),
        (
            "coupling_v2_5_manifest.json",
            EXPECTED_COUPLING_V25_MANIFEST_SHA256,
            7_266u64,
        ),
        (
            "sep2026_p_whipsaw_calibration.json",
            EXPECTED_SEP2026_CALIBRATION_SHA256,
            7_228u64,
        ),
        (
            "shadow_v2_models_frozen.npz",
            EXPECTED_MICROFM_V04_R2_SHADOW_NPZ_SHA256,
            993_782u64,
        ),
    ];
    for (idx, (exp_name, exp_sha, exp_size)) in expected.iter().enumerate() {
        let m = &manifest.embedded_models[idx];
        assert_eq!(m.name, *exp_name);
        assert_eq!(m.sha256, *exp_sha);
        assert_eq!(m.size_bytes, *exp_size);
    }

    let def_toml = manifest
        .default_config_toml
        .as_deref()
        .expect("default_config_toml present");
    let parsed_def = PluginConfig::parse_toml(def_toml).expect("default_config_toml must validate");
    assert_eq!(parsed_def.strategy.policy_version, 5);
}

#[tokio::test]
async fn embedded_and_external_bundle_dir_enforce_sha256_on_all_5_files() {
    let embedded = verify_embedded_assets().expect("embedded SHA-256 self-check");
    assert_eq!(embedded.len(), 5);
    let loaded_emb = load_verified_bundles(None).expect("load embedded bundles");
    assert_eq!(loaded_emb.source_label, "embedded");
    assert_eq!(
        loaded_emb.active_bundle_sha256,
        EXPECTED_MESOFM_V25_NPZ_SHA256
    );

    let tmp = TempDirGuard::new("bundle-override");
    let src = frozen_assets_src_dir();
    let files = [
        "mesofm_v2_5_frozen.npz",
        "coupling_v2_5_frozen.npz",
        "coupling_v2_5_manifest.json",
        "sep2026_p_whipsaw_calibration.json",
        "shadow_v2_models_frozen.npz",
    ];
    for f in &files {
        let bytes = fs::read(src.join(f)).expect("read frozen asset");
        fs::write(tmp.path().join(f), bytes).expect("write writable copy of frozen asset");
    }

    // Valid external bundle_dir succeeds
    let loaded_ext = load_verified_bundles(Some(tmp.path())).expect("valid external bundle_dir");
    assert!(loaded_ext.source_label.starts_with("external_bundle_dir:"));

    // Tampering 1 byte in ANY of the 5 files must fail closed with SHA-256 mismatch
    for f in &files {
        let target = tmp.path().join(f);
        let orig = fs::read(&target).unwrap();
        let mut bad = orig.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        fs::write(&target, &bad).unwrap();

        let err = load_verified_bundles(Some(tmp.path()))
            .expect_err(&format!("tampered {f} must be rejected"));
        assert!(
            err.contains("EXTERNAL_BUNDLE_SHA256_MISMATCH"),
            "expected SHA-256 mismatch error for {f}, got: {err}"
        );

        // Restore original bytes before testing the next file
        fs::write(&target, &orig).unwrap();
    }

    // Also verify the spawned binary exits non-zero at startup when bundle_dir is tampered
    let target_man = tmp.path().join("coupling_v2_5_manifest.json");
    let mut bad_man = fs::read(&target_man).unwrap();
    bad_man[0] ^= 0x01;
    fs::write(&target_man, bad_man).unwrap();

    let bad_cfg_path = tmp.path().join("bad_bundle.toml");
    fs::write(
        &bad_cfg_path,
        format!(
            "[strategy]\npolicy_version = 5\n[model]\nbundle_dir = \"{}\"\n[feed]\nprovider = \"plugin_internal\"\nvenue = \"BITGET\"\nmarket = \"PERP\"\nobserve_universe = \"OMD-72\"\ntrade_symbols = [\"BTCUSDT.P\"]\nws_enabled = false\nmeso_fetch_network = false\n[risk]\n",
            tmp.path().display()
        ),
    )
    .unwrap();

    let out = Command::new(plugin_bin_path())
        .arg("--config")
        .arg(&bad_cfg_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .unwrap();
    assert!(
        !out.status.success(),
        "binary must fail closed on tampered external bundle"
    );
    assert!(
        out.stdout.is_empty(),
        "stdout must remain 100% pure (errors strictly on stderr)"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("EXTERNAL_BUNDLE_SHA256_MISMATCH")
    );
}

#[test]
fn config_and_risk_guardrails_enforce_fee_tiers_notional_drawdown_and_staleness() {
    let default_cfg = PluginConfig::parse_toml(DEFAULT_CONFIG_TOML).expect("valid default TOML");
    assert_eq!(default_cfg.strategy.policy_version, 5);
    assert_eq!(default_cfg.trade_whitelist.len(), 6);

    // 1. Unknown field in [risk] fails closed under deny_unknown_fields
    let unknown_key_toml = format!("{DEFAULT_CONFIG_TOML}\nunknown_risk_knob = 123\n");
    assert!(PluginConfig::parse_toml(&unknown_key_toml).is_err());

    // 2. Disabling SHA-256 verification or changing policy_version fails closed
    assert!(
        PluginConfig::parse_toml(
            "[strategy]\npolicy_version = 4\n[model]\n[feed]\ntrade_symbols = [\"BTCUSDT.P\"]\n[risk]\n"
        )
        .is_err()
    );
    assert!(
        PluginConfig::parse_toml(
            "[strategy]\npolicy_version = 5\n[model]\nverify_sha256 = false\n[feed]\ntrade_symbols = [\"BTCUSDT.P\"]\n[risk]\n"
        )
        .is_err()
    );

    // 3. Bitget fee-tier guardrail rejects Group B (2.00 bps/side) symbol when cap is 1.50 bps
    let fee_violation = r#"
[strategy]
policy_version = 5
[model]
[feed]
trade_symbols = ["ZECUSDT.P"]
[risk]
max_taker_fee_bps_group_b = 1.50
"#;
    let fee_err = PluginConfig::parse_toml(fee_violation).unwrap_err();
    assert!(fee_err.contains("FEE_TIER_GUARDRAIL_VIOLATION"), "{fee_err}");

    // 4. Runtime risk checks: stale_feed_ms, notional caps, max_open_positions, and daily drawdown breaker
    let cfg = PluginConfig::parse_toml(
        r#"
[strategy]
policy_version = 5
[model]
[feed]
trade_symbols = ["BTCUSDT.P", "ETHUSDT.P"]
[risk]
default_order_notional_usdt = 150.0
max_position_notional_usdt = 200.0
max_total_notional_usdt = 250.0
max_open_positions = 2
max_daily_drawdown_usdt = 10.0
stale_feed_ms = 2000
max_spread_bps = 4.0
min_edge_over_cost_bps = 0.0
"#,
    )
    .unwrap();

    let mut risk = PortfolioRiskManager::new();
    let day1_ms = 1_798_800_000_000_i64;

    // Stale feed (> 2000ms) blocked
    assert!(matches!(
        risk.check_entry_allowed(
            Symbol::BtcUsdt,
            &cfg,
            day1_ms,
            Some(2_500),
            Some(95_000.0),
            Some(95_010.0),
            None,
        ),
        EntryRiskVerdict::Blocked(r) if r.contains("STALE_FEED")
    ));

    // Fresh feed with missing MesoV25Packet under `policy_version = 5` is explicitly blocked (`P2-1`)
    assert_eq!(
        risk.check_entry_allowed(
            Symbol::BtcUsdt,
            &cfg,
            day1_ms,
            Some(120),
            Some(95_000.0),
            Some(95_010.0),
            None,
        ),
        EntryRiskVerdict::Blocked("BLOCK:MISSING_MESO_V25_PACKET".to_string())
    );

    let sample_v25_pkt = MesoV25Packet {
        symbol: "BTC".to_string(),
        bar_close_ts_ms: day1_ms - 30_000,
        computed_at_ms: day1_ms - 29_500,
        infer_ms: 1.0,
        atr15_bps: 25.0,
        z_meso: [0.1; 64],
        z_regime: [0.05; 16],
        mu_ret_bps: [10.0, 15.0, 25.0, 35.0],
        sigma_ret_bps: [20.0, 28.0, 42.0, 70.0],
        z_edge_h: [0.5; 4],
        up_q50: [12.0, 20.0, 28.0, 38.0],
        up_q80: [20.0, 32.0, 45.0, 60.0],
        dn_q50: [12.0, 20.0, 28.0, 38.0],
        dn_q80: [20.0, 32.0, 45.0, 60.0],
        p_liq50_1h: [0.03, 0.03],
        p_tox: [0.04, 0.04],
        p_whipsaw: 0.05,
        xsec10: [0.0; 10],
        rwa_gap8: [0.0; 8],
    };

    // Fresh feed with valid MesoV25Packet allowed
    assert_eq!(
        risk.check_entry_allowed(
            Symbol::BtcUsdt,
            &cfg,
            day1_ms,
            Some(120),
            Some(95_000.0),
            Some(95_010.0),
            Some(&sample_v25_pkt),
        ),
        EntryRiskVerdict::Allowed
    );

    // Fill 200 USDT on BTC -> ETH (150 USDT) must be blocked by max_total_notional_usdt (200 + 150 > 250)
    risk.on_fill("BTCUSDT.P", "BUY", 100_000.0, 0.002, day1_ms, &cfg)
        .unwrap();
    assert!(matches!(
        risk.check_entry_allowed(
            Symbol::EthUsdt,
            &cfg,
            day1_ms + 100,
            Some(50),
            Some(3_000.0),
            Some(3_000.3),
            None,
        ),
        EntryRiskVerdict::Blocked(r) if r.contains("MAX_TOTAL_NOTIONAL")
    ));

    // Close BTC at a $12 loss (> max_daily_drawdown_usdt = $10) -> trips daily circuit breaker!
    risk.on_position_closed("BTCUSDT.P", Some(93_500.0), day1_ms + 1_000, &cfg)
        .unwrap();
    assert_eq!(risk.open_positions_count(), 0);
    assert!(risk.is_circuit_breaker_tripped());
    assert!(matches!(
        risk.check_entry_allowed(
            Symbol::BtcUsdt,
            &cfg,
            day1_ms + 2_000,
            Some(50),
            Some(93_500.0),
            Some(93_510.0),
            None,
        ),
        EntryRiskVerdict::Blocked(r) if r.contains("MAX_DAILY_DRAWDOWN")
    ));

    // Next UTC day automatically resets intraday circuit breaker (new 5m packet timestamp)
    let day2_ms = day1_ms + 86_400_000;
    let mut day2_v25_pkt = sample_v25_pkt;
    day2_v25_pkt.bar_close_ts_ms = day2_ms - 30_000;
    assert_eq!(
        risk.check_entry_allowed(
            Symbol::BtcUsdt,
            &cfg,
            day2_ms,
            Some(50),
            Some(94_000.0),
            Some(94_010.0),
            Some(&day2_v25_pkt),
        ),
        EntryRiskVerdict::Allowed
    );
    assert!(!risk.is_circuit_breaker_tripped());
}

async fn read_next_plugin_msg<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut tokio::io::Lines<R>,
    timeout_dur: Duration,
) -> PluginToHostMessage {
    let line = tokio::time::timeout(timeout_dur, reader.next_line())
        .await
        .expect("timed out waiting for plugin NDJSON line on stdout")
        .expect("stdout read error")
        .expect("unexpected EOF on plugin stdout");
    let trimmed = line.trim();
    assert!(
        trimmed.starts_with('{') && trimmed.ends_with('}'),
        "stdout polluted by non-JSON line: `{line}`"
    );
    let raw_val: Value =
        serde_json::from_str(trimmed).expect("every stdout line must be valid JSON");
    assert!(
        raw_val.get("type").is_some(),
        "every stdout line must be a typed ABI v1 message: `{line}`"
    );
    serde_json::from_value(raw_val).expect("valid PluginToHostMessage")
}

#[tokio::test]
async fn full_stdio_ndjson_abi_v1_lifecycle_init_heartbeat_intent_fill_close_reload_and_drain() {
    let tmp = TempDirGuard::new("stdio-lifecycle");
    let tail_dir = tmp.path().join("tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();

    // Seed offline 1,500-bar 1m tails for 3 OMD-72 symbols aligned to the current 5m barrier
    // so `CausalMeso5mUpdater::warmup_all_v25_barrier` runs the REAL MesoFM v2.5 + LOO xsec10
    // + MesoFM v2 Step 4 forward passes with zero external network dependency.
    let now_ms = now_epoch_ms();
    let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
    seed_offline_1m_tail_symbol(&tail_dir, "BTC", t_barrier_ms, 1_500, 92_000.0, 0.20);
    seed_offline_1m_tail_symbol(&tail_dir, "ETH", t_barrier_ms, 1_500, 3_100.0, -0.15);
    seed_offline_1m_tail_symbol(&tail_dir, "SOL", t_barrier_ms, 1_500, 185.0, -0.25);

    let init_toml = format!(
        r#"
[strategy]
name = "orion-mesomicro-v2.5"
version = "2.5.0"
policy_version = 5
track = "arm_s3_exit_v25"
directional_bias = "BOTH"
eval_interval_ms = 5000
heartbeat_interval_ms = 5000
cooldown_after_exit_sec = 5.0
max_vol_15s_bps = 60.0

[model]
verify_sha256 = true
expected_p_whipsaw_entry_max = 0.124354

[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
timeframes = ["1m", "5m"]
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
warmup_1m_bars = 10800
min_meso_active_symbols = 3
min_micro_warmup_bars = 65
tail_dir = "{}"

[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 2
max_daily_drawdown_usdt = 25.0
stale_feed_ms = 10000
max_spread_bps = 4.0
bitget_fee_tier = "VIP0_TAKER"
max_taker_fee_bps_group_a = 1.50
max_taker_fee_bps_group_b = 2.00
max_taker_fee_bps_group_c = 0.65
max_roundtrip_cost_bps = 7.50
min_edge_over_cost_bps = 0.0
kill_switch = false
"#,
        tail_dir.display()
    );

    let cfg_file = tmp.path().join("plugin.toml");
    fs::write(&cfg_file, &init_toml).unwrap();

    let mut child = Command::new(plugin_bin_path())
        .arg("--config")
        .arg(&cfg_file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn orion-mesomicro-plugin");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut stdout_lines = BufReader::new(stdout).lines();

    async fn send_host_msg(w: &mut tokio::process::ChildStdin, msg: &HostToPluginMessage) {
        let line = encode_ndjson_line(msg).unwrap();
        w.write_all(line.as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }

    // 1. Send `Init` -> must immediately receive initial `Heartbeat` with `warmup_ready == false`
    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::Init {
            strategy_id: "strat_e2e_v25".to_string(),
            workspace_id: "ws_e2e".to_string(),
            config_toml: init_toml.clone(),
            open_positions: vec![],
        },
    )
    .await;

    let first_msg = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(10)).await;
    let init_pid = match first_msg {
        PluginToHostMessage::Heartbeat {
            policy_version,
            warmup_ready,
            metrics,
            ..
        } => {
            assert_eq!(policy_version, Some(5));
            assert!(
                !warmup_ready,
                "plugin MUST NOT report warmup_ready before 65 MicroFM 1s bars & Meso barrier"
            );
            metrics["pid"].as_i64().expect("pid in heartbeat metrics")
        }
        other => panic!("expected initial Heartbeat(warmup_ready=false), got {other:?}"),
    };

    // Give the background offline Meso 10,800-bar barrier task a brief moment to complete
    tokio::time::sleep(Duration::from_millis(350)).await;

    // 2. Feed < 65 1s bars first (40 bars) -> warmup_ready must remain false and emit ZERO intents
    let cur_sec = now_epoch_ms().div_euclid(1000);
    let total_n = 180_i64;
    let base_sec = cur_sec - 170;
    let mut px_btc = 95_000.0;

    for i in 0..40_i64 {
        let sec = base_sec + i;
        let ret_bp = 0.8 * ((i as f64) * 0.2).sin();
        let o = px_btc;
        let c = o * (1.0 + ret_bp * 1e-4);
        let h = o.max(c) * 1.00002;
        let l = o.min(c) * 0.99998;
        send_host_msg(
            &mut stdin,
            &HostToPluginMessage::MarketBar {
                venue: "BITGET".to_string(),
                symbol: "BTCUSDT.P".to_string(),
                timeframe: "1m".to_string(),
                open_time_ms: sec * 1000,
                close_time_ms: sec * 1000 + 500,
                open: o,
                high: h,
                low: l,
                close: c,
                volume: 3.0,
                is_closed: true,
            },
        )
        .await;
        px_btc = c;
    }

    // 3. Stream remaining 1s bars (`40..total_n`) across BOTH disallowed `SOLUSDT.P` and whitelisted
    //    `BTCUSDT.P` following a classic swing-high -> pullback -> high-volume orderflow breakout
    //    that triggers real `MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit` (`LONG`) AFTER `Ready`!
    let mut saw_ready = false;
    let mut saw_warm_heartbeat = false;
    let mut triggered_intent: Option<(String, String, f64)> = None;

    for i in 40..total_n {
        let sec = base_sec + i;
        let (ret_bp, vol) = if i < total_n - 45 {
            (0.8 * ((i as f64) * 0.2).sin(), 3.0)
        } else if i < total_n - 25 {
            (3.0, 5.0)
        } else if i < total_n - 7 {
            (-2.5, 2.0)
        } else {
            (2.5, 280.0)
        };
        let o = px_btc;
        let mid = o * (1.0 + ret_bp * 1e-4);
        let sp = mid * 0.4e-4;
        let bid = mid - 0.5 * sp;
        let ask = mid + 0.5 * sp;
        let c = if i >= total_n - 7 { ask } else { mid };
        let h = o.max(c).max(ask);
        let l = o.min(c).min(bid);
        px_btc = c;

        // Also send identical aggressive bars for non-whitelisted `SOLUSDT.P` to prove whitelist blocks it
        send_host_msg(
            &mut stdin,
            &HostToPluginMessage::MarketBar {
                venue: "BITGET".to_string(),
                symbol: "SOLUSDT.P".to_string(),
                timeframe: "1m".to_string(),
                open_time_ms: sec * 1000,
                close_time_ms: sec * 1000 + 100,
                open: 185.0,
                high: 185.15,
                low: 184.98,
                close: 185.12,
                volume: vol,
                is_closed: true,
            },
        )
        .await;

        send_host_msg(
            &mut stdin,
            &HostToPluginMessage::MarketBar {
                venue: "BITGET".to_string(),
                symbol: "BTCUSDT.P".to_string(),
                timeframe: "1m".to_string(),
                open_time_ms: sec * 1000,
                close_time_ms: sec * 1000 + 250,
                open: o,
                high: h,
                low: l,
                close: c,
                volume: vol,
                is_closed: true,
            },
        )
        .await;

        // Drain any outbound NDJSON lines emitted so far
        while let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(12), stdout_lines.next_line()).await
        {
            let val: Value = serde_json::from_str(raw.trim()).expect("pure JSON stdout");
            // Verify zero SNIPED Arena game fields on stdout
            assert!(val.get("stacks").is_none());
            assert!(val.get("round_id").is_none());
            assert!(val.get("confidence").is_none());

            let msg: PluginToHostMessage = serde_json::from_value(val).expect("ABI v1 msg");
            match msg {
                PluginToHostMessage::Ready {
                    policy_version,
                    active_bundle_sha256,
                } => {
                    assert_eq!(policy_version, Some(5));
                    assert_eq!(
                        active_bundle_sha256.as_deref(),
                        Some(EXPECTED_MESOFM_V25_NPZ_SHA256)
                    );
                    saw_ready = true;
                }
                PluginToHostMessage::Heartbeat { warmup_ready, .. } => {
                    if warmup_ready {
                        saw_warm_heartbeat = true;
                    }
                }
                PluginToHostMessage::Intent {
                    intent_id,
                    symbol,
                    action,
                    reference_price,
                    ..
                } => {
                    assert!(
                        saw_ready,
                        "Intent MUST NEVER be emitted before Ready (`warmup_ready == true`)"
                    );
                    assert_eq!(
                        symbol, "BTCUSDT.P",
                        "only whitelisted trade_symbols may emit Intent (got {symbol})"
                    );
                    assert!(
                        matches!(action.as_str(), "LONG" | "SHORT"),
                        "expected standard open action LONG or SHORT, got {action}"
                    );
                    triggered_intent = Some((
                        intent_id.expect("intent_id present"),
                        action,
                        reference_price.expect("reference_price present"),
                    ));
                }
                PluginToHostMessage::Log { .. } => {}
                PluginToHostMessage::Drained => panic!("unexpected Drained before Drain"),
            }
        }
        if triggered_intent.is_some() {
            break;
        }
    }

    // Allow the plugin to finish evaluating the final queued breakout bar in debug builds.
    let settle_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while triggered_intent.is_none() && tokio::time::Instant::now() < settle_deadline {
        let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(200), stdout_lines.next_line()).await
        else {
            continue;
        };
        let val: Value = serde_json::from_str(raw.trim()).expect("pure JSON stdout");
        let msg: PluginToHostMessage = serde_json::from_value(val).expect("ABI v1 msg");
        match msg {
            PluginToHostMessage::Ready { .. } => saw_ready = true,
            PluginToHostMessage::Heartbeat { warmup_ready, .. } if warmup_ready => {
                saw_warm_heartbeat = true;
            }
            PluginToHostMessage::Intent {
                intent_id,
                symbol,
                action,
                reference_price,
                ..
            } => {
                assert!(saw_ready);
                assert_eq!(symbol, "BTCUSDT.P");
                assert!(matches!(action.as_str(), "LONG" | "SHORT"));
                triggered_intent = Some((
                    intent_id.expect("intent_id present"),
                    action,
                    reference_price.expect("reference_price present"),
                ));
            }
            _ => {}
        }
    }

    assert!(saw_ready, "plugin must emit Ready once 10,800-bar Meso + 65-bar Micro warmup finishes");
    assert!(saw_warm_heartbeat, "plugin must emit Heartbeat(warmup_ready=true)");
    let (intent_id, open_action, ref_px) = match triggered_intent {
        Some(t) => t,
        None => {
            // Print child stderr to diagnose exact gate state if no intent fired
            drop(stdin);
            let out = child.wait_with_output().await.unwrap();
            panic!(
                "real MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit must emit open Intent; stderr=\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    };

    // 4. Send `Fill` -> verifies single-shot `entry_px` calibration & position sync
    let fill_side = if open_action == "LONG" { "BUY" } else { "SELL" };
    let calibrated_px = ref_px + 12.75;
    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::Fill {
            intent_id: Some(intent_id),
            order_id: "ord_e2e_fill_1".to_string(),
            symbol: "BTCUSDT.P".to_string(),
            side: fill_side.to_string(),
            entry_price: calibrated_px,
            filled_qty: 0.002,
            ts_ms: now_epoch_ms(),
        },
    )
    .await;

    let mut saw_fill_calibrated = false;
    while !saw_fill_calibrated {
        match read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await {
            PluginToHostMessage::Log { message, .. } if message.contains("FILL_CALIBRATED") => {
                assert!(
                    message.contains("ord_e2e_fill_1")
                        && message.contains(&format!("entry_px={calibrated_px:.6}")),
                    "unexpected FILL_CALIBRATED payload: {message}"
                );
                saw_fill_calibrated = true;
            }
            _ => {}
        }
    }

    // 5. Send `PositionClosed` (UI manual close / SL) -> immediately zeros position (no ghost pos!)
    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::PositionClosed {
            symbol: "BTCUSDT.P".to_string(),
            reason: "ui_manual_close".to_string(),
            exit_price: Some(calibrated_px + 25.0),
            ts_ms: now_epoch_ms(),
        },
    )
    .await;

    let mut saw_pos_closed = false;
    while !saw_pos_closed {
        match read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await {
            PluginToHostMessage::Log { message, .. } if message.contains("POSITION_CLOSED") => {
                assert!(
                    message.contains("cleared=true") && message.contains("open_count=0"),
                    "PositionClosed must zero local open_count: {message}"
                );
                saw_pos_closed = true;
            }
            _ => {}
        }
    }

    // 5b. Anti-ghost-position proof: send a -200 bps flash-crash tick right after `PositionClosed`.
    //     If any ghost `v5_stepper` or `TrackedPosition` remained, `V25_SAFETY_SL` would emit a spurious `CLOSE`.
    let crash_px = calibrated_px * 0.98;
    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::MarketTick {
            venue: "BITGET".to_string(),
            symbol: "BTCUSDT.P".to_string(),
            ts_ms: (base_sec + total_n + 2) * 1000,
            last: crash_px,
            bid: crash_px - 2.0,
            ask: crash_px + 2.0,
        },
    )
    .await;
    if let Ok(Ok(Some(extra_line))) =
        tokio::time::timeout(Duration::from_millis(80), stdout_lines.next_line()).await
    {
        let extra_msg: PluginToHostMessage = serde_json::from_str(extra_line.trim()).unwrap();
        assert!(
            !matches!(extra_msg, PluginToHostMessage::Intent { .. }),
            "must NOT emit any ghost Intent after PositionClosed, got {extra_msg:?}"
        );
    }

    // 6. Send `ReloadConfig` -> hot-reloads whitelist + kill_switch in-place (same PID!)
    let reloaded_toml = init_toml
        .replace(
            "trade_symbols = [\"BTCUSDT.P\"]",
            "trade_symbols = [\"BTCUSDT.P\", \"ETHUSDT.P\"]",
        )
        .replace("kill_switch = false", "kill_switch = true");

    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::ReloadConfig {
            config_toml: reloaded_toml,
        },
    )
    .await;

    let mut saw_reload_hb = false;
    while !saw_reload_hb {
        if let PluginToHostMessage::Heartbeat {
            warmup_ready,
            metrics,
            ..
        } = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await
        {
            if metrics["config_generation"].as_u64() == Some(2) {
                assert!(warmup_ready, "hot reload must preserve warmup_ready");
                assert_eq!(
                    metrics["pid"].as_i64(),
                    Some(init_pid),
                    "PID must not change on ReloadConfig"
                );
                assert_eq!(metrics["trade_whitelist_count"].as_u64(), Some(2));
                assert_eq!(metrics["open_positions_count"].as_u64(), Some(0));
                assert_eq!(metrics["risk_kill_switch"].as_bool(), Some(true));
                saw_reload_hb = true;
            }
        }
    }

    // 7. Send `Drain` -> flat portfolio immediately emits `Drained` and exits with code 0
    send_host_msg(
        &mut stdin,
        &HostToPluginMessage::Drain {
            reason: "e2e_lifecycle_complete".to_string(),
        },
    )
    .await;

    let mut saw_drained = false;
    while !saw_drained {
        if matches!(
            read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await,
            PluginToHostMessage::Drained
        ) {
            saw_drained = true;
        }
    }

    let exit_status = tokio::time::timeout(Duration::from_secs(4), child.wait())
        .await
        .expect("plugin must exit promptly after Drained")
        .expect("wait status");
    assert!(
        exit_status.success(),
        "plugin must exit cleanly with code 0 on Drain, got {exit_status:?}"
    );
}

#[tokio::test]
async fn drain_with_open_position_waits_until_position_closed_before_emitting_drained() {
    let tmp = TempDirGuard::new("drain-open-pos");
    let tail_dir = tmp.path().join("tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();
    let now_ms = now_epoch_ms();
    let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
    seed_offline_1m_tail_symbol(&tail_dir, "BTC", t_barrier_ms, 800, 94_000.0, 0.5);

    let cfg_toml = format!(
        r#"
[strategy]
policy_version = 5
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_meso_active_symbols = 1
tail_dir = "{}"
[risk]
"#,
        tail_dir.display()
    );

    let mut child = Command::new(plugin_bin_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn plugin");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout_lines = BufReader::new(child.stdout.take().unwrap()).lines();

    // Init with 1 inherited open position (tests `state_handoff`!)
    let init_line = encode_ndjson_line(&HostToPluginMessage::Init {
        strategy_id: "strat_drain".to_string(),
        workspace_id: "ws_drain".to_string(),
        config_toml: cfg_toml,
        open_positions: vec![PluginPositionSnapshot {
            symbol: "BTCUSDT.P".to_string(),
            side: "LONG".to_string(),
            qty: 0.001,
            entry_price: 94_000.0,
            opened_at_ms: now_ms - 10_000,
        }],
    })
    .unwrap();
    stdin.write_all(init_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let hb = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(10)).await;
    match hb {
        PluginToHostMessage::Heartbeat { metrics, .. } => {
            assert_eq!(metrics["open_positions_count"].as_u64(), Some(1));
        }
        other => panic!("expected Heartbeat, got {other:?}"),
    }

    // Send `Drain` while position is open -> must log DRAINING and stay alive (NOT emit Drained yet!)
    let drain_line = encode_ndjson_line(&HostToPluginMessage::Drain {
        reason: "hot_swap_cutover".to_string(),
    })
    .unwrap();
    stdin.write_all(drain_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let log_msg = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await;
    match log_msg {
        PluginToHostMessage::Log { message, .. } => {
            assert!(message.contains("DRAINING") && message.contains("open_positions=1"));
        }
        other => panic!("expected DRAINING log, got {other:?}"),
    }

    // Confirm process has NOT emitted Drained while position is open
    assert!(
        tokio::time::timeout(Duration::from_millis(150), stdout_lines.next_line())
            .await
            .is_err(),
        "plugin must wait for open position to close before emitting Drained"
    );

    // Push an adverse tick (-90 bps below 94,000 entry, above 50x MMR liquidation -158 bps) while draining ->
    // 12-step `UnifiedV25PositionStepper` MUST emit a protective `CLOSE` Intent (`V25_SAFETY_SL`)!
    let sl_tick = encode_ndjson_line(&HostToPluginMessage::MarketTick {
        venue: "BITGET".to_string(),
        symbol: "BTCUSDT.P".to_string(),
        ts_ms: now_epoch_ms() + 2_000,
        last: 93_150.0,
        bid: 93_148.0,
        ask: 93_152.0,
    })
    .unwrap();
    stdin.write_all(sl_tick.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let mut saw_protective_close = false;
    for _ in 0..5 {
        if let PluginToHostMessage::Intent {
            symbol,
            action,
            reason,
            ..
        } = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await
        {
            assert_eq!(symbol, "BTCUSDT.P");
            assert_eq!(action, "CLOSE");
            assert!(
                reason.as_deref().unwrap_or("").contains("V25_SAFETY_SL"),
                "expected V25_SAFETY_SL close reason from 12-step stepper, got {reason:?}"
            );
            saw_protective_close = true;
            break;
        }
    }
    assert!(
        saw_protective_close,
        "UnifiedV25PositionStepper must still emit protective CLOSE during Drain"
    );

    // Now confirm position closed -> plugin must immediately emit `Drained` and exit 0
    let close_line = encode_ndjson_line(&HostToPluginMessage::PositionClosed {
        symbol: "BTCUSDT.P".to_string(),
        reason: "position_closed".to_string(),
        exit_price: Some(94_120.0),
        ts_ms: now_epoch_ms(),
    })
    .unwrap();
    stdin.write_all(close_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let mut saw_drained = false;
    for _ in 0..4 {
        if matches!(
            read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await,
            PluginToHostMessage::Drained
        ) {
            saw_drained = true;
            break;
        }
    }
    assert!(saw_drained, "must emit Drained once open position closes");
    let status = tokio::time::timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success());
}

#[tokio::test]
async fn sparse_bitget_ws_trade_cadence_reaches_warmup_ready() {
    let tmp = TempDirGuard::new("sparse-micro-warmup");
    let tail_dir = tmp.path().join("tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();

    let now_ms = now_epoch_ms();
    let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
    seed_offline_1m_tail_symbol(&tail_dir, "BTC", t_barrier_ms, 1_500, 92_000.0, 0.10);
    seed_offline_1m_tail_symbol(&tail_dir, "ETH", t_barrier_ms, 1_500, 3_100.0, -0.05);
    seed_offline_1m_tail_symbol(&tail_dir, "SOL", t_barrier_ms, 1_500, 185.0, 0.02);

    let cfg_toml = format!(
        r#"
[strategy]
name = "orion-mesomicro-v2.5"
version = "2.5.0"
policy_version = 5
track = "arm_s3_exit_v25"
directional_bias = "BOTH"
eval_interval_ms = 100
heartbeat_interval_ms = 150

[model]
verify_sha256 = true
expected_p_whipsaw_entry_max = 0.124354

[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
timeframes = ["1m", "5m"]
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
warmup_1m_bars = 10800
min_meso_active_symbols = 3
min_micro_warmup_bars = 65
tail_dir = "{}"

[risk]
default_order_notional_usdt = 100.0
max_position_notional_usdt = 250.0
max_total_notional_usdt = 500.0
max_open_positions = 2
max_daily_drawdown_usdt = 25.0
stale_feed_ms = 5000
max_spread_bps = 4.0
bitget_fee_tier = "PRO6_MM_TIER1"
max_taker_fee_bps_group_a = 1.50
max_taker_fee_bps_group_b = 2.00
max_taker_fee_bps_group_c = 0.65
max_roundtrip_cost_bps = 7.50
min_edge_over_cost_bps = 1.00
kill_switch = true
"#,
        tail_dir.display()
    );

    let mut child = Command::new(plugin_bin_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn orion-mesomicro-plugin");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut stdout_lines = BufReader::new(stdout).lines();

    let init_line = encode_ndjson_line(&HostToPluginMessage::Init {
        strategy_id: "strat_sparse_warmup".to_string(),
        workspace_id: "ws_e2e".to_string(),
        config_toml: cfg_toml,
        open_positions: vec![],
    })
    .unwrap();
    stdin.write_all(init_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let _ = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(10)).await;
    tokio::time::sleep(Duration::from_millis(350)).await;

    // Simulate realistic Bitget WS ~2.5s trade batches over 70s (~24 active 1s buckets out of 65).
    let cur_sec = now_epoch_ms().div_euclid(1000);
    for step in 0..24_i64 {
        let sec = cur_sec - 69 + step * 3;
        let px = 92_000.0 + (step as f64) * 0.5;
        let line = encode_ndjson_line(&HostToPluginMessage::MarketTick {
            venue: "BITGET".to_string(),
            symbol: "BTCUSDT.P".to_string(),
            ts_ms: sec * 1000,
            last: px,
            bid: px - 0.5,
            ask: px + 0.5,
        })
        .unwrap();
        stdin.write_all(line.as_bytes()).await.unwrap();
    }
    stdin.flush().await.unwrap();

    let mut saw_ready = false;
    let mut saw_warm_hb = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline && !(saw_ready && saw_warm_hb) {
        if let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(500), stdout_lines.next_line()).await
        {
            if let Ok(msg) = serde_json::from_str::<PluginToHostMessage>(&raw) {
                match msg {
                    PluginToHostMessage::Ready { .. } => saw_ready = true,
                    PluginToHostMessage::Heartbeat {
                        warmup_ready,
                        metrics,
                        ..
                    } if warmup_ready => {
                        assert_eq!(metrics["risk_kill_switch"], serde_json::json!(true));
                        assert!(metrics["micro_ready_trade_symbols"].as_u64().unwrap_or(0) >= 1);
                        saw_warm_hb = true;
                    }
                    PluginToHostMessage::Intent { .. } => {
                        panic!("kill_switch=true must never emit Intent");
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(saw_ready, "sparse ~3s trade cadence over 65s must emit Ready");
    assert!(saw_warm_hb, "sparse ~3s trade cadence must emit Heartbeat(warmup_ready=true)");

    let shutdown = encode_ndjson_line(&HostToPluginMessage::Shutdown).unwrap();
    let _ = stdin.write_all(shutdown.as_bytes()).await;
    let _ = stdin.flush().await;
    let status = tokio::time::timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success());
}

#[test]
fn external_array_universe_omd72_json_and_pepe_1000x_fallback_contract() {
    // 1. Embedded ShadowBundle defaults PEPE -> 1000PEPEUSDT (no external JSON file)
    let emb = load_verified_bundles(None).expect("embedded bundle");
    let pepe_emb = emb
        .shadow_bundle
        .universe_meta_72
        .get("PEPE")
        .expect("PEPE in embedded universe_meta_72");
    assert_eq!(pepe_emb.binance_symbol, "1000PEPEUSDT");
    assert_eq!(pepe_emb.bitget_symbol, "PEPEUSDT");

    // 2. External `universe_omd72.json` with `"symbols": [ ... ]` JSON Array
    let tmp = TempDirGuard::new("array-u72-json");
    let src = frozen_assets_src_dir();
    let npz_dst = tmp.path().join("shadow_v2_models_frozen.npz");
    fs::write(&npz_dst, fs::read(src.join("shadow_v2_models_frozen.npz")).unwrap()).unwrap();

    let u72_arr_path = tmp.path().join("universe_omd72.json");
    let arr_doc = serde_json::json!({
        "generated_utc": "2026-12-28T08:40:25Z",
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
            },
            {
                "index": 25,
                "symbol": "NVDA",
                "group": "C",
                "bitget_taker_fee_bps_per_side": 0.65,
                "bitget_taker_fee_bps_roundtrip": 1.30,
                "bitget": { "symbol": "NVDAUSDT" },
                "binance": { "symbol": "NVDAUSDT" }
            }
        ]
    });
    fs::write(&u72_arr_path, serde_json::to_string_pretty(&arr_doc).unwrap()).unwrap();

    let loaded = load_shadow_bundle(&npz_dst, None, Some(&u72_arr_path))
        .expect("load ShadowBundle with array universe_omd72.json");
    assert_eq!(loaded.universe_meta_72.len(), 72);
    assert_eq!(loaded.universe_meta_72["PEPE"].binance_symbol, "1000PEPEUSDT");
    assert_eq!(loaded.universe_meta_72["PEPE"].bitget_symbol, "PEPEUSDT");
    assert_eq!(loaded.universe_meta_72["NVDA"].group, "C");
    assert!((loaded.universe_meta_72["NVDA"].bitget_taker_fee_bps_roundtrip - 1.30).abs() < 1e-12);

    // 3. Bitget 1m fallback 1000x scaling parity & Binance dynamic limit
    let mult = bitget_fallback_contract_multiplier(
        &loaded.universe_meta_72["PEPE"].binance_symbol,
        &loaded.universe_meta_72["PEPE"].bitget_symbol,
    );
    assert_eq!(mult, 1000.0);

    let t0 = 1_798_800_000_000_i64;
    let body = serde_json::json!({
        "code": "00000",
        "data": [[
            t0.to_string(),
            "0.00000385",
            "0.00000395",
            "0.00000380",
            "0.00000392",
            "1500000000",
            "5850.00"
        ]]
    });
    let mut raw = Raw1mCandles::default();
    append_bitget_1m_fallback_page(&body, t0, t0 + ONE_MIN_MS, mult, &mut raw).unwrap();
    assert_eq!(raw.len(), 1);
    assert!((raw.open[0] - 0.00385).abs() < 1e-12);
    assert!((raw.high[0] - 0.00395).abs() < 1e-12);
    assert!((raw.low[0] - 0.00380).abs() < 1e-12);
    assert!((raw.close[0] - 0.00392).abs() < 1e-12);
    assert!((raw.volume[0] - 1_500_000.0).abs() < 1e-9);
    assert!((raw.quote_volume.as_ref().unwrap()[0] - 5850.00).abs() < 1e-9);

    assert_eq!(compute_binance_klines_limit(t0, t0 + 4 * ONE_MIN_MS), 10);
    assert_eq!(binance_klines_request_weight(10), 1);
    assert_eq!(binance_klines_request_weight(99), 1);
    assert_eq!(binance_klines_request_weight(100), 2);
    assert_eq!(binance_klines_request_weight(499), 2);
    assert_eq!(binance_klines_request_weight(500), 5);
    assert_eq!(binance_klines_request_weight(1000), 5);
    assert_eq!(binance_klines_request_weight(1001), 10);
    assert_eq!(binance_klines_request_weight(1500), 10);
    assert_eq!(
        bitget_fallback_contract_multiplier("1000000MOGUSDT", "MOGUSDT"),
        1_000_000.0
    );
    assert_eq!(
        bitget_fallback_contract_multiplier("1MBABYDOGEUSDT", "BABYDOGEUSDT"),
        1_000_000.0
    );
    assert!((MESO_PUBLIC_RATE_LIMIT_PER_SEC - 24.0).abs() < 1e-12);
    assert_eq!(MESO_FETCH_CONCURRENCY, 12);

    // 4. Explicit non-existent `universe_omd72_path` MUST fail closed (`P2-7`)
    let missing_u72 = tmp.path().join("does_not_exist_omd72.json");
    let missing_err = load_shadow_bundle(&npz_dst, None, Some(&missing_u72))
        .expect_err("explicit missing universe_omd72_path must return Err");
    assert!(
        missing_err.contains("Missing explicit universe_omd72 json:"),
        "unexpected missing universe error: {missing_err}"
    );

    // 5. Top-level object without `"symbols"` ignores metadata keys (`version`, `generated_utc`)
    let top_obj = serde_json::json!({
        "version": "1.0",
        "generated_utc": "2027-01-02T00:00:00Z",
        "summary": { "count": 72 },
        "BTC": { "group": "A", "binance": { "symbol": "BTCUSDT" } },
        "PEPE": { "group": "A" }
    });
    let parsed_top = parse_universe_omd72_json(&top_obj);
    assert_eq!(parsed_top.len(), 2);
    assert!(!parsed_top.contains_key("VERSION"));
    assert!(!parsed_top.contains_key("SUMMARY"));
    assert_eq!(parsed_top["PEPE"].binance_symbol, "1000PEPEUSDT");
}

#[tokio::test]
async fn e2e_stdio_same_meso_packet_reentry_guard_blocks_churn_after_cooldown() {
    let tmp = TempDirGuard::new("stdio-same-meso-reentry");
    let tail_dir = tmp.path().join("tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();

    let now_ms = now_epoch_ms();
    let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
    seed_offline_1m_tail_symbol(&tail_dir, "BTC", t_barrier_ms, 1_500, 92_000.0, 0.20);
    seed_offline_1m_tail_symbol(&tail_dir, "ETH", t_barrier_ms, 1_500, 3_100.0, -0.15);
    seed_offline_1m_tail_symbol(&tail_dir, "SOL", t_barrier_ms, 1_500, 185.0, -0.25);

    let cfg_toml = format!(
        r#"
[strategy]
policy_version = 5
directional_bias = "BOTH"
eval_interval_ms = 5000
heartbeat_interval_ms = 5000
cooldown_after_exit_sec = 1.0
max_vol_15s_bps = 60.0
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["BTCUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_meso_active_symbols = 3
min_micro_warmup_bars = 65
tail_dir = "{}"
[risk]
min_edge_over_cost_bps = 0.0
"#,
        tail_dir.display()
    );

    let mut child = Command::new(plugin_bin_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn plugin");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout_lines = BufReader::new(child.stdout.take().unwrap()).lines();

    let init_line = encode_ndjson_line(&HostToPluginMessage::Init {
        strategy_id: "strat_reentry_e2e".to_string(),
        workspace_id: "ws_e2e".to_string(),
        config_toml: cfg_toml,
        open_positions: vec![],
    })
    .unwrap();
    stdin.write_all(init_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();
    let _ = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(10)).await;
    tokio::time::sleep(Duration::from_millis(350)).await;

    let cur_sec = now_epoch_ms().div_euclid(1000);
    let total_n = 180_i64;
    let base_sec = cur_sec - 170;
    let mut px_btc = 95_000.0;
    let mut first_intent: Option<(String, String, f64, i64)> = None;

    for i in 0..total_n {
        let sec = base_sec + i;
        let (ret_bp, vol) = if i < total_n - 45 {
            (0.8 * ((i as f64) * 0.2).sin(), 3.0)
        } else if i < total_n - 25 {
            (3.0, 5.0)
        } else if i < total_n - 7 {
            (-2.5, 2.0)
        } else {
            (2.5, 280.0)
        };
        let o = px_btc;
        let mid = o * (1.0 + ret_bp * 1e-4);
        let sp = mid * 0.4e-4;
        let bid = mid - 0.5 * sp;
        let ask = mid + 0.5 * sp;
        let c = if i >= total_n - 7 { ask } else { mid };
        let h = o.max(c).max(ask);
        let l = o.min(c).min(bid);
        px_btc = c;

        let bar_line = encode_ndjson_line(&HostToPluginMessage::MarketBar {
            venue: "BITGET".to_string(),
            symbol: "BTCUSDT.P".to_string(),
            timeframe: "1m".to_string(),
            open_time_ms: sec * 1000,
            close_time_ms: sec * 1000 + 250,
            open: o,
            high: h,
            low: l,
            close: c,
            volume: vol,
            is_closed: true,
        })
        .unwrap();
        stdin.write_all(bar_line.as_bytes()).await.unwrap();
        stdin.flush().await.unwrap();

        while let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(12), stdout_lines.next_line()).await
        {
            if let Ok(PluginToHostMessage::Intent {
                intent_id,
                action,
                reference_price,
                ..
            }) = serde_json::from_str::<PluginToHostMessage>(raw.trim())
            {
                first_intent = Some((
                    intent_id.unwrap(),
                    action,
                    reference_price.unwrap(),
                    sec,
                ));
            }
        }
        if first_intent.is_some() {
            break;
        }
    }

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while first_intent.is_none() && tokio::time::Instant::now() < deadline {
        if let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(150), stdout_lines.next_line()).await
        {
            if let Ok(PluginToHostMessage::Intent {
                intent_id,
                action,
                reference_price,
                ..
            }) = serde_json::from_str::<PluginToHostMessage>(raw.trim())
            {
                first_intent = Some((
                    intent_id.unwrap(),
                    action,
                    reference_price.unwrap(),
                    base_sec + total_n,
                ));
            }
        }
    }
    let (intent_id, open_action, ref_px, entry_sec) =
        first_intent.expect("initial entry intent must fire");
    let fill_side = if open_action == "LONG" { "BUY" } else { "SELL" };

    // Confirm Fill, then immediately close via PositionClosed at `entry_sec + 1`
    let fill_line = encode_ndjson_line(&HostToPluginMessage::Fill {
        intent_id: Some(intent_id),
        order_id: "ord_reentry_1".to_string(),
        symbol: "BTCUSDT.P".to_string(),
        side: fill_side.to_string(),
        entry_price: ref_px,
        filled_qty: 0.002,
        ts_ms: entry_sec * 1000,
    })
    .unwrap();
    let close_line = encode_ndjson_line(&HostToPluginMessage::PositionClosed {
        symbol: "BTCUSDT.P".to_string(),
        reason: "tp_exit".to_string(),
        exit_price: Some(ref_px + 20.0),
        ts_ms: (entry_sec + 1) * 1000,
    })
    .unwrap();
    stdin.write_all(fill_line.as_bytes()).await.unwrap();
    stdin.write_all(close_line.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    // Wait until POSITION_CLOSED log arrives AND > 1.0s wall-clock cooldown elapses
    let mut saw_closed = false;
    while !saw_closed {
        if let PluginToHostMessage::Log { message, .. } =
            read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(4)).await
        {
            if message.contains("POSITION_CLOSED") {
                saw_closed = true;
            }
        }
    }
    tokio::time::sleep(Duration::from_millis(1150)).await;

    // Push 12 more aggressive breakout bars well past `cooldown_after_exit_sec = 1.0s` while still
    // on the SAME 5m `t_barrier_ms` MesoV25Packet -> ZERO re-entry intents may be emitted!
    for step in 2..14_i64 {
        let sec = entry_sec.max(now_epoch_ms().div_euclid(1000)) + step;
        let o = px_btc;
        let mid = o * (1.0 + 2.5 * 1e-4);
        let sp = mid * 0.4e-4;
        let bid = mid - 0.5 * sp;
        let ask = mid + 0.5 * sp;
        px_btc = ask;
        let bar_line = encode_ndjson_line(&HostToPluginMessage::MarketBar {
            venue: "BITGET".to_string(),
            symbol: "BTCUSDT.P".to_string(),
            timeframe: "1m".to_string(),
            open_time_ms: sec * 1000,
            close_time_ms: sec * 1000 + 250,
            open: o,
            high: ask,
            low: o.min(bid),
            close: ask,
            volume: 320.0,
            is_closed: true,
        })
        .unwrap();
        stdin.write_all(bar_line.as_bytes()).await.unwrap();
    }
    stdin.flush().await.unwrap();

    while let Ok(Ok(Some(raw))) =
        tokio::time::timeout(Duration::from_millis(250), stdout_lines.next_line()).await
    {
        let msg: PluginToHostMessage = serde_json::from_str(raw.trim()).unwrap();
        assert!(
            !matches!(msg, PluginToHostMessage::Intent { .. }),
            "SAME_MESO_PACKET_REENTRY guard must block re-entry on identical 5m packet, got {msg:?}"
        );
    }

    let shutdown = encode_ndjson_line(&HostToPluginMessage::Shutdown).unwrap();
    let _ = stdin.write_all(shutdown.as_bytes()).await;
    let _ = stdin.flush().await;
    let status = tokio::time::timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success());
}

#[tokio::test]
async fn e2e_multi_symbol_market_bar_does_not_bypass_v_score_ranking_on_eval_interval() {
    let tmp = TempDirGuard::new("multi-sym-vscore-e2e");
    let tail_dir = tmp.path().join("tail_omd72");
    fs::create_dir_all(&tail_dir).unwrap();

    // Seed ETH (whitelist index 0, drift 0.10) and SOL (whitelist index 2, drift 0.20, proven higher
    // Meso z_edge & Ridge `v_score`), with BTC (-0.25) providing negative LOO anchor so BOTH ETH and
    // SOL pass `Arm_S3_Exit` LONG while SOL (`idx=2`, pushed last!) strictly outranks ETH (`idx=0`, pushed first!).
    let now_ms = now_epoch_ms();
    let t_barrier_ms = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
    seed_offline_1m_tail_symbol(&tail_dir, "ETH", t_barrier_ms, 1_500, 3_100.0, 0.10);
    seed_offline_1m_tail_symbol(&tail_dir, "BTC", t_barrier_ms, 1_500, 92_000.0, -0.25);
    seed_offline_1m_tail_symbol(&tail_dir, "SOL", t_barrier_ms, 1_500, 185.0, 0.20);

    // Keep `eval_interval_ms = 5_000` during bar ingestion to prove `MarketBar` alone emits
    // ZERO flat open intents when `trade_symbols.len() > 1`, then `ReloadConfig(eval_interval_ms=100)`
    // triggers `evaluate_all_symbols()` to pick the single `v_score` winner!
    let init_toml = format!(
        r#"
[strategy]
policy_version = 5
directional_bias = "BOTH"
eval_interval_ms = 5000
heartbeat_interval_ms = 5000
max_vol_15s_bps = 60.0
[model]
[feed]
provider = "terminal_host"
venue = "BITGET"
market = "PERP"
observe_universe = "OMD-72"
trade_symbols = ["ETHUSDT.P", "BTCUSDT.P", "SOLUSDT.P"]
ws_enabled = false
meso_fetch_network = false
min_meso_active_symbols = 3
min_micro_warmup_bars = 65
tail_dir = "{}"
[risk]
max_open_positions = 1
min_edge_over_cost_bps = 0.0
"#,
        tail_dir.display()
    );

    let mut child = Command::new(plugin_bin_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn plugin");
    let mut host_wr = child.stdin.take().unwrap();
    let mut stdout_lines = BufReader::new(child.stdout.take().unwrap()).lines();

    let init_line = encode_ndjson_line(&HostToPluginMessage::Init {
        strategy_id: "strat_multisym_e2e".to_string(),
        workspace_id: "ws_e2e".to_string(),
        config_toml: init_toml.clone(),
        open_positions: vec![],
    })
    .unwrap();
    host_wr.write_all(init_line.as_bytes()).await.unwrap();
    host_wr.flush().await.unwrap();
    let _ = read_next_plugin_msg(&mut stdout_lines, Duration::from_secs(10)).await;
    tokio::time::sleep(Duration::from_millis(450)).await;

    let cur_sec = now_epoch_ms().div_euclid(1000) + 5;
    let total_n = 180_i64;
    let start_sec = cur_sec - total_n + 1;
    let mut pxs = [3_100.0_f64, 92_000.0_f64, 185.0_f64];
    let syms = ["ETHUSDT.P", "BTCUSDT.P", "SOLUSDT.P"];

    for i in 0..total_n {
        let sec = start_sec + i;
        let (ret_bp, vol) = if i < total_n - 45 {
            (0.8 * ((i as f64) * 0.2).sin(), 3.0)
        } else if i < total_n - 25 {
            (3.0, 5.0)
        } else if i < total_n - 7 {
            (-2.5, 2.0)
        } else {
            (2.5, 280.0)
        };
        for idx in 0..3 {
            let o = pxs[idx];
            let mid = o * (1.0 + ret_bp * 1e-4);
            let sp = mid * 0.4e-4;
            let bid = mid - 0.5 * sp;
            let ask = mid + 0.5 * sp;
            let c = if i >= total_n - 7 { ask } else { mid };
            pxs[idx] = c;
            let line = encode_ndjson_line(&HostToPluginMessage::MarketBar {
                venue: "BITGET".to_string(),
                symbol: syms[idx].to_string(),
                timeframe: "1m".to_string(),
                open_time_ms: sec * 1000,
                close_time_ms: sec * 1000 + 200,
                open: o,
                high: o.max(c).max(ask),
                low: o.min(c).min(bid),
                close: c,
                volume: vol,
                is_closed: true,
            })
            .unwrap();
            host_wr.write_all(line.as_bytes()).await.unwrap();
        }
    }
    host_wr.flush().await.unwrap();

    // Drain outbound messages for 150ms while `eval_interval_ms = 60_000`:
    // `Ready` MUST arrive, and ZERO `Intent` messages may be emitted by `MarketBar` directly!
    let mut saw_ready = false;
    while let Ok(Ok(Some(raw))) =
        tokio::time::timeout(Duration::from_millis(150), stdout_lines.next_line()).await
    {
        let msg: PluginToHostMessage = serde_json::from_str(raw.trim()).unwrap();
        match msg {
            PluginToHostMessage::Ready { .. } => saw_ready = true,
            PluginToHostMessage::Intent { .. } => {
                panic!("MarketBar must NOT emit flat entry directly when trade_whitelist.len() > 1: {msg:?}");
            }
            _ => {}
        }
    }
    assert!(saw_ready, "plugin must transition to Ready");

    // Hot-reload `eval_interval_ms = 100` so `eval_interval.tick()` runs `evaluate_all_symbols()`!
    let fast_eval_toml = init_toml.replace("eval_interval_ms = 5000", "eval_interval_ms = 100");
    let reload_line = encode_ndjson_line(&HostToPluginMessage::ReloadConfig {
        config_toml: fast_eval_toml,
    })
    .unwrap();
    host_wr.write_all(reload_line.as_bytes()).await.unwrap();
    host_wr.flush().await.unwrap();

    let mut winner: Option<String> = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        let Ok(Ok(Some(raw))) =
            tokio::time::timeout(Duration::from_millis(200), stdout_lines.next_line()).await
        else {
            continue;
        };
        let msg: PluginToHostMessage = serde_json::from_str(raw.trim()).unwrap();
        if let PluginToHostMessage::Intent { symbol, action, .. } = msg {
            assert_eq!(action, "LONG");
            assert!(
                winner.is_none(),
                "max_open_positions=1 must emit strictly 1 winner, got second intent on {symbol}"
            );
            winner = Some(symbol);
            break;
        }
    }
    let winning_sym = winner.expect("evaluate_all_symbols must emit 1 winning Intent");
    assert_eq!(
        winning_sym, "SOLUSDT.P",
        "SOLUSDT.P (idx=2, higher v_score) must beat first-pushed ETHUSDT.P (idx=0)"
    );

    let shutdown = encode_ndjson_line(&HostToPluginMessage::Shutdown).unwrap();
    host_wr.write_all(shutdown.as_bytes()).await.unwrap();
    host_wr.flush().await.unwrap();
    let status = tokio::time::timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success());
}
