//! Pure-Rust native OMD-72 dual-track SNIPED Arena live player binary (`sniped-mesomicro`).

use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::time::Instant;

use sniped_mesomicro::ledger::LiveTradeDB;
use sniped_mesomicro::meso_updater::CausalMeso5mUpdater;
use sniped_mesomicro::models::load_shadow_bundle;
use sniped_mesomicro::runtime::{
    build_symbol_ws_url, ms_to_utc_iso, read_proc_rss_mb_async, resolve_player_credentials,
    resolve_policy_version, resolve_v25_artifact_paths, utc_now_iso, MesoMicroV2PlayerRuntime,
    SymbolArenaSession,
};
use sniped_mesomicro::strategy::{
    GroupAConcurrencyCoordinator, MesoMicroV2Strategy, MesoStateStore,
};
use sniped_mesomicro::universe::{
    parse_symbols_arg, partition_symbol_shards, CLIENT_POLICY_VERSION_V5, RUNTIME_ENGINE_NAME,
    SYMBOL_SESSION_SHARD_SIZE,
};
use sniped_mesomicro::v25::{load_v25_bundle, P_WHIPSAW_ENTRY_MAX};
use tracing_subscriber::EnvFilter;

#[derive(Debug)]
struct CliArgs {
    symbols: String,
    env_file: PathBuf,
    ws_url: Option<String>,
    policy_version: Option<u32>,
    models_npz: PathBuf,
    manifest_json: PathBuf,
    universe_json: Option<PathBuf>,
    meso_v25_npz: Option<PathBuf>,
    coupling_v25_npz: Option<PathBuf>,
    coupling_v25_manifest: Option<PathBuf>,
    whipsaw_calibration_json: Option<PathBuf>,
    seed_1m_npz: PathBuf,
    tail_dir: PathBuf,
    db_path: PathBuf,
    heartbeat_path: PathBuf,
    heartbeat_interval_sec: f64,
    min_warmup_bars: usize,
    reconnect_base_sec: f64,
    reconnect_max_sec: f64,
    action_cooldown_sec: f64,
    max_runtime_sec: Option<f64>,
    dry_run: bool,
    dry_run_meso_offline: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            symbols: "ALL".to_string(),
            env_file: PathBuf::from(".env"),
            ws_url: None,
            policy_version: None,
            models_npz: PathBuf::from("shadow_v2_models_frozen.npz"),
            manifest_json: PathBuf::from("shadow_v2_bundle_manifest.json"),
            universe_json: None,
            meso_v25_npz: None,
            coupling_v25_npz: None,
            coupling_v25_manifest: None,
            whipsaw_calibration_json: None,
            seed_1m_npz: PathBuf::from("meso_1m_seed_omd72_10800.npz"),
            tail_dir: PathBuf::from("meso_1m_tail_omd72"),
            db_path: PathBuf::from("live_trades.sqlite"),
            heartbeat_path: PathBuf::from("heartbeat.json"),
            heartbeat_interval_sec: 15.0,
            min_warmup_bars: 65,
            reconnect_base_sec: 1.5,
            reconnect_max_sec: 30.0,
            action_cooldown_sec: 0.25,
            max_runtime_sec: None,
            dry_run: false,
            dry_run_meso_offline: false,
        }
    }
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {name}"))
        };
        match flag {
            "--symbols" => cfg.symbols = next_val(&mut i, flag)?,
            "--env-file" => cfg.env_file = PathBuf::from(next_val(&mut i, flag)?),
            "--ws-url" => cfg.ws_url = Some(next_val(&mut i, flag)?),
            "--policy-version" => {
                cfg.policy_version = Some(
                    next_val(&mut i, flag)?
                        .parse::<u32>()
                        .map_err(|e| format!("Invalid {flag}: {e}"))?,
                );
            }
            "--models-npz" => cfg.models_npz = PathBuf::from(next_val(&mut i, flag)?),
            "--manifest-json" => cfg.manifest_json = PathBuf::from(next_val(&mut i, flag)?),
            "--universe-json" => cfg.universe_json = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--meso-v25-npz" => cfg.meso_v25_npz = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--coupling-v25-npz" => {
                cfg.coupling_v25_npz = Some(PathBuf::from(next_val(&mut i, flag)?));
            }
            "--coupling-v25-manifest" => {
                cfg.coupling_v25_manifest = Some(PathBuf::from(next_val(&mut i, flag)?));
            }
            "--whipsaw-calibration-json" => {
                cfg.whipsaw_calibration_json = Some(PathBuf::from(next_val(&mut i, flag)?));
            }
            "--seed-1m-npz" => cfg.seed_1m_npz = PathBuf::from(next_val(&mut i, flag)?),
            "--tail-dir" => cfg.tail_dir = PathBuf::from(next_val(&mut i, flag)?),
            "--db-path" => cfg.db_path = PathBuf::from(next_val(&mut i, flag)?),
            "--heartbeat-path" => cfg.heartbeat_path = PathBuf::from(next_val(&mut i, flag)?),
            "--heartbeat-interval-sec" => {
                cfg.heartbeat_interval_sec = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid {flag}: {e}"))?;
            }
            "--min-warmup-bars" => {
                cfg.min_warmup_bars = next_val(&mut i, flag)?
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid {flag}: {e}"))?;
            }
            "--reconnect-base-sec" => {
                cfg.reconnect_base_sec = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid {flag}: {e}"))?;
            }
            "--reconnect-max-sec" => {
                cfg.reconnect_max_sec = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid {flag}: {e}"))?;
            }
            "--action-cooldown-sec" => {
                cfg.action_cooldown_sec = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid {flag}: {e}"))?;
            }
            "--max-runtime-sec" => {
                cfg.max_runtime_sec = Some(
                    next_val(&mut i, flag)?
                        .parse::<f64>()
                        .map_err(|e| format!("Invalid {flag}: {e}"))?,
                );
            }
            "--dry-run" => cfg.dry_run = true,
            "--dry-run-meso-offline" => cfg.dry_run_meso_offline = true,
            "-h" | "--help" => {
                println!(
                    "sniped-mesomicro — Pure-Rust OMD-72 dual-track MESOMICRO-V2 SNIPED Arena player"
                );
                std::process::exit(0);
            }
            other => return Err(format!("Unknown CLI argument: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    if let Err(err) = run_main().await {
        eprintln!("[MESOMICRO-V2 ERROR] {err}");
        std::process::exit(1);
    }
}

async fn run_main() -> Result<(), String> {
    let args = parse_cli_args()?;
    let symbols = parse_symbols_arg(&args.symbols)?;

    let env_file = args.env_file.clone();
    let ws_url_override = args.ws_url.clone();
    let dry_run = args.dry_run;
    let policy_ver_override = args.policy_version;
    let env_file_for_pol = args.env_file.clone();
    let (api_key, base_ws_url) = tokio::task::spawn_blocking(move || {
        resolve_player_credentials(&env_file, ws_url_override.as_deref(), dry_run)
    })
    .await
    .map_err(|e| format!("credentials blocking task join error: {e}"))??;

    let policy_version = tokio::task::spawn_blocking(move || {
        resolve_policy_version(policy_ver_override, &env_file_for_pol)
    })
    .await
    .map_err(|e| format!("policy_version blocking task join error: {e}"))??;

    let models_npz = args.models_npz.clone();
    let manifest_json = args.manifest_json.clone();
    let universe_json = args.universe_json.clone();
    let bundle = Arc::new(
        tokio::task::spawn_blocking(move || {
            load_shadow_bundle(
                &models_npz,
                Some(&manifest_json),
                universe_json.as_deref(),
            )
        })
        .await
        .map_err(|e| format!("bundle load blocking task join error: {e}"))??,
    );

    // Load & hard-verify frozen v2.5 bundle ONLY when `policy_version == 5` (1-second rollback to v4
    // via `SNIPED_POLICY_VERSION=4` skips v2.5 artifact loading completely).
    let v25_bundle = if policy_version == CLIENT_POLICY_VERSION_V5 {
        let env_file_v25 = args.env_file.clone();
        let cli_meso = args.meso_v25_npz.clone();
        let cli_coupling = args.coupling_v25_npz.clone();
        let cli_manifest = args.coupling_v25_manifest.clone();
        let cli_calib = args.whipsaw_calibration_json.clone();
        let loaded = tokio::task::spawn_blocking(move || {
            let paths = resolve_v25_artifact_paths(
                &env_file_v25,
                cli_meso.as_deref(),
                cli_coupling.as_deref(),
                cli_manifest.as_deref(),
                cli_calib.as_deref(),
            );
            load_v25_bundle(
                &paths.meso_v25_npz,
                &paths.coupling_v25_npz,
                &paths.coupling_v25_manifest,
                &paths.whipsaw_calibration_json,
            )
            .map_err(|e| format!("MesoFM v2.5 startup hard verification failed: {e}"))
        })
        .await
        .map_err(|e| format!("v25 bundle load blocking task join error: {e}"))??;
        Some(Arc::new(loaded))
    } else {
        None
    };

    let meso_store = MesoStateStore::new();
    let seed_1m_npz = args.seed_1m_npz.clone();
    let tail_dir = args.tail_dir.clone();
    let bundle_for_updater = bundle.clone();
    let v25_for_updater = v25_bundle.clone();
    let meso_updater = Arc::new(
        tokio::task::spawn_blocking(move || match v25_for_updater {
            Some(v25) => {
                CausalMeso5mUpdater::new_with_v25(bundle_for_updater, v25, seed_1m_npz, tail_dir)
            }
            None => CausalMeso5mUpdater::new(bundle_for_updater, seed_1m_npz, tail_dir),
        })
        .await
        .map_err(|e| format!("meso updater init blocking task join error: {e}"))??,
    );
    let group_a_coord = GroupAConcurrencyCoordinator::default();
    let db_path = args.db_path.clone();
    let db = tokio::task::spawn_blocking(move || LiveTradeDB::open(&db_path))
        .await
        .map_err(|e| format!("ledger open blocking task join error: {e}"))??;

    let mono_origin = Instant::now();
    let active_hud_viewers = Arc::new(AtomicUsize::new(0));
    let mut sessions = Vec::with_capacity(symbols.len());
    for sym in &symbols {
        let strategy = match &v25_bundle {
            Some(v25) => MesoMicroV2Strategy::new_v5(
                sym,
                bundle.clone(),
                v25.clone(),
                meso_store.clone(),
                group_a_coord.clone(),
                args.min_warmup_bars,
            )?,
            None => MesoMicroV2Strategy::new(
                sym,
                bundle.clone(),
                meso_store.clone(),
                group_a_coord.clone(),
                args.min_warmup_bars,
            )?,
        };
        let sym_ws_url = build_symbol_ws_url(&base_ws_url, sym, true)?;
        sessions.push(Arc::new(SymbolArenaSession::new(
            strategy,
            sym.clone(),
            api_key.clone(),
            sym_ws_url,
            db.clone(),
            args.reconnect_base_sec,
            args.reconnect_max_sec,
            args.action_cooldown_sec,
            mono_origin,
            active_hud_viewers.clone(),
        )));
    }

    let mut runtime_inner = MesoMicroV2PlayerRuntime::new(
        bundle.clone(),
        meso_store,
        meso_updater,
        group_a_coord,
        db,
        sessions,
        args.heartbeat_path.clone(),
        args.heartbeat_interval_sec,
        args.max_runtime_sec,
        mono_origin,
    )?;
    if let Some(v25) = v25_bundle {
        runtime_inner = runtime_inner.with_v25(policy_version, v25);
    } else {
        runtime_inner.policy_version = policy_version;
    }
    let runtime = Arc::new(runtime_inner);

    let (rss_mb, _) = read_proc_rss_mb_async().await;
    let db_for_boot = runtime.db.clone();
    let db_rows = tokio::task::spawn_blocking(move || db_for_boot.count_trades())
        .await
        .unwrap_or(0);
    let auth_mode = if args.dry_run {
        "dry_run_placeholder"
    } else {
        "env_configured"
    };
    let shards = partition_symbol_shards(&symbols, SYMBOL_SESSION_SHARD_SIZE);
    if let Some(v25) = &runtime.v25_bundle {
        tracing::info!(
            "[MESOMICRO-V2.5 BOOT] engine={} torch_loaded=false policy_v={} meso_v25_sha={}... coupling_v25_sha={}... p_whipsaw_max={:.6} symbols={} shards={} db={} db_rows={} rss={rss_mb:.2}MB auth={auth_mode}",
            RUNTIME_ENGINE_NAME,
            runtime.policy_version,
            &v25.meso_v25_npz_sha256[..16],
            &v25.coupling_v25_npz_sha256[..16],
            P_WHIPSAW_ENTRY_MAX,
            runtime.sessions.len(),
            shards.len(),
            args.db_path.display(),
            db_rows,
        );
    } else {
        tracing::info!(
            "[MESOMICRO-V2 BOOT] engine={} torch_loaded=false bundle_sha={}... symbols={} shards={} policy_v={} db={} db_rows={} rss={rss_mb:.2}MB auth={auth_mode}",
            RUNTIME_ENGINE_NAME,
            &runtime.bundle.models_npz_sha256[..16],
            runtime.sessions.len(),
            shards.len(),
            runtime.policy_version,
            args.db_path.display(),
            db_rows,
        );
    }

    if args.dry_run {
        if args.dry_run_meso_offline {
            if runtime.meso_updater.has_v25() {
                let (v2_pkts, v25_snap, total_ms, compute_ms) = runtime
                    .meso_updater
                    .warmup_all_v25_barrier(&runtime.target_base_syms, None, false)
                    .await?;
                let active_n = v25_snap.active_symbols;
                let inactive_n = v25_snap.inactive_symbols;
                let barrier_iso = ms_to_utc_iso(v25_snap.t_barrier_ms)
                    .unwrap_or_else(|| "none".to_string());
                runtime.meso_store.swap_v25_barrier_snapshot(
                    v2_pkts,
                    v25_snap,
                    total_ms,
                    compute_ms,
                    utc_now_iso(),
                );
                let (rss_now, peak_now) = read_proc_rss_mb_async().await;
                println!(
                    "[DRY-RUN MESO v2.5] barrier={barrier_iso} active={active_n}/{} inactive={inactive_n} total_ms={total_ms:.2} compute_only_ms={compute_ms:.2} rss={rss_now:.2}MB peak_rss={peak_now:.2}MB",
                    runtime.target_base_syms.len()
                );
            } else {
                let (pkts, total_ms, compute_ms) = runtime
                    .meso_updater
                    .warmup_all(&runtime.target_base_syms, None, false)
                    .await;
                let pkts_n = pkts.len();
                runtime
                    .meso_store
                    .update_many(pkts, total_ms, compute_ms, utc_now_iso());
                let (rss_now, peak_now) = read_proc_rss_mb_async().await;
                println!(
                    "[DRY-RUN MESO] offline seed packets={pkts_n}/{} total_ms={total_ms:.2} compute_only_ms={compute_ms:.2} rss={rss_now:.2}MB peak_rss={peak_now:.2}MB",
                    runtime.target_base_syms.len()
                );
            }
        }
        let (rss_final, _) = read_proc_rss_mb_async().await;
        let db_for_mode = runtime.db.clone();
        let journal_mode = tokio::task::spawn_blocking(move || db_for_mode.journal_mode())
            .await
            .unwrap_or_default();
        println!(
            "[DRY-RUN] OK: policy_version={} {} isolated lite sessions prepared; SQLite WAL ({}) ready; zero network connections opened; rss={rss_final:.2}MB.",
            runtime.policy_version,
            runtime.sessions.len(),
            journal_mode,
        );
        return Ok(());
    }

    runtime.run().await
}
