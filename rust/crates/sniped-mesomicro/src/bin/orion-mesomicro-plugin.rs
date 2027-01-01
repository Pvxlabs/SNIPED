//! Pure-Rust single-binary Terminal V2 Strategy Plugin (`orion.plugin.v1`):
//! `MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit` (`policy_version = 5`).
//!
//! All logs go strictly to `stderr`; `stdout` is 100% pure ABI v1 JSON (`--describe`) or NDJSON.

use std::io::Write;

use sniped_mesomicro::plugin_abi::{
    PLUGIN_NAME, PLUGIN_VERSION, PluginCliMode, build_plugin_manifest, parse_plugin_cli_args,
    run_plugin_stdio_loop,
};
use tracing_subscriber::EnvFilter;

fn main() {
    let cli_mode = match parse_plugin_cli_args(std::env::args().skip(1)) {
        Ok(mode) => mode,
        Err(err) => {
            eprintln!("[{PLUGIN_NAME} CLI ERROR] {err}");
            std::process::exit(2);
        }
    };

    match cli_mode {
        PluginCliMode::Describe => {
            match build_plugin_manifest() {
                Ok(manifest) => {
                    let json = match serde_json::to_string(&manifest) {
                        Ok(s) => s,
                        Err(err) => {
                            eprintln!("[{PLUGIN_NAME} MANIFEST ERROR] {err}");
                            std::process::exit(1);
                        }
                    };
                    let mut out = std::io::stdout().lock();
                    if let Err(err) = writeln!(out, "{json}").and_then(|()| out.flush()) {
                        eprintln!("[{PLUGIN_NAME} STDOUT ERROR] {err}");
                        std::process::exit(1);
                    }
                    std::process::exit(0);
                }
                Err(err) => {
                    eprintln!("[{PLUGIN_NAME} SHA256 SELF-CHECK FAILED] {err}");
                    std::process::exit(1);
                }
            }
        }
        PluginCliMode::Help => {
            eprintln!(
                "{PLUGIN_NAME} v{PLUGIN_VERSION} — Orion Strategy Plugin ABI v1 (MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit, policy_version=5)\n\
                 Usage:\n  \
                   {PLUGIN_NAME} --describe\n  \
                   {PLUGIN_NAME} [--config <path/to/config.toml>]"
            );
            std::process::exit(0);
        }
        PluginCliMode::Version => {
            eprintln!("{PLUGIN_NAME} {PLUGIN_VERSION}");
            std::process::exit(0);
        }
        PluginCliMode::Run { config_path } => {
            let filter =
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(std::io::stderr)
                .with_ansi(false)
                .init();

            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("[{PLUGIN_NAME} TOKIO INIT ERROR] {err}");
                    std::process::exit(1);
                }
            };

            if let Err(err) = rt.block_on(run_plugin_stdio_loop(config_path)) {
                eprintln!("[{PLUGIN_NAME} RUNTIME ERROR] {err}");
                std::process::exit(1);
            }
        }
    }
}
