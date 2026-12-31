# Route B Stage 4: Pure-Rust `MesoFM v2.5` + `Arm_S3_Exit` (`policy_version = 5`) Port Report

- **Date**: `2026-12-31`
- **Target Crate**: `/work/dev/SNIPED/rust/crates/sniped-mesomicro/`
- **Policy Version**: `5` (`MesoFM v2.5` + unified `MesoV25LifecycleQSocket` + `p_whipsaw_entry_max = 0.124354`), with **1-second rollback to `policy_version = 4`** via `SNIPED_POLICY_VERSION=4` (or `--policy-version 4`).
- **Runtime Dependencies**: Pure Rust single binary (`12 MB` release `sniped-mesomicro`, `torch_loaded=false`, zero Python, zero PyTorch, zero external `.so` dependencies).
- **Authoritative Read-Only Reference Sources** (verified untouched, SHA-256 unchanged):
  - `mesofm_v2_5_frozen.npz`: `e5e3622c10e78ef6403cd31d4d991b5f7418d0a3d08c3c1e5204f63a1cd21c79`
  - `coupling_v2_5_frozen.npz`: `0738fb1b0b11ee8737191cd0a5e29139d96f11a97c197561b88fe031311f0c60`
  - `coupling_v2_5_manifest.json` & `sep2026_p_whipsaw_calibration.json` (`locked_p_whipsaw_entry_max = 0.124354`, `december_data_touched = false`, `584,305` Sep-2026 Val rows / `9,706` positive whipsaw rows).
- **Production Safety**: `sniped-prod` was NOT touched or deployed; `/work/dev/orion-mesofm` was strictly read-only.

---

## 1. Change Manifest

### New Modules & Artifacts
| File | Lines | Purpose |
|---|---:|---|
| `src/v25/mod.rs` | 676 | Compile-time locked constants (`P_WHIPSAW_ENTRY_MAX = 0.124354`, SHA-256 hashes, `FEAT_ENV_FLOOR_*` `4/6/4/6`, `GATE_ENV_FLOOR_*` `4/6/10/6`), strict `Side { Long, Short }`, `CouplingV25PolicyConfig::validate()`, and hard-error `load_v25_bundle` (zero `debug_assert!`). |
| `src/v25/features.rs` | 985 | Bit-exact `america_new_york_utcoffset_sec_v25` (2024–2028 EDT/EST, no NYSE holiday calendar), `compute_rwa_session_gap_features_8`, `SymXsecCausalSeries` (incl. `inactive_at`), `compute_symbol_xsec_causal_inputs`, LOO `compute_loo_cross_sectional_features_10` (`np_sign_f32`), `augment_xsec10`, `build_entry_film_cond_24`, `sanitize_lc16_zero_group_id_v25`, `build_lifecycle_lc_clean_16`, `build_meso_v25_envelope_12`. |
| `src/v25/models.rs` | 1,932 | Pure-`f32` forward primitives (`layernorm_f32_v25` biased variance `eps=1e-5`, 8-lane `f32::mul_add` `linear_f32_v25`, `silu`/`sigmoid`/`softplus`/`softmax`), `CausalTCNV25`, `MesoFMV25` (6 tokens, 4 heads incl. calibrated `p_whipsaw`), `MesoV25EntryFiLMSocket`, and `MesoV25LifecycleQSocket` (immutable `[1,0,1,1,0]` mask, frozen prior `Err(FrozenImmutable)`, stack-resident zero-heap `precompute_h2_one` + `predict_q_step`). |
| `src/v25/stepper.rs` | 1,175 | `MesoV25Packet` validity contracts (`age <= 600s` & all finite), `check_base_entry_permitted_v2`, `check_s3_exit_entry_permitted` (`p_whipsaw > P_WHIPSAW_ENTRY_MAX`), `check_v25_entry_permitted`, verbatim 12-step `UnifiedV25PositionStepper`, and `simulate_unified_v25_qsocket_trade`. |
| `tests/fixtures/v25_gate_a_b_parity_fixture.npz` | 667.8 KB | Offline deterministic parity fixture (`395` arrays): 8 Crypto+RWA symbols (`BTC, ETH, SOL, NEAR, NVDA, SPY, SQQQ, XAU`) across 4 US RTH open 5m epochs (`B=1` `PureNumpyMesoFMV25`), 24 DST 2024–2028 + weekday Christmas no-NYSE-holiday vectors, 72-symbol single-`t_barrier_ms` LOO `xsec10` (active + 3 timed-out `inactive`), and 64 Gate B states (32 real live + 32 synthetic). |
| `tests/v25_gates_parity_and_replay.rs` | 1,844 | Automated startup hard-check & v4 rollback test, Gate A (`<= 1e-6`), Gate B (`<= 1e-6` + full boundary suite), Gate C (188 pure-model live trajectory replay), and release-mode 1Hz latency benchmark (`#[ignore]`). |

### Modified Existing Files (100% `v4` Backward Compatible)
| File | Key Additions |
|---|---|
| `src/lib.rs` | Exported `pub mod v25;`. |
| `src/npz.rs` | Added `<i4`/`=i4` (`int32` -> `NpyData::I64`) and `|u1`/`<u1`/`=u1`/`|b1` (`NpyData::U8` + `NpzArchive::get_u8`). |
| `src/universe.rs` | Preserved `CLIENT_POLICY_VERSION = 4`; added `CLIENT_POLICY_VERSION_V5 = 5`, `TRACK_ARM_S3_EXIT_V25 = "arm_s3_exit_v25"`, and `StrategyTrack::ArmS3ExitV25` (`hud_code = 25.0`). |
| `src/ledger.rs` | Added `TRACK_ARM_S3_EXIT_V25` to `LiveTradeDB::summary_by_track()`, preserving dual-anchor exact-BBO WAL SQLite ledger. |
| `src/strategy.rs` | Added `MesoV25BarrierSnapshot` + single-lock atomic `MesoStateStore::swap_v25_barrier_snapshot`, `get_v25`, `v25_telemetry`; added `p_whipsaw` & `mae_q80_15m_bps` to `EntryGateDiag` and `entry_price: Option<f64>` to `TickInput`; added `MesoMicroV2Strategy::new_v5` + `manage_open_position_v5` while keeping `v4` (`new(...)` / `manage_open_position`) untouched. |
| `src/meso_updater.rs` | Preserved Stage-1 `10,800`-bar `NpzStreamReader` streaming architecture; added `BARRIER_FETCH_TIMEOUT_SEC = 15`, `PreparedV25BarrierSymbol` (`~8.5 KB`/symbol), `extract_symbol_v25_barrier_features` (strict `idx60 >= 8` & exact `t_dec_ms == t_barrier_ms`), `finalize_v25_barrier_snapshot`, `CausalMeso5mUpdater::new_with_v25`, `warmup_all_v25_barrier`, and `refresh_5m_v25_barrier`. |
| `src/runtime.rs` | Added `resolve_policy_version` (`4` or `5`), `resolve_v25_artifact_paths`, `MesoMicroV2PlayerRuntime::with_v25`, `v5` barrier branches in `meso_5m_loop` & `run()`, and v2.5 SHA-256 / barrier telemetry in `heartbeat.json`. |
| `src/main.rs` | Added `--policy-version`, `--meso-v25-npz`, `--coupling-v25-npz`, `--coupling-v25-manifest`, `--whipsaw-calibration-json` flags; `SNIPED_POLICY_VERSION=4` skips loading v2.5 artifacts completely and runs the untouched `v4` stack. |
| `tests/parity_and_strategy.rs` | Added `entry_price: None` to the 2 existing `TickInput` literals (zero behavioral change). |

---

## 2. Verification of the Five Opus 5.5 Production Red Lines

1. **Local Virtual 60s Shot-Clock + Proactive `max_hold_sec = 1800`**:
   - `UnifiedV25PositionStepper` maintains local `arena_rem_sec` initialized to `60` (`ARENA_SHOT_CLOCK_SEC`), renews locally to `60` on virtual `EXTEND` without emitting any WS `EXTEND` or server `LOCK` frames (`src/strategy.rs:2467-2690`), enforces `SAFE` mode `<= 60s` virtual `ARENA_EXPIRED` -> active `CLOSE`, and proactively closes at `max_hold_sec = 1800` (`V25_MAX_HOLD`) independent of `sniped-server`'s `3600s` physical cap.
2. **Verbatim 12-Step State-Machine Priority & NaN/Stale Handling**:
   - `UnifiedV25PositionStepper::step_1hz` (`src/v25/stepper.rs:731-1097`) strictly executes: (0) `dt > 0` monotonic check -> (1) sub-second worst-price 50x isolated Bitget MMR liquidation (`LIQUIDATED`, dynamic `liquidation_ret_bp()`) -> (2) arrival mark-to-market -> (3) hard SL (`V25_SAFETY_SL`) -> (4) 180s `FEED_GAP_END` watchdog at post-gap arrival price -> (5) virtual `ARENA_EXPIRED` -> (6) Meso validity (`age <= 600s` & all fields `is_finite()`) / cached fallback / `SAFE` mode -> (7) Q-Socket / local lock floor / virtual `EXTEND`.
   - Any `NaN`/`Inf` rejects entry (`check_s3_exit_entry_permitted`) and falls back / switches to `SAFE` mode in-position; `enum Side { Long, Short }` eliminates `0` representation; `FEAT_ENV_FLOOR_*` (`4/6/4/6`) and `GATE_ENV_FLOOR_*` (`4/6/10/6`) are separated by name and verified in unit tests.
3. **72-Symbol Synchronized `t_barrier_ms` + Bit-Exact `rwa_gap8`**:
   - `refresh_5m_v25_barrier` (`src/meso_updater.rs:1727-1895`) aligns all 72 symbols on a single `t_barrier_ms`, applies `BARRIER_FETCH_TIMEOUT_SEC = 15` per symbol (marking timed-out or unaligned symbols `SymXsecCausalSeries::inactive_at(t_barrier_ms)` — never reusing older bars), runs LOO `xsec10` + `MesoFMV25` + `MesoFMV2Step4`, and atomically swaps all 72 packets in one lock (`MesoStateStore::swap_v25_barrier_snapshot`).
   - `america_new_york_utcoffset_sec_v25` & `compute_rwa_session_gap_features_8` replicate Python's 2024–2028 EDT/EST transitions and **absence of NYSE holiday calendar** with `0.000e0` error (verified on weekday Dec 25 14:30/14:35 UTC).
4. **Pure-`f32` Forward Parity & Hard Startup Verification (Zero `debug_assert!`)**:
   - All neural linear layers (`linear_f32_v25` 8-lane `f32::mul_add`), biased-variance LayerNorm (`layernorm_f32_v25`, `eps = 1e-5_f32`), activations, `lc16[10:13] = 0` hard zeroing, FiLM `[γ|β]` with `0.25 * tanh(β)`, immutable `non_close_mask = [1, 0, 1, 1, 0]`, and frozen `action_prior` (`Err(FrozenImmutable)` on mutation) run in `f32` (with only the 6 scalar `expm1`/`log1p` bps conversions matching `mesofm_v2_5_numpy_ref.py:805,899,905-908`).
   - `load_v25_bundle` (`src/v25/mod.rs:396-676`) returns hard `Err` on any mismatch across `mesofm_v2_5_frozen.npz` SHA-256 (verified on raw file bytes before ZIP parsing), `coupling_v2_5_frozen.npz` SHA-256, `coupling_v2_5_manifest.json`, and `sep2026_p_whipsaw_calibration.json`. `grep -rn debug_assert src/v25/` returns **0** code matches. Entry comparison is strictly `p_whipsaw > P_WHIPSAW_ENTRY_MAX` (`0.124354`).
5. **Three Mandatory Parity/Replay Integration Gates**: All implemented in `tests/v25_gates_parity_and_replay.rs` and passing.

---

## 3. Gate A / B / C Exact Numerical Parity & Replay Results

### Gate A — `MesoFM v2.5` Features, LOO `xsec10`, `rwa_gap8`, 72-Symbol Barrier & Backbone (`<= 1e-6`)
Evaluated across 8 Crypto+RWA symbols (`BTC, ETH, SOL, NEAR, NVDA, SPY, SQQQ, XAU`) × 4 US RTH open 5m epochs (`32` samples, `B=1` `PureNumpyMesoFMV25`) + 24 DST 2024–2028 & weekday Dec-25 vectors + 72-symbol single-`t_barrier_ms` barrier (all active & 3 timed-out `inactive`):

| Metric | Max Observed Error (Rust vs Python) | Threshold | Status |
|---|---:|---:|---|
| `SMC + ClearAir` (`x1, x3, x5, x15`) | `0.000e0` | `<= 1e-6` | PASS |
| `x_ctx` (`32D`) | `0.000e0` | `<= 1e-6` | PASS |
| `x_regime` (`20D`) | `0.000e0` | `<= 1e-6` | PASS |
| `rwa_gap8` (`8D`, incl. DST + Dec-25 no-holiday) | `0.000e0` | `<= 1e-6` | PASS |
| LOO `xsec10` (`8`-sym & `72`-sym active & `72`-sym 3-timeout) | `0.000e0` | `<= 1e-6` | PASS |
| LOO self-poisoning peer invariance (`xsec10[0..9]`, `loo_med15`) | `0.0 ULP` | `0.0 ULP` | PASS |
| `p_whipsaw` head | `3.725e-8` | `<= 1e-6` | PASS |
| Unit-scale / prob heads (`z_edge_h, p_liq50_1h, p_liq100_1h, p_tox, p_whipsaw`) | `2.086e-7` | `<= 1e-6` | PASS |
| All 24 `MesoFMV25` output tensors (`\|a-b\| / max(\|b\|, 1.0)`) | `9.369e-7` | `<= 1e-6` | PASS |

### Gate B — `MesoV25LifecycleQSocket`, `MesoV25EntryFiLMSocket` & Boundary Suite (`<= 1e-6`)
Evaluated across 64 states (32 real live states + 32 synthetic states spanning `Long`/`Short`, Groups A/B/C, and `u_bp` up to `±120 bp`):

| Metric | Max Observed Error (Rust vs Python) | Threshold | Status |
|---|---:|---:|---|
| `lc_clean_16` (`16D`, `lc16[10:13] == 0`) | `0.000e0` | `<= 1e-6` | PASS |
| `meso_env_12` (`12D`) | `0.000e0` | `<= 1e-6` | PASS |
| `entry_cond_24` (`24D`) | `5.960e-8` | `<= 1e-6` | PASS |
| `MesoV25EntryFiLMSocket` (`v_entry_usdt`) | `4.768e-7` | `<= 1e-6` | PASS |
| `MesoV25LifecycleQSocket` (`q5`, 32 real live states raw abs) | `9.537e-7` | `<= 1e-6` | PASS |
| `MesoV25LifecycleQSocket` (`q5`, all 64 states `atol/rtol`) | `4.510e-7` | `<= 1e-6` | PASS |
| `lc16[10..13]` group-ID poison invariance | `0.0 ULP` | `0.0 ULP` | PASS |
| Boundary suite (entry/in-pos NaN, `>600s` fallback -> `SAFE` `<=60s` `ARENA_EXPIRED` -> `CLOSE`, zero WS `EXTEND`/`LOCK`, `max_hold_sec=1800`, `FEED_GAP_END` liq->SL->arrival priority, dynamic `-250bp` liq, `dt<=0`, strict `Side`, floor separation) | All assertions verified | 100% | PASS |

### Gate C — Live 196-Round / 188 Pure-Model Trajectory Exact Replay (`<= 1e-4 USDT`)
Full 1Hz pure-Rust replay over all 188 pure-model trajectories (`312,095` 1Hz steps) from `/work/dev/orion-mesofm/coupling_v2_5/cache/live_dec30_31_trajectories.pkl`:

| Metric | Rust `policy_version = 5` | Python `PureNumpyCouplingV25Bundle` | Error / Delta | Status |
|---|---:|---:|---:|---|
| Executed trades | `180` | `180` | `0` | PASS |
| `p_whipsaw` blocked trades | `8` (`{8,9,12,13,14,15,152,162}`) | `8` (`{8,9,12,13,14,15,152,162}`) | `0` | PASS |
| US RTH open massacre blocked | `4 / 4` (`{8, 13, 14, 15}`) | `4 / 4` (`{8, 13, 14, 15}`) | `0` | PASS |
| Per-trade `end_reason` parity | `180 / 180` exact | `180 / 180` exact | `100.0%` | PASS |
| Per-trade `hold_sec` parity | `180 / 180` exact | `180 / 180` exact | `100.0%` | PASS |
| Max single-trade PnL error | — | — | `0.000e0 USDT` | PASS |
| Total Net PnL (exact unrounded) | `+$34.83585630` | `+$34.83585630` | `0.000e0 USDT` | PASS |
| Total Net PnL (headline 2dp) | `+$34.84` | `+$34.84` | `$0.00` | PASS |

Exact `end_reason` breakdown across the 180 executed trades:
- `V25_QSOCKET_PROFIT_CLOSE`: `74`
- `V25_QSOCKET_ADVERSE_CUT`: `54`
- `V25_QSOCKET_STALL_CUT`: `36`
- `V25_QSOCKET_LOCK_FLOOR`: `13`
- `V25_SAFETY_SL`: `2`
- `ARENA_EXPIRED`: `1`

---

## 4. Verification Gates, Release Latency & Memory Budget (`e2-medium`)

### Workspace Verification
- `RUSTC_WRAPPER= cargo test --workspace`: **PASS** (all 6 crates, 0 failures; `sniped-mesomicro` 16/16 active tests passing: 4 unit + 5 v4 parity/strategy + 3 Stage-1 10800/BBO + 4 v2.5 Gate A/B/C/Startup).
- `RUSTC_WRAPPER= cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings, 0 errors).
- `RUSTC_WRAPPER= cargo build --release --bin sniped-mesomicro`: **PASS** (`12 MB` binary).

### Release-Mode Latency & Memory Telemetry (`--release`)
Measured on P620 Linux against `/work/dev/orion-mesofm/diag_probe_200r/live_snapshot/omd72_1m_dec20_31.npz` (all 72 OMD-72 symbols, `10,800` 1m bars/symbol streaming):

| Benchmark | Mean | P50 | P99 | Max | RSS / Peak HWM |
|---|---:|---:|---:|---:|---:|
| 1Hz `MesoV25LifecycleQSocket` + `UnifiedV25PositionStepper::step_1hz` (`n=10,000`) | `20.05 us` | `19.98 us` | `23.17 us` | `33.15 us` | `8.22 MB` / `8.22 MB` |
| 1Hz Full Single-Symbol E2E (`bars_to_matrix` + `MicroFM` + `Q-Socket` + `Stepper`, `n=2,000`) | `487.68 us` | `487.42 us` | `497.83 us` | `648.47 us` | `8.22 MB` / `8.22 MB` |
| 72-Symbol 5m `v5` Synchronized Barrier (`--dry-run-meso-offline`, `72/72` active) | `1,701.72 ms` total (`1,444.17 ms` pure Rust compute) | — | — | — | `20.07 MB` / `20.07 MB` |
| 72-Symbol 5m `v4` Rollback (`SNIPED_POLICY_VERSION=4 --dry-run-meso-offline`, `72/72` active) | `1,408.75 ms` total (`1,171.97 ms` pure Rust compute) | — | — | — | `14.50 MB` / `17.21 MB` |

**`e2-medium` (4 GB RAM, 2 vCPU) Headroom Assessment**:
- Peak RSS during full 72-symbol `10,800`-bar `v5` barrier warmup is **`20.07 MB`** (**0.50%** of 4 GB RAM, `+2.86 MB` vs `v4`).
- 72-symbol 5m barrier compute takes **`1.44 s`** out of the `300 s` 5m cycle (**0.48%** duty cycle).
- 72-symbol 1Hz full E2E inference sums to `~35.1 ms/sec` (**3.5%** of a single core).

---

## 5. 1-Second Rollback Runbook (`v5` <-> `v4`)

- Default runtime mode is `policy_version = 5` (`MesoFM v2.5` + `Arm_S3_Exit`).
- To roll back immediately to `policy_version = 4` (`MesoFM v2 Step 4` + Dual-Track `Arm 5 / Arm 2`) without recompiling or removing v2.5 artifacts:
  ```bash
  export SNIPED_POLICY_VERSION=4   # or pass --policy-version 4
  ```
- Under `SNIPED_POLICY_VERSION=4`, `sniped-mesomicro` skips loading all 4 v2.5 artifacts, runs `CausalMeso5mUpdater::new` + `MesoMicroV2Strategy::new`, and reports `"policy_version": 4` in `heartbeat.json`.

---

## 6. Exact Line-Number Audit Table (for Opus 5.5 Read-Only Rust Audit)

All line ranges verified programmatically against the final files on disk under `/work/dev/SNIPED/rust/crates/sniped-mesomicro/`:

| Audit Area | File | Line Range | Symbol / Contract |
|---|---|---:|---|
| Compile-time `p_whipsaw` & SHA-256 locks | `src/v25/mod.rs` | `52-66` | `P_WHIPSAW_ENTRY_MAX = 0.124354`, `EXPECTED_*_SHA256`, `EXPECTED_NON_CLOSE_MASK_V25` |
| Separate feature vs gate floors | `src/v25/mod.rs` | `105-117` | `FEAT_ENV_FLOOR_*` (`4/6/4/6`) vs `GATE_ENV_FLOOR_*` (`4/6/10/6`) |
| Strict `Side` enum (zero `0`) | `src/v25/mod.rs` | `123-170` | `enum Side { Long, Short }`, `try_from_i32`, `try_from_f32` |
| Policy config validation | `src/v25/mod.rs` | `260-335` | `CouplingV25PolicyConfig::validate()` |
| Hard startup verification (4 files, zero `debug_assert!`) | `src/v25/mod.rs` | `396-676` | `load_v25_bundle` (raw SHA-256 before ZIP parse, manifest & calibration cross-checks) |
| `rwa_gap8` + 2024–2028 EDT/EST (no NYSE holiday) | `src/v25/features.rs` | `24-216` | `america_new_york_utcoffset_sec_v25`, `compute_rwa_session_gap_features_8` |
| LOO `xsec10` + `inactive_at` + `np_sign_f32` | `src/v25/features.rs` | `222-672` | `SymXsecCausalSeries`, `compute_symbol_xsec_causal_inputs`, `compute_loo_cross_sectional_features_10`, `augment_xsec10` |
| `lc16[10:13] = 0` & 12D/24D builders | `src/v25/features.rs` | `752-985` | `build_entry_film_cond_24`, `sanitize_lc16_zero_group_id_v25`, `build_lifecycle_lc_clean_16`, `build_meso_v25_envelope_12` |
| Pure-`f32` LayerNorm (`eps=1e-5`) & 8-lane FMA linear | `src/v25/models.rs` | `73-163` | `layernorm_f32_v25`, `linear_f32_v25` |
| `MesoFMV25` 6-token backbone + 4 heads (`p_whipsaw`) | `src/v25/models.rs` | `206-1285` | `CausalTCNV25`, `MesoFMV25::from_npz`, `MesoFMV25::forward_one` (`704-1285`) |
| `MesoV25EntryFiLMSocket` | `src/v25/models.rs` | `1294-1595` | `MesoV25EntryFiLMSocket::forward_one`, `score_candidate` |
| `MesoV25LifecycleQSocket` (frozen prior, zero-heap step) | `src/v25/models.rs` | `1599-1932` | `set_action_prior` (`1726`), `precompute_h2_one` (`1744`), `predict_q_step` (`1788-1921`) |
| `MesoV25Packet` validity (`<=600s` & finite) | `src/v25/stepper.rs` | `28-148` | `is_valid_meso_v25_step_packet`, `is_valid_meso_v25_entry_packet` |
| `Arm_S3_Exit` entry gate (`p_whipsaw > 0.124354`) | `src/v25/stepper.rs` | `278-356` | `check_s3_exit_entry_permitted` |
| Verbatim 12-step position stepper + virtual 60s clock | `src/v25/stepper.rs` | `479-1097` | `UnifiedV25PositionStepper::new`, `step_1hz` (`731-1097`) |
| Offline episode replay simulator | `src/v25/stepper.rs` | `1099-1175` | `simulate_unified_v25_qsocket_trade` |
| 72-symbol `t_barrier_ms` streaming extractor & LOO barrier | `src/meso_updater.rs` | `42-672` | `BARRIER_FETCH_TIMEOUT_SEC = 15`, `PreparedV25BarrierSymbol`, `extract_symbol_v25_barrier_features` (`312-546`), `finalize_v25_barrier_snapshot` (`552-662`) |
| Async `v5` warmup & 5m barrier refresh (`>15s` -> `inactive`) | `src/meso_updater.rs` | `1525-1895` | `warmup_all_v25_barrier`, `refresh_5m_v25_barrier` |
| Atomic 72-symbol snapshot store & `v5` strategy runtime | `src/strategy.rs` | `235-365`, `1373-1410`, `2467-2716` | `MesoV25BarrierSnapshot`, `swap_v25_barrier_snapshot`, `MesoMicroV2Strategy::new_v5`, `manage_open_position_v5` |
| `SNIPED_POLICY_VERSION=4\|5` routing & `meso_5m_loop` | `src/runtime.rs` | `164-260`, `1158-1370` | `resolve_policy_version`, `resolve_v25_artifact_paths`, `with_v25`, `meso_5m_loop` |
| CLI flags, startup hard-fail & `--dry-run-meso-offline` | `src/main.rs` | `27-415` | `CliArgs`, `run_main` |
| Startup + Gate A + Gate B + Gate C + Release Benchmark | `tests/v25_gates_parity_and_replay.rs` | `203-1844` | `test_v25_startup_hard_verification_and_v4_rollback`, `gate_a_*`, `gate_b_*`, `gate_c_*`, `release_1hz_single_symbol_latency_benchmark` |
