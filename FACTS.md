## Core Modules & Entry Points
- `rust/crates/`: Pure-Rust 6-crate backend workspace — `sniped-core`, `sniped-market` (OMD-72 72-symbol 6-shard Bitget live WS feed & filters), `sniped-auth` (Argon2id + HS256 JWT + `dl_ak_` Agent Keys), `sniped-arena` (Real-BBO matching, 4 tactical skills, 3600s physical max-hold cap with no 60s forced close and legacy no-op `EXTEND`), `sniped-mesomicro` (native pure-Rust `MESOMICRO-V2` player offloaded from async workers), and `sniped-server` (REST + `/api/v1/arena/stream` + adaptive lite agent WS stream).
- `apps/game/`: React + TypeScript + Vite frontend (`PerpetualArena.tsx`, DPR-aware `chart-canvas.ts` + SVG overlay, `ArenaStreamClient` incremental WS reducer with connect timeout, visibility/inFlight polling gates, and roster guard).

## Environment & Data Paths
- P620 repo root: `/work/dev/SNIPED` (`Pvxlabs/SNIPED`, `CARGO_TARGET_DIR=/lab/cache/sniped-rust-target`); macOS mirror `/Users/tinzleung/github/SNIPED`.
- Production host: GCP Tokyo `sniped-prod` (`34.84.140.115`, `https://sniped.proveuxs.com` behind Caddy TLS), running pure-Rust `sniped-server` with frozen MesoFM v2 `.npz` bundle.
- Verification gates: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `npx tsc --noEmit`, `vitest run`, and `VITE_*= npm run build`.

## Current Version & Runtime State
- `main` (`be43ddd`) is live on `sniped-prod`: OMD-72 72-symbol sharded WS, native pure-Rust `MESOMICRO-V2` (`policy_version = 4`, bound directly to user account `tinzleung`; legacy Python `mesomicro_v2`, `V4R2`, and Shadows retired), blocking SQLite/NPZ/heartbeat IO offloaded from Tokio workers, and WS/polling storm guards active.

## Key Decisions & Conclusions
- `[ADOPTED]` Pure-Rust V2 single-binary production stack (`sniped-server` + `sniped-mesomicro`) with zero Python runtime on the live execution path, Real-BBO execution, and adaptive lite WS framing for high-frequency agent ticks.
- `[ADOPTED]` Lock Arena UI & gameplay invariants: 3 primary action buttons, visible-candle Auto-Fit Y-axis, DPR Canvas geometry + lightweight SVG level tags, elapsed hold-duration timer with 3600s physical safety cap (60s forced close removed, legacy `EXTEND` no-op), and 5-round magazine cap.
