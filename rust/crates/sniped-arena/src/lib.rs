//! Pure-Rust Perpetual Arena engine mirroring the Python game-service rules.

pub mod engine;
pub mod features;
pub mod formula;
pub mod persistence;
pub mod provider;
pub mod types;

pub use engine::{
    lite_summary_from_snapshot, ActionOptions, ArenaClock, ArenaEngine, ArenaError,
    ArenaLitePollResult, ManualArenaClock, SystemArenaClock,
};
pub use features::{
    compute_arena_features, compute_lite_arena_features, compute_smc_summary, ArenaFeatureVector,
    ArenaLiteFeatures, SmcLevelZone, SmcTelemetryFeatures,
};
pub use persistence::{
    ArenaPersistenceNotifier, AtomicJsonArenaFile, DEFAULT_ARENA_STATE_PATH,
};
pub use provider::{ArenaMarket, MarketEngineAdapter, MarketSample, MarketTickInputs};
pub use types::*;
