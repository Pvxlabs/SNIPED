//! Async debounced Arena state persistence (PostgreSQL `arena_user_state` + atomic JSON fallback).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use serde_json::Value;
use sniped_arena::{
    ArenaAgentPolicy, ArenaConditionalTriggers, ArenaEngine, ArenaPersistenceNotifier,
    ArenaRoundAttribution, AtomicJsonArenaFile, MarketEngineAdapter, PersistedPlayerStats,
    PersistedUserArenaState, ShadowFleetScoreboard, DEFAULT_ARENA_STATE_PATH,
};
use sniped_market::MarketEngine;
use sqlx::types::Json;
use sqlx::{PgPool, Row};
use tokio::sync::{mpsc, oneshot, Notify};
use uuid::Uuid;

pub const DEFAULT_DEBOUNCE_DURATION: Duration = Duration::from_millis(150);

const CREATE_ARENA_USER_STATE_SQL: &str = "\
CREATE TABLE IF NOT EXISTS arena_user_state (
    user_id UUID PRIMARY KEY,
    policy JSONB,
    triggers JSONB,
    stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    attributions JSONB NOT NULL DEFAULT '[]'::jsonb,
    shadow_scoreboard JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)";

const LOAD_ARENA_USER_STATES_SQL: &str = "\
SELECT user_id, policy, triggers, stats, attributions, shadow_scoreboard, updated_at
FROM arena_user_state
ORDER BY updated_at ASC";

const UPSERT_ARENA_USER_STATE_SQL: &str = "\
INSERT INTO arena_user_state (
    user_id, policy, triggers, stats, attributions, shadow_scoreboard, updated_at
)
VALUES ($1, $2, $3, $4, $5, $6, now())
ON CONFLICT (user_id) DO UPDATE SET
    policy = EXCLUDED.policy,
    triggers = EXCLUDED.triggers,
    stats = EXCLUDED.stats,
    attributions = EXCLUDED.attributions,
    shadow_scoreboard = EXCLUDED.shadow_scoreboard,
    updated_at = now()";

/// Resolve `ARENA_STATE_PATH` from environment or `.env`, defaulting to `./data/arena_state.json`.
pub fn resolve_arena_state_path() -> PathBuf {
    sniped_auth::env_or_dotenv("ARENA_STATE_PATH")
        .map(|raw| PathBuf::from(raw.trim()))
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from(DEFAULT_ARENA_STATE_PATH))
}

#[derive(Clone)]
pub enum ArenaStorageBackend {
    Postgres(PgPool),
    JsonFile(AtomicJsonArenaFile),
}

impl ArenaStorageBackend {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Postgres(_) => "postgres",
            Self::JsonFile(_) => "json_file",
        }
    }
}

pub async fn ensure_postgres_table(pool: &PgPool) -> Result<(), sqlx::Error> {
    sqlx::query(CREATE_ARENA_USER_STATE_SQL)
        .execute(pool)
        .await?;
    Ok(())
}

pub async fn load_postgres_states(
    pool: &PgPool,
) -> Result<Vec<PersistedUserArenaState>, sqlx::Error> {
    let rows = sqlx::query(LOAD_ARENA_USER_STATES_SQL)
        .fetch_all(pool)
        .await?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let user_id: Uuid = row.try_get("user_id")?;
        let raw_policy: Option<Json<Value>> = row.try_get("policy")?;
        let policy = raw_policy.and_then(|json_val| {
            serde_json::from_value::<ArenaAgentPolicy>(json_val.0)
                .map_err(|err| {
                    tracing::warn!("failed decoding persisted policy for {user_id}: {err}");
                })
                .ok()
        });
        let raw_triggers: Option<Json<Value>> = row.try_get("triggers")?;
        let triggers = raw_triggers.and_then(|json_val| {
            serde_json::from_value::<ArenaConditionalTriggers>(json_val.0)
                .map_err(|err| {
                    tracing::warn!("failed decoding persisted triggers for {user_id}: {err}");
                })
                .ok()
        });
        let raw_stats: Json<Value> = row.try_get("stats")?;
        let stats = serde_json::from_value::<PersistedPlayerStats>(raw_stats.0).unwrap_or_else(
            |err| {
                tracing::warn!("failed decoding persisted stats for {user_id}: {err}");
                PersistedPlayerStats::default()
            },
        );
        let raw_attributions: Json<Value> = row.try_get("attributions")?;
        let attributions =
            serde_json::from_value::<Vec<ArenaRoundAttribution>>(raw_attributions.0)
                .unwrap_or_else(|err| {
                    tracing::warn!("failed decoding persisted attributions for {user_id}: {err}");
                    Vec::new()
                });
        let raw_shadow: Option<Json<Value>> = row.try_get("shadow_scoreboard")?;
        let shadow_scoreboard = raw_shadow.and_then(|json_val| {
            serde_json::from_value::<ShadowFleetScoreboard>(json_val.0)
                .map_err(|err| {
                    tracing::warn!(
                        "failed decoding persisted shadow_scoreboard for {user_id}: {err}"
                    );
                })
                .ok()
        });
        let updated_at: DateTime<Utc> = row.try_get("updated_at")?;
        out.push(PersistedUserArenaState {
            user_id,
            policy,
            triggers,
            stats,
            attributions,
            shadow_scoreboard,
            updated_at: updated_at.to_rfc3339_opts(SecondsFormat::AutoSi, false),
        });
    }
    Ok(out)
}

pub async fn upsert_postgres_states(
    pool: &PgPool,
    states: &[PersistedUserArenaState],
) -> Result<(), sqlx::Error> {
    for item in states {
        sqlx::query(UPSERT_ARENA_USER_STATE_SQL)
            .bind(item.user_id)
            .bind(item.policy.as_ref().map(Json))
            .bind(item.triggers.as_ref().map(Json))
            .bind(Json(&item.stats))
            .bind(Json(&item.attributions))
            .bind(item.shadow_scoreboard.as_ref().map(Json))
            .execute(pool)
            .await?;
    }
    Ok(())
}

struct DirtyQueueNotifier {
    dirty_users: Mutex<HashSet<Uuid>>,
    wake: Notify,
}

impl DirtyQueueNotifier {
    fn new() -> Self {
        Self {
            dirty_users: Mutex::new(HashSet::new()),
            wake: Notify::new(),
        }
    }

    fn drain(&self) -> Vec<Uuid> {
        let mut guard = self.dirty_users.lock();
        guard.drain().collect()
    }

    fn requeue(&self, user_ids: &[Uuid]) {
        if user_ids.is_empty() {
            return;
        }
        let mut guard = self.dirty_users.lock();
        for id in user_ids {
            guard.insert(*id);
        }
    }
}

impl ArenaPersistenceNotifier for DirtyQueueNotifier {
    fn notify_dirty(&self, user_id: Uuid) {
        self.dirty_users.lock().insert(user_id);
        self.wake.notify_one();
    }
}

enum WorkerCommand {
    Flush(oneshot::Sender<()>),
    Shutdown(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct ArenaPersistenceHandle {
    backend_kind: &'static str,
    control_tx: mpsc::UnboundedSender<WorkerCommand>,
}

impl ArenaPersistenceHandle {
    pub fn backend_kind(&self) -> &'static str {
        self.backend_kind
    }

    /// Force an immediate flush of all pending debounced updates.
    pub async fn flush(&self) {
        let (tx, rx) = oneshot::channel();
        if self.control_tx.send(WorkerCommand::Flush(tx)).is_ok() {
            let _ = rx.await;
        }
    }

    /// Flush all pending updates and terminate the background persistence worker.
    pub async fn shutdown(&self) {
        let (tx, rx) = oneshot::channel();
        if self.control_tx.send(WorkerCommand::Shutdown(tx)).is_ok() {
            let _ = rx.await;
        }
    }
}

/// Build a persistence-attached `ArenaEngine` using PostgreSQL `arena_user_state` when `pg_pool`
/// is available, or falling back to an atomic JSON file at `json_fallback_path`
/// (`ARENA_STATE_PATH` / `./data/arena_state.json`).
pub async fn build_persistent_arena_engine(
    market: MarketEngine,
    pg_pool: Option<PgPool>,
    json_fallback_path: Option<PathBuf>,
    debounce: Duration,
) -> (ArenaEngine, ArenaPersistenceHandle) {
    let notifier = Arc::new(DirtyQueueNotifier::new());
    let adapter = Arc::new(MarketEngineAdapter::new(market));
    let arena = ArenaEngine::new(adapter).with_persistence(notifier.clone());

    let backend = match pg_pool {
        Some(pool) => match init_postgres_into_engine(&pool, &arena).await {
            Ok(loaded_count) => {
                tracing::info!(
                    "arena persistence: postgresql (arena_user_state, loaded {loaded_count} users)"
                );
                ArenaStorageBackend::Postgres(pool)
            }
            Err(error) => {
                tracing::warn!(
                    "postgres arena_user_state unavailable ({error}); falling back to atomic JSON"
                );
                let path = json_fallback_path.unwrap_or_else(resolve_arena_state_path);
                init_json_into_engine(&path, &arena)
            }
        },
        None => {
            let path = json_fallback_path.unwrap_or_else(resolve_arena_state_path);
            init_json_into_engine(&path, &arena)
        }
    };

    let handle = spawn_persistence_worker(arena.clone(), backend, notifier, debounce);
    (arena, handle)
}

async fn init_postgres_into_engine(
    pool: &PgPool,
    arena: &ArenaEngine,
) -> Result<usize, sqlx::Error> {
    ensure_postgres_table(pool).await?;
    let rows = load_postgres_states(pool).await?;
    let count = rows.len();
    if count > 0 {
        arena.hydrate_persisted_states(rows, None);
    }
    Ok(count)
}

fn init_json_into_engine(path: &Path, arena: &ArenaEngine) -> ArenaStorageBackend {
    let store = AtomicJsonArenaFile::new(path.to_path_buf());
    match store.load() {
        Ok(Some(snapshot)) => {
            let count = snapshot.users.len();
            let states: Vec<PersistedUserArenaState> = snapshot.users.into_values().collect();
            arena.hydrate_persisted_states(states, snapshot.latest_shadow_scoreboard);
            tracing::info!(
                "arena persistence: atomic json ({}, loaded {count} users)",
                path.display()
            );
        }
        Ok(None) => {
            tracing::info!(
                "arena persistence: atomic json ({}, fresh state)",
                path.display()
            );
        }
        Err(error) => {
            tracing::warn!(
                "failed loading arena JSON state from {} ({error}); starting empty",
                path.display()
            );
        }
    }
    ArenaStorageBackend::JsonFile(store)
}

fn spawn_persistence_worker(
    arena: ArenaEngine,
    backend: ArenaStorageBackend,
    notifier: Arc<DirtyQueueNotifier>,
    debounce: Duration,
) -> ArenaPersistenceHandle {
    let backend_kind = backend.kind();
    let (control_tx, mut control_rx) = mpsc::unbounded_channel::<WorkerCommand>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = notifier.wake.notified() => {
                    // Coalesce burst mutations during debounce window unless flush/shutdown arrives.
                    tokio::select! {
                        _ = tokio::time::sleep(debounce) => {
                            flush_pending(&arena, &backend, &notifier).await;
                        }
                        cmd = control_rx.recv() => {
                            match cmd {
                                Some(WorkerCommand::Flush(ack)) => {
                                    flush_pending(&arena, &backend, &notifier).await;
                                    let _ = ack.send(());
                                }
                                Some(WorkerCommand::Shutdown(ack)) => {
                                    flush_pending(&arena, &backend, &notifier).await;
                                    let _ = ack.send(());
                                    break;
                                }
                                None => {
                                    flush_pending(&arena, &backend, &notifier).await;
                                    break;
                                }
                            }
                        }
                    }
                }
                cmd = control_rx.recv() => {
                    match cmd {
                        Some(WorkerCommand::Flush(ack)) => {
                            flush_pending(&arena, &backend, &notifier).await;
                            let _ = ack.send(());
                        }
                        Some(WorkerCommand::Shutdown(ack)) => {
                            flush_pending(&arena, &backend, &notifier).await;
                            let _ = ack.send(());
                            break;
                        }
                        None => {
                            flush_pending(&arena, &backend, &notifier).await;
                            break;
                        }
                    }
                }
            }
        }
    });

    ArenaPersistenceHandle {
        backend_kind,
        control_tx,
    }
}

async fn flush_pending(
    arena: &ArenaEngine,
    backend: &ArenaStorageBackend,
    notifier: &DirtyQueueNotifier,
) {
    let dirty_ids = notifier.drain();
    if dirty_ids.is_empty() {
        return;
    }
    match backend {
        ArenaStorageBackend::Postgres(pool) => {
            let states = arena.export_users_states(&dirty_ids);
            if states.is_empty() {
                return;
            }
            if let Err(error) = upsert_postgres_states(pool, &states).await {
                tracing::warn!("failed persisting arena_user_state to PostgreSQL: {error}");
                notifier.requeue(&dirty_ids);
            }
        }
        ArenaStorageBackend::JsonFile(store) => {
            let snapshot = arena.export_all_persisted_state();
            let store_cloned = store.clone();
            let write_res =
                tokio::task::spawn_blocking(move || store_cloned.save_atomic(snapshot)).await;
            match write_res {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    tracing::warn!("failed persisting arena JSON snapshot: {error}");
                    notifier.requeue(&dirty_ids);
                }
                Err(join_error) => {
                    tracing::warn!("arena JSON persistence task panicked: {join_error}");
                    notifier.requeue(&dirty_ids);
                }
            }
        }
    }
}
