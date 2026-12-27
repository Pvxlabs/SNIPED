//! Non-blocking persistence notification hook and atomic JSON file store.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use uuid::Uuid;

use crate::types::{now_iso, PersistedArenaSnapshot};

pub const DEFAULT_ARENA_STATE_PATH: &str = "./data/arena_state.json";

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Lightweight non-blocking hook notified whenever a user's durable arena state changes.
pub trait ArenaPersistenceNotifier: Send + Sync {
    fn notify_dirty(&self, user_id: Uuid);
}

/// Atomic temp-file + `fsync` + `rename` JSON store for zero-DB deployments.
#[derive(Debug, Clone)]
pub struct AtomicJsonArenaFile {
    path: PathBuf,
}

impl AtomicJsonArenaFile {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<Option<PersistedArenaSnapshot>, String> {
        if !self.path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&self.path)
            .map_err(|err| format!("failed reading arena state {}: {err}", self.path.display()))?;
        if bytes.iter().all(|byte| byte.is_ascii_whitespace()) {
            return Ok(None);
        }
        let snapshot: PersistedArenaSnapshot = serde_json::from_slice(&bytes)
            .map_err(|err| format!("failed parsing arena state {}: {err}", self.path.display()))?;
        Ok(Some(snapshot))
    }

    pub fn save_atomic(&self, mut snapshot: PersistedArenaSnapshot) -> Result<(), String> {
        snapshot.version = 1;
        if snapshot.updated_at.is_empty() {
            snapshot.updated_at = now_iso();
        }
        let parent = self
            .path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed creating arena state directory {}: {err}",
                parent.display()
            )
        })?;
        let file_name = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("arena_state.json");
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

        let serialized = serde_json::to_vec_pretty(&snapshot)
            .map_err(|err| format!("failed serializing arena state JSON: {err}"))?;

        let write_result = (|| -> Result<(), std::io::Error> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&serialized)?;
            file.sync_all()?;
            fs::rename(&tmp_path, &self.path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "failed writing atomic arena state {}: {err}",
                self.path.display()
            ));
        }
        Ok(())
    }
}
