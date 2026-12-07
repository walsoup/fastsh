use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::fs;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use crate::runner_win::OwnedHandle;
use parking_lot::{Mutex, RwLock};
use windows_sys::Win32::Foundation::{
    GetLastError, ERROR_IO_PENDING, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, ReadDirectoryChangesW, FILE_ACTION_MODIFIED, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OVERLAPPED, FILE_LIST_DIRECTORY, FILE_NOTIFY_CHANGE_DIR_NAME,
    FILE_NOTIFY_CHANGE_FILE_NAME, FILE_NOTIFY_CHANGE_LAST_WRITE, FILE_NOTIFY_CHANGE_SIZE,
    FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Threading::{
    CreateEventW, ResetEvent, SetEvent, WaitForMultipleObjects, INFINITE,
};

const MAX_CACHE_CONTENT_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_SINGLE_CACHED_FILE_BYTES: usize = 512 * 1024;
const MAX_CACHED_TREE_ENTRIES: usize = 50_000;
const MAX_WATCHED_ROOTS: usize = 8;
/// Number of content-LRU shards. Each shard enforces
/// `MAX_CACHE_CONTENT_BYTES / CONTENT_SHARDS` (1 MiB), so the sum across
/// shards can never exceed the 64 MiB global cap.
const CONTENT_SHARDS: usize = 64;
const MAX_CANONICAL_CACHE_ENTRIES: usize = 4096;

#[derive(Clone, Debug)]
pub struct CachedFileEntry {
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub file_name: String,
    pub ext_lower: String,
    pub is_dir: bool,
    pub is_file: bool,
    pub is_symlink: bool,
}

#[allow(dead_code)]
pub struct TreeRecord {
    pub root: PathBuf,
    pub hidden: bool,
    pub no_ignore: bool,
    pub max_depth: Option<usize>,
    pub entries: Arc<Vec<CachedFileEntry>>,
    pub skipped_ignored: usize,
    pub dirty: Arc<AtomicBool>,
    pub watcher_epoch: u64,
    pub built_at: Instant,
}

#[derive(Hash, PartialEq, Eq, Clone)]
pub struct TreeKey {
    pub root: PathBuf,
    pub hidden: bool,
    pub no_ignore: bool,
    pub max_depth: Option<usize>,
}

struct FileContentEntry {
    size: u64,
    mtime_ns: u128,
    gen_num: u64,
    bytes: Arc<Vec<u8>>,
}

struct ContentLru {
    map: HashMap<String, FileContentEntry>,
    order: VecDeque<(String, u64)>,
    next_gen: u64,
    total_bytes: usize,
    max_bytes: usize,
}

#[allow(dead_code)]
impl ContentLru {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            next_gen: 0,
            total_bytes: 0,
            max_bytes,
        }
    }

    fn compact_if_needed(&mut self) {
        if self.order.len() > self.map.len().saturating_mul(2).saturating_add(1024) {
            let map = &self.map;
            self.order
                .retain(|(k, g)| map.get(k).map(|e| e.gen_num == *g).unwrap_or(false));
        }
    }

    fn insert(&mut self, key: String, size: u64, mtime_ns: u128, bytes: Arc<Vec<u8>>) {
        let blen = bytes.len();
        if blen > MAX_SINGLE_CACHED_FILE_BYTES || blen > self.max_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
        }
        while self.total_bytes + blen > self.max_bytes {
            let Some((evict_key, evict_gen)) = self.order.pop_front() else {
                break;
            };
            if self
                .map
                .get(&evict_key)
                .map(|e| e.gen_num == evict_gen)
                .unwrap_or(false)
            {
                if let Some(removed) = self.map.remove(&evict_key) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
                }
            }
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        let gen_num = self.next_gen;
        self.total_bytes += blen;
        self.order.push_back((key.clone(), gen_num));
        self.map.insert(
            key,
            FileContentEntry {
                size,
                mtime_ns,
                gen_num,
                bytes,
            },
        );
        self.compact_if_needed();
    }

    fn get_if_matching(&self, key: &str, size: u64, mtime_ns: u128) -> Option<Arc<Vec<u8>>> {
        let hit = self.map.get(key)?;
        if hit.size == size && hit.mtime_ns == mtime_ns {
            Some(hit.bytes.clone())
        } else {
            None
        }
    }

    fn get_unchecked(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.map.get(key).map(|e| e.bytes.clone())
    }

    fn remove(&mut self, key: &str) {
        if let Some(removed) = self.map.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
        }
        self.compact_if_needed();
    }

    fn remove_under(&mut self, prefix: &str) {
        let slash_prefix = format!("{}\\", prefix.trim_end_matches('\\'));
        let to_remove: Vec<String> = self
            .map
            .keys()
            .filter(|k| k.as_str() == prefix || k.starts_with(&slash_prefix))
            .cloned()
            .collect();
        for k in to_remove {
            self.remove(&k);
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

/// Fast 64-bit FNV-1a hash used for shard selection on normalized keys.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn content_shard_index(key: &str) -> usize {
    (fnv1a64(key.as_bytes()) & (CONTENT_SHARDS as u64 - 1)) as usize
}

/// 64-shard content LRU. Each shard is a [`ContentLru`] capped at
/// `MAX_CACHE_CONTENT_BYTES / CONTENT_SHARDS` bytes (1 MiB), so the global
/// 64 MiB cap and `MAX_SINGLE_CACHED_FILE_BYTES` are both strictly enforced
/// while parallel readers only contend on their own shard's lock.
struct ShardedContentLru {
    shards: Box<[RwLock<ContentLru>]>,
}

impl ShardedContentLru {
    fn new() -> Self {
        Self {
            shards: (0..CONTENT_SHARDS)
                .map(|_| RwLock::new(ContentLru::new(MAX_CACHE_CONTENT_BYTES / CONTENT_SHARDS)))
                .collect(),
        }
    }

    fn get_if_matching(&self, key: &str, size: u64, mtime_ns: u128) -> Option<Arc<Vec<u8>>> {
        self.shards[content_shard_index(key)]
            .read()
            .get_if_matching(key, size, mtime_ns)
    }

    fn get_unchecked(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.shards[content_shard_index(key)].read().get_unchecked(key)
    }

    fn insert(&self, key: String, size: u64, mtime_ns: u128, bytes: Arc<Vec<u8>>) {
        let idx = content_shard_index(&key);
        self.shards[idx].write().insert(key, size, mtime_ns, bytes);
    }

    fn remove(&self, key: &str) {
        self.shards[content_shard_index(key)].write().remove(key);
    }

    fn remove_under(&self, prefix: &str) {
        // Keys under a prefix hash across all shards, so visit every shard.
        for shard in self.shards.iter() {
            shard.write().remove_under(prefix);
        }
    }

    fn clear(&self) {
        for shard in self.shards.iter() {
            shard.write().clear();
        }
    }

    fn total_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.read().total_bytes).sum()
    }
}

/// Per-shard hit/miss counters, cache-line padded to avoid false sharing.
#[repr(align(64))]
struct ShardCounter {
    hits: AtomicU64,
    misses: AtomicU64,
}

thread_local! {
    static LRU_KEY_SCRATCH: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Normalizes `p` into `out` (cleared first) exactly as [`lru_key`] does,
/// reusing the caller's buffer instead of allocating a fresh `String`.
fn lru_key_into(p: &Path, out: &mut String) {
    out.clear();
    let s = p.to_string_lossy();
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        out.push_str(r"\\");
        for c in unc.chars() {
            out.push(if c == '/' { '\\' } else { c.to_ascii_lowercase() });
        }
        return;
    }
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    for c in stripped.chars() {
        out.push(if c == '/' { '\\' } else { c.to_ascii_lowercase() });
    }
}

/// Runs `f` with the normalized LRU key for `p` held in a thread-local
/// reusable scratch buffer, so read lookups allocate no heap `String`.
fn with_lru_key<R>(p: &Path, f: impl FnOnce(&str) -> R) -> R {
    LRU_KEY_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        lru_key_into(p, &mut buf);
        f(&buf)
    })
}

pub struct DirWatcher {
    active: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    pub(crate) tree_epoch: Arc<AtomicU64>,
    pub(crate) content_epoch: Arc<AtomicU64>,
    stop_event: Option<Arc<OwnedHandle>>,
}

impl DirWatcher {
    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        if let Some(evt) = &self.stop_event {
            if evt.is_valid() {
                unsafe {
                    SetEvent(evt.raw());
                }
            }
        }
    }
}

impl Drop for DirWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct WorkspaceCache {
    enabled: AtomicBool,
    trees: Mutex<HashMap<TreeKey, Arc<TreeRecord>>>,
    watchers: Mutex<VecDeque<(PathBuf, Arc<DirWatcher>)>>,
    contents: ShardedContentLru,
    canonical_cache: RwLock<HashMap<PathBuf, PathBuf>>,
    shard_counters: Box<[ShardCounter]>,
}

static WORKSPACE_CACHE: OnceLock<WorkspaceCache> = OnceLock::new();

pub fn global() -> &'static WorkspaceCache {
    WORKSPACE_CACHE.get_or_init(|| {
        let disabled = std::env::var("FASTSH_NO_CACHE")
            .ok()
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
        WorkspaceCache {
            enabled: AtomicBool::new(!disabled),
            trees: Mutex::new(HashMap::new()),
            watchers: Mutex::new(VecDeque::new()),
            contents: ShardedContentLru::new(),
            canonical_cache: RwLock::new(HashMap::new()),
            shard_counters: (0..CONTENT_SHARDS)
                .map(|_| ShardCounter {
                    hits: AtomicU64::new(0),
                    misses: AtomicU64::new(0),
                })
                .collect(),
        }
    })
}

fn lru_key(p: &Path) -> String {
    let mut s = String::new();
    lru_key_into(p, &mut s);
    s
}

/// Fresh (uncached) canonicalization. The `bool` reports whether
/// `canonicalize_clean` succeeded, i.e. the path existed and the result is
/// safe to memoize; fallback results for missing paths are never cached so
/// a path created later canonicalizes correctly on the next call.
fn canonical_key_uncached(p: &Path) -> (PathBuf, bool) {
    match crate::shell::canonicalize_clean(p) {
        Ok(clean) => (
            PathBuf::from(clean.to_string_lossy().replace('/', "\\")),
            true,
        ),
        Err(_) => (PathBuf::from(p.to_string_lossy().replace('/', "\\")), false),
    }
}

fn canonical_key(p: &Path) -> PathBuf {
    canonical_key_uncached(p).0
}

fn paths_ci_prefix(candidate: &Path, root: &Path) -> bool {
    let c = candidate.to_string_lossy().replace('/', "\\").to_ascii_lowercase();
    let r = root
        .to_string_lossy()
        .replace('/', "\\")
        .trim_end_matches('\\')
        .to_ascii_lowercase();
    if c == r {
        return true;
    }
    c.starts_with(&format!("{r}\\"))
}

pub(crate) fn metadata_sig(meta: &fs::Metadata) -> (u64, u128) {
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (size, mtime_ns)
}

impl WorkspaceCache {
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Cached [`canonical_key`]: repeated calls for the same input path skip
    /// the Win32 `fs::canonicalize` syscall. Entries are pruned on every
    /// mutation/invalidation path (see `prune_canonical_cache` callers) and
    /// only successful canonicalizations of existing paths are stored.
    fn canonical_key_cached(&self, p: &Path) -> PathBuf {
        if let Some(cached) = self.canonical_cache.read().get(p).cloned() {
            return cached;
        }
        let (canon, existed) = canonical_key_uncached(p);
        if existed {
            let mut map = self.canonical_cache.write();
            if map.len() >= MAX_CANONICAL_CACHE_ENTRIES {
                map.clear();
            }
            map.insert(p.to_path_buf(), canon.clone());
        }
        canon
    }

    /// Drops canonical-cache entries for `targets` themselves and anything
    /// underneath them (by input key or by resolved value), preserving
    /// symlink/mutation freshness after structural changes.
    fn prune_canonical_cache(&self, targets: &[&Path]) {
        if targets.is_empty() {
            return;
        }
        self.canonical_cache.write().retain(|k, v| {
            !targets
                .iter()
                .any(|t| paths_ci_prefix(k, t) || paths_ci_prefix(v, t))
        });
    }

    fn shard_for_path(&self, p: &Path) -> usize {
        content_shard_index(&p.to_string_lossy())
    }

    fn record_hit(&self, shard: usize) {
        self.shard_counters[shard & (CONTENT_SHARDS - 1)]
            .hits
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_miss(&self, shard: usize) {
        self.shard_counters[shard & (CONTENT_SHARDS - 1)]
            .misses
            .fetch_add(1, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub fn set_enabled(&self, val: bool) {
        self.enabled.store(val, Ordering::Relaxed);
        if !val {
            self.clear_all();
        }
    }

    #[allow(dead_code)]
    pub fn clear_all(&self) {
        self.trees.lock().clear();
        let mut w = self.watchers.lock();
        while let Some((_, dw)) = w.pop_front() {
            dw.stop();
        }
        self.contents.clear();
        self.canonical_cache.write().clear();
    }

    #[allow(dead_code)]
    pub fn unwatch_root(&self, root: &Path) {
        let key_root = canonical_key(root);
        self.trees
            .lock()
            .retain(|k, _| !paths_ci_prefix(&k.root, &key_root));
        let mut w = self.watchers.lock();
        let mut kept = VecDeque::new();
        while let Some((p, dw)) = w.pop_front() {
            if paths_ci_prefix(&p, &key_root) || paths_ci_prefix(&key_root, &p) {
                dw.stop();
            } else {
                kept.push_back((p, dw));
            }
        }
        *w = kept;
        self.prune_canonical_cache(&[root, key_root.as_path()]);
        with_lru_key(&key_root, |k| self.contents.remove_under(k));
    }

    pub fn invalidate_file_mutation(&self, path: &Path, created_or_deleted: bool) {
        if !self.is_enabled() {
            return;
        }
        let canon = canonical_key(path);
        self.prune_canonical_cache(&[path, canon.as_path()]);
        with_lru_key(path, |k| self.contents.remove(k));
        with_lru_key(&canon, |k| self.contents.remove(k));
        let name = canon
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if created_or_deleted || name == ".gitignore" || name == ".ignore" || canon.is_dir() {
            self.invalidate_tree(&canon);
        } else {
            let watchers = self.watchers.lock();
            for (p, dw) in watchers.iter() {
                if paths_ci_prefix(&canon, p) {
                    dw.content_epoch.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
    }

    pub fn invalidate_tree(&self, path: &Path) {
        if !self.is_enabled() {
            return;
        }
        let canon = canonical_key(path);
        {
            let watchers = self.watchers.lock();
            for (p, dw) in watchers.iter() {
                if paths_ci_prefix(&canon, p) || paths_ci_prefix(p, &canon) {
                    dw.tree_epoch.fetch_add(1, Ordering::AcqRel);
                    dw.content_epoch.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
        let trees = self.trees.lock();
        for (k, rec) in trees.iter() {
            if paths_ci_prefix(&canon, &k.root) || paths_ci_prefix(&k.root, &canon) {
                rec.dirty.store(true, Ordering::Release);
            }
        }
        drop(trees);
        self.prune_canonical_cache(&[path, canon.as_path()]);
        with_lru_key(path, |k| self.contents.remove_under(k));
        with_lru_key(&canon, |k| self.contents.remove_under(k));
    }

    /// Starts or attaches an active watcher before beginning a tree walk, capturing its epoch.
    pub fn begin_watched_walk(&self, root: &Path) -> Option<(Arc<DirWatcher>, u64)> {
        if !self.is_enabled() {
            return None;
        }
        let canon_root = self.canonical_key_cached(root);
        if !canon_root.is_dir() {
            return None;
        }
        let dw = self.ensure_watcher(&canon_root);
        if !dw.active.load(Ordering::Acquire) {
            return None;
        }
        let epoch = dw.tree_epoch.load(Ordering::Acquire);
        Some((dw, epoch))
    }

    /// Returns cached tree entries if the directory has an active non-dirty watcher at matching epoch.
    pub fn get_tree(
        &self,
        root: &Path,
        hidden: bool,
        no_ignore: bool,
        max_depth: Option<usize>,
    ) -> Option<Arc<TreeRecord>> {
        if !self.is_enabled() {
            return None;
        }
        let key = TreeKey {
            root: self.canonical_key_cached(root),
            hidden,
            no_ignore,
            max_depth,
        };
        let counter_shard = self.shard_for_path(&key.root);
        let current_epoch = {
            let watchers = self.watchers.lock();
            watchers
                .iter()
                .find(|(p, _)| *p == key.root)
                .and_then(|(_, w)| {
                    if w.active.load(Ordering::Acquire) {
                        Some(w.tree_epoch.load(Ordering::Acquire))
                    } else {
                        None
                    }
                })
        };

        let Some(watcher_epoch) = current_epoch else {
            self.record_miss(counter_shard);
            return None;
        };

        let guard = self.trees.lock();
        if let Some(rec) = guard.get(&key) {
            if !rec.dirty.load(Ordering::Acquire) && rec.watcher_epoch == watcher_epoch {
                self.record_hit(counter_shard);
                return Some(rec.clone());
            }
        }
        self.record_miss(counter_shard);
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put_tree(
        &self,
        root: &Path,
        hidden: bool,
        no_ignore: bool,
        max_depth: Option<usize>,
        mut entries: Vec<CachedFileEntry>,
        skipped_ignored: usize,
        walk_ticket: Option<(Arc<DirWatcher>, u64)>,
    ) {
        if !self.is_enabled() || entries.len() > MAX_CACHED_TREE_ENTRIES {
            return;
        }
        let canon_root = self.canonical_key_cached(root);
        if !canon_root.is_dir() {
            return;
        }
        let (dw, walk_epoch) = match walk_ticket {
            Some((dw, epoch)) => {
                if !dw.active.load(Ordering::Acquire)
                    || dw.tree_epoch.load(Ordering::Acquire) != epoch
                {
                    return;
                }
                (dw, epoch)
            }
            None => {
                let dw = self.ensure_watcher(&canon_root);
                if !dw.active.load(Ordering::Acquire) {
                    return;
                }
                let ep = dw.tree_epoch.load(Ordering::Acquire);
                (dw, ep)
            }
        };

        for e in &mut entries {
            if !e.rel_path.is_empty() && e.rel_path != "." && !e.rel_path.starts_with("..") {
                e.abs_path = canon_root.join(e.rel_path.replace('/', "\\"));
            }
        }

        if dw.tree_epoch.load(Ordering::Acquire) != walk_epoch {
            return;
        }

        let key = TreeKey {
            root: canon_root.clone(),
            hidden,
            no_ignore,
            max_depth,
        };
        let rec = Arc::new(TreeRecord {
            root: canon_root,
            hidden,
            no_ignore,
            max_depth,
            entries: Arc::new(entries),
            skipped_ignored,
            dirty: Arc::new(AtomicBool::new(false)),
            watcher_epoch: walk_epoch,
            built_at: Instant::now(),
        });
        let mut trees = self.trees.lock();
        if trees.len() >= 24 && !trees.contains_key(&key) {
            trees.clear();
        }
        trees.insert(key, rec);
    }

    fn ensure_watcher(&self, canon_root: &Path) -> Arc<DirWatcher> {
        let mut evicted_roots = Vec::new();
        {
            let mut watchers = self.watchers.lock();
            let mut i = 0;
            while i < watchers.len() {
                if !watchers[i].1.active.load(Ordering::Acquire)
                    || watchers[i].1.stop.load(Ordering::Acquire)
                {
                    if let Some((dead_root, dead_w)) = watchers.remove(i) {
                        dead_w.stop();
                        evicted_roots.push(dead_root);
                    }
                } else {
                    i += 1;
                }
            }
            if let Some((_, existing)) = watchers.iter().find(|(p, _)| p == canon_root) {
                let ret = existing.clone();
                drop(watchers);
                for old_root in evicted_roots {
                    self.trees.lock().retain(|k, _| k.root != old_root);
                    self.prune_canonical_cache(&[old_root.as_path()]);
                    with_lru_key(&old_root, |k| self.contents.remove_under(k));
                }
                return ret;
            }

            while watchers.len() >= MAX_WATCHED_ROOTS {
                if let Some((old_root, old_w)) = watchers.pop_front() {
                    old_w.stop();
                    evicted_roots.push(old_root);
                }
            }

            let watcher = spawn_dir_watcher(canon_root.to_path_buf());
            if watcher.active.load(Ordering::Acquire) {
                watchers.push_back((canon_root.to_path_buf(), watcher.clone()));
            }
            drop(watchers);
            for old_root in evicted_roots {
                self.trees.lock().retain(|k, _| k.root != old_root);
                self.prune_canonical_cache(&[old_root.as_path()]);
                with_lru_key(&old_root, |k| self.contents.remove_under(k));
            }
            watcher
        }
    }

    /// Fast O(1) read-lock cache lookup returning `None` on miss (used for cache-only fast path).
    pub fn get_cached_bytes(&self, path: &Path) -> Option<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return None;
        }
        with_lru_key(path, |key| {
            let hit = self.contents.get_unchecked(key);
            if hit.is_some() {
                self.record_hit(content_shard_index(key));
            }
            hit
        })
    }

    /// Reads file bytes with metadata validation against the hot LRU cache.
    pub fn read_file_verified(&self, path: &Path) -> std::io::Result<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return fs::read(path).map(Arc::new);
        }
        let canon = self.canonical_key_cached(path);
        let counter_shard = self.shard_for_path(&canon);
        let meta = fs::metadata(&canon)?;
        let (size, mtime_ns) = metadata_sig(&meta);
        if size as usize <= MAX_SINGLE_CACHED_FILE_BYTES {
            let hit = with_lru_key(&canon, |key| {
                self.contents.get_if_matching(key, size, mtime_ns)
            });
            if let Some(hit) = hit {
                self.record_hit(counter_shard);
                return Ok(hit);
            }
        }
        self.record_miss(counter_shard);
        let bytes = Arc::new(fs::read(&canon)?);
        if bytes.len() <= MAX_SINGLE_CACHED_FILE_BYTES
            && memchr::memchr(0, &bytes[..bytes.len().min(8192)]).is_none()
        {
            // Miss path only: materialize the owned key to store in the LRU.
            let key = with_lru_key(&canon, |k| k.to_string());
            self.contents.insert(key, size, mtime_ns, bytes.clone());
        }
        Ok(bytes)
    }

    /// Fast hot-walk file read when `ReadDirectoryChangesW` guarantees eviction on writes.
    pub fn read_file_for_watched_walk(&self, path: &Path) -> std::io::Result<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return fs::read(path).map(Arc::new);
        }
        let counter_shard = self.shard_for_path(path);
        let hit = with_lru_key(path, |key| self.contents.get_unchecked(key));
        if let Some(hit) = hit {
            self.record_hit(counter_shard);
            return Ok(hit);
        }
        self.record_miss(counter_shard);
        let mut file = fs::File::open(path)?;
        let meta = file.metadata()?;
        let (size, mtime_ns) = metadata_sig(&meta);
        let mut raw = Vec::with_capacity(size.min(MAX_SINGLE_CACHED_FILE_BYTES as u64) as usize);
        std::io::Read::read_to_end(&mut file, &mut raw)?;
        let bytes = Arc::new(raw);
        if bytes.len() <= MAX_SINGLE_CACHED_FILE_BYTES
            && memchr::memchr(0, &bytes[..bytes.len().min(8192)]).is_none()
        {
            // Miss path only: materialize the owned key to store in the LRU.
            let key = with_lru_key(path, |k| k.to_string());
            self.contents.insert(key, size, mtime_ns, bytes.clone());
        }
        Ok(bytes)
    }

    pub fn put_file_bytes_batch(&self, items: Vec<(PathBuf, u64, u128, Arc<Vec<u8>>)>) {
        if !self.is_enabled() || items.is_empty() {
            return;
        }
        for (p, size, mtime_ns, bytes) in items {
            if bytes.len() <= MAX_SINGLE_CACHED_FILE_BYTES {
                self.contents
                    .insert(lru_key(&p), size, mtime_ns, bytes);
            }
        }
    }

    pub fn stats_summary(&self) -> (usize, usize, usize, u64, u64) {
        let tree_count = self.trees.lock().len();
        let entry_count: usize = self.trees.lock().values().map(|r| r.entries.len()).sum();
        let lru_bytes = self.contents.total_bytes();
        let hits: u64 = self
            .shard_counters
            .iter()
            .map(|c| c.hits.load(Ordering::Relaxed))
            .sum();
        let misses: u64 = self
            .shard_counters
            .iter()
            .map(|c| c.misses.load(Ordering::Relaxed))
            .sum();
        (tree_count, entry_count, lru_bytes, hits, misses)
    }
}

fn spawn_dir_watcher(root: PathBuf) -> Arc<DirWatcher> {
    let active = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let tree_epoch = Arc::new(AtomicU64::new(1));
    let content_epoch = Arc::new(AtomicU64::new(1));

    let wide: Vec<u16> = root
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dir_raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_LIST_DIRECTORY,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
            null_mut(),
        )
    };
    if dir_raw == INVALID_HANDLE_VALUE || dir_raw.is_null() {
        return Arc::new(DirWatcher {
            active,
            stop,
            tree_epoch,
            content_epoch,
            stop_event: None,
        });
    }
    let dir_handle = Arc::new(OwnedHandle(dir_raw));

    let io_raw = unsafe { CreateEventW(null(), 1, 0, null()) };
    let stop_raw = unsafe { CreateEventW(null(), 1, 0, null()) };
    if io_raw.is_null() || stop_raw.is_null() {
        if !io_raw.is_null() {
            drop(OwnedHandle(io_raw));
        }
        if !stop_raw.is_null() {
            drop(OwnedHandle(stop_raw));
        }
        return Arc::new(DirWatcher {
            active,
            stop,
            tree_epoch,
            content_epoch,
            stop_event: None,
        });
    }
    let io_event = Arc::new(OwnedHandle(io_raw));
    let stop_event = Arc::new(OwnedHandle(stop_raw));

    let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);

    let active_t = active.clone();
    let stop_t = stop.clone();
    let tree_ep_t = tree_epoch.clone();
    let content_ep_t = content_epoch.clone();
    let dir_t = dir_handle.clone();
    let io_t = io_event.clone();
    let stop_ev_t = stop_event.clone();
    let root_t = root.clone();

    thread::spawn(move || {
        let mut buf = vec![0u32; 16 * 1024]; // 64 KB, 4-byte aligned
        let filter = FILE_NOTIFY_CHANGE_FILE_NAME
            | FILE_NOTIFY_CHANGE_DIR_NAME
            | FILE_NOTIFY_CHANGE_LAST_WRITE
            | FILE_NOTIFY_CHANGE_SIZE;
        let mut armed_sent = false;

        while !stop_t.load(Ordering::Acquire) {
            unsafe {
                ResetEvent(io_t.raw());
            }
            let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
            ov.hEvent = io_t.raw();

            let ok = unsafe {
                ReadDirectoryChangesW(
                    dir_t.raw(),
                    buf.as_mut_ptr() as *mut core::ffi::c_void,
                    (buf.len() * std::mem::size_of::<u32>()) as u32,
                    1,
                    filter,
                    null_mut(),
                    &mut ov,
                    None,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                if err != ERROR_IO_PENDING {
                    if !armed_sent {
                        let _ = ready_tx.send(false);
                    }
                    break;
                }
            }
            if !armed_sent {
                armed_sent = true;
                active_t.store(true, Ordering::Release);
                let _ = ready_tx.send(true);
            }

            let handles = [io_t.raw(), stop_ev_t.raw()];
            let wait_res = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
            if wait_res != WAIT_OBJECT_0 || stop_t.load(Ordering::Acquire) {
                unsafe {
                    CancelIoEx(dir_t.raw(), &ov);
                    let mut dummy: u32 = 0;
                    GetOverlappedResult(dir_t.raw(), &ov, &mut dummy, 1);
                }
                break;
            }

            let mut returned: u32 = 0;
            let got = unsafe { GetOverlappedResult(dir_t.raw(), &ov, &mut returned, 1) };
            if got == 0 || stop_t.load(Ordering::Acquire) {
                break;
            }
            if returned == 0 {
                tree_ep_t.fetch_add(1, Ordering::AcqRel);
                content_ep_t.fetch_add(1, Ordering::AcqRel);
                with_lru_key(&root_t, |k| global().contents.remove_under(k));
                global().prune_canonical_cache(&[root_t.as_path()]);
                continue;
            }

            let ret_len = (returned as usize).min(buf.len() * std::mem::size_of::<u32>());
            let buf_bytes =
                unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, ret_len) };

            let mut offset = 0usize;
            let mut structural_change = false;
            loop {
                if offset.saturating_add(12) > ret_len {
                    break;
                }
                let next_entry =
                    u32::from_le_bytes(buf_bytes[offset..offset + 4].try_into().unwrap()) as usize;
                let action =
                    u32::from_le_bytes(buf_bytes[offset + 4..offset + 8].try_into().unwrap());
                let name_len =
                    u32::from_le_bytes(buf_bytes[offset + 8..offset + 12].try_into().unwrap())
                        as usize;
                let name_start = offset + 12;
                let name_end = name_start.saturating_add(name_len);
                if name_end > ret_len {
                    break;
                }
                let mut wide_name = Vec::with_capacity(name_len / 2);
                for chunk in buf_bytes[name_start..name_end].as_chunks::<2>().0 {
                    wide_name.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                let rel = OsString::from_wide(&wide_name);
                let full_changed = root_t.join(&rel);
                with_lru_key(&full_changed, |k| global().contents.remove(k));
                global().prune_canonical_cache(&[full_changed.as_path()]);
                content_ep_t.fetch_add(1, Ordering::AcqRel);

                let rel_lower = rel.to_string_lossy().to_ascii_lowercase();
                if action != FILE_ACTION_MODIFIED
                    || rel_lower.ends_with(".gitignore")
                    || rel_lower.ends_with(".ignore")
                {
                    structural_change = true;
                }

                if next_entry == 0 {
                    break;
                }
                if next_entry < 12 || offset.saturating_add(next_entry) > ret_len {
                    break;
                }
                offset += next_entry;
            }

            if structural_change {
                tree_ep_t.fetch_add(1, Ordering::AcqRel);
            }
        }

        active_t.store(false, Ordering::Release);
    });

    let _ = ready_rx.recv_timeout(Duration::from_millis(500));

    Arc::new(DirWatcher {
        active,
        stop,
        tree_epoch,
        content_epoch,
        stop_event: Some(stop_event),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_invalidates_synchronously_and_via_watcher() {
        let base = std::env::temp_dir().join(format!("fastsh_wcache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let file = base.join("sample.txt");
        fs::write(&file, "v1\n").unwrap();

        let cache = global();
        assert!(cache.is_enabled());
        let d1 = cache.read_file_verified(&file).unwrap();
        assert_eq!(&*d1, b"v1\n");

        fs::write(&file, "v2_updated\n").unwrap();
        let d2 = cache.read_file_verified(&file).unwrap();
        assert_eq!(&*d2, b"v2_updated\n");

        cache.unwatch_root(&base);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn lru_key_normalizes_unc_and_lru_evicts_old_entries() {
        assert_eq!(
            lru_key(Path::new(r"\\?\UNC\Server\Share\Repo\File.RS")),
            r"\\server\share\repo\file.rs"
        );
        assert_eq!(
            lru_key(Path::new(r"\\?\F:\Repos\Fastsh\SRC\Main.rs")),
            r"f:\repos\fastsh\src\main.rs"
        );

        let mut lru = ContentLru::new(10);
        lru.insert("a".into(), 1, 0, Arc::new(vec![1; 6]));
        lru.insert("b".into(), 1, 0, Arc::new(vec![2; 6]));
        // 'a' should be evicted because max_bytes is 10
        assert!(lru.get_if_matching("a", 1, 0).is_none());
        assert!(lru.get_if_matching("b", 1, 0).is_some());
    }

    #[test]
    fn stale_walk_epoch_rejects_outdated_tree_snapshot() {
        let base = std::env::temp_dir().join(format!("fastsh_wcache_epoch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let f = base.join("a.txt");
        fs::write(&f, "hello\n").unwrap();

        let cache = global();
        let ticket = cache.begin_watched_walk(&base).unwrap();
        // Bump tree_epoch via synchronous tree mutation before stale walk commits
        cache.invalidate_tree(&base);
        cache.put_tree(
            &base,
            false,
            false,
            None,
            vec![CachedFileEntry {
                abs_path: f.clone(),
                rel_path: "a.txt".into(),
                file_name: "a.txt".into(),
                ext_lower: "txt".into(),
                is_dir: false,
                is_file: true,
                is_symlink: false,
            }],
            0,
            Some(ticket),
        );
        assert!(cache.get_tree(&base, false, false, None).is_none());

        cache.unwatch_root(&base);
        let _ = fs::remove_dir_all(&base);
    }
}
