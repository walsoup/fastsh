use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::future::join_all;
use htmd::node::Node;
use htmd::element_handler::{ElementHandler, HandlerResult, Handlers};
use htmd::{Element, HtmlToMarkdown};
use parking_lot::RwLock;
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ETAG, IF_NONE_MATCH, LOCATION};
use reqwest::{Client, Method, StatusCode, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::digest::{self, DocKind, JumpHint};
use crate::output;
use crate::shell::SourceRef;

#[allow(dead_code)]
pub const DEFAULT_FETCH_MAX_CHARS: usize = 24_000;
const MAX_TEXT_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_BINARY_SAVE_BYTES: usize = 50 * 1024 * 1024;
const CACHE_TTL_SECS: u64 = 3600;
const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 3_000;
const DEFAULT_TOTAL_TIMEOUT_MS: u64 = 8_000;
const MAX_MEM_CACHE_ENTRIES: usize = 64;

#[derive(Clone)]
struct MemCacheEntry {
    ts: u64,
    original_bytes: usize,
    kind: String,
    final_url: String,
    x_markdown_tokens: Option<String>,
    is_link_hub: bool,
    cache_path: PathBuf,
    body: Arc<str>,
    /// Lazily cached pre-stripped display body (for this entry's requested
    /// URL with `raw=false, keep_links=false`), avoiding re-running
    /// `Url::parse` + `is_link_hub` + `strip_doc_links_for_display`.
    display_body: Option<Arc<str>>,
}

struct WebRuntime {
    client: Client,
    cache_dir: PathBuf,
    mem_cache: RwLock<HashMap<String, MemCacheEntry>>,
}

static WEB_RUNTIME: OnceLock<Result<WebRuntime, String>> = OnceLock::new();

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn web_runtime() -> Result<&'static WebRuntime, String> {
    WEB_RUNTIME
        .get_or_init(|| {
            let mut headers = HeaderMap::new();
            headers.insert(
                ACCEPT,
                HeaderValue::from_static(
                    "text/markdown, text/plain;q=0.9, text/html;q=0.8, application/json;q=0.7, */*;q=0.5",
                ),
            );
            let client = Client::builder()
                .connect_timeout(Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS))
                .timeout(Duration::from_millis(DEFAULT_TOTAL_TIMEOUT_MS))
                .http2_adaptive_window(true)
                .pool_max_idle_per_host(16)
                .redirect(reqwest::redirect::Policy::none())
                .user_agent(concat!("fastsh/", env!("CARGO_PKG_VERSION"), " (Windows NT 10.0; Win64; x64)"))
                .default_headers(headers)
                .build()
                .map_err(|e| format!("failed to build HTTP client: {e}"))?;

            let cache_dir = default_cache_dir();
            Ok(WebRuntime {
                client,
                cache_dir,
                mem_cache: RwLock::new(HashMap::new()),
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

fn default_cache_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("fastsh").join("cache").join("web");
        }
    }
    std::env::temp_dir().join("fastsh-web-cache")
}

/// Pure-Rust 128-bit FNV-1a hex digest for compact cache keys without extra crates.
fn cache_key(url: &str, raw: bool) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0xaf63_bd4c_8601_b7df;
    let mode_byte = if raw { 1u8 } else { 0u8 };
    for &b in std::iter::once(&mode_byte).chain(url.as_bytes()) {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= b as u64;
    }
    format!("{h1:016x}{h2:016x}")
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Serialize, Deserialize)]
struct CacheMeta {
    url: String,
    #[serde(default)]
    final_url: String,
    status: u16,
    original_bytes: usize,
    cleaned_bytes: usize,
    kind: String,
    cached_at_secs: u64,
    #[serde(default)]
    etag: Option<String>,
    #[serde(default)]
    x_markdown_tokens: Option<String>,
    #[serde(default)]
    is_link_hub: bool,
}

#[derive(Clone)]
struct CachedRecord {
    body: Arc<str>,
    display_body: Option<Arc<str>>,
    original_bytes: usize,
    kind: String,
    final_url: String,
    etag: Option<String>,
    x_markdown_tokens: Option<String>,
    is_link_hub: bool,
    cache_path: PathBuf,
}

enum CacheLookup {
    Fresh(CachedRecord),
    Expired(CachedRecord),
    Miss,
}

fn insert_mem_cache(rt: &WebRuntime, key: String, entry: MemCacheEntry) {
    let mut mem = rt.mem_cache.write();
    if mem.len() >= MAX_MEM_CACHE_ENTRIES && !mem.contains_key(&key) {
        mem.clear();
    }
    mem.insert(key, entry);
}

/// Stores a lazily computed display body on an existing mem-cache entry
/// (first writer wins); a no-op if the entry vanished or already has one.
fn store_mem_display_body(rt: &WebRuntime, key: &str, display_body: Arc<str>) {
    let mut mem = rt.mem_cache.write();
    if let Some(entry) = mem.get_mut(key) {
        if entry.display_body.is_none() {
            entry.display_body = Some(display_body);
        }
    }
}

fn read_cache_status(rt: &WebRuntime, url: &str, raw: bool) -> CacheLookup {
    let key = cache_key(url, raw);
    let now = now_unix_secs();
    {
        let mem = rt.mem_cache.read();
        if let Some(hit) = mem.get(&key) {
            if now.saturating_sub(hit.ts) < CACHE_TTL_SECS {
                return CacheLookup::Fresh(CachedRecord {
                    body: Arc::clone(&hit.body),
                    display_body: hit.display_body.clone(),
                    original_bytes: hit.original_bytes,
                    kind: hit.kind.clone(),
                    final_url: hit.final_url.clone(),
                    etag: None,
                    x_markdown_tokens: hit.x_markdown_tokens.clone(),
                    is_link_hub: hit.is_link_hub,
                    cache_path: hit.cache_path.clone(),
                });
            }
        }
    }

    // Legacy `.cache` cleanup happens only in `write_cache`; stat-ing for it
    // on every miss here would cost an extra syscall per cache miss.

    let meta_path = rt.cache_dir.join(format!("{key}.meta.json"));
    let body_path = rt.cache_dir.join(format!("{key}.txt"));
    let Ok(meta_str) = fs::read_to_string(&meta_path) else {
        return CacheLookup::Miss;
    };
    let Ok(meta) = serde_json::from_str::<CacheMeta>(&meta_str) else {
        return CacheLookup::Miss;
    };
    let Ok(body) = fs::read_to_string(&body_path) else {
        return CacheLookup::Miss;
    };
    if meta.url != url || meta.cleaned_bytes != body.len() {
        return CacheLookup::Miss;
    }

    let final_url = if meta.final_url.is_empty() {
        meta.url.clone()
    } else {
        meta.final_url
    };
    let orig_b = meta.original_bytes.max(body.len());
    let body_arc: Arc<str> = Arc::from(body.as_str());
    let rec = CachedRecord {
        body: Arc::clone(&body_arc),
        display_body: None,
        original_bytes: orig_b,
        kind: meta.kind.clone(),
        final_url: final_url.clone(),
        etag: meta.etag,
        x_markdown_tokens: meta.x_markdown_tokens.clone(),
        is_link_hub: meta.is_link_hub,
        cache_path: body_path.clone(),
    };
    if now.saturating_sub(meta.cached_at_secs) < CACHE_TTL_SECS {
        insert_mem_cache(
            rt,
            key,
            MemCacheEntry {
                ts: meta.cached_at_secs,
                original_bytes: orig_b,
                kind: meta.kind,
                final_url,
                x_markdown_tokens: meta.x_markdown_tokens,
                is_link_hub: meta.is_link_hub,
                cache_path: body_path,
                body: body_arc,
                display_body: None,
            },
        );
        CacheLookup::Fresh(rec)
    } else {
        CacheLookup::Expired(rec)
    }
}

fn read_cached_body_by_path(
    url: &str,
    raw: bool,
    cache_path: Option<&Path>,
) -> Option<Arc<str>> {
    if let Ok(rt) = web_runtime() {
        let key = cache_key(url, raw);
        let mem = rt.mem_cache.read();
        if let Some(hit) = mem.get(&key) {
            return Some(Arc::clone(&hit.body));
        }
    }
    cache_path
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|s| Arc::from(s.as_str()))
}

pub(crate) fn read_cached_display_body(
    url: &str,
    raw: bool,
    keep_links: bool,
    cache_path: Option<&Path>,
) -> Option<String> {
    if raw || keep_links {
        return read_cached_body_by_path(url, raw, cache_path).map(|b| b.to_string());
    }
    // Stripped-display mode: on a warm mem-cache hit, reuse (or lazily
    // compute and cache) the entry's pre-stripped display body so repeated
    // calls skip `Url::parse` + `is_link_hub` + link stripping entirely.
    if let Ok(rt) = web_runtime() {
        let key = cache_key(url, raw);
        let warm: Option<(Arc<str>, Option<Arc<str>>)> = {
            let mem = rt.mem_cache.read();
            mem.get(&key)
                .map(|hit| (Arc::clone(&hit.body), hit.display_body.clone()))
        };
        if let Some((body, display_body)) = warm {
            if let Some(display) = display_body {
                return Some(display.to_string());
            }
            let base = Url::parse(url).ok();
            let hub = is_link_hub(url, &body);
            let stripped = strip_doc_links_for_display(&body, base.as_ref(), hub, false);
            store_mem_display_body(rt, &key, Arc::from(stripped.as_str()));
            return Some(stripped);
        }
    }
    // Disk fallback (also when the runtime is unavailable): same stripping
    // computation as before, without populating the mem cache.
    let body = read_cached_body_by_path(url, raw, cache_path)?;
    let base = Url::parse(url).ok();
    let hub = is_link_hub(url, &body);
    Some(strip_doc_links_for_display(&body, base.as_ref(), hub, keep_links))
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.tmp.{}.{seq}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("cache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = File::create(&tmp_path).and_then(|mut f| {
        f.write_all(bytes)?;
        f.flush()
    });
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(path);
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_cache(
    rt: &WebRuntime,
    url: &str,
    final_url: &str,
    raw: bool,
    status: u16,
    original_bytes: usize,
    kind: &str,
    etag: Option<String>,
    x_markdown_tokens: Option<String>,
    is_link_hub: bool,
    body: &str,
) -> PathBuf {
    let key = cache_key(url, raw);
    let now = now_unix_secs();
    let body_path = rt.cache_dir.join(format!("{key}.txt"));
    let meta_path = rt.cache_dir.join(format!("{key}.meta.json"));
    let legacy_path = rt.cache_dir.join(format!("{key}.cache"));

    insert_mem_cache(
        rt,
        key,
        MemCacheEntry {
            ts: now,
            original_bytes,
            kind: kind.to_string(),
            final_url: final_url.to_string(),
            x_markdown_tokens: x_markdown_tokens.clone(),
            is_link_hub,
            cache_path: body_path.clone(),
            body: Arc::from(body),
            display_body: None,
        },
    );

    if fs::create_dir_all(&rt.cache_dir).is_err() {
        return body_path;
    }
    let meta = CacheMeta {
        url: url.to_string(),
        final_url: final_url.to_string(),
        status,
        original_bytes,
        cleaned_bytes: body.len(),
        kind: kind.to_string(),
        cached_at_secs: now,
        etag,
        x_markdown_tokens,
        is_link_hub,
    };
    if let Ok(meta_json) = serde_json::to_string(&meta) {
        if atomic_write_file(&body_path, body.as_bytes()).is_ok() {
            let _ = atomic_write_file(&meta_path, meta_json.as_bytes());
        }
    }
    if legacy_path.exists() {
        let _ = fs::remove_file(&legacy_path);
    }
    body_path
}

#[derive(Debug, Clone)]
pub struct FetchOptions {
    pub url: String,
    pub raw: bool,
    pub fresh: bool,
    pub keep_links: bool,
    pub max_chars: usize,
    pub lines: Option<(usize, usize)>,
    pub find: Option<String>,
    pub section: Option<String>,
    pub query: Option<String>,
    pub timeout_ms: Option<u64>,
    pub out_file: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct FetchResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub web_tag: String,
    pub elapsed_ms: u128,
    pub source_ref: Option<SourceRef>,
    pub original_bytes: usize,
    pub from_cache: bool,
}

fn is_private_or_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let oct = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || (oct[0] == 100 && (oct[1] & 0xc0) == 64) // CGNAT 100.64.0.0/10
                || (oct[0] == 192 && oct[1] == 0 && oct[2] == 2) // TEST-NET-1
                || (oct[0] == 198 && (oct[1] & 0xfe) == 18) // benchmarking 198.18.0.0/15
                || (oct[0] == 198 && oct[1] == 51 && oct[2] == 100)
                || (oct[0] == 203 && oct[1] == 0 && oct[2] == 113)
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_private_or_loopback_ip(IpAddr::V4(mapped));
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg[0] & 0xfe00) == 0xfc00 // ULA fc00::/7
                || (seg[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
        }
    }
}

fn is_disallowed_hostname(host: &str) -> bool {
    let low = host.trim_end_matches('.').to_ascii_lowercase();
    low.is_empty()
        || low == "localhost"
        || low.ends_with(".localhost")
        || low.ends_with(".local")
        || low.ends_with(".internal")
        || low == "metadata"
}

pub(crate) async fn validate_url_ssrf(url_str: &str, allow_local: bool) -> Result<Url, String> {
    let parsed = Url::parse(url_str)
        .map_err(|_| format!("fetch: invalid URL '{url_str}' (expected http:// or https://)"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "fetch: invalid URL scheme '{}' (expected http:// or https://)",
            parsed.scheme()
        ));
    }
    if allow_local {
        return Ok(parsed);
    }
    let host_str = parsed
        .host_str()
        .ok_or_else(|| format!("fetch: missing host in URL '{url_str}'"))?;
    if is_disallowed_hostname(host_str) {
        return Err(format!(
            "[blocked by SSRF guard: private/loopback host '{host_str}' is not allowed]"
        ));
    }
    let clean_ip_host = host_str.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = clean_ip_host.parse::<IpAddr>() {
        if is_private_or_loopback_ip(ip) {
            return Err(format!(
                "[blocked by SSRF guard: private/loopback IP '{ip}' is not allowed]"
            ));
        }
        return Ok(parsed);
    }
    let port = parsed.port_or_known_default().unwrap_or(80);
    if let Ok(addrs) = tokio::net::lookup_host((host_str, port)).await {
        for addr in addrs {
            if is_private_or_loopback_ip(addr.ip()) {
                return Err(format!(
                    "[blocked by SSRF guard: host '{host_str}' resolves to private/loopback IP '{}']",
                    addr.ip()
                ));
            }
        }
    }
    Ok(parsed)
}

fn fail_fetch(start: Instant, err: String, exit_code: i32, web_tag: &str) -> FetchResult {
    FetchResult {
        stdout: String::new(),
        stderr: if err.ends_with('\n') || err.is_empty() { err } else { format!("{err}\n") },
        exit_code,
        web_tag: web_tag.to_string(),
        elapsed_ms: start.elapsed().as_millis(),
        source_ref: None,
        original_bytes: 0,
        from_cache: false,
    }
}

fn build_source_ref(
    opts: &FetchOptions,
    cache_path: PathBuf,
    kind: &str,
) -> Option<SourceRef> {
    if opts.out_file.is_some() {
        return None;
    }
    let filtered = opts.section.is_some()
        || opts.find.is_some()
        || opts.lines.is_some()
        || opts.max_chars > 0;
    Some(SourceRef {
        url: opts.url.clone(),
        cache_path: Some(cache_path),
        kind: kind.to_string(),
        query: opts.query.clone(),
        keep_links: opts.keep_links,
        filtered,
    })
}

fn arxiv_pdf_hint(url: &Url, mime: &str) -> String {
    if mime != "application/pdf" {
        return String::new();
    }
    let host = url.host_str().unwrap_or("");
    if host.eq_ignore_ascii_case("arxiv.org") || host.eq_ignore_ascii_case("www.arxiv.org") {
        if let Some(rest) = url.path().strip_prefix("/pdf/") {
            let id = rest.trim_end_matches(".pdf").trim_matches('/');
            if !id.is_empty() {
                return format!(" — tip: try `fetch https://arxiv.org/html/{id}` for clean text");
            }
        }
    }
    String::new()
}

pub async fn fetch_url(opts: FetchOptions) -> FetchResult {
    fetch_url_internal(opts, true, true).await
}

async fn fetch_url_internal(
    opts: FetchOptions,
    allow_local_initial: bool,
    allow_long_url_in_hints: bool,
) -> FetchResult {
    let start = Instant::now();
    let rt = match web_runtime() {
        Ok(r) => r,
        Err(e) => return fail_fetch(start, format!("fetch: {e}"), 1, "web · error"),
    };

    if !opts.url.starts_with("http://") && !opts.url.starts_with("https://") {
        return fail_fetch(
            start,
            format!("fetch: invalid URL '{}' (expected http:// or https://)", opts.url),
            2,
            "web · invalid url",
        );
    }

    if let Err(msg) = validate_url_ssrf(&opts.url, allow_local_initial).await {
        return fail_fetch(start, msg, 2, "web · blocked");
    }

    // Fast path: in-memory + local TTL disk cache (< 1 ms)
    let mut expired_cached: Option<CachedRecord> = None;
    if !opts.fresh && opts.out_file.is_none() {
        match read_cache_status(rt, &opts.url, opts.raw) {
            CacheLookup::Fresh(rec) => {
                let is_md = !opts.raw && rec.kind == "md";
                let src_ref = build_source_ref(&opts, rec.cache_path.clone(), &rec.kind);
                let mut tag = "web · cached".to_string();
                if let Some(ref tok) = rec.x_markdown_tokens {
                    tag.push_str(&format!(" · {tok} tok"));
                }
                let orig_b = rec.original_bytes.max(rec.body.len());
                // The cached display body is computed against the requested
                // URL; it is provably identical to this fetch's stripping
                // (final_url base + stored hub) only when there was no
                // redirect, the entry is Markdown, and links are stripped.
                // Reuse it (computing and caching it on first use) so
                // repeated --query/--lines calls skip re-stripping.
                let can_use_display = is_md && !opts.keep_links && rec.final_url == opts.url;
                let (md_string, pre_stripped) = if can_use_display {
                    if let Some(display) = &rec.display_body {
                        (display.to_string(), true)
                    } else {
                        let base = Url::parse(&rec.final_url).ok();
                        let stripped = strip_doc_links_for_display(
                            &rec.body,
                            base.as_ref(),
                            rec.is_link_hub,
                            false,
                        );
                        store_mem_display_body(
                            rt,
                            &cache_key(&opts.url, opts.raw),
                            Arc::from(stripped.as_str()),
                        );
                        (stripped, true)
                    }
                } else {
                    (rec.body.to_string(), false)
                };
                return match format_fetched_body_checked(
                    md_string,
                    &opts,
                    is_md,
                    &rec.final_url,
                    rec.is_link_hub,
                    allow_long_url_in_hints,
                    pre_stripped,
                ) {
                    Ok(body) => FetchResult {
                        stdout: ensure_trailing_newline(body),
                        stderr: String::new(),
                        exit_code: 0,
                        web_tag: tag,
                        elapsed_ms: start.elapsed().as_millis(),
                        source_ref: src_ref,
                        original_bytes: orig_b,
                        from_cache: true,
                    },
                    Err((code, msg)) => fail_fetch(start, msg, code, "web · filter error"),
                };
            }
            CacheLookup::Expired(rec) => {
                expired_cached = Some(rec);
            }
            CacheLookup::Miss => {}
        }
    }

    let timeout = Duration::from_millis(opts.timeout_ms.unwrap_or(DEFAULT_TOTAL_TIMEOUT_MS).max(100));
    let deadline = Instant::now() + timeout;
    let initial_url = match Url::parse(&opts.url) {
        Ok(u) => u,
        Err(e) => {
            return fail_fetch(
                start,
                format!("fetch: invalid URL '{}': {e}", opts.url),
                2,
                "web · invalid url",
            );
        }
    };
    let mut cur_url = initial_url.clone();
    let mut hops = 0usize;
    let mut resp = loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return fail_fetch(
                start,
                format!("fetch: {}: timed out after {}ms", opts.url, timeout.as_millis()),
                124,
                "web · timed out",
            );
        }
        let mut req = rt.client.request(Method::GET, cur_url.clone()).timeout(rem);
        if opts.raw {
            req = req.header(ACCEPT, "text/html,application/xhtml+xml,*/*;q=0.8");
        }
        if hops == 0 {
            if let Some(ref rec) = expired_cached {
                if let Some(ref etag) = rec.etag {
                    req = req.header(IF_NONE_MATCH, etag.as_str());
                }
            }
        }
        let r = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let reason = if e.is_timeout() {
                    format!("timed out after {}ms", timeout.as_millis())
                } else if e.is_connect() {
                    format!("connection failed: {e}")
                } else {
                    e.to_string()
                };
                return fail_fetch(
                    start,
                    format!("fetch: {}: {reason}", opts.url),
                    if e.is_timeout() { 124 } else { 1 },
                    if e.is_timeout() { "web · timed out" } else { "web · error" },
                );
            }
        };
        if r.status().is_redirection() {
            hops += 1;
            if hops > 5 {
                return fail_fetch(
                    start,
                    format!("fetch: {}: too many redirects (>5)", opts.url),
                    1,
                    "web · redirect error",
                );
            }
            let Some(loc) = r.headers().get(LOCATION).and_then(|v| v.to_str().ok()) else {
                break r;
            };
            let next_url = match cur_url.join(loc) {
                Ok(u) => u,
                Err(e) => {
                    return fail_fetch(
                        start,
                        format!("fetch: invalid redirect '{loc}': {e}"),
                        1,
                        "web · redirect error",
                    );
                }
            };
            let same_origin = next_url.origin() == initial_url.origin();
            if !(allow_local_initial && same_origin) {
                if let Err(msg) = validate_url_ssrf(next_url.as_str(), false).await {
                    return fail_fetch(start, msg, 2, "web · blocked");
                }
            }
            cur_url = next_url;
            continue;
        }
        break r;
    };

    let status = resp.status();
    let resp_etag = resp
        .headers()
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let resp_md_tokens = resp
        .headers()
        .get("x-markdown-tokens")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if status == StatusCode::NOT_MODIFIED {
        if let Some(rec) = expired_cached {
            let final_etag = resp_etag.or(rec.etag);
            let tokens = resp_md_tokens.or(rec.x_markdown_tokens);
            let orig_b = rec.original_bytes.max(rec.body.len());
            let cache_path = write_cache(
                rt,
                &opts.url,
                &rec.final_url,
                opts.raw,
                200,
                orig_b,
                &rec.kind,
                final_etag,
                tokens.clone(),
                rec.is_link_hub,
                &rec.body,
            );
            let is_md = !opts.raw && rec.kind == "md";
            let src_ref = build_source_ref(&opts, cache_path, &rec.kind);
            let mut web_tag = "web · 304 cached".to_string();
            if let Some(ref tok) = tokens {
                web_tag.push_str(&format!(" · {tok} tok"));
            }
            return match format_fetched_body_checked(
                rec.body.to_string(),
                &opts,
                is_md,
                &rec.final_url,
                rec.is_link_hub,
                allow_long_url_in_hints,
                false,
            ) {
                Ok(out_body) => FetchResult {
                    stdout: ensure_trailing_newline(out_body),
                    stderr: String::new(),
                    exit_code: 0,
                    web_tag,
                    elapsed_ms: start.elapsed().as_millis(),
                    source_ref: src_ref,
                    original_bytes: orig_b,
                    from_cache: true,
                },
                Err((code, msg)) => fail_fetch(start, msg, code, "web · filter error"),
            };
        }
    }
    if is_block_status(status) {
        return FetchResult {
            stdout: format!(
                "[blocked: HTTP {} / JS-rendered or bot-protected — use a real browser]\n",
                status.as_u16()
            ),
            stderr: String::new(),
            exit_code: 2,
            web_tag: "web · blocked".to_string(),
            elapsed_ms: start.elapsed().as_millis(),
            source_ref: None,
            original_bytes: 0,
            from_cache: false,
        };
    }

    if !status.is_success() {
        return fail_fetch(
            start,
            format!("fetch: HTTP {} for {}", status.as_u16(), opts.url),
            1,
            &format!("web · HTTP {}", status.as_u16()),
        );
    }

    let mime = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(';').next().unwrap_or("").trim().to_ascii_lowercase())
        .unwrap_or_else(|| "application/octet-stream".to_string());

    if is_binary_mime(&mime) {
        if let Some(out_path) = opts.out_file {
            if let Some(parent) = out_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let mut file = match File::create(&out_path) {
                Ok(f) => f,
                Err(e) => {
                    return fail_fetch(
                        start,
                        format!("fetch: failed to create '{}': {e}", out_path.display()),
                        1,
                        "web · error",
                    );
                }
            };
            let mut total_written = 0usize;
            loop {
                match resp.chunk().await {
                    Ok(Some(chunk)) => {
                        if total_written + chunk.len() > MAX_BINARY_SAVE_BYTES {
                            return fail_fetch(
                                start,
                                format!("fetch: binary download exceeded {} limit", format_bytes(MAX_BINARY_SAVE_BYTES)),
                                1,
                                "web · too large",
                            );
                        }
                        if let Err(e) = file.write_all(&chunk) {
                            return fail_fetch(start, format!("fetch: write error: {e}"), 1, "web · error");
                        }
                        total_written += chunk.len();
                    }
                    Ok(None) => break,
                    Err(e) => return fail_fetch(start, format!("fetch: stream error: {e}"), 1, "web · error"),
                }
            }
            let sz = format_bytes(total_written);
            return FetchResult {
                stdout: format!("[saved: {mime}, {sz} -> {}]\n", out_path.display()),
                stderr: String::new(),
                exit_code: 0,
                web_tag: format!("web · saved {sz}"),
                elapsed_ms: start.elapsed().as_millis(),
                source_ref: None,
                original_bytes: total_written,
                from_cache: false,
            };
        }

        let size_str = resp
            .content_length()
            .map(|n| format_bytes(n as usize))
            .unwrap_or_else(|| "unknown size".to_string());
        let tip = arxiv_pdf_hint(&cur_url, &mime);
        return FetchResult {
            stdout: format!("[binary: {mime}, {size_str} — pass -o <path> to save{tip}]\n"),
            stderr: String::new(),
            exit_code: 0,
            web_tag: format!("web · binary {size_str}"),
            elapsed_ms: start.elapsed().as_millis(),
            source_ref: None,
            original_bytes: 0,
            from_cache: false,
        };
    }

    // Stream text/HTML body up to 2 MiB
    let mut raw_bytes = Vec::new();
    let mut truncated_stream = false;
    loop {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = MAX_TEXT_BODY_BYTES.saturating_sub(raw_bytes.len());
                if remaining == 0 {
                    truncated_stream = true;
                    break;
                }
                if chunk.len() > remaining {
                    raw_bytes.extend_from_slice(&chunk[..remaining]);
                    truncated_stream = true;
                    break;
                }
                raw_bytes.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(e) => {
                return fail_fetch(
                    start,
                    format!("fetch: stream error for {}: {e}", opts.url),
                    1,
                    "web · error",
                );
            }
        }
    }

    let original_bytes = raw_bytes.len();
    // Catch mislabeled binary responses via NUL byte scan in the first 8 KB.
    if !opts.raw && memchr::memchr(0, &raw_bytes[..raw_bytes.len().min(8192)]).is_some() {
        if let Some(ref out_path) = opts.out_file {
            if let Some(parent) = out_path.parent() {
                if let Err(e) = fs::create_dir_all(parent) {
                    return fail_fetch(
                        start,
                        format!("fetch: failed to create parent for '{}': {e}", out_path.display()),
                        1,
                        "web · error",
                    );
                }
            }
            if let Err(e) = fs::write(out_path, &raw_bytes) {
                return fail_fetch(
                    start,
                    format!("fetch: failed to write '{}': {e}", out_path.display()),
                    1,
                    "web · error",
                );
            }
            let sz = format_bytes(original_bytes);
            return FetchResult {
                stdout: format!("[saved: {mime}, {sz} -> {}]\n", out_path.display()),
                stderr: String::new(),
                exit_code: 0,
                web_tag: format!("web · saved {sz}"),
                elapsed_ms: start.elapsed().as_millis(),
                source_ref: None,
                original_bytes,
                from_cache: false,
            };
        }
        let sz = format_bytes(original_bytes);
        let tip = arxiv_pdf_hint(&cur_url, &mime);
        return FetchResult {
            stdout: format!("[binary: {mime}, {size_str} — pass -o <path> to save{tip}]\n", size_str = sz),
            stderr: String::new(),
            exit_code: 0,
            web_tag: format!("web · binary {sz}"),
            elapsed_ms: start.elapsed().as_millis(),
            source_ref: None,
            original_bytes,
            from_cache: false,
        };
    }

    let raw_text = String::from_utf8_lossy(&raw_bytes).into_owned();
    let is_html = is_html_mime(&mime) || looks_like_html(&raw_text);
    let is_json = mime == "application/json" || mime.ends_with("+json");
    let final_url_str = cur_url.as_str().to_string();

    if is_html && !opts.raw {
        let html_for_distill = raw_text.clone();
        let distilled = tokio::task::spawn_blocking(move || distill_html_rich(&html_for_distill))
            .await
            .unwrap_or_else(|e| Err(format!("distill task failed: {e}")));

        match distilled {
            Ok(rich) => {
                let body_no_title = strip_leading_title_chars(&rich.md);
                let md = rich.md;
                let mut kind_tag = "md";

                if rich.used_json_ld {
                    kind_tag = "json-ld";
                } else if body_no_title < 80
                    && (looks_like_js_or_bot_wall(status, &raw_text, &md) || rich.has_spa_markers)
                {
                    let mut summary = String::new();
                    if !rich.title.is_empty() {
                        summary.push_str(&format!("# {}\n", rich.title));
                    }
                    if !rich.meta_desc.is_empty() {
                        summary.push_str(&format!("{}\n", rich.meta_desc));
                    }
                    summary.push_str(&format!(
                        "[blocked: HTTP {} / JS-rendered SPA or bot-protected — use a real browser]\n",
                        status.as_u16()
                    ));
                    return FetchResult {
                        stdout: summary,
                        stderr: String::new(),
                        exit_code: 2,
                        web_tag: "web · blocked".to_string(),
                        elapsed_ms: start.elapsed().as_millis(),
                        source_ref: None,
                        original_bytes,
                        from_cache: false,
                    };
                } else if looks_like_js_or_bot_wall(status, &raw_text, &md) {
                    return FetchResult {
                        stdout: format!(
                            "[blocked: HTTP {} / JS-rendered or bot-protected — use a real browser]\n",
                            status.as_u16()
                        ),
                        stderr: String::new(),
                        exit_code: 2,
                        web_tag: "web · blocked".to_string(),
                        elapsed_ms: start.elapsed().as_millis(),
                        source_ref: None,
                        original_bytes,
                        from_cache: false,
                    };
                }

                let mut canonical_md = canonicalize_md_links(&md, &cur_url);
                if truncated_stream {
                    canonical_md.push_str("\n\n[stream capped at 2MB]");
                }
                let hub = is_link_hub(&final_url_str, &canonical_md);

                if let Some(ref out_path) = opts.out_file {
                    if let Some(parent) = out_path.parent() {
                        if let Err(e) = fs::create_dir_all(parent) {
                            return fail_fetch(
                                start,
                                format!("fetch: failed to create parent for '{}': {e}", out_path.display()),
                                1,
                                "web · error",
                            );
                        }
                    }
                    if let Err(e) = fs::write(out_path, canonical_md.as_bytes()) {
                        return fail_fetch(
                            start,
                            format!("fetch: failed to write '{}': {e}", out_path.display()),
                            1,
                            "web · error",
                        );
                    }
                }

                let cache_path = write_cache(
                    rt,
                    &opts.url,
                    &final_url_str,
                    false,
                    status.as_u16(),
                    original_bytes,
                    "md",
                    resp_etag.clone(),
                    resp_md_tokens.clone(),
                    hub,
                    &canonical_md,
                );

                let mut web_tag = format!(
                    "web · {} -> {} {kind_tag}",
                    format_bytes(original_bytes),
                    format_bytes(canonical_md.len())
                );
                if let Some(ref tok) = resp_md_tokens {
                    web_tag.push_str(&format!(" · {tok} tok"));
                }
                let src_ref = build_source_ref(&opts, cache_path, "md");
                match format_fetched_body_checked(
                    canonical_md,
                    &opts,
                    true,
                    &final_url_str,
                    hub,
                    allow_long_url_in_hints,
                    false,
                ) {
                    Ok(out_body) => FetchResult {
                        stdout: ensure_trailing_newline(out_body),
                        stderr: String::new(),
                        exit_code: 0,
                        web_tag,
                        elapsed_ms: start.elapsed().as_millis(),
                        source_ref: src_ref,
                        original_bytes,
                        from_cache: false,
                    },
                    Err((code, msg)) => fail_fetch(start, msg, code, "web · filter error"),
                }
            }
            Err(e) => fail_fetch(start, format!("fetch: HTML conversion error: {e}"), 1, "web · error"),
        }
    } else {
        if !opts.raw && !is_json && looks_like_js_or_bot_wall(status, &raw_text, &raw_text) {
            return FetchResult {
                stdout: format!(
                    "[blocked: HTTP {} / JS-rendered or bot-protected — use a real browser]\n",
                    status.as_u16()
                ),
                stderr: String::new(),
                exit_code: 2,
                web_tag: "web · blocked".to_string(),
                elapsed_ms: start.elapsed().as_millis(),
                source_ref: None,
                original_bytes,
                from_cache: false,
            };
        }

        let kind = passthrough_kind(&mime, opts.raw);
        let is_md = !opts.raw && kind == "md";
        let mut text = if is_md {
            canonicalize_md_links(&raw_text, &cur_url)
        } else {
            raw_text
        };
        if truncated_stream {
            text.push_str("\n\n[stream capped at 2MB]");
        }
        let hub = is_md && is_link_hub(&final_url_str, &text);

        if let Some(ref out_path) = opts.out_file {
            if let Some(parent) = out_path.parent() {
                if let Err(e) = fs::create_dir_all(parent) {
                    return fail_fetch(
                        start,
                        format!("fetch: failed to create parent for '{}': {e}", out_path.display()),
                        1,
                        "web · error",
                    );
                }
            }
            if let Err(e) = fs::write(out_path, text.as_bytes()) {
                return fail_fetch(
                    start,
                    format!("fetch: failed to write '{}': {e}", out_path.display()),
                    1,
                    "web · error",
                );
            }
        }

        let cache_path = write_cache(
            rt,
            &opts.url,
            &final_url_str,
            opts.raw,
            status.as_u16(),
            original_bytes,
            kind,
            resp_etag,
            resp_md_tokens.clone(),
            hub,
            &text,
        );

        let mut web_tag = format!("web · {} {}", format_bytes(text.len()), kind);
        if let Some(ref tok) = resp_md_tokens {
            web_tag.push_str(&format!(" · {tok} tok"));
        }
        let src_ref = build_source_ref(&opts, cache_path, kind);
        match format_fetched_body_checked(
            text,
            &opts,
            is_md,
            &final_url_str,
            hub,
            allow_long_url_in_hints,
            false,
        ) {
            Ok(out_body) => FetchResult {
                stdout: ensure_trailing_newline(out_body),
                stderr: String::new(),
                exit_code: 0,
                web_tag,
                elapsed_ms: start.elapsed().as_millis(),
                source_ref: src_ref,
                original_bytes,
                from_cache: false,
            },
            Err((code, msg)) => fail_fetch(start, msg, code, "web · filter error"),
        }
    }
}

fn is_block_status(status: StatusCode) -> bool {
    matches!(
        status.as_u16(),
        401 | 403 | 429 | 503
    )
}

fn is_binary_mime(mime: &str) -> bool {
    mime.starts_with("image/")
        || mime.starts_with("video/")
        || mime.starts_with("audio/")
        || mime.starts_with("font/")
        || matches!(
            mime,
            "application/pdf"
                | "application/octet-stream"
                | "application/zip"
                | "application/gzip"
                | "application/x-gzip"
                | "application/x-tar"
                | "application/x-7z-compressed"
                | "application/x-bzip2"
                | "application/x-xz"
                | "application/java-archive"
                | "application/vnd.ms-excel"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                | "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                | "application/wasm"
        )
}

fn is_html_mime(mime: &str) -> bool {
    matches!(mime, "text/html" | "application/xhtml+xml")
}

fn looks_like_html(text: &str) -> bool {
    let trimmed = text.trim_start();
    let head: String = trimmed.chars().take(64).collect();
    let lower = head.to_ascii_lowercase();
    lower.starts_with("<!doctype html") || lower.starts_with("<html")
}

fn passthrough_kind(mime: &str, raw: bool) -> &'static str {
    if raw {
        return "raw";
    }
    if mime == "text/markdown" || mime == "text/x-markdown" {
        "md"
    } else if mime == "application/json" || mime.ends_with("+json") {
        "json"
    } else if mime == "application/xml" || mime == "text/xml" || mime.ends_with("+xml") {
        "xml"
    } else {
        "text"
    }
}

struct DistilledHtml {
    md: String,
    title: String,
    meta_desc: String,
    used_json_ld: bool,
    has_spa_markers: bool,
}

struct SkipHiddenAndChromeHandler;

impl ElementHandler for SkipHiddenAndChromeHandler {
    fn handle(&self, handlers: &dyn Handlers, element: &Element) -> Option<HandlerResult> {
        let is_hidden = element.node.attr("hidden").is_some()
            || element
                .node
                .attr("aria-hidden")
                .is_some_and(|v| v.eq_ignore_ascii_case("true"));
        if is_hidden {
            return None;
        }
        if let Some(role) = element.node.attr("role") {
            let low = role.trim().to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "navigation" | "banner" | "contentinfo" | "complementary" | "dialog" | "alertdialog"
            ) {
                return None;
            }
        }
        handlers.fallback(element)
    }
}

fn node_text_preview(node: &Node<'_>) -> String {
    let mut out = String::new();
    let mut child = node.first_child();
    while let Some(c) = child {
        if let Some(t) = c.text() {
            out.push_str(&t);
        } else {
            out.push_str(&node_text_preview(&c));
        }
        if out.len() > 512 {
            break;
        }
        child = c.next_sibling();
    }
    out
}

fn extract_json_ld_fields(val: &Value, headline: &mut Option<String>, article: &mut Option<String>, desc: &mut Option<String>) {
    match val {
        Value::Object(map) => {
            if headline.is_none() {
                if let Some(h) = map.get("headline").or_else(|| map.get("name")).and_then(|v| v.as_str()) {
                    let c = collapse_whitespace_single_line(h);
                    if !c.is_empty() {
                        *headline = Some(c);
                    }
                }
            }
            if let Some(ab) = map.get("articleBody").and_then(|v| v.as_str()) {
                let c = ab.trim();
                if article.as_ref().is_none_or(|prev| c.len() > prev.len()) {
                    *article = Some(c.to_string());
                }
            }
            if desc.is_none() {
                if let Some(d) = map.get("description").and_then(|v| v.as_str()) {
                    let c = collapse_whitespace_single_line(d);
                    if !c.is_empty() {
                        *desc = Some(c);
                    }
                }
            }
            for v in map.values() {
                if matches!(v, Value::Object(_) | Value::Array(_)) {
                    extract_json_ld_fields(v, headline, article, desc);
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                extract_json_ld_fields(v, headline, article, desc);
            }
        }
        _ => {}
    }
}

struct DomScan<'a> {
    title: String,
    meta_desc: String,
    json_ld_article: Option<String>,
    json_ld_headline: Option<String>,
    main_tag: Option<Node<'a>>,
    role_main: Option<Node<'a>>,
    content_id: Option<Node<'a>>,
    first_article: Option<Node<'a>>,
    substantial_articles: usize,
    body_tag: Option<Node<'a>>,
    has_spa_root_id: bool,
    script_count: usize,
}

fn scan_dom<'a>(node: &Node<'a>, acc: &mut DomScan<'a>) {
    if let Some(tag) = node.tag_name() {
        match tag {
            "title" if acc.title.is_empty() => {
                acc.title = collapse_whitespace_single_line(&node_text_preview(node));
            }
            "meta" => {
                let name = node.attr("name").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                let prop = node.attr("property").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                if (name == "description" || prop == "og:description") && acc.meta_desc.is_empty() {
                    if let Some(c) = node.attr("content") {
                        acc.meta_desc = collapse_whitespace_single_line(&c);
                    }
                }
            }
            "script" => {
                acc.script_count += 1;
                if node.attr("type").is_some_and(|t| t.eq_ignore_ascii_case("application/ld+json")) {
                    let mut raw = String::new();
                    let mut ch = node.first_child();
                    while let Some(n) = ch {
                        if let Some(t) = n.text() {
                            raw.push_str(&t);
                        }
                        ch = n.next_sibling();
                    }
                    if let Ok(val) = serde_json::from_str::<Value>(raw.trim()) {
                        let mut ld_desc = None;
                        extract_json_ld_fields(&val, &mut acc.json_ld_headline, &mut acc.json_ld_article, &mut ld_desc);
                        if acc.meta_desc.is_empty() {
                            if let Some(d) = ld_desc {
                                acc.meta_desc = d;
                            }
                        }
                    }
                }
            }
            "main" if acc.main_tag.is_none() => acc.main_tag = Some(node.clone()),
            "body" if acc.body_tag.is_none() => acc.body_tag = Some(node.clone()),
            "article" if node_text_preview(node).trim().len() >= 40 => {
                acc.substantial_articles += 1;
                if acc.first_article.is_none() {
                    acc.first_article = Some(node.clone());
                }
            }
            _ => {}
        }
        if acc.role_main.is_none() && node.attr("role").is_some_and(|r| r.eq_ignore_ascii_case("main")) {
            acc.role_main = Some(node.clone());
        }
        if let Some(id_attr) = node.attr("id") {
            let low = id_attr.to_ascii_lowercase();
            if matches!(low.as_str(), "root" | "__next" | "app") {
                acc.has_spa_root_id = true;
            }
            if acc.content_id.is_none()
                && matches!(low.as_str(), "content" | "main-content" | "main" | "mw-content-text")
            {
                acc.content_id = Some(node.clone());
            }
        }
    }

    let mut child = node.first_child();
    while let Some(c) = child {
        scan_dom(&c, acc);
        child = c.next_sibling();
    }
}

fn strip_leading_title_chars(md: &str) -> usize {
    let mut lines = md.lines();
    let first = lines.next().unwrap_or("");
    let body = if first.starts_with("# ") {
        lines.collect::<Vec<_>>().join("\n")
    } else {
        md.to_string()
    };
    body.trim().chars().count()
}

/// Shared HTML-to-Markdown converter. Building a converter registers its
/// full handler tables, so build it once and reuse it for every fetch;
/// `OnceLock` sharing requires `HtmlToMarkdown: Sync + Send`, which the
/// compiler enforces here.
static HTML_CONVERTER: OnceLock<HtmlToMarkdown> = OnceLock::new();

fn html_converter() -> &'static HtmlToMarkdown {
    HTML_CONVERTER.get_or_init(|| {
        HtmlToMarkdown::builder()
            .skip_tags(vec![
                "script", "style", "nav", "header", "footer", "aside", "svg", "noscript",
                "iframe", "template",
            ])
            .add_handler(
                vec![
                    "div", "section", "ul", "ol", "span", "p", "form", "dialog", "table", "a",
                    "button",
                ],
                SkipHiddenAndChromeHandler,
            )
            .build()
    })
}

/// Converts HTML to clean, compact Markdown, filtering ARIA/hidden chrome and multi-`<article>` threads cleanly.
fn distill_html_rich(html: &str) -> Result<DistilledHtml, String> {
    let converter = html_converter();

    let parsed = converter
        .html_to_tree(html)
        .map_err(|e| format!("html parse error: {e}"))?;
    let root = parsed.root();
    let mut scan = DomScan {
        title: String::new(),
        meta_desc: String::new(),
        json_ld_article: None,
        json_ld_headline: None,
        main_tag: None,
        role_main: None,
        content_id: None,
        first_article: None,
        substantial_articles: 0,
        body_tag: None,
        has_spa_root_id: false,
        script_count: 0,
    };
    scan_dom(&root, &mut scan);

    let mut md = String::new();
    if let Some(ref main_node) = scan.main_tag {
        md = converter.convert(main_node).unwrap_or_default();
    }
    if md.trim().len() < 80 {
        if let Some(ref role_main) = scan.role_main {
            let rm_md = converter.convert(role_main).unwrap_or_default();
            if rm_md.trim().len() > md.trim().len() {
                md = rm_md;
            }
        }
    }
    if md.trim().len() < 80 {
        if let Some(ref cid_node) = scan.content_id {
            let cid_md = converter.convert(cid_node).unwrap_or_default();
            if cid_md.trim().len() > md.trim().len() {
                md = cid_md;
            }
        }
    }
    // Only zoom to single <article> if this is NOT a multi-article list/thread (comments 2..N)!
    if md.trim().len() < 80 && scan.substantial_articles <= 1 {
        if let Some(ref article_node) = scan.first_article {
            let art_md = converter.convert(article_node).unwrap_or_default();
            if art_md.trim().len() > md.trim().len() {
                md = art_md;
            }
        }
    }
    if md.trim().len() < 80 {
        if let Some(ref body_node) = scan.body_tag {
            let body_md = converter.convert(body_node).unwrap_or_default();
            if body_md.trim().len() > md.trim().len() {
                md = body_md;
            }
        }
    }
    if md.trim().is_empty() {
        md = converter.convert(&parsed).unwrap_or_default();
    }

    let mut compact = compact_markdown(&md);
    if !scan.title.is_empty() && !compact.starts_with("# ") {
        if compact.is_empty() {
            compact = format!("# {}", scan.title);
        } else {
            compact = format!("# {}\n\n{compact}", scan.title);
        }
    }
    let has_spa_markers = scan.has_spa_root_id || scan.script_count >= 2;
    let mut used_json_ld = false;
    if strip_leading_title_chars(&compact) < 80 && has_spa_markers {
        if let Some(ref article_body) = scan.json_ld_article {
            if article_body.chars().count() >= 200 {
                let hdr = scan
                    .json_ld_headline
                    .as_deref()
                    .or(if scan.title.is_empty() { None } else { Some(scan.title.as_str()) });
                compact = match hdr {
                    Some(h) => format!("# {h}\n\n{article_body}"),
                    None => article_body.clone(),
                };
                used_json_ld = true;
            }
        }
    }
    Ok(DistilledHtml {
        md: compact,
        title: scan.title,
        meta_desc: scan.meta_desc,
        used_json_ld,
        has_spa_markers,
    })
}

#[cfg(test)]
pub fn distill_html(html: &str) -> Result<String, String> {
    Ok(distill_html_rich(html)?.md)
}

fn collapse_whitespace_single_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_markdown(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut blank_run = 0usize;
    for raw_line in input.lines() {
        let line = raw_line.trim_end();
        if line.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
        }
    }
    out.trim().to_string()
}

pub fn looks_like_js_or_bot_wall(status: StatusCode, raw_html: &str, cleaned: &str) -> bool {
    if is_block_status(status) {
        return true;
    }
    if cleaned.trim().chars().count() >= 250 {
        return false;
    }
    let hay = format!(
        "{}\n{}",
        raw_html.to_ascii_lowercase(),
        cleaned.to_ascii_lowercase()
    );
    const MARKERS: &[&str] = &[
        "just a moment",
        "enable javascript",
        "checking your browser",
        "cf-browser-verification",
        "cf-challenge",
        "captcha",
        "access denied",
        "attention required",
        "please turn javascript on",
        "you need to enable javascript",
        "verify you are human",
        "ddos-guard",
        "incapsula",
    ];
    MARKERS.iter().any(|m| hay.contains(m))
}

fn rewrite_md_links_line(
    line: &str,
    rewrite: &mut impl FnMut(&str, &str) -> String,
) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    let mut in_tick = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            out.push_str(&line[i..i + run]);
            if in_tick == 0 {
                in_tick = run;
            } else if in_tick == run {
                in_tick = 0;
            }
            i += run;
            continue;
        }
        if in_tick == 0 && bytes[i] == b'[' && (i == 0 || bytes[i - 1] != b'!') {
            let mut depth = 1usize;
            let mut inner_tick = 0usize;
            let mut j = i + 1;
            while j < bytes.len() && depth > 0 {
                if bytes[j] == b'`' {
                    let run = bytes[j..].iter().take_while(|&&b| b == b'`').count();
                    if inner_tick == 0 {
                        inner_tick = run;
                    } else if inner_tick == run {
                        inner_tick = 0;
                    }
                    j += run;
                    continue;
                }
                if inner_tick == 0 {
                    if bytes[j] == b'[' {
                        depth += 1;
                    } else if bytes[j] == b']' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                j += 1;
            }
            if inner_tick == 0 && depth == 0 && j + 1 < bytes.len() && bytes[j + 1] == b'(' {
                let mut k = j + 2;
                let mut p_depth = 1usize;
                while k < bytes.len() && p_depth > 0 {
                    if bytes[k] == b'(' {
                        p_depth += 1;
                    } else if bytes[k] == b')' {
                        p_depth -= 1;
                        if p_depth == 0 {
                            break;
                        }
                    }
                    k += 1;
                }
                if p_depth == 0 {
                    let label = &line[i + 1..j];
                    let target = line[j + 2..k].trim();
                    let url_only = target.split_whitespace().next().unwrap_or("");
                    out.push_str(&rewrite(label, url_only));
                    i = k + 1;
                    continue;
                }
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn rewrite_links_in_md(md: &str, mut rewrite: impl FnMut(&str, &str) -> String) -> String {
    let mut out = String::with_capacity(md.len());
    let mut ft = digest::FenceTracker::default();
    for segment in md.split_inclusive('\n') {
        let (line, has_nl) = if let Some(s) = segment.strip_suffix('\n') {
            (s, true)
        } else {
            (segment, false)
        };
        if ft.feed_line(line) {
            out.push_str(line);
        } else {
            out.push_str(&rewrite_md_links_line(line, &mut rewrite));
        }
        if has_nl {
            out.push('\n');
        }
    }
    out
}

fn canonicalize_md_links(md: &str, base_url: &Url) -> String {
    rewrite_links_in_md(md, |label, url_only| {
        let clean_label = label.replace(['\r', '\n'], " ");
        if url_only.is_empty()
            || url_only.starts_with('#')
            || url_only.starts_with("http://")
            || url_only.starts_with("https://")
            || url_only.starts_with("mailto:")
            || url_only.starts_with("javascript:")
        {
            format!("[{clean_label}]({url_only})")
        } else if let Ok(joined) = base_url.join(url_only) {
            format!("[{clean_label}]({})", joined.as_str())
        } else {
            format!("[{clean_label}]({url_only})")
        }
    })
}

fn is_link_hub(url: &str, md: &str) -> bool {
    let low_url = url.to_ascii_lowercase();
    let path_part = low_url.split('?').next().unwrap_or(&low_url);
    if path_part.ends_with("/llms.txt")
        || path_part.ends_with("/llms-full.txt")
        || path_part.ends_with("/sitemap.xml")
        || path_part.ends_with("/index.md")
    {
        return true;
    }

    let mut non_empty_lines = 0usize;
    let mut hub_link_lines = 0usize;
    let mut link_count = 0usize;
    let mut ft = digest::FenceTracker::default();
    for raw in md.lines() {
        let line = raw.trim();
        if ft.feed_line(raw) || line.is_empty() {
            continue;
        }
        non_empty_lines += 1;
        if line.starts_with('#') {
            continue;
        }
        let numbered_item = {
            let digits = line.bytes().take_while(|b| b.is_ascii_digit()).count();
            digits > 0 && line[digits..].starts_with(". [")
        };
        let is_hub_item_shape = line.starts_with("- [")
            || line.starts_with("* [")
            || line.starts_with("+ [")
            || line.starts_with('|')
            || line.starts_with('[')
            || numbered_item;
        if is_hub_item_shape {
            let non_frag_links = line
                .match_indices("](")
                .filter(|(idx, _)| !line[idx + 2..].trim_start().starts_with('#'))
                .count();
            if non_frag_links > 0 {
                hub_link_lines += 1;
                link_count += non_frag_links;
            }
        }
    }
    non_empty_lines > 0 && link_count >= 8 && (hub_link_lines * 100 / non_empty_lines >= 45)
}

#[cfg(test)]
pub fn strip_relative_doc_links(md: &str) -> String {
    rewrite_links_in_md(md, |label, url_only| {
        if url_only.starts_with("http://") || url_only.starts_with("https://") {
            format!("[{label}]({url_only})")
        } else {
            label.to_string()
        }
    })
}

fn is_bare_anchor_label(label: &str) -> bool {
    matches!(label.trim(), "§" | "¶" | "#" | "🔗")
}

fn hosts_same_site(u: &Url, base: &Url) -> bool {
    if u.origin() == base.origin() {
        return true;
    }
    match (u.host_str(), base.host_str()) {
        (Some(uh), Some(bh)) => {
            let ua = uh.trim_start_matches("www.").to_ascii_lowercase();
            let ba = bh.trim_start_matches("www.").to_ascii_lowercase();
            !ua.is_empty() && ua == ba
        }
        _ => false,
    }
}

fn is_bulky_action_url(u: &str) -> bool {
    u.contains("play.rust-lang.org") || (u.len() > 160 && u.bytes().filter(|&b| b == b'%').count() >= 5)
}

fn strip_doc_links_for_display(
    md: &str,
    base_url: Option<&Url>,
    link_hub: bool,
    keep_links: bool,
) -> String {
    rewrite_links_in_md(md, |label, url_only| {
        if keep_links {
            return format!("[{label}]({url_only})");
        }
        if is_bare_anchor_label(label) {
            return String::new();
        }
        if url_only.starts_with("http://") || url_only.starts_with("https://") {
            if link_hub {
                return format!("[{label}]({url_only})");
            }
            if is_bulky_action_url(url_only) {
                return label.to_string();
            }
            if let Some(base) = base_url {
                if let Ok(u) = Url::parse(url_only) {
                    if hosts_same_site(&u, base) {
                        return label.to_string();
                    }
                }
            }
            format!("[{label}]({url_only})")
        } else if link_hub && !url_only.is_empty() && !url_only.starts_with('#') {
            format!("[{label}]({url_only})")
        } else {
            label.to_string()
        }
    })
}

fn extract_section_md(md: &str, query: &str) -> Option<String> {
    let q_low = query.to_ascii_lowercase();
    let chunks = digest::parse_chunks(md, DocKind::Markdown);
    let idx = chunks.iter().position(|c| {
        !c.heading.is_empty()
            && c.level > 0
            && c.heading.to_ascii_lowercase().contains(&q_low)
    })?;
    let start_level = chunks[idx].level;
    let byte_start = chunks[idx].byte_start;
    let mut byte_end = md.len();
    for next in chunks.iter().skip(idx + 1) {
        if next.level > 0 && next.level <= start_level {
            byte_end = next.byte_start;
            break;
        }
    }
    Some(md[byte_start..byte_end].trim_end().to_string())
}

fn format_fetched_body_checked(
    mut md: String,
    opts: &FetchOptions,
    is_markdown: bool,
    final_url: &str,
    link_hub: bool,
    allow_long_url: bool,
    pre_stripped: bool,
) -> Result<String, (i32, String)> {
    let base_parsed = Url::parse(final_url).ok();
    if is_markdown && !opts.raw && !pre_stripped {
        md = strip_doc_links_for_display(&md, base_parsed.as_ref(), link_hub, opts.keep_links);
    }
    let mut section_line_offset = 0usize;
    if let Some(ref sec) = opts.section {
        if is_markdown {
            if let Some(extracted) = extract_section_md(&md, sec) {
                let before_bytes = md.find(&extracted).unwrap_or(0);
                section_line_offset = md[..before_bytes].lines().count();
                md = extracted;
            } else {
                return Err((1, format!("fetch: section '{sec}' not found")));
            }
        } else {
            return Err((1, "fetch: --section requires Markdown/HTML content (got non-Markdown)".to_string()));
        }
    }
    if let Some(ref q) = opts.query {
        let jump = JumpHint::Web {
            url: opts.url.clone(),
            compact_only: !allow_long_url,
        };
        let budget = if opts.max_chars > 0 { opts.max_chars } else { 12_000 };
        md = digest::extract_query_chunks(
            &md,
            q,
            budget,
            if is_markdown { Some("md") } else { None },
            section_line_offset,
            &jump,
        );
    }
    if let Some(ref pat) = opts.find {
        md = digest::extract_find_with_breadcrumbs(&md, pat, section_line_offset)?;
    }
    if let Some((start_l, end_l)) = opts.lines {
        if start_l > 0 && end_l >= start_l {
            let all_lines: Vec<&str> = md.lines().collect();
            let total_lines = all_lines.len();
            let s_idx = start_l.saturating_sub(1);
            if s_idx >= total_lines {
                md = format!("[lines {start_l}-{end_l} out of range (document has {total_lines} lines)]");
            } else {
                let e_idx = end_l.min(total_lines);
                let mut sliced = all_lines[s_idx..e_idx].join("\n");
                if start_l > 1 || e_idx < total_lines {
                    sliced.push_str(&format!(
                        "\n\n[showing lines {start_l}-{e_idx} of {total_lines} — pass --lines 0 for all]"
                    ));
                }
                md = sliced;
            }
        }
    }
    if opts.query.is_none() {
        Ok(apply_max_chars(md, opts.max_chars))
    } else {
        Ok(md)
    }
}

#[cfg(test)]
pub fn format_fetched_body(md: String, opts: &FetchOptions) -> String {
    match format_fetched_body_checked(md, opts, !opts.raw, &opts.url, false, true, false) {
        Ok(s) => s,
        Err((_, msg)) => format!("[{msg}]"),
    }
}

pub fn apply_max_chars(text: String, max_chars: usize) -> String {
    if max_chars == 0 {
        return text;
    }
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text;
    }
    let cut_byte = text
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(text.len());
    let search_start = output::ceil_char_boundary(&text, cut_byte.saturating_sub(200)).min(cut_byte);
    let snap = text[search_start..cut_byte]
        .rfind('\n')
        .map(|rel| search_start + rel)
        .unwrap_or(cut_byte);
    let shown_chars = text[..snap].chars().count();
    format!(
        "{}\n\n[truncated at {shown_chars} / {total_chars} chars — pass --max-chars 0 for full output]",
        text[..snap].trim_end()
    )
}

fn ensure_trailing_newline(mut s: String) -> String {
    if !s.is_empty() && !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

pub fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

// ============================================================================
// Provider-agnostic `websearch` + parallel `--fetch N`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchProvider {
    Brave(String),
    Tavily(String),
    Exa(String),
    Searxng(String),
}

impl SearchProvider {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Brave(_) => "brave",
            Self::Tavily(_) => "tavily",
            Self::Exa(_) => "exa",
            Self::Searxng(_) => "searxng",
        }
    }
}

pub fn detect_search_provider_with_env(env: &HashMap<OsString, OsString>) -> Option<SearchProvider> {
    for (var, ctor) in [
        ("BRAVE_API_KEY", SearchProvider::Brave as fn(String) -> SearchProvider),
        ("TAVILY_API_KEY", SearchProvider::Tavily as fn(String) -> SearchProvider),
        ("EXA_API_KEY", SearchProvider::Exa as fn(String) -> SearchProvider),
        ("SEARXNG_URL", SearchProvider::Searxng as fn(String) -> SearchProvider),
    ] {
        let from_shell = env
            .iter()
            .find(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case(var))
            .map(|(_, v)| v.to_string_lossy().into_owned());
        let val_opt = from_shell.or_else(|| std::env::var(var).ok());
        if let Some(val) = val_opt {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(ctor(trimmed.to_string()));
            }
        }
    }
    None
}

pub fn detect_search_provider() -> Option<SearchProvider> {
    detect_search_provider_with_env(&HashMap::new())
}

pub fn search_provider_status() -> String {
    match detect_search_provider() {
        Some(p) => format!("ready ({})", p.name()),
        None => "none configured (set BRAVE_API_KEY, TAVILY_API_KEY, EXA_API_KEY, or SEARXNG_URL)"
            .to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub query: String,
    pub limit: usize,
    pub fetch_count: usize,
    pub max_chars: Option<usize>,
    pub fresh: bool,
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub web_tag: String,
    pub original_bytes: usize,
    pub fetched_pages: usize,
    pub cached_hits: usize,
}

#[allow(dead_code)]
pub async fn run_websearch(opts: SearchOptions) -> SearchOutcome {
    run_websearch_with_env(opts, &HashMap::new()).await
}

pub(crate) fn websearch_per_page_budget(n_fetch: usize, override_max_chars: Option<usize>) -> usize {
    override_max_chars.unwrap_or_else(|| (12_000 / n_fetch.max(1)).clamp(800, 4_000))
}

pub async fn run_websearch_with_env(
    opts: SearchOptions,
    env: &HashMap<OsString, OsString>,
) -> SearchOutcome {
    let Some(provider) = detect_search_provider_with_env(env) else {
        return SearchOutcome {
            stdout: String::new(),
            stderr: "websearch: no search provider configured — set BRAVE_API_KEY, TAVILY_API_KEY, EXA_API_KEY, or SEARXNG_URL\n".to_string(),
            exit_code: 1,
            web_tag: "web · unconfigured".to_string(),
            original_bytes: 0,
            fetched_pages: 0,
            cached_hits: 0,
        };
    };

    let rt = match web_runtime() {
        Ok(r) => r,
        Err(e) => {
            return SearchOutcome {
                stdout: String::new(),
                stderr: format!("websearch: {e}\n"),
                exit_code: 1,
                web_tag: "web · error".to_string(),
                original_bytes: 0,
                fetched_pages: 0,
                cached_hits: 0,
            };
        }
    };

    let limit = opts.limit.clamp(1, 20);
    let timeout = Duration::from_millis(opts.timeout_ms.unwrap_or(DEFAULT_TOTAL_TIMEOUT_MS).max(200));

    let hits = match query_provider(rt, &provider, &opts.query, limit, timeout).await {
        Ok(h) => h,
        Err(e) => {
            return SearchOutcome {
                stdout: String::new(),
                stderr: format!("websearch ({}): {e}\n", provider.name()),
                exit_code: 1,
                web_tag: format!("web · {} error", provider.name()),
                original_bytes: 0,
                fetched_pages: 0,
                cached_hits: 0,
            };
        }
    };

    if hits.is_empty() {
        return SearchOutcome {
            stdout: format!("No results for '{}'\n", opts.query),
            stderr: String::new(),
            exit_code: 0,
            web_tag: format!("web · {} · 0 results", provider.name()),
            original_bytes: 0,
            fetched_pages: 0,
            cached_hits: 0,
        };
    }

    if opts.fetch_count == 0 {
        let mut out = String::new();
        for (idx, hit) in hits.iter().enumerate() {
            let title = collapse_whitespace_single_line(&hit.title);
            let snip = collapse_whitespace_single_line(&hit.snippet);
            out.push_str(&format!("{}. {} | {} | {}\n", idx + 1, title, hit.url, snip));
        }
        return SearchOutcome {
            stdout: out,
            stderr: String::new(),
            exit_code: 0,
            web_tag: format!("web · {} · {} results", provider.name(), hits.len()),
            original_bytes: 0,
            fetched_pages: 0,
            cached_hits: 0,
        };
    }

    let n_fetch = opts.fetch_count.min(hits.len()).min(12);
    let per_page_budget = websearch_per_page_budget(n_fetch, opts.max_chars);
    let futs = hits.iter().take(n_fetch).map(|hit| {
        fetch_url_internal(
            FetchOptions {
                url: hit.url.clone(),
                raw: false,
                fresh: opts.fresh,
                keep_links: false,
                max_chars: per_page_budget,
                lines: None,
                find: None,
                section: None,
                query: Some(opts.query.clone()),
                timeout_ms: opts.timeout_ms,
                out_file: None,
            },
            false,
            false,
        )
    });
    let fetched = join_all(futs).await;

    let mut ok_count = 0usize;
    let mut cached_hits = 0usize;
    let mut total_original_bytes = 0usize;
    let mut out = String::new();
    for (idx, (hit, res)) in hits.iter().take(n_fetch).zip(fetched).enumerate() {
        if idx > 0 {
            out.push_str("\n---\n\n");
        }
        let title = collapse_whitespace_single_line(&hit.title);
        out.push_str(&format!("## [{}] {}\n", idx + 1, title));
        out.push_str(&format!("URL: {}\n", hit.url));
        out.push_str(&format!("Source: [{}ms · {}]\n\n", res.elapsed_ms, res.web_tag));
        total_original_bytes += res.original_bytes;
        if res.from_cache {
            cached_hits += 1;
        }
        if res.exit_code == 0 {
            ok_count += 1;
            out.push_str(res.stdout.trim_end());
            out.push('\n');
        } else if !res.stdout.trim().is_empty() {
            out.push_str(res.stdout.trim());
            out.push('\n');
        } else if !res.stderr.trim().is_empty() {
            out.push_str(&format!("[skipped: {}]\n", res.stderr.trim()));
        } else {
            out.push_str(&format!("[skipped: exit {}]\n", res.exit_code));
        }
    }

    SearchOutcome {
        stdout: out,
        stderr: if ok_count == 0 {
            format!("websearch: all {n_fetch} page fetches failed or were blocked\n")
        } else {
            String::new()
        },
        exit_code: if ok_count == 0 { 1 } else { 0 },
        web_tag: format!(
            "web · {} · fetched {ok_count}/{n_fetch} pages",
            provider.name()
        ),
        original_bytes: total_original_bytes,
        fetched_pages: ok_count,
        cached_hits,
    }
}

async fn query_provider(
    rt: &WebRuntime,
    provider: &SearchProvider,
    query: &str,
    limit: usize,
    timeout: Duration,
) -> Result<Vec<SearchHit>, String> {
    let resp = match provider {
        SearchProvider::Brave(key) => rt
            .client
            .get("https://api.search.brave.com/res/v1/web/search")
            .query(&[("q", query), ("count", &limit.to_string())])
            .header("X-Subscription-Token", key)
            .header(ACCEPT, "application/json")
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?,
        SearchProvider::Tavily(key) => rt
            .client
            .post("https://api.tavily.com/search")
            .json(&serde_json::json!({
                "api_key": key,
                "query": query,
                "max_results": limit,
                "search_depth": "basic"
            }))
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?,
        SearchProvider::Exa(key) => rt
            .client
            .post("https://api.exa.ai/search")
            .header("x-api-key", key)
            .json(&serde_json::json!({
                "query": query,
                "numResults": limit,
                "contents": { "highlights": { "numSentences": 2 } }
            }))
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?,
        SearchProvider::Searxng(base) => {
            let url = format!("{}/search", base.trim_end_matches('/'));
            rt.client
                .get(url)
                .query(&[("q", query), ("format", "json")])
                .header(ACCEPT, "application/json")
                .timeout(timeout)
                .send()
                .await
                .map_err(|e| e.to_string())?
        }
    };

    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let mut resp = resp;
    let mut raw_json = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("read error: {e}"))? {
        if raw_json.len() + chunk.len() > MAX_TEXT_BODY_BYTES {
            return Err("search provider response exceeded 2MB cap".to_string());
        }
        raw_json.extend_from_slice(&chunk);
    }
    let val: Value = serde_json::from_slice(&raw_json).map_err(|e| format!("invalid JSON: {e}"))?;
    Ok(parse_provider_results(provider, &val, limit))
}

pub fn parse_provider_results(provider: &SearchProvider, val: &Value, limit: usize) -> Vec<SearchHit> {
    let arr = match provider {
        SearchProvider::Brave(_) => val
            .get("web")
            .and_then(|w| w.get("results"))
            .and_then(|r| r.as_array()),
        SearchProvider::Tavily(_) | SearchProvider::Exa(_) | SearchProvider::Searxng(_) => {
            val.get("results").and_then(|r| r.as_array())
        }
    };
    let Some(items) = arr else {
        return Vec::new();
    };
    let mut seen_urls = HashSet::new();
    items
        .iter()
        .filter_map(|item| {
            let url = item.get("url")?.as_str()?.trim().to_string();
            if url.is_empty() || !seen_urls.insert(url.clone()) {
                return None;
            }
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or(&url)
                .to_string();
            let snippet = match provider {
                SearchProvider::Brave(_) => item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                SearchProvider::Tavily(_) | SearchProvider::Searxng(_) => item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                SearchProvider::Exa(_) => item
                    .get("highlights")
                    .and_then(|v| v.as_array())
                    .map(|hs| {
                        hs.iter()
                            .filter_map(|x| x.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .or_else(|| {
                        item.get("text")
                            .and_then(|v| v.as_str())
                            .map(|s| s.chars().take(240).collect())
                    })
                    .unwrap_or_default(),
            };
            Some(SearchHit {
                title,
                url,
                snippet,
            })
        })
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distill_html_extracts_main_and_strips_chrome() {
        let html = r#"
        <!doctype html>
        <html>
          <head><title>Rust OnceLock Docs</title><style>.x{color:red}</style></head>
          <body>
            <nav><a href="/">Home</a><a href="/docs">Docs</a></nav>
            <main>
              <h1>OnceLock</h1>
              <p>A synchronization primitive which can be written to only once.</p>
              <p>More details here so it clears the minimum main content length cleanly.</p>
            </main>
            <footer>Copyright 2026</footer>
            <script>console.log("noise")</script>
          </body>
        </html>
        "#;
        let md = distill_html(html).unwrap();
        assert!(md.starts_with("# OnceLock"));
        assert!(md.contains("synchronization primitive"));
        assert!(!md.contains("Home"));
        assert!(!md.contains("Copyright 2026"));
        assert!(!md.contains("console.log"));
        assert!(!md.contains("color:red"));

        let no_h1 = r#"<html><head><title>Title Fallback</title></head><body><main><p>Body paragraph with enough characters to clear the 80 char threshold cleanly.</p></main></body></html>"#;
        let md2 = distill_html(no_h1).unwrap();
        assert!(md2.starts_with("# Title Fallback"));
    }

    #[test]
    fn block_classifier_catches_403_and_js_challenge() {
        assert!(looks_like_js_or_bot_wall(StatusCode::FORBIDDEN, "denied", "denied"));
        assert!(looks_like_js_or_bot_wall(
            StatusCode::OK,
            "<html><body>Just a moment... Checking your browser</body></html>",
            "Just a moment... Checking your browser"
        ));
        assert!(!looks_like_js_or_bot_wall(
            StatusCode::OK,
            "<html><body><p>Normal short page</p></body></html>",
            &"a".repeat(300)
        ));
    }

    #[test]
    fn max_chars_truncates_cleanly_with_notice() {
        let s = "line one\nline two\nline three\nline four".to_string();
        let cut = apply_max_chars(s, 18);
        assert!(cut.starts_with("line one\nline two"));
        assert!(cut.contains("truncated at"));
        assert!(cut.contains("--max-chars 0"));
    }

    #[test]
    fn strip_links_and_targeted_filters_work() {
        let sample = "# Arc\n\nUses [Mutex](struct.Mutex.html \"struct std::sync::Mutex\") and [Rust](https://www.rust-lang.org \"home\").\n\n## Examples\nLine A\nget_or_init here\nLine B\n\n## Footer\nEnd";
        let opts = FetchOptions {
            url: "https://x.test".into(),
            raw: false,
            fresh: false,
            keep_links: false,
            max_chars: 24_000,
            lines: None,
            find: None,
            section: Some("Examples".into()),
            query: None,
            timeout_ms: None,
            out_file: None,
        };
        let stripped = strip_relative_doc_links(sample);
        assert!(stripped.contains("Uses Mutex and [Rust](https://www.rust-lang.org)."));
        let sec = format_fetched_body(sample.into(), &opts);
        assert!(sec.contains("## Examples"));
        assert!(sec.contains("get_or_init"));
        assert!(!sec.contains("## Footer"));

        let mut fopts = opts.clone();
        fopts.section = None;
        fopts.find = Some("get_or_init".into());
        let found = format_fetched_body(sample.into(), &fopts);
        assert!(found.contains("get_or_init"));
        assert!(!found.contains("Mutex"));
    }

    #[test]
    fn parses_all_four_search_providers() {
        let brave = serde_json::json!({
            "web": { "results": [{"title": "B1", "url": "https://b.test", "description": "desc b"}] }
        });
        assert_eq!(
            parse_provider_results(&SearchProvider::Brave("k".into()), &brave, 5),
            vec![SearchHit { title: "B1".into(), url: "https://b.test".into(), snippet: "desc b".into() }]
        );

        let tavily = serde_json::json!({
            "results": [{"title": "T1", "url": "https://t.test", "content": "desc t"}]
        });
        assert_eq!(
            parse_provider_results(&SearchProvider::Tavily("k".into()), &tavily, 5),
            vec![SearchHit { title: "T1".into(), url: "https://t.test".into(), snippet: "desc t".into() }]
        );

        let exa = serde_json::json!({
            "results": [{"title": "E1", "url": "https://e.test", "highlights": ["hl1", "hl2"]}]
        });
        assert_eq!(
            parse_provider_results(&SearchProvider::Exa("k".into()), &exa, 5),
            vec![SearchHit { title: "E1".into(), url: "https://e.test".into(), snippet: "hl1 hl2".into() }]
        );

        let searx = serde_json::json!({
            "results": [{"title": "S1", "url": "https://s.test", "content": "desc s"}]
        });
        assert_eq!(
            parse_provider_results(&SearchProvider::Searxng("http://x".into()), &searx, 5),
            vec![SearchHit { title: "S1".into(), url: "https://s.test".into(), snippet: "desc s".into() }]
        );
    }

    #[test]
    fn max_chars_and_markdown_filters_respect_utf8_and_code_fences() {
        let multi = "αβγδεζηθικ\n".repeat(4);
        let capped = apply_max_chars(multi, 10);
        assert!(capped.is_char_boundary(capped.len()));
        assert!(capped.contains("truncated at"));

        let md = "# Title\n\n```md\n# FakeHeading\n[keep](local.html)\n```\n\nInline `[stay](here.md)` and [drop](rel.md \"tip\").\n\n## Real Section\nBody line\n";
        let stripped = strip_relative_doc_links(md);
        assert!(stripped.contains("[keep](local.html)"));
        assert!(stripped.contains("`[stay](here.md)`"));
        assert!(stripped.contains("and drop."));

        let sec = extract_section_md(md, "Real Section").unwrap();
        assert!(sec.contains("Body line"));
        assert!(extract_section_md(md, "FakeHeading").is_none());
    }

    #[tokio::test]
    async fn ssrf_guard_blocks_private_targets_on_redirect_and_allows_direct_loopback() {
        assert!(validate_url_ssrf("http://127.0.0.1:8080/health", true).await.is_ok());
        assert!(validate_url_ssrf("http://127.0.0.1:8080/health", false).await.is_err());
        assert!(validate_url_ssrf("http://169.254.169.254/latest/meta-data/", false).await.is_err());
        assert!(validate_url_ssrf("http://10.0.0.1/", false).await.is_err());
        assert!(validate_url_ssrf("http://localhost:3000/", false).await.is_err());
        assert!(validate_url_ssrf("http://[::1]:8080/", false).await.is_err());
    }

    #[test]
    fn link_hubs_and_line_invariant_preserve_links_and_newlines() {
        let llms_txt = "# Docs Hub\n\n- [Guide](guides/intro.md \"Intro\")\n- [CLI](cli.md)\n- [SDK](sdk.md)\n";
        assert!(is_link_hub("https://docs.example.test/llms.txt", llms_txt));
        let base = Url::parse("https://docs.example.test/llms.txt").unwrap();
        let canonical = canonicalize_md_links(llms_txt, &base);
        let display_hub = strip_doc_links_for_display(&canonical, Some(&base), true, false);
        assert!(display_hub.contains("https://docs.example.test/guides/intro.md"));
        assert_eq!(canonical.lines().count(), display_hub.lines().count());
        assert_eq!(
            canonical.bytes().filter(|&b| b == b'\n').count(),
            display_hub.bytes().filter(|&b| b == b'\n').count()
        );

        let normal = "# Spec\n\nUses [Foo\nBar](rel.md \"tip\").\nNext line.\n";
        let normal_canon = canonicalize_md_links(normal, &base);
        let normal_disp = strip_doc_links_for_display(&normal_canon, Some(&base), false, false);
        let rel_stripped = strip_relative_doc_links(normal);
        assert_eq!(
            normal.bytes().filter(|&b| b == b'\n').count(),
            normal_canon.bytes().filter(|&b| b == b'\n').count()
        );
        assert_eq!(
            normal_canon.bytes().filter(|&b| b == b'\n').count(),
            normal_disp.bytes().filter(|&b| b == b'\n').count()
        );
        assert_eq!(
            normal.bytes().filter(|&b| b == b'\n').count(),
            rel_stripped.bytes().filter(|&b| b == b'\n').count()
        );
    }

    #[test]
    fn multi_article_thread_preserves_all_comments_and_closing_fix() {
        let mut html = String::from("<html><head><title>Issue Thread #42</title></head><body><div id=\"comments\">");
        for i in 1..=40 {
            if i == 20 {
                html.push_str("<article><p>Comment 20 code reproducer:</p><pre><code>fn repro() { panic!(\"boom\"); }</code></pre></article>");
            } else if i == 40 {
                html.push_str("<article><p>Comment 40 FIX: upgrade crate v2.3.1 resolves the hang completely.</p></article>");
            } else {
                html.push_str(&format!("<article><p>Comment {i}: verifying behavior across workers with enough words to exceed 80 chars comfortably.</p></article>"));
            }
        }
        html.push_str("</div></body></html>");
        let dist = distill_html_rich(&html).unwrap();
        assert!(dist.md.contains("Comment 1:"));
        assert!(dist.md.contains("Comment 20"));
        assert!(dist.md.contains("Comment 40 FIX"));

        let digested = digest::smart_digest(&dist.md, 1_600, Some("md"), 0, &JumpHint::None);
        assert!(digested.len() <= 1_600);
        assert!(digested.contains("Comment 1:"));
        assert!(digested.contains("repro()"));
        assert!(digested.contains("Comment 40 FIX"));
    }

    #[test]
    fn spa_json_ld_and_meta_extract_article_without_chrome() {
        let html = r#"<!doctype html>
        <html>
          <head>
            <title>SPA News</title>
            <meta name="description" content="Fallback summary from meta tag." />
            <script type="application/ld+json">
              {"@context":"https://schema.org","headline":"JSON-LD Story Headline","articleBody":"Complete story body stored in structured LD JSON so client-rendered SPAs still surrender readable facts cleanly. Adding sufficient narrative detail across multiple sentences to exceed two hundred characters comfortably and represent real journalism metadata."}
            </script>
          </head>
          <body>
            <div hidden>Hidden banner</div>
            <div aria-hidden="true">Screenreader hidden junk</div>
            <div role="dialog">Accept all cookies now</div>
            <div id="__next"></div>
            <script>window.__DATA__={};</script>
          </body>
        </html>"#;
        let dist = distill_html_rich(html).unwrap();
        assert!(dist.used_json_ld);
        assert!(dist.md.contains("JSON-LD Story Headline"));
        assert!(dist.md.contains("Complete story body"));
        assert_eq!(dist.meta_desc, "Fallback summary from meta tag.");
        assert!(!dist.md.contains("Hidden banner"));
        assert!(!dist.md.contains("Accept all cookies"));
    }

    #[test]
    fn arxiv_pdf_hint_and_split_cache_roundtrip_work() {
        let u1 = Url::parse("https://arxiv.org/pdf/2401.12345.pdf").unwrap();
        let u2 = Url::parse("https://arxiv.org/pdf/2401.12345").unwrap();
        let u3 = Url::parse("https://example.com/file.pdf").unwrap();
        assert!(arxiv_pdf_hint(&u1, "application/pdf").contains("arxiv.org/html/2401.12345"));
        assert!(arxiv_pdf_hint(&u2, "application/pdf").contains("arxiv.org/html/2401.12345"));
        assert!(arxiv_pdf_hint(&u3, "application/pdf").is_empty());
        assert!(arxiv_pdf_hint(&u1, "text/html").is_empty());

        let tmp = std::env::temp_dir().join(format!("fastsh-web-split-cache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let rt = WebRuntime {
            client: Client::new(),
            cache_dir: tmp.clone(),
            mem_cache: RwLock::new(HashMap::new()),
        };
        let url = "https://split-cache.test/doc";
        let key = cache_key(url, false);
        let legacy = tmp.join(format!("{key}.cache"));
        fs::write(&legacy, b"legacy_junk").unwrap();
        let body_text = "# Doc\nLine 2\nLine 3\n";
        let body_path = write_cache(
            &rt,
            url,
            url,
            false,
            200,
            512,
            "md",
            Some("\"v1\"".into()),
            Some("420".into()),
            false,
            body_text,
        );
        assert!(body_path.ends_with(format!("{key}.txt")));
        assert!(tmp.join(format!("{key}.meta.json")).exists());
        assert!(!legacy.exists(), "legacy .cache must be cleaned up");
        assert_eq!(fs::read_to_string(&body_path).unwrap(), body_text);

        // Clear memory cache to prove disk split-cache read works
        rt.mem_cache.write().clear();
        match read_cache_status(&rt, url, false) {
            CacheLookup::Fresh(rec) => {
                assert_eq!(&*rec.body, body_text);
                assert_eq!(rec.x_markdown_tokens.as_deref(), Some("420"));
                assert_eq!(rec.cache_path, body_path);
            }
            _ => panic!("expected Fresh hit from split cache"),
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn websearch_per_page_budget_scales_with_fetch_count() {
        assert_eq!(websearch_per_page_budget(1, None), 4_000);
        assert_eq!(websearch_per_page_budget(3, None), 4_000);
        assert_eq!(websearch_per_page_budget(5, None), 2_400);
        assert_eq!(websearch_per_page_budget(20, None), 800);
        assert_eq!(websearch_per_page_budget(5, Some(1500)), 1_500);
    }

    #[test]
    fn rustdoc_not_link_hub_and_strips_backtick_links_while_cache_keeps_canonical() {
        let rustdoc = concat!(
            "# Struct [`String`](struct.String.html) [§](#top)\n\n",
            "See [`Vec`](../vec/struct.Vec.html) and [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110).\n\n",
            "## [Implementations](#implementations) [§](#implementations)\n\n",
            "### impl [`String`](struct.String.html)\n\n",
            "#### [`pub fn push_str`](struct.String.html#method.push_str) [§](#method.push_str)\n\n",
            "Appends [`&str`](../primitive.str.html) and [Run](https://play.rust-lang.org/?version=stable&code=%5D%0Afn+main%28%29+%7B%7D).\n\n",
            "Prose lines explaining UTF-8 allocation behavior without hub list styling.\n",
            "More narrative text so link_lines remains well below the hub threshold.\n",
        );
        let base_url = "https://doc.rust-lang.org/std/string/struct.String.html";
        let base = Url::parse(base_url).unwrap();
        assert!(!is_link_hub(base_url, rustdoc));

        let html_dir_list = (0..12)
            .map(|i| format!("- [Module Item {i}](mod_{i}/index.html)"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(is_link_hub("https://docs.example.test/api/", &html_dir_list));

        let canonical = canonicalize_md_links(rustdoc, &base);
        assert!(canonical.contains("[`Vec`](https://doc.rust-lang.org/std/vec/struct.Vec.html)"));
        assert!(canonical.contains("[`String`](https://doc.rust-lang.org/std/string/struct.String.html)"));

        let display = strip_doc_links_for_display(&canonical, Some(&base), false, false);
        assert!(display.contains("See `Vec` and [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110)."), "got:\n{display}");
        assert!(display.contains("### impl `String`"), "got:\n{display}");
        assert!(display.contains("Appends `&str` and Run."), "got:\n{display}");
        assert!(!display.contains("https://doc.rust-lang.org/"), "same-origin link not stripped:\n{display}");
        assert!(!display.contains("play.rust-lang.org"), "playground URL not stripped:\n{display}");
        assert!(!display.contains('§'), "bare anchor glyph not dropped:\n{display}");
        assert_eq!(
            canonical.bytes().filter(|&b| b == b'\n').count(),
            display.bytes().filter(|&b| b == b'\n').count()
        );

        let kept = strip_doc_links_for_display(&canonical, Some(&base), false, true);
        assert!(kept.contains("https://doc.rust-lang.org/std/vec/struct.Vec.html"));
        assert!(kept.contains("play.rust-lang.org"));
    }
}
