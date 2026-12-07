//! Ignored end-to-end performance benchmark harness for fastsh hot paths.
//!
//! Spawns a persistent `fastsh mcp` child process over stdin/stdout JSON-RPC
//! (`initialize` -> `notifications/initialized` -> `tools/call`) and measures
//! real wall latency of deterministic synthetic workloads placed under
//! `std::env::temp_dir()`. Fixtures are removed when each benchmark finishes.
//!
//! Every benchmark asserts exact result correctness (counts and matches)
//! before printing one structured timing line per workload:
//!
//! ```text
//! BENCH <name> <median_us>us <mean_us>us
//! ```
//!
//! All benchmarks are `#[ignore]` so a normal `cargo test` run stays fast
//! (it only compiles this file). Run the harness with:
//!
//! ```powershell
//! cargo test --release --locked --test perf_bench -- --ignored --nocapture
//! ```
//!
//! Uses only `std` plus `serde_json` (already a dependency); no PII, no
//! hardcoded personal paths, no unreleased model names.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long one `tools/call` may take before the harness fails loudly
/// instead of hanging forever.
const CALL_TIMEOUT: Duration = Duration::from_secs(120);
/// Timed repetitions per workload after the warm-up call.
const WARM_ITERS: usize = 7;
/// Tool used for every hot-path measurement.
const TOOL_RUN: &str = "run";

// ============================================================================
// Persistent MCP stdio client (newline-delimited JSON-RPC 2.0)
// ============================================================================

type ResponseSlot = Arc<(Mutex<HashMap<u64, serde_json::Value>>, Condvar)>;

struct Mcp {
    child: Child,
    stdin: ChildStdin,
    next_id: u64,
    slot: ResponseSlot,
    reader: Option<JoinHandle<()>>,
}

impl Mcp {
    fn spawn() -> Self {
        let bin = env!("CARGO_BIN_EXE_fastsh");
        let mut child = Command::new(bin)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn fastsh mcp child");
        let stdin = child.stdin.take().expect("take mcp child stdin");
        let stdout = child.stdout.take().expect("take mcp child stdout");
        let slot: ResponseSlot = Arc::new((Mutex::new(HashMap::new()), Condvar::new()));
        let reader_slot = Arc::clone(&slot);
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let line = match line {
                    Ok(line) => line,
                    Err(_) => break,
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                if let Some(id) = value.get("id").and_then(serde_json::Value::as_u64) {
                    let (lock, cvar) = &*reader_slot;
                    lock.lock().expect("response slot lock").insert(id, value);
                    cvar.notify_all();
                }
            }
        });
        let mut client = Self {
            child,
            stdin,
            next_id: 1,
            slot,
            reader: Some(reader),
        };
        client.handshake();
        client
    }

    fn handshake(&mut self) {
        let response = self.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "perf-bench", "version": "0.0.0"}
            }),
        );
        assert!(
            response.get("result").is_some(),
            "mcp initialize failed: {response}"
        );
        self.notify("notifications/initialized", serde_json::json!({}));
    }

    fn send_framed(&mut self, payload: &str) {
        let mut framed = payload.to_string();
        framed.push('\n');
        self.stdin
            .write_all(framed.as_bytes())
            .expect("write to mcp child stdin");
        self.stdin.flush().expect("flush mcp child stdin");
    }

    fn request(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        let id = self.next_id;
        self.next_id += 1;
        let line = serde_json::to_string(
            &serde_json::json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
        )
        .expect("encode JSON-RPC request");
        self.send_framed(&line);
        let (lock, cvar) = &*self.slot;
        let (mut pending, _wait) = cvar
            .wait_timeout_while(
                lock.lock().expect("response slot lock"),
                CALL_TIMEOUT,
                |map| !map.contains_key(&id),
            )
            .expect("response slot wait");
        match pending.remove(&id) {
            Some(value) => {
                if let Some(error) = value.get("error") {
                    panic!("mcp method {method} returned error: {error}");
                }
                value
            }
            None => panic!(
                "mcp method {method} timed out after {}s",
                CALL_TIMEOUT.as_secs()
            ),
        }
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) {
        let line = serde_json::to_string(
            &serde_json::json!({"jsonrpc": "2.0", "method": method, "params": params}),
        )
        .expect("encode JSON-RPC notification");
        self.send_framed(&line);
    }

    /// Calls the `run` tool with an uncapped response budget and returns
    /// `(text, is_error)`. A non-zero tool exit still yields `result` text,
    /// so callers assert on the text itself (needed for `diff -u`).
    fn call_run(&mut self, cmd: &str, cwd: &Path) -> (String, bool) {
        let response = self.request(
            "tools/call",
            serde_json::json!({
                "name": TOOL_RUN,
                "arguments": {
                    "cmd": cmd,
                    "cwd": cwd.to_string_lossy(),
                    "max_output_bytes": 0
                }
            }),
        );
        let result = response
            .get("result")
            .unwrap_or_else(|| panic!("tools/call {cmd:?} has no result: {response}"));
        let is_error = result
            .get("isError")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let mut text = String::new();
        if let Some(items) = result.get("content").and_then(|v| v.as_array()) {
            for item in items {
                if let Some(part) = item.get("text").and_then(|v| v.as_str()) {
                    text.push_str(part);
                }
            }
        }
        (text, is_error)
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Helpers: stats, output shaping, fixtures, deterministic RNG
// ============================================================================

/// Median and mean of latency samples in microseconds.
fn stats_us(samples: &[u128]) -> (u128, u128) {
    assert!(!samples.is_empty(), "no latency samples recorded");
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let mean = sorted.iter().sum::<u128>() / sorted.len() as u128;
    (median, mean)
}

fn bench_report(name: &str, samples: &[u128]) {
    let (median, mean) = stats_us(samples);
    println!("BENCH {name} {median}us {mean}us");
}

/// Body lines of a `run` result: drops the trailing `[Nms · label]` footer.
fn body_lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim_end)
        .filter(|line| {
            let trimmed = line.trim();
            !(trimmed.starts_with('[') && trimmed.ends_with(']'))
        })
        .collect()
}

/// Self-cleaning fixture root under the system temp dir.
struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn fresh(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("fastsh-perf-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        Self { dir }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Deterministic 64-bit LCG (fixed seed per workload, no RNG crate needed).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

// ============================================================================
// 600-file synthetic Rust workspace (shared by rg / counts / fd / outline)
// ============================================================================

const RS6_COUNT: usize = 600;
const RS6_PATTERNS: [&str; 6] = [
    "alpha_token",
    "beta_token",
    "gamma_token",
    "BenchRec",
    "bench_alpha_",
    "bench fixture",
];

fn rs_file_text(i: usize) -> String {
    format!(
        "// bench fixture {i}\n\
         pub fn bench_alpha_{i}() {{\n\
         \x20   let alpha_token = {i};\n\
         \x20   let beta_token = alpha_token + 1;\n\
         \x20   let gamma_token = beta_token + 1;\n\
         }}\n\
         pub struct BenchRec{i} {{\n\
         \x20   pub alpha_token: u64,\n\
         }}\n"
    )
}

/// Matching-line hits of `pattern` inside one template file (template text is
/// index-independent for every pattern in [`RS6_PATTERNS`]).
fn template_line_hits(pattern: &str) -> usize {
    rs_file_text(0)
        .lines()
        .filter(|line| line.contains(pattern))
        .count()
}

fn build_rs6(root: &Path) -> PathBuf {
    let dir = root.join("rs6");
    std::fs::create_dir_all(&dir).expect("create rs6 dir");
    for i in 0..RS6_COUNT {
        std::fs::write(dir.join(format!("mod_{i:04}.rs")), rs_file_text(i))
            .expect("write rs fixture");
    }
    dir
}

// ============================================================================
// Benchmarks
// ============================================================================

/// Tiny command latency: 100 timed `echo ok` iterations over persistent MCP.
#[test]
#[ignore]
fn bench_tiny_echo() {
    let fixture = Fixture::fresh("tiny_echo");
    let mut mcp = Mcp::spawn();
    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run("echo ok", &fixture.dir);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "echo ok failed: {text}");
        assert!(
            body_lines(&text).iter().any(|line| line.trim() == "ok"),
            "unexpected echo output: {text}"
        );
    }
    bench_report("tiny_echo", &samples);
}

/// Plain `rg` over the 600-file workspace: one cold call, then warm calls.
#[test]
#[ignore]
fn bench_rg_cold_warm() {
    let fixture = Fixture::fresh("rg");
    let workspace = build_rs6(&fixture.dir);
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        assert!(
            !text.is_empty(),
            "rg returned empty text (tool error?)"
        );
        let hits = body_lines(text)
            .iter()
            .filter(|line| line.contains("bench_alpha_"))
            .count();
        assert_eq!(hits, RS6_COUNT, "rg match-line count wrong: {text}");
    };

    let start = Instant::now();
    let (cold_text, cold_error) = mcp.call_run("rg -F bench_alpha_ .", &workspace);
    let cold_us = start.elapsed().as_micros();
    assert!(!cold_error, "cold rg failed: {cold_text}");
    check(&cold_text);
    bench_report("rg_cold", &[cold_us]);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run("rg -F bench_alpha_ .", &workspace);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "warm rg failed: {text}");
        check(&text);
    }
    bench_report("rg_warm", &samples);
}

/// Multi-pattern `rg --counts -F` (6 patterns): one cold call, then warm.
#[test]
#[ignore]
fn bench_rg_counts_cold_warm() {
    let fixture = Fixture::fresh("rg_counts");
    let workspace = build_rs6(&fixture.dir);
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let mut got: HashMap<String, usize> = HashMap::new();
        for line in body_lines(text) {
            let (pattern, count) = line
                .split_once('\t')
                .unwrap_or_else(|| panic!("malformed counts line: {line}"));
            got.insert(
                pattern.to_string(),
                count
                    .trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("bad count in line: {line}")),
            );
        }
        assert_eq!(got.len(), RS6_PATTERNS.len(), "counts output wrong: {text}");
        for pattern in RS6_PATTERNS {
            let expected = template_line_hits(pattern) * RS6_COUNT;
            assert_eq!(
                got.get(pattern),
                Some(&expected),
                "pattern {pattern} count wrong: {text}"
            );
        }
    };
    let cmd = "rg --counts -F -e alpha_token -e beta_token -e gamma_token \
               -e BenchRec -e bench_alpha_ -e 'bench fixture' .";

    let start = Instant::now();
    let (cold_text, cold_error) = mcp.call_run(cmd, &workspace);
    let cold_us = start.elapsed().as_micros();
    assert!(!cold_error, "cold rg --counts failed: {cold_text}");
    check(&cold_text);
    bench_report("rg_counts_cold", &[cold_us]);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run(cmd, &workspace);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "warm rg --counts failed: {text}");
        check(&text);
    }
    bench_report("rg_counts_warm", &samples);
}

/// Warm `fd -t f` file listing over the 600-file workspace.
#[test]
#[ignore]
fn bench_fd_warm() {
    let fixture = Fixture::fresh("fd");
    let workspace = build_rs6(&fixture.dir);
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let files = body_lines(text);
        assert_eq!(files.len(), RS6_COUNT, "fd file count wrong: {text}");
    };

    let (warmup, warmup_error) = mcp.call_run("fd -t f .", &workspace);
    assert!(!warmup_error, "fd warm-up failed: {warmup}");
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run("fd -t f .", &workspace);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "fd failed: {text}");
        check(&text);
    }
    bench_report("fd_warm", &samples);
}

/// Warm `fd -t f -e rs | xargs wc -l` over 300 files (25 lines each).
#[test]
#[ignore]
fn bench_xargs_wc_warm() {
    const FILES: usize = 300;
    const LINES_PER_FILE: usize = 25;
    const EXPECTED_TOTAL: usize = FILES * LINES_PER_FILE;

    let fixture = Fixture::fresh("xargs_wc");
    let dir = fixture.dir.join("wcl");
    std::fs::create_dir_all(&dir).expect("create wcl dir");
    for j in 0..FILES {
        let mut text = String::new();
        for k in 0..LINES_PER_FILE {
            text.push_str(&format!("let row_{k} = {j} + {k}; // wcl fixture\n"));
        }
        std::fs::write(dir.join(format!("w_{j:03}.rs")), text).expect("write wcl fixture");
    }
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let mut grand_total = 0usize;
        let mut data_rows = 0usize;
        for line in body_lines(text) {
            let mut fields = line.split_whitespace();
            let first = fields.next().unwrap_or_else(|| panic!("bad wc line: {line}"));
            let value: usize = first
                .parse()
                .unwrap_or_else(|_| panic!("bad wc count in line: {line}"));
            if fields.last().is_some_and(|last| last == "total") {
                grand_total += value;
            } else {
                assert_eq!(value, LINES_PER_FILE, "per-file wc count wrong: {line}");
                data_rows += 1;
            }
        }
        assert_eq!(grand_total, EXPECTED_TOTAL, "wc grand total wrong: {text}");
        assert_eq!(data_rows, FILES, "wc data row count wrong: {text}");
    };
    let cmd = "fd -t f -e rs . | xargs wc -l";

    let (warmup, warmup_error) = mcp.call_run(cmd, &dir);
    assert!(!warmup_error, "wc warm-up failed: {warmup}");
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run(cmd, &dir);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "wc failed: {text}");
        check(&text);
    }
    bench_report("xargs_wc_warm", &samples);
}

/// `awk` log analytics over a 60,000-line synthetic log: counts status=500
/// lines plus per-IP and per-path histograms.
#[test]
#[ignore]
fn bench_awk_log() {
    const LOG_LINES: usize = 60_000;
    const EXPECTED_500: usize = LOG_LINES / 10;

    let fixture = Fixture::fresh("awk");
    let dir = fixture.dir.join("logs");
    std::fs::create_dir_all(&dir).expect("create logs dir");
    let mut log = String::with_capacity(4_400_000);
    let mut rng = Lcg(0x243F_6A88_85A3_08D3);
    let mut expected_500 = 0usize;
    for i in 0..LOG_LINES {
        let ip = 1 + i % 8;
        let path = ["a", "b", "c"][i % 3];
        let status = if i % 10 == 9 {
            expected_500 += 1;
            500
        } else if rng.next() % 20 < 15 {
            200
        } else {
            404
        };
        log.push_str(&format!("ip=10.0.0.{ip} path=/api/{path} status={status}\n"));
    }
    assert_eq!(expected_500, EXPECTED_500, "fixture 500-count drift");
    std::fs::write(dir.join("app.log"), log).expect("write log fixture");
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let mut status_500: Option<usize> = None;
        let mut ip_sum = 0usize;
        let mut ip_keys = 0usize;
        let mut path_sum = 0usize;
        let mut path_keys = 0usize;
        for line in body_lines(text) {
            if let Some(rest) = line.strip_prefix("e500=") {
                status_500 = Some(
                    rest.trim()
                        .parse()
                        .unwrap_or_else(|_| panic!("bad e500 value: {line}")),
                );
            } else if let Some(rest) = line.strip_prefix("ipc") {
                ip_sum += rest
                    .trim()
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("bad ipc value: {line}"));
                ip_keys += 1;
            } else if let Some(rest) = line.strip_prefix("pathc") {
                path_sum += rest
                    .trim()
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("bad pathc value: {line}"));
                path_keys += 1;
            } else {
                panic!("unexpected awk output line: {line}");
            }
        }
        assert_eq!(status_500, Some(EXPECTED_500), "status=500 count wrong: {text}");
        assert_eq!(ip_keys, 8, "distinct ip count wrong: {text}");
        assert_eq!(ip_sum, LOG_LINES, "ip histogram sum wrong: {text}");
        assert_eq!(path_keys, 3, "distinct path count wrong: {text}");
        assert_eq!(path_sum, LOG_LINES, "path histogram sum wrong: {text}");
    };
    let cmd = "awk '/status=500/ { e500++ } { ipc[$1]++; pathc[$2]++ } \
               END { print \"e500=\", e500; for (k in ipc) print \"ipc\", ipc[k]; \
               for (k in pathc) print \"pathc\", pathc[k] }' logs/app.log";

    let (warmup, warmup_error) = mcp.call_run(cmd, &fixture.dir);
    assert!(!warmup_error, "awk warm-up failed: {warmup}");
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run(cmd, &fixture.dir);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "awk failed: {text}");
        check(&text);
    }
    bench_report("awk_log", &samples);
}

/// `sort -rn` over 30,000 synthetic numeric lines: exact order asserted.
#[test]
#[ignore]
fn bench_sort_numeric() {
    const SORT_LINES: usize = 30_000;

    let fixture = Fixture::fresh("sort");
    let dir = fixture.dir.join("nums");
    std::fs::create_dir_all(&dir).expect("create nums dir");
    let mut rng = Lcg(0xB7E1_51F1_5EED_2A6B);
    let mut numbers = String::with_capacity(220_000);
    let mut min = u64::MAX;
    let mut max = 0u64;
    for _ in 0..SORT_LINES {
        let value = rng.next() % 1_000_000;
        min = min.min(value);
        max = max.max(value);
        numbers.push_str(&format!("{value}\n"));
    }
    std::fs::write(dir.join("numbers.txt"), numbers).expect("write numbers fixture");
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let lines = body_lines(text);
        assert_eq!(lines.len(), SORT_LINES, "sort line count wrong");
        let mut previous: Option<u64> = None;
        for (index, line) in lines.iter().enumerate() {
            let value: u64 = line
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("bad sort value at {index}: {line}"));
            if index == 0 {
                assert_eq!(value, max, "sort first value is not max");
            }
            if let Some(prev) = previous {
                assert!(value <= prev, "sort order violated at {index}: {prev} < {value}");
            }
            previous = Some(value);
        }
        assert_eq!(previous, Some(min), "sort last value is not min");
    };

    let (warmup, warmup_error) = mcp.call_run("sort -rn numbers.txt", &dir);
    assert!(!warmup_error, "sort warm-up failed");
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run("sort -rn numbers.txt", &dir);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "sort failed");
        check(&text);
    }
    bench_report("sort_numeric", &samples);
}

/// `diff -u` over two 4,000-line files with 40 scattered substitutions.
/// `diff` exits 1 on differences, so only the text is asserted.
#[test]
#[ignore]
fn bench_diff_unified() {
    const DIFF_LINES: usize = 4_000;
    const CHANGED_EVERY: usize = 100;
    const EXPECTED_CHANGED: usize = DIFF_LINES / CHANGED_EVERY;

    let fixture = Fixture::fresh("diff");
    let dir = fixture.dir.join("diff");
    std::fs::create_dir_all(&dir).expect("create diff dir");
    let mut before = String::with_capacity(120_000);
    let mut after = String::with_capacity(120_000);
    for i in 0..DIFF_LINES {
        before.push_str(&format!("line {i:04} data-{i}\n"));
        if i % CHANGED_EVERY == CHANGED_EVERY - 1 {
            after.push_str(&format!("line {i:04} CHANGED-{i}\n"));
        } else {
            after.push_str(&format!("line {i:04} data-{i}\n"));
        }
    }
    std::fs::write(dir.join("a.txt"), before).expect("write diff a.txt");
    std::fs::write(dir.join("b.txt"), after).expect("write diff b.txt");
    let mut mcp = Mcp::spawn();

    let check = |text: &str| {
        let lines = body_lines(text);
        let minus = lines
            .iter()
            .filter(|line| line.starts_with('-') && !line.starts_with("---"))
            .count();
        let plus = lines
            .iter()
            .filter(|line| line.starts_with('+') && !line.starts_with("+++"))
            .count();
        let hunks = lines.iter().filter(|line| line.starts_with("@@")).count();
        assert_eq!(minus, EXPECTED_CHANGED, "diff minus count wrong: {text}");
        assert_eq!(plus, EXPECTED_CHANGED, "diff plus count wrong: {text}");
        assert!(hunks >= 1, "diff has no hunks: {text}");
        assert!(text.contains("CHANGED-"), "diff missing changed marker");
    };

    let (warmup, _) = mcp.call_run("diff -u a.txt b.txt", &dir);
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, _) = mcp.call_run("diff -u a.txt b.txt", &dir);
        samples.push(start.elapsed().as_micros());
        check(&text);
    }
    bench_report("diff_unified", &samples);
}

/// Warm `outline` over the 600-file workspace (uncapped symbol listing).
#[test]
#[ignore]
fn bench_outline_warm() {
    let fixture = Fixture::fresh("outline");
    let workspace = build_rs6(&fixture.dir);
    let mut mcp = Mcp::spawn();

    // Each template file contributes `pub fn`, `pub struct`, and `pub alpha_token` (indent <= 4).
    const EXPECTED_OUTLINE_LINES: usize = RS6_COUNT * 3;
    let check = |text: &str| {
        let lines = body_lines(text);
        assert_eq!(
            lines.len(),
            EXPECTED_OUTLINE_LINES,
            "outline line count wrong ({} lines)",
            lines.len()
        );
        assert!(
            lines.iter().any(|line| line.contains("bench_alpha_7()")),
            "outline missing marker fn"
        );
        assert!(
            lines.iter().any(|line| line.contains("pub struct BenchRec7")),
            "outline missing marker struct"
        );
    };

    let (warmup, warmup_error) = mcp.call_run("outline --max-lines 0 .", &workspace);
    assert!(!warmup_error, "outline warm-up failed: {warmup}");
    check(&warmup);

    let mut samples = Vec::with_capacity(WARM_ITERS);
    for _ in 0..WARM_ITERS {
        let start = Instant::now();
        let (text, is_error) = mcp.call_run("outline --max-lines 0 .", &workspace);
        samples.push(start.elapsed().as_micros());
        assert!(!is_error, "outline failed: {text}");
        check(&text);
    }
    bench_report("outline_warm", &samples);
}

/// Cold one-shot CLI latency baseline: a fresh `fastsh run` per iteration.
#[test]
#[ignore]
fn bench_cli_cold_echo() {
    let fixture = Fixture::fresh("cli_echo");
    let bin = env!("CARGO_BIN_EXE_fastsh");
    let mut samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let start = Instant::now();
        let output = Command::new(bin)
            .arg("run")
            .arg("--cwd")
            .arg(fixture.dir.as_os_str())
            .arg("echo ok")
            .output()
            .expect("spawn fastsh run");
        samples.push(start.elapsed().as_micros());
        assert!(output.status.success(), "cli run failed: {output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.lines().next().is_some_and(|line| line.trim() == "ok"),
            "unexpected cli output: {stdout}"
        );
    }
    bench_report("cli_cold_echo", &samples);
}
