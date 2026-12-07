use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::SystemTime;

use deno_task_shell::{ExecuteResult, ShellCommand, ShellCommandContext, ShellPipeReader, ShellPipeWriter};
use futures::future::LocalBoxFuture;
use futures::FutureExt;
use grep_matcher::Matcher;
use grep_regex::RegexMatcherBuilder;
use ignore::WalkBuilder;

use crate::output;
use crate::runner_win;
use crate::shell::{
    arg_strings, dispatch_subcommand, read_text_inputs, ExecCtx, ExecStats, PathAccess,
};
use crate::workspace_cache;

fn pipe_bytes(stdout: &mut ShellPipeWriter, stderr: &mut ShellPipeWriter, out: &[u8], err: &[u8]) {
    if !out.is_empty() {
        let _ = stdout.write_all(out);
    }
    if !err.is_empty() {
        let _ = stderr.write_all(err);
    }
}

// ============================================================================
// `cut`
// ============================================================================

pub struct CutCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for CutCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_cut_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

#[derive(Clone)]
struct RangeSpec {
    ranges: Vec<(usize, Option<usize>)>, // 1-based inclusive
}

impl RangeSpec {
    fn parse(spec: &str) -> Result<Self, String> {
        let mut ranges = Vec::new();
        for part in spec.split(',') {
            let p = part.trim();
            if p.is_empty() {
                return Err(format!("cut: invalid range '{spec}'"));
            }
            if let Some((a, b)) = p.split_once('-') {
                let start = if a.is_empty() {
                    1
                } else {
                    a.parse::<usize>().map_err(|_| format!("cut: invalid range '{spec}'"))?.max(1)
                };
                let end = if b.is_empty() {
                    None
                } else {
                    Some(b.parse::<usize>().map_err(|_| format!("cut: invalid range '{spec}'"))?.max(1))
                };
                ranges.push((start, end));
            } else {
                let idx = p.parse::<usize>().map_err(|_| format!("cut: invalid range '{spec}'"))?.max(1);
                ranges.push((idx, Some(idx)));
            }
        }
        Ok(Self { ranges })
    }

    fn contains(&self, pos_1based: usize) -> bool {
        self.ranges
            .iter()
            .any(|&(s, e)| pos_1based >= s && e.map(|hi| pos_1based <= hi).unwrap_or(true))
    }
}

pub(crate) fn run_cut_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut delim = '\t';
    let mut fields: Option<RangeSpec> = None;
    let mut chars_spec: Option<RangeSpec> = None;
    let mut only_delimited = false;
    let mut complement = false;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !after_dashdash && arg == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash {
            match arg.as_str() {
                "-s" | "--only-delimited" => only_delimited = true,
                "--complement" => complement = true,
                "-d" | "--delimiter" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        let _ = stderr.write_line("cut: -d requires a delimiter");
                        return 1;
                    };
                    delim = v.chars().next().unwrap_or('\0');
                }
                "-f" | "--fields" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        let _ = stderr.write_line("cut: -f requires a field list");
                        return 1;
                    };
                    match RangeSpec::parse(v) {
                        Ok(r) => fields = Some(r),
                        Err(e) => {
                            let _ = stderr.write_line(&e);
                            return 1;
                        }
                    }
                }
                "-c" | "--characters" | "-b" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        let _ = stderr.write_line("cut: -c requires a range list");
                        return 1;
                    };
                    match RangeSpec::parse(v) {
                        Ok(r) => chars_spec = Some(r),
                        Err(e) => {
                            let _ = stderr.write_line(&e);
                            return 1;
                        }
                    }
                }
                s if s.starts_with("-d") && s.len() > 2 => {
                    delim = s[2..].chars().next().unwrap_or('\0');
                }
                s if s.starts_with("-f") && s.len() > 2 => match RangeSpec::parse(&s[2..]) {
                    Ok(r) => fields = Some(r),
                    Err(e) => {
                        let _ = stderr.write_line(&e);
                        return 1;
                    }
                },
                s if s.starts_with("-c") && s.len() > 2 => match RangeSpec::parse(&s[2..]) {
                    Ok(r) => chars_spec = Some(r),
                    Err(e) => {
                        let _ = stderr.write_line(&e);
                        return 1;
                    }
                },
                s if s.starts_with('-') && s.len() > 1 => {
                    let _ = stderr.write_line(&format!("cut: unsupported flag '{s}' (supported: -d, -f, -c, -s, --complement)"));
                    return 1;
                }
                _ => files.push(arg.clone()),
            }
        } else {
            files.push(arg.clone());
        }
        i += 1;
    }

    if fields.is_none() && chars_spec.is_none() {
        let _ = stderr.write_line("cut: specify -f <fields> or -c <chars>");
        return 1;
    }

    let lines = match read_text_inputs(&files, cwd, ctx, &stdin, "cut", stderr) {
        Ok(l) => l,
        Err(c) => return c,
    };

    let mut cap = 0usize;
    for line in &lines {
        cap = cap.saturating_add(line.len().saturating_add(1));
    }
    let mut out = String::with_capacity(cap);
    for line in lines {
        let clean = line.trim_end_matches('\r');
        if let Some(ref spec) = chars_spec {
            for (idx, ch) in clean.chars().enumerate() {
                if spec.contains(idx + 1) ^ complement {
                    out.push(ch);
                }
            }
            out.push('\n');
        } else if let Some(ref spec) = fields {
            if !clean.contains(delim) {
                if !only_delimited {
                    out.push_str(clean);
                    out.push('\n');
                }
                continue;
            }
            let mut first = true;
            for (idx, part) in clean.split(delim).enumerate() {
                if spec.contains(idx + 1) ^ complement {
                    if !first {
                        out.push(delim);
                    }
                    first = false;
                    out.push_str(part);
                }
            }
            out.push('\n');
        }
    }
    pipe_bytes(stdout, stderr, out.as_bytes(), b"");
    0
}

// ============================================================================
// `tr`
// ============================================================================

pub struct TrCommand {
    pub stats: Arc<ExecStats>,
}

impl ShellCommand for TrCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.stats.used_builtin.store(true, Ordering::Relaxed);
        async move {
            let args = arg_strings(&context.args);
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || run_tr_sync(&args, stdin, &mut stdout, &mut stderr))
                .await
                .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

fn expand_tr_set(spec: &str) -> Vec<char> {
    let mut out = Vec::new();
    let bytes = spec.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &spec[i..];
        if rest.starts_with("[:lower:]") {
            out.extend('a'..='z');
            i += 9;
            continue;
        } else if rest.starts_with("[:upper:]") {
            out.extend('A'..='Z');
            i += 9;
            continue;
        } else if rest.starts_with("[:digit:]") {
            out.extend('0'..='9');
            i += 9;
            continue;
        } else if rest.starts_with("[:space:]") {
            out.extend([' ', '\t', '\n', '\r']);
            i += 9;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        let clen = ch.len_utf8();
        let actual = if ch == '\\' && i + 1 < bytes.len() {
            let esc = spec[i + 1..].chars().next().unwrap();
            i += 1 + esc.len_utf8();
            match esc {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '0' => '\0',
                '\\' => '\\',
                other => other,
            }
        } else {
            i += clen;
            ch
        };
        if i < bytes.len() && bytes[i] == b'-' && i + 1 < bytes.len() {
            let end_ch = spec[i + 1..].chars().next().unwrap();
            if actual as u32 <= end_ch as u32 {
                for code in (actual as u32)..=(end_ch as u32) {
                    if let Some(c) = char::from_u32(code) {
                        out.push(c);
                    }
                }
                i += 1 + end_ch.len_utf8();
                continue;
            }
        }
        out.push(actual);
    }
    out
}

enum TrCharMap {
    Ascii(Box<[i16; 128]>),
    General(HashMap<char, usize>),
}

fn tr_char_map(set: &[char]) -> TrCharMap {
    let ascii = set.len() <= i16::MAX as usize && set.iter().all(|c| (*c as u32) < 128);
    if ascii {
        let mut table = Box::new([-1i16; 128]);
        for (i, &ch) in set.iter().enumerate() {
            let slot = &mut table[ch as usize];
            if *slot < 0 {
                *slot = i as i16;
            }
        }
        TrCharMap::Ascii(table)
    } else {
        let mut map = HashMap::with_capacity(set.len());
        for (i, &ch) in set.iter().enumerate() {
            map.entry(ch).or_insert(i);
        }
        TrCharMap::General(map)
    }
}

fn tr_pos(map: &TrCharMap, ch: char) -> Option<usize> {
    match map {
        TrCharMap::Ascii(table) => {
            let u = ch as u32;
            if u >= 128 {
                None
            } else {
                let pos = table[u as usize];
                if pos < 0 { None } else { Some(pos as usize) }
            }
        }
        TrCharMap::General(map) => map.get(&ch).copied(),
    }
}

pub(crate) fn run_tr_sync(
    args: &[String],
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut delete = false;
    let mut squeeze = false;
    let mut complement = false;
    let mut sets = Vec::new();
    let mut after_dashdash = false;

    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'd' => delete = true,
                    's' => squeeze = true,
                    'c' | 'C' => complement = true,
                    other => {
                        let _ = stderr.write_line(&format!("tr: unsupported flag '-{other}'"));
                        return 1;
                    }
                }
            }
        } else {
            sets.push(a.clone());
        }
    }
    if sets.is_empty() {
        let _ = stderr.write_line("tr: missing set1");
        return 1;
    }

    let mut raw = Vec::new();
    if let Err(e) = stdin.pipe_to(&mut raw) {
        let _ = stderr.write_line(&format!("tr: {e}"));
        return 1;
    }
    let text = String::from_utf8_lossy(&raw);
    let set1 = expand_tr_set(&sets[0]);
    let set2 = sets.get(1).map(|s| expand_tr_set(s)).unwrap_or_default();

    let set1_map = tr_char_map(&set1);
    let set2_map = tr_char_map(&set2);
    let mut out = String::with_capacity(text.len());
    let mut last_out: Option<char> = None;

    for ch in text.chars() {
        let in_set1 = tr_pos(&set1_map, ch).is_some();
        if delete && (if complement { !in_set1 } else { in_set1 }) {
            continue;
        }
        let mapped = if !delete && !set2.is_empty() {
            if complement {
                if !in_set1 {
                    *set2.last().unwrap_or(&ch)
                } else {
                    ch
                }
            } else if let Some(pos) = tr_pos(&set1_map, ch) {
                set2[pos.min(set2.len() - 1)]
            } else {
                ch
            }
        } else {
            ch
        };
        let in_squeeze = if delete {
            !set2.is_empty() && tr_pos(&set2_map, mapped).is_some()
        } else if !set2.is_empty() {
            tr_pos(&set2_map, mapped).is_some()
        } else if complement {
            tr_pos(&set1_map, mapped).is_none()
        } else {
            tr_pos(&set1_map, mapped).is_some()
        };
        if squeeze && in_squeeze && last_out == Some(mapped) {
            continue;
        }
        out.push(mapped);
        last_out = Some(mapped);
    }

    pipe_bytes(stdout, stderr, out.as_bytes(), b"");
    0
}

// ============================================================================
// `tee` (`--root` guarded)
// ============================================================================

pub struct TeeCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for TeeCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_tee_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_tee_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut append = false;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && (a == "-a" || a == "--append") {
            append = true;
        } else if !after_dashdash && a == "-i" {
        } else if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            let _ = stderr.write_line(&format!("tee: unsupported flag '{a}'"));
            return 1;
        } else {
            files.push(a.clone());
        }
    }
    let mut data = Vec::new();
    if let Err(e) = stdin.pipe_to(&mut data) {
        let _ = stderr.write_line(&format!("tee: {e}"));
        return 1;
    }
    let _ = stdout.write_all(&data);
    let mut code = 0;
    for f in files {
        let clean = match ctx.resolve_path(cwd, &f, PathAccess::Write) {
            Ok(c) => c,
            Err(msg) => {
                let _ = stderr.write_line(&msg);
                code = 1;
                continue;
            }
        };
        let res = if append {
            OpenOptions::new().create(true).append(true).open(&clean)
        } else {
            File::create(&clean)
        };
        match res.and_then(|mut file| file.write_all(&data)) {
            Ok(()) => workspace_cache::global().invalidate_file_mutation(&clean, true),
            Err(e) => {
                let _ = stderr.write_line(&format!("tee: {f}: {e}"));
                code = 1;
            }
        }
    }
    code
}

// ============================================================================
// `xargs` (parallel + in-process built-in fast path)
// ============================================================================

pub struct XargsCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for XargsCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let env = context.state.env_vars().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_xargs_sync(&args, &cwd, &env, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

fn split_xargs_items(bytes: &[u8], null_sep: bool, line_mode: bool) -> Vec<String> {
    let raw = String::from_utf8_lossy(bytes);
    if null_sep {
        return raw
            .split('\0')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
    }
    if line_mode {
        return raw
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.to_string())
            .collect();
    }
    // No quotes or backslashes: whitespace split matches the state machine with zero quote tracking.
    if !bytes.contains(&b'\'') && !bytes.contains(&b'"') && !bytes.contains(&b'\\') {
        return raw.split_whitespace().map(|s| s.to_string()).collect();
    }
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else if ch == '\\' && q == '"' {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '\'' || ch == '"' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                items.push(std::mem::take(&mut cur));
            }
        } else if ch == '\\' {
            if let Some(n) = chars.next() {
                cur.push(n);
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        items.push(cur);
    }
    items
}

fn chunk_xargs_args(base_args: &[String], items: &[String], max_args: Option<usize>) -> Vec<Vec<String>> {
    const CMDLINE_BUDGET_BYTES: usize = 16_384;
    let base_bytes: usize = base_args.iter().map(|s| s.len() + 3).sum();
    let max_n = max_args.unwrap_or(4096);
    let mut out = Vec::new();
    let mut cur = base_args.to_vec();
    let mut cur_bytes = base_bytes;
    let mut cur_count = 0usize;

    for item in items {
        let item_bytes = item.len() + 3;
        if cur_count > 0 && (cur_count >= max_n || cur_bytes + item_bytes > CMDLINE_BUDGET_BYTES) {
            out.push(std::mem::replace(&mut cur, base_args.to_vec()));
            cur_bytes = base_bytes;
            cur_count = 0;
        }
        cur.push(item.clone());
        cur_bytes += item_bytes;
        cur_count += 1;
    }
    if cur_count > 0 {
        out.push(cur);
    }
    out
}

fn run_xargs_sync(
    args: &[String],
    cwd: &Path,
    env: &HashMap<std::ffi::OsString, std::ffi::OsString>,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut null_sep = false;
    let mut no_run_empty = false;
    let mut max_args: Option<usize> = None;
    let mut replace_str: Option<String> = None;
    let mut max_procs: usize = 1;
    let mut cmd_idx = args.len();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-0" | "--null" => null_sep = true,
            "-r" | "--no-run-if-empty" => no_run_empty = true,
            "-t" => {}
            "-n" | "--max-args" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    let _ = stderr.write_line("xargs: -n requires a number");
                    return 1;
                };
                match v.parse::<usize>() {
                    Ok(n) if n > 0 => max_args = Some(n),
                    _ => {
                        let _ = stderr.write_line(&format!("xargs: invalid -n '{v}'"));
                        return 1;
                    }
                }
            }
            "-P" | "--max-procs" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    let _ = stderr.write_line("xargs: -P requires a number");
                    return 1;
                };
                let parsed = v.parse::<usize>().unwrap_or(1);
                max_procs = if parsed == 0 {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .clamp(1, 16)
                } else {
                    parsed.clamp(1, 16)
                };
            }
            "-I" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    let _ = stderr.write_line("xargs: -I requires a placeholder string");
                    return 1;
                };
                replace_str = Some(v.clone());
            }
            s if s.starts_with("-n") && s.len() > 2 => {
                max_args = s[2..].parse::<usize>().ok().filter(|&n| n > 0);
            }
            s if s.starts_with("-P") && s.len() > 2 => {
                let parsed = s[2..].parse::<usize>().unwrap_or(1);
                max_procs = if parsed == 0 {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .clamp(1, 16)
                } else {
                    parsed.clamp(1, 16)
                };
            }
            s if s.starts_with("-I") && s.len() > 2 => {
                replace_str = Some(s[2..].to_string());
            }
            "--" => {
                cmd_idx = i + 1;
                break;
            }
            s if s.starts_with('-') && s.len() > 1 => {
                let _ = stderr.write_line(&format!("xargs: unsupported flag '{s}'"));
                return 1;
            }
            _ => {
                cmd_idx = i;
                break;
            }
        }
        i += 1;
    }

    let mut data = Vec::new();
    if let Err(e) = stdin.pipe_to(&mut data) {
        let _ = stderr.write_line(&format!("xargs: {e}"));
        return 1;
    }
    let items = split_xargs_items(&data, null_sep, replace_str.is_some());
    let (cmd_name, base_args): (String, Vec<String>) = if cmd_idx < args.len() {
        (args[cmd_idx].clone(), args[cmd_idx + 1..].to_vec())
    } else {
        ("echo".to_string(), Vec::new())
    };

    if items.is_empty() {
        if no_run_empty || replace_str.is_some() {
            return 0;
        }
        let (code, o, e, used_ext) = dispatch_subcommand(&cmd_name, &base_args, cwd, env, ctx);
        if used_ext {
            ctx.stats.used_external.store(true, Ordering::Relaxed);
        }
        pipe_bytes(stdout, stderr, o.as_bytes(), e.as_bytes());
        return code;
    }

    let invocations: Vec<Vec<String>> = if let Some(ref repl) = replace_str {
        items
            .into_iter()
            .map(|item| {
                base_args
                    .iter()
                    .map(|a| a.replace(repl, &item))
                    .collect::<Vec<_>>()
            })
            .collect()
    } else {
        chunk_xargs_args(&base_args, &items, max_args)
    };

    let mut overall_code = 0;
    if max_procs <= 1 || invocations.len() <= 1 {
        for inv in invocations {
            if ctx.stats.abort_flag.load(Ordering::Relaxed) {
                return if overall_code != 0 { overall_code } else { 124 };
            }
            let (code, o, e, used_ext) = dispatch_subcommand(&cmd_name, &inv, cwd, env, ctx);
            if used_ext {
                ctx.stats.used_external.store(true, Ordering::Relaxed);
            }
            pipe_bytes(stdout, stderr, o.as_bytes(), e.as_bytes());
            if code != 0 {
                overall_code = code;
            }
        }
    } else {
        let workers = max_procs.min(invocations.len());
        let queue = parking_lot::Mutex::new(invocations.into_iter().enumerate().collect::<VecDeque<_>>());
        let results = parking_lot::Mutex::new(Vec::<(usize, i32, String, String, bool)>::new());
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    if ctx.stats.abort_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let next = queue.lock().pop_front();
                    let Some((idx, inv)) = next else { break };
                    let (code, o, e, used_ext) = dispatch_subcommand(&cmd_name, &inv, cwd, env, ctx);
                    results.lock().push((idx, code, o, e, used_ext));
                });
            }
        });
        let mut done = results.into_inner();
        done.sort_by_key(|r| r.0);
        for (_, code, o, e, used_ext) in done {
            if used_ext {
                ctx.stats.used_external.store(true, Ordering::Relaxed);
            }
            pipe_bytes(stdout, stderr, o.as_bytes(), e.as_bytes());
            if code != 0 {
                overall_code = code;
            }
        }
    }
    overall_code
}

// ============================================================================
// `nl`, `stat`, `du`, `basename`, `dirname`, `realpath`, `touch`, `printf`, `which`, `env`, `fold`
// ============================================================================

pub struct NlCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for NlCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_nl_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_nl_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut number_empty = false;
    let mut width = 6usize;
    let mut sep = "\t".to_string();
    let mut start_num = 1usize;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;
    while i < args.len() {
        if !after_dashdash && args[i] == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash {
            match args[i].as_str() {
                "-ba" => number_empty = true,
                "-bt" => number_empty = false,
                "-w" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        width = v.parse().unwrap_or(6).max(1);
                    }
                }
                "-s" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        sep = v.clone();
                    }
                }
                "-v" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        start_num = v.parse().unwrap_or(1);
                    }
                }
                s if s.starts_with("-b") && s.len() > 2 => number_empty = s == "-ba",
                s if s.starts_with('-') && s.len() > 1 => {
                    let _ = stderr.write_line(&format!("nl: unsupported flag '{s}'"));
                    return 1;
                }
                _ => files.push(args[i].clone()),
            }
        } else {
            files.push(args[i].clone());
        }
        i += 1;
    }
    let lines = match read_text_inputs(&files, cwd, ctx, &stdin, "nl", stderr) {
        Ok(l) => l,
        Err(c) => return c,
    };
    let mut out = String::with_capacity(
        lines.iter().map(|l| l.len().saturating_add(width).saturating_add(sep.len()).saturating_add(1)).sum(),
    );
    let mut num = start_num;
    for line in &lines {
        let clean = line.trim_end_matches('\r');
        if !number_empty && clean.trim().is_empty() {
            for _ in 0..width {
                out.push(' ');
            }
        } else {
            push_right_usize(&mut out, num, width);
            num += 1;
        }
        out.push_str(&sep);
        out.push_str(clean);
        out.push('\n');
    }
    pipe_bytes(stdout, stderr, out.as_bytes(), b"");
    0
}

fn push_right_usize(out: &mut String, mut n: usize, width: usize) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digits = buf.len() - i;
    if digits < width {
        for _ in 0..(width - digits) {
            out.push(' ');
        }
    }
    out.push_str(std::str::from_utf8(&buf[i..]).unwrap_or(""));
}

pub struct StatCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for StatCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                let (c, out, err) = run_stat_sync(&args, &cwd, &ctx);
                pipe_bytes(&mut stdout, &mut stderr, out.as_bytes(), err.as_bytes());
                c
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_stat_sync(args: &[String], cwd: &Path, ctx: &ExecCtx) -> (i32, String, String) {
    let mut show_lines = false;
    let mut paths = Vec::new();
    let mut after_dashdash = false;
    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && (a == "--lines" || a == "-l") {
            show_lines = true;
        } else if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            return (
                1,
                String::new(),
                format!("stat: unsupported flag '{a}' (use --lines)\n"),
            );
        } else {
            paths.push(a.clone());
        }
    }
    if paths.is_empty() {
        return (1, String::new(), "stat: missing operand\n".to_string());
    }
    let mut code = 0;
    let mut out = String::new();
    let mut err = String::new();
    for p in paths {
        let full = match ctx.resolve_path(cwd, &p, PathAccess::Read) {
            Ok(f) => f,
            Err(msg) => {
                err.push_str(&format!("{msg}\n"));
                code = 1;
                continue;
            }
        };
        match fs::metadata(&full) {
            Ok(meta) => {
                let kind = if meta.is_dir() {
                    "dir"
                } else if meta.is_file() {
                    "file"
                } else {
                    "other"
                };
                if show_lines && meta.is_file() {
                    let lines = workspace_cache::global()
                        .read_file_verified(&full)
                        .map(|b| memchr::memchr_iter(b'\n', &b).count())
                        .unwrap_or(0);
                    out.push_str(&format!("{p}\t{kind}\t{}\t{lines} lines\n", meta.len()));
                } else {
                    out.push_str(&format!("{p}\t{kind}\t{} bytes\n", meta.len()));
                }
            }
            Err(e) => {
                err.push_str(&format!("stat: {p}: {e}\n"));
                code = 1;
            }
        }
    }
    (code, out, err)
}

pub struct DuCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for DuCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                let (c, out, err) = run_du_sync(&args, &cwd, &ctx);
                pipe_bytes(&mut stdout, &mut stderr, out.as_bytes(), err.as_bytes());
                c
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_du_sync(args: &[String], cwd: &Path, ctx: &ExecCtx) -> (i32, String, String) {
    let mut summarize = false;
    let mut human = false;
    let mut max_depth: Option<usize> = None;
    let mut paths = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash && (a == "-d" || a == "--max-depth") {
            i += 1;
            let Some(v) = args.get(i) else {
                return (1, String::new(), "du: -d requires a depth\n".to_string());
            };
            match v.parse::<usize>() {
                Ok(n) => max_depth = Some(n),
                Err(_) => return (1, String::new(), format!("du: invalid depth '{v}'\n")),
            }
        } else if !after_dashdash && a.starts_with("--max-depth=") {
            let v = &a["--max-depth=".len()..];
            match v.parse::<usize>() {
                Ok(n) => max_depth = Some(n),
                Err(_) => return (1, String::new(), format!("du: invalid depth '{v}'\n")),
            }
        } else if !after_dashdash && a.starts_with("-d") && a.len() > 2 && a[2..].bytes().all(|b| b.is_ascii_digit()) {
            max_depth = a[2..].parse().ok();
        } else if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    's' => summarize = true,
                    'h' => human = true,
                    other => {
                        return (1, String::new(), format!("du: unsupported flag '-{other}'\n"));
                    }
                }
            }
        } else {
            paths.push(a.clone());
        }
        i += 1;
    }
    if paths.is_empty() {
        paths.push(".".to_string());
    }

    let mut out = String::new();
    let mut err = String::new();
    let mut code = 0;
    for p in paths {
        let root = match ctx.resolve_path(cwd, &p, PathAccess::Read) {
            Ok(r) => r,
            Err(msg) => {
                err.push_str(&format!("{msg}\n"));
                code = 1;
                continue;
            }
        };
        let meta = match fs::metadata(&root) {
            Ok(m) => m,
            Err(e) => {
                err.push_str(&format!("du: {p}: {e}\n"));
                code = 1;
                continue;
            }
        };
        if !meta.is_dir() {
            let sz = meta.len();
            let disp = if human {
                crate::web::format_bytes(sz as usize)
            } else {
                format!("{}", sz.div_ceil(1024))
            };
            out.push_str(&format!("{disp}\t{p}\n"));
            continue;
        }

        let mut totals: HashMap<PathBuf, u64> = HashMap::new();
        totals.insert(root.clone(), 0);
        for entry in WalkBuilder::new(&root).standard_filters(false).threads(4).build().flatten() {
            if ctx.root.is_some()
                && entry.path_is_symlink()
                && ctx
                    .resolve_path(cwd, &entry.path().to_string_lossy(), PathAccess::Read)
                    .is_err()
            {
                continue;
            }
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                totals.entry(entry.path().to_path_buf()).or_insert(0);
            } else if entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let mut cur = entry.path().parent();
                while let Some(dir) = cur {
                    *totals.entry(dir.to_path_buf()).or_insert(0) += sz;
                    if dir == root {
                        break;
                    }
                    cur = dir.parent();
                }
            }
        }
        if summarize {
            let tot = totals.get(&root).copied().unwrap_or(0);
            let disp = if human {
                crate::web::format_bytes(tot as usize)
            } else {
                format!("{}", tot.div_ceil(1024))
            };
            out.push_str(&format!("{disp}\t{p}\n"));
        } else {
            let mut rows: Vec<(PathBuf, u64)> = totals.into_iter().collect();
            rows.sort_by(|a, b| a.0.cmp(&b.0));
            for (dir, sz) in rows {
                let depth = dir.strip_prefix(&root).map(|r| r.components().count()).unwrap_or(0);
                if max_depth.map(|m| depth <= m).unwrap_or(true) {
                    let disp = if human {
                        crate::web::format_bytes(sz as usize)
                    } else {
                        format!("{}", sz.div_ceil(1024))
                    };
                    let rel = dir.strip_prefix(cwd).unwrap_or(&dir).to_string_lossy().replace('\\', "/");
                    let label = if rel.is_empty() { "." } else { &rel };
                    out.push_str(&format!("{disp}\t{label}\n"));
                }
            }
        }
    }
    (code, out, err)
}

pub struct PathUtilCommand {
    pub(crate) ctx: ExecCtx,
    pub kind: PathUtilKind,
}

#[derive(Clone, Copy)]
pub enum PathUtilKind {
    Basename,
    Dirname,
    Realpath,
}

impl ShellCommand for PathUtilCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let args = arg_strings(&context.args);
        let cwd = context.state.cwd().clone();
        let mut stdout = context.stdout;
        let mut stderr = context.stderr;
        let (code, out, err) = run_path_util_sync(self.kind, &args, &cwd, &self.ctx);
        pipe_bytes(&mut stdout, &mut stderr, out.as_bytes(), err.as_bytes());
        Box::pin(futures::future::ready(ExecuteResult::from_exit_code(code)))
    }
}

pub(crate) fn run_path_util_sync(
    kind: PathUtilKind,
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
) -> (i32, String, String) {
    let mut after_dashdash = false;
    let mut positional = Vec::new();
    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        positional.push(a);
    }
    let Some(raw) = positional.first() else {
        return (1, String::new(), "missing path operand\n".to_string());
    };
    let norm = raw.replace('\\', "/");
    match kind {
        PathUtilKind::Basename => {
            let mut b = Path::new(&norm)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or(norm);
            if let Some(suffix) = positional.get(1) {
                if b.len() > suffix.len() && b.ends_with(suffix.as_str()) {
                    b.truncate(b.len() - suffix.len());
                }
            }
            (0, format!("{b}\n"), String::new())
        }
        PathUtilKind::Dirname => {
            let d = Path::new(&norm)
                .parent()
                .map(|p| {
                    let s = p.to_string_lossy().into_owned();
                    if s.is_empty() { ".".to_string() } else { s }
                })
                .unwrap_or_else(|| ".".to_string());
            (0, format!("{d}\n"), String::new())
        }
        PathUtilKind::Realpath => match ctx.resolve_path(cwd, raw, PathAccess::Read) {
            Ok(resolved) => {
                let canonical = crate::shell::canonicalize_clean(&resolved).unwrap_or(resolved);
                if let Some(ref r) = ctx.root {
                    if let Err(msg) = crate::shell::check_path_within_root_access(r, &canonical, PathAccess::Read) {
                        return (1, String::new(), format!("{msg}\n"));
                    }
                }
                (
                    0,
                    format!("{}\n", canonical.to_string_lossy().replace('\\', "/")),
                    String::new(),
                )
            }
            Err(msg) => (1, String::new(), format!("{msg}\n")),
        },
    }
}

pub struct TouchCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for TouchCommand {
    fn execute(&self, mut context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let args = arg_strings(&context.args);
        let cwd = context.state.cwd().clone();
        let (code, out, err) = run_touch_sync(&args, &cwd, &self.ctx);
        pipe_bytes(&mut context.stdout, &mut context.stderr, out.as_bytes(), err.as_bytes());
        Box::pin(futures::future::ready(ExecuteResult::from_exit_code(code)))
    }
}

pub(crate) fn run_touch_sync(args: &[String], cwd: &Path, ctx: &ExecCtx) -> (i32, String, String) {
    let mut no_create = false;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && (a == "-c" || a == "--no-create") {
            no_create = true;
        } else if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            return (1, String::new(), format!("touch: unsupported flag '{a}'\n"));
        } else {
            files.push(a.clone());
        }
    }
    if files.is_empty() {
        return (1, String::new(), "touch: missing file operand\n".to_string());
    }
    let mut code = 0;
    let mut err = String::new();
    for a in files {
        let clean = match ctx.resolve_path(cwd, &a, PathAccess::Write) {
            Ok(c) => c,
            Err(msg) => {
                err.push_str(&format!("{msg}\n"));
                code = 1;
                continue;
            }
        };
        if clean.exists() {
            match OpenOptions::new().write(true).open(&clean) {
                Ok(file) => {
                    if let Err(e) = file.set_modified(SystemTime::now()) {
                        err.push_str(&format!("touch: {a}: {e}\n"));
                        code = 1;
                    } else {
                        workspace_cache::global().invalidate_file_mutation(&clean, true);
                    }
                }
                Err(e) => {
                    err.push_str(&format!("touch: {a}: {e}\n"));
                    code = 1;
                }
            }
        } else if !no_create {
            match OpenOptions::new().create(true).write(true).truncate(false).open(&clean) {
                Ok(_) => workspace_cache::global().invalidate_file_mutation(&clean, true),
                Err(e) => {
                    err.push_str(&format!("touch: {a}: {e}\n"));
                    code = 1;
                }
            }
        }
    }
    (code, String::new(), err)
}

pub struct PrintfCommand {
    pub stats: Arc<ExecStats>,
}

impl ShellCommand for PrintfCommand {
    fn execute(&self, mut context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.stats.used_builtin.store(true, Ordering::Relaxed);
        let args = arg_strings(&context.args);
        let (code, out, err) = run_printf_sync(&args);
        pipe_bytes(&mut context.stdout, &mut context.stderr, out.as_bytes(), err.as_bytes());
        Box::pin(futures::future::ready(ExecuteResult::from_exit_code(code)))
    }
}

pub(crate) fn run_printf_sync(args: &[String]) -> (i32, String, String) {
    if args.is_empty() {
        return (0, String::new(), String::new());
    }
    let start_idx = if args[0] == "--" { 1 } else { 0 };
    if start_idx >= args.len() {
        return (0, String::new(), String::new());
    }
    let formatted = format_printf(&args[start_idx], &args[start_idx + 1..]);
    (0, formatted, String::new())
}

pub fn format_printf(fmt: &str, args: &[String]) -> String {
    format_printf_inner(fmt, args, true)
}

fn format_printf_arg_padded(rendered: String, left_align: bool, zero_pad: bool, width: usize) -> String {
    let char_len = rendered.chars().count();
    if width <= char_len {
        return rendered;
    }
    let pad = width - char_len;
    if left_align {
        format!("{rendered}{}", " ".repeat(pad))
    } else if zero_pad {
        if let Some(sign) = rendered.chars().next().filter(|c| matches!(c, '-' | '+' | ' ')) {
            format!("{sign}{}{}", "0".repeat(pad), &rendered[sign.len_utf8()..])
        } else {
            format!("{}{rendered}", "0".repeat(pad))
        }
    } else {
        format!("{}{rendered}", " ".repeat(pad))
    }
}

fn format_printf_inner(fmt: &str, args: &[String], unescape_fmt: bool) -> String {
    let mut out = String::new();
    let mut arg_idx = 0usize;
    for _pass in 0..1024 {
        let start_arg_idx = arg_idx;
        let mut chars = fmt.chars().peekable();
        while let Some(ch) = chars.next() {
            if unescape_fmt && ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('a') => out.push('\x07'),
                    Some('b') => out.push('\x08'),
                    Some('f') => out.push('\x0c'),
                    Some('v') => out.push('\x0b'),
                    Some(d @ '0'..='7') => {
                        let mut val = (d as u8 - b'0') as u32;
                        for _ in 0..2 {
                            if let Some(&nd @ '0'..='7') = chars.peek() {
                                chars.next();
                                val = val * 8 + (nd as u8 - b'0') as u32;
                            } else {
                                break;
                            }
                        }
                        if let Some(c) = char::from_u32(val) {
                            out.push(c);
                        }
                    }
                    Some(o) => out.push(o),
                    None => out.push('\\'),
                }
            } else if ch == '%' {
                if chars.peek() == Some(&'%') {
                    chars.next();
                    out.push('%');
                    continue;
                }
                let mut left_align = false;
                let mut zero_pad = false;
                let mut plus_sign = false;
                let mut space_sign = false;
                while let Some(&f) = chars.peek() {
                    match f {
                        '-' => left_align = true,
                        '0' => zero_pad = true,
                        '+' => plus_sign = true,
                        ' ' => space_sign = true,
                        '#' => {}
                        _ => break,
                    }
                    chars.next();
                }
                if left_align {
                    zero_pad = false;
                }
                let mut width_str = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_digit() {
                        width_str.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let width: usize = width_str.parse().unwrap_or(0);
                let mut prec: Option<usize> = None;
                if chars.peek() == Some(&'.') {
                    chars.next();
                    let mut prec_str = String::new();
                    while let Some(&c) = chars.peek() {
                        if c.is_ascii_digit() {
                            prec_str.push(c);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    prec = Some(prec_str.parse().unwrap_or(0));
                }
                // Optional length modifiers like l/ll/h
                while let Some(&c) = chars.peek() {
                    if matches!(c, 'l' | 'h' | 'z') {
                        chars.next();
                    } else {
                        break;
                    }
                }
                let kind = chars.next().unwrap_or('s');
                let val = args.get(arg_idx).map(String::as_str).unwrap_or("");
                arg_idx += 1;
                match kind {
                    'd' | 'i' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0) as i64;
                        let s = if n >= 0 && plus_sign {
                            format!("+{n}")
                        } else if n >= 0 && space_sign {
                            format!(" {n}")
                        } else {
                            n.to_string()
                        };
                        out.push_str(&format_printf_arg_padded(s, left_align, zero_pad, width));
                    }
                    'u' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0).max(0.0) as u64;
                        out.push_str(&format_printf_arg_padded(n.to_string(), left_align, zero_pad, width));
                    }
                    'x' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0) as i64;
                        out.push_str(&format_printf_arg_padded(format!("{n:x}"), left_align, zero_pad, width));
                    }
                    'X' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0) as i64;
                        out.push_str(&format_printf_arg_padded(format!("{n:X}"), left_align, zero_pad, width));
                    }
                    'o' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0) as i64;
                        out.push_str(&format_printf_arg_padded(format!("{n:o}"), left_align, zero_pad, width));
                    }
                    'f' | 'F' => {
                        let n = val.trim().parse::<f64>().unwrap_or(0.0);
                        let p = prec.unwrap_or(6);
                        let raw = format!("{n:.p$}");
                        let s = if !raw.starts_with('-') && plus_sign {
                            format!("+{raw}")
                        } else if !raw.starts_with('-') && space_sign {
                            format!(" {raw}")
                        } else {
                            raw
                        };
                        out.push_str(&format_printf_arg_padded(s, left_align, zero_pad, width));
                    }
                    'c' => {
                        let c_str = val.chars().next().map(|c| c.to_string()).unwrap_or_default();
                        out.push_str(&format_printf_arg_padded(c_str, left_align, false, width));
                    }
                    _ => {
                        let s = if let Some(p) = prec {
                            val.chars().take(p).collect::<String>()
                        } else {
                            val.to_string()
                        };
                        out.push_str(&format_printf_arg_padded(s, left_align, false, width));
                    }
                }
            } else {
                out.push(ch);
            }
        }
        if arg_idx >= args.len() || arg_idx == start_arg_idx {
            break;
        }
    }
    out
}

pub struct WhichCommand {
    pub stats: Arc<ExecStats>,
}

impl ShellCommand for WhichCommand {
    fn execute(&self, mut context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.stats.used_builtin.store(true, Ordering::Relaxed);
        let args = arg_strings(&context.args);
        let cwd = context.state.cwd().clone();
        let env = context.state.env_vars().clone();
        let (code, out, err) = run_which_sync(&args, &cwd, &env);
        pipe_bytes(&mut context.stdout, &mut context.stderr, out.as_bytes(), err.as_bytes());
        Box::pin(futures::future::ready(ExecuteResult::from_exit_code(code)))
    }
}

pub(crate) fn run_which_sync(
    args: &[String],
    cwd: &Path,
    env: &HashMap<std::ffi::OsString, std::ffi::OsString>,
) -> (i32, String, String) {
    let mut code = 0;
    let mut out = String::new();
    let mut err = String::new();
    let mut after_dashdash = false;
    for name in args {
        if !after_dashdash && name == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && name.starts_with('-') {
            continue;
        }
        if crate::shell::is_builtin_name(name) {
            out.push_str(&format!("{name}: fastsh built-in\n"));
        } else if let Ok(p) = runner_win::resolve_executable(std::ffi::OsStr::new(name), cwd, env) {
            out.push_str(&format!("{}\n", p.to_string_lossy().replace('\\', "/")));
        } else {
            err.push_str(&format!("{name} not found\n"));
            code = 1;
        }
    }
    (code, out, err)
}

pub struct EnvCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for EnvCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let env_orig = context.state.env_vars().clone();
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_env_sync(&args, &cwd, &env_orig, &ctx, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_env_sync(
    args: &[String],
    cwd: &Path,
    env_orig: &HashMap<std::ffi::OsString, std::ffi::OsString>,
    ctx: &ExecCtx,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut clear_env = false;
    let mut unsets: Vec<String> = Vec::new();
    let mut assigns: Vec<(String, String)> = Vec::new();
    let mut cmd_idx = args.len();
    let mut after_dashdash = false;
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash && (a == "-i" || a == "--ignore-environment") {
            clear_env = true;
        } else if !after_dashdash && a == "-u" {
            i += 1;
            let Some(k) = args.get(i) else {
                let _ = stderr.write_line("env: -u requires a variable name");
                return 125;
            };
            unsets.push(k.clone());
        } else if !after_dashdash && a.starts_with("--unset=") {
            unsets.push(a["--unset=".len()..].to_string());
        } else if !after_dashdash && a.starts_with("-u") && a.len() > 2 {
            unsets.push(a[2..].to_string());
        } else if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            let _ = stderr.write_line(&format!("env: unsupported flag '{a}'"));
            return 125;
        } else if let Some((k, v)) = a.split_once('=') {
            assigns.push((k.to_string(), v.to_string()));
        } else {
            cmd_idx = i;
            break;
        }
        i += 1;
    }

    let mut env_map: HashMap<std::ffi::OsString, std::ffi::OsString> = if clear_env {
        HashMap::new()
    } else {
        env_orig.clone()
    };
    for u in unsets {
        let stale: Vec<_> = env_map
            .keys()
            .filter(|k| k.to_string_lossy().eq_ignore_ascii_case(&u))
            .cloned()
            .collect();
        for k in stale {
            env_map.remove(&k);
        }
    }
    for (k, v) in assigns {
        let stale: Vec<_> = env_map
            .keys()
            .filter(|ek| ek.to_string_lossy().eq_ignore_ascii_case(&k))
            .cloned()
            .collect();
        for sk in stale {
            env_map.remove(&sk);
        }
        env_map.insert(std::ffi::OsString::from(k), std::ffi::OsString::from(v));
    }

    if cmd_idx < args.len() {
        let cmd_name = &args[cmd_idx];
        let cmd_args = &args[cmd_idx + 1..];
        let (code, o, e, used_ext) = dispatch_subcommand(cmd_name, cmd_args, cwd, &env_map, ctx);
        if used_ext {
            ctx.stats.used_external.store(true, Ordering::Relaxed);
        }
        pipe_bytes(stdout, stderr, o.as_bytes(), e.as_bytes());
        code
    } else {
        let mut pairs: Vec<(String, String)> = env_map
            .iter()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = String::new();
        for (k, v) in pairs {
            out.push_str(&format!("{k}={v}\n"));
        }
        pipe_bytes(stdout, stderr, out.as_bytes(), b"");
        0
    }
}

pub struct FoldCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for FoldCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_fold_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

fn wrap_fold_line(line: &str, width: usize, break_spaces: bool, by_bytes: bool, out: &mut String) {
    if line.is_empty() {
        out.push('\n');
        return;
    }
    let mut rest = line;
    while !rest.is_empty() {
        let mut count = 0usize;
        let mut split_idx = None;
        let mut last_space_end = None;
        for (idx, ch) in rest.char_indices() {
            let step = if by_bytes { ch.len_utf8() } else { 1 };
            if count > 0 && count + step > width {
                split_idx = Some(idx);
                break;
            }
            count += step;
            if break_spaces && (ch == ' ' || ch == '\t') {
                last_space_end = Some(idx + ch.len_utf8());
            }
            if count >= width {
                let next_idx = idx + ch.len_utf8();
                if next_idx < rest.len() {
                    split_idx = Some(next_idx);
                }
                break;
            }
        }
        let cut = match split_idx {
            Some(idx) => {
                if break_spaces {
                    if let Some(sp) = last_space_end {
                        if sp > 0 { sp } else { idx }
                    } else {
                        idx
                    }
                } else {
                    idx
                }
            }
            None => rest.len(),
        };
        out.push_str(&rest[..cut]);
        out.push('\n');
        rest = &rest[cut..];
    }
}

pub(crate) fn run_fold_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut width = 80usize;
    let mut break_spaces = false;
    let mut by_bytes = false;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash {
            match a.as_str() {
                "-s" | "--spaces" => break_spaces = true,
                "-b" | "--bytes" => by_bytes = true,
                "-w" | "--width" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        let _ = stderr.write_line("fold: -w requires a width");
                        return 1;
                    };
                    match v.parse::<usize>() {
                        Ok(w) if w > 0 => width = w,
                        _ => {
                            let _ = stderr.write_line(&format!("fold: invalid width '{v}'"));
                            return 1;
                        }
                    }
                }
                s if s.starts_with("--width=") => {
                    let v = &s["--width=".len()..];
                    match v.parse::<usize>() {
                        Ok(w) if w > 0 => width = w,
                        _ => {
                            let _ = stderr.write_line(&format!("fold: invalid width '{v}'"));
                            return 1;
                        }
                    }
                }
                s if s.starts_with("-w") && s.len() > 2 => {
                    match s[2..].parse::<usize>() {
                        Ok(w) if w > 0 => width = w,
                        _ => {
                            let _ = stderr.write_line(&format!("fold: invalid width '{}'", &s[2..]));
                            return 1;
                        }
                    }
                }
                s if s.starts_with('-') && s.len() > 1 => {
                    for ch in s[1..].chars() {
                        match ch {
                            's' => break_spaces = true,
                            'b' => by_bytes = true,
                            _ => {
                                let _ = stderr.write_line(&format!("fold: unsupported flag '{s}'"));
                                return 1;
                            }
                        }
                    }
                }
                _ => files.push(a.clone()),
            }
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    let lines = match read_text_inputs(&files, cwd, ctx, &stdin, "fold", stderr) {
        Ok(l) => l,
        Err(c) => return c,
    };
    let base: usize = lines.iter().map(|l| l.len().saturating_add(1)).sum();
    let extra = base.checked_div(width).unwrap_or(0);
    let mut out = String::with_capacity(base.saturating_add(extra));
    for line in &lines {
        wrap_fold_line(line.trim_end_matches('\r'), width, break_spaces, by_bytes, &mut out);
    }
    pipe_bytes(stdout, stderr, out.as_bytes(), b"");
    0
}

pub struct CompactCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for CompactCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_compact_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_compact_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut files = Vec::new();
    let mut after_dashdash = false;
    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            let _ = stderr.write_line(&format!("compact: unsupported flag '{a}'"));
            return 1;
        }
        files.push(a.clone());
    }
    let lines = match read_text_inputs(&files, cwd, ctx, &stdin, "compact", stderr) {
        Ok(l) => l,
        Err(c) => return c,
    };
    let mut joined = String::with_capacity(lines.iter().map(|l| l.len().saturating_add(1)).sum());
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            joined.push('\n');
        }
        joined.push_str(line);
    }
    let clean = output::strip_ansi(&joined);
    let mut folded = output::fold_compact(&clean);
    if !folded.is_empty() && !folded.ends_with('\n') {
        folded.push('\n');
    }
    pipe_bytes(stdout, stderr, folded.as_bytes(), b"");
    0
}

// ============================================================================
// Mini-`awk` (field extraction, regex patterns, associative aggregation)
// ============================================================================

pub struct AwkCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for AwkCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let stdin = context.stdin;
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                run_awk_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(2);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

#[derive(Clone, Debug, PartialEq)]
enum AwkTok {
    Ident(String),
    Str(String),
    Regex(String),
    Num(f64),
    Field(Box<AwkTok>),
    Sym(String),
    Newline,
}

#[derive(Clone, Debug)]
struct RePat {
    re: Option<grep_regex::RegexMatcher>,
}

fn compile_re(pat: &str) -> RePat {
    RePat { re: RegexMatcherBuilder::new().build(pat).ok() }
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

fn assign_op_from(op: &str) -> AssignOp {
    match op {
        "+=" => AssignOp::Add,
        "-=" => AssignOp::Sub,
        "*=" => AssignOp::Mul,
        "/=" => AssignOp::Div,
        _ => AssignOp::Set,
    }
}

#[derive(Clone, Debug)]
enum AwkExpr {
    Str(String),
    Num(f64),
    Var(String),
    Field(Box<AwkExpr>),
    Index { name: String, key: Box<AwkExpr> },
    Not(Box<AwkExpr>),
    Neg(Box<AwkExpr>),
    Pow(Box<AwkExpr>, Box<AwkExpr>),
    Or(Box<AwkExpr>, Box<AwkExpr>),
    And(Box<AwkExpr>, Box<AwkExpr>),
    Match { lhs: Box<AwkExpr>, pat: Box<AwkExpr>, neg: bool },
    Cmp { op: CmpOp, lhs: Box<AwkExpr>, rhs: Box<AwkExpr> },
    Arith { op: ArithOp, lhs: Box<AwkExpr>, rhs: Box<AwkExpr> },
    Concat(Vec<AwkExpr>),
    Call { name: String, args: Vec<AwkExpr> },
    Regex(Box<RePat>),
}

#[derive(Clone, Debug)]
enum AwkVal {
    Num(f64),
    Str(String),
}

#[allow(clippy::float_cmp)]
fn num_nonzero(n: f64) -> bool {
    n != 0.0
}

fn fmt_awk_num(v: f64) -> String {
    if v.is_finite() && (v - v.round()).abs() < 1e-12 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

impl AwkVal {
    fn as_num(&self) -> f64 {
        match self {
            AwkVal::Num(n) => *n,
            AwkVal::Str(s) => s.trim().parse().unwrap_or(0.0),
        }
    }

    fn try_num(&self) -> Option<f64> {
        match self {
            AwkVal::Num(n) => Some(*n),
            AwkVal::Str(s) => s.trim().parse().ok(),
        }
    }

    fn is_truthy(&self) -> bool {
        match self {
            AwkVal::Num(n) => num_nonzero(*n),
            AwkVal::Str(s) => {
                if s.is_empty() {
                    false
                } else if let Ok(n) = s.trim().parse::<f64>() {
                    num_nonzero(n)
                } else {
                    true
                }
            }
        }
    }

    fn into_string(self) -> String {
        match self {
            AwkVal::Num(n) => fmt_awk_num(n),
            AwkVal::Str(s) => s,
        }
    }

    fn into_key(self) -> String {
        self.into_string()
    }

    fn field_index(&self) -> usize {
        match self {
            AwkVal::Num(n) => {
                if n.is_finite() {
                    let r = n.round();
                    if (n - r).abs() < 1e-12 && (0.0..1e15).contains(&r) {
                        return r as usize;
                    }
                }
                fmt_awk_num(*n).parse().unwrap_or(0)
            }
            AwkVal::Str(s) => s.trim().parse().unwrap_or(0),
        }
    }
}

fn show_val(v: &AwkVal) -> std::borrow::Cow<'_, str> {
    match v {
        AwkVal::Str(s) => std::borrow::Cow::Borrowed(s.as_str()),
        AwkVal::Num(n) => std::borrow::Cow::Owned(fmt_awk_num(*n)),
    }
}

#[allow(clippy::float_cmp)]
fn cmp_f(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn cmp_vals(op: CmpOp, l: &AwkVal, r: &AwkVal) -> bool {
    if let (AwkVal::Num(a), AwkVal::Num(b)) = (l, r) {
        return cmp_f(op, *a, *b);
    }
    if let (Some(a), Some(b)) = (l.try_num(), r.try_num()) {
        return cmp_f(op, a, b);
    }
    let ls = show_val(l);
    let rs = show_val(r);
    match op {
        CmpOp::Eq => ls == rs,
        CmpOp::Ne => ls != rs,
        CmpOp::Lt => ls < rs,
        CmpOp::Le => ls <= rs,
        CmpOp::Gt => ls > rs,
        CmpOp::Ge => ls >= rs,
    }
}

#[allow(clippy::float_cmp)]
fn arith(op: ArithOp, a: f64, b: f64) -> f64 {
    match op {
        ArithOp::Add => a + b,
        ArithOp::Sub => a - b,
        ArithOp::Mul => a * b,
        ArithOp::Div => {
            if b != 0.0 {
                a / b
            } else {
                0.0
            }
        }
        ArithOp::Mod => {
            if b != 0.0 {
                a % b
            } else {
                0.0
            }
        }
    }
}

fn arith_assign(a: f64, op: AssignOp, b: f64) -> f64 {
    match op {
        AssignOp::Add => arith(ArithOp::Add, a, b),
        AssignOp::Sub => arith(ArithOp::Sub, a, b),
        AssignOp::Mul => arith(ArithOp::Mul, a, b),
        AssignOp::Div => arith(ArithOp::Div, a, b),
        AssignOp::Set => b,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FsMode {
    White,
    Char,
    Regex,
    Literal,
}

fn re_match(re: &Option<grep_regex::RegexMatcher>, hay: &str) -> bool {
    re.as_ref()
        .and_then(|rm| rm.is_match(hay.as_bytes()).ok())
        .unwrap_or(false)
}

fn spans_white(line: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut chars = line.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        let start = idx;
        let mut end = idx + ch.len_utf8();
        while let Some(&(nidx, nch)) = chars.peek() {
            if nch.is_whitespace() {
                break;
            }
            end = nidx + nch.len_utf8();
            chars.next();
        }
        spans.push((start, end));
    }
    spans
}

fn spans_char(line: &str, delim: char) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    if delim.is_ascii() {
        let needle = delim as u8;
        for (i, &b) in line.as_bytes().iter().enumerate() {
            if b == needle {
                spans.push((start, i));
                start = i + 1;
            }
        }
        spans.push((start, line.len()));
        return spans;
    }
    for (i, ch) in line.char_indices() {
        if ch == delim {
            spans.push((start, i));
            start = i + ch.len_utf8();
        }
    }
    spans.push((start, line.len()));
    spans
}

fn spans_literal(line: &str, sep: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    if sep.is_empty() {
        spans.push((0, 0));
        for (i, ch) in line.char_indices() {
            spans.push((i, i + ch.len_utf8()));
        }
        spans.push((line.len(), line.len()));
        return spans;
    }
    let mut start = 0usize;
    while let Some(rel) = line[start..].find(sep) {
        spans.push((start, start + rel));
        start += rel + sep.len();
    }
    spans.push((start, line.len()));
    spans
}

fn spans_regex(line: &str, rm: &grep_regex::RegexMatcher) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut last = 0usize;
    let _ = rm.find_iter(line.as_bytes(), |m| {
        if line.get(last..m.start()).is_none() {
            return false;
        }
        if m.end() == last {
            return false;
        }
        spans.push((last, m.start()));
        last = m.end();
        true
    });
    if line.get(last..).is_some() {
        spans.push((last, line.len()));
    } else {
        spans.push((line.len(), line.len()));
    }
    spans
}

fn compute_spans(
    line: &str,
    mode: FsMode,
    ch: char,
    lit: &str,
    re: Option<&grep_regex::RegexMatcher>,
) -> Vec<(usize, usize)> {
    match mode {
        FsMode::White => spans_white(line),
        FsMode::Char => spans_char(line, ch),
        FsMode::Regex => match re {
            Some(rm) => spans_regex(line, rm),
            None => spans_literal(line, lit),
        },
        FsMode::Literal => spans_literal(line, lit),
    }
}

fn buf_push(out: &mut String, s: &str) {
    out.push_str(s);
}

fn apply_sub(rm: &grep_regex::RegexMatcher, repl: &str, orig: &str, global: bool) -> (String, usize) {
    let mut count = 0usize;
    let mut res = String::with_capacity(orig.len());
    let mut last = 0usize;
    let _ = rm.find_iter(orig.as_bytes(), |m| {
        let (Some(prefix), Some(matched)) = (orig.get(last..m.start()), orig.get(m.start()..m.end())) else {
            return false;
        };
        res.push_str(prefix);
        res.push_str(&expand_awk_sub_repl(repl, matched));
        last = m.end();
        count += 1;
        global
    });
    res.push_str(orig.get(last..).unwrap_or(""));
    (res, count)
}

#[derive(Clone, Debug)]
enum AwkPat {
    Always,
    Begin,
    End,
    Regex(grep_regex::RegexMatcher),
    Expr(AwkExpr),
}

#[derive(Clone, Debug)]
struct AwkRule {
    pat: AwkPat,
    body: Vec<AwkStmt>,
}

#[derive(Clone, Debug)]
enum AwkStmt {
    Print(Vec<AwkExpr>),
    Printf(Vec<AwkExpr>),
    Assign { name: String, idx: Option<AwkExpr>, op: AssignOp, rhs: AwkExpr },
    AssignField { idx: AwkExpr, op: AssignOp, rhs: AwkExpr },
    Inc { name: String, idx: Option<AwkExpr>, delta: f64 },
    Delete { arr: String, idx: Option<AwkExpr> },
    If { cond: AwkExpr, then_b: Vec<AwkStmt>, else_b: Vec<AwkStmt> },
    ForIn { var: String, arr: String, body: Vec<AwkStmt> },
    ForC {
        init: Option<Box<AwkStmt>>,
        cond: Option<AwkExpr>,
        step: Option<Box<AwkStmt>>,
        body: Vec<AwkStmt>,
    },
    While { cond: AwkExpr, body: Vec<AwkStmt> },
    Break,
    Continue,
    Next,
    Exit(Option<AwkExpr>),
    ExprStmt(AwkExpr),
}

enum SubDest {
    Whole,
    Var(String),
    Arr(String, String),
    Field(usize),
    None,
}

struct AwkVm {
    vars: HashMap<String, AwkVal>,
    arrays: HashMap<String, HashMap<String, AwkVal>>,
    nr: f64,
    fnr: f64,
    nf: f64,
    nr_over: Option<AwkVal>,
    fnr_over: Option<AwkVal>,
    nf_over: Option<AwkVal>,
    line: String,
    spans: Vec<(usize, usize)>,
    spans_ready: bool,
    owned: Option<Vec<String>>,
    fs: String,
    ofs: String,
    fs_mode: FsMode,
    fs_char: char,
    fs_re: Option<grep_regex::RegexMatcher>,
    fs_gen: u64,
    fs_snap_mode: FsMode,
    fs_snap_char: char,
    fs_snap_lit: String,
    fs_snap_re: Option<grep_regex::RegexMatcher>,
    fs_snap_gen: u64,
    out: String,
    next_flag: bool,
    break_flag: bool,
    continue_flag: bool,
    exiting: bool,
    exit_code: Option<i32>,
    regex_cache: HashMap<String, Option<grep_regex::RegexMatcher>>,
}

impl AwkVm {
    fn new() -> Self {
        let mut vm = Self {
            vars: HashMap::new(),
            arrays: HashMap::new(),
            nr: 0.0,
            fnr: 0.0,
            nf: 0.0,
            nr_over: None,
            fnr_over: None,
            nf_over: None,
            line: String::new(),
            spans: Vec::new(),
            spans_ready: false,
            owned: None,
            fs: String::new(),
            ofs: " ".to_string(),
            fs_mode: FsMode::White,
            fs_char: ' ',
            fs_re: None,
            fs_gen: 0,
            fs_snap_mode: FsMode::White,
            fs_snap_char: ' ',
            fs_snap_lit: String::new(),
            fs_snap_re: None,
            fs_snap_gen: 0,
            out: String::new(),
            next_flag: false,
            break_flag: false,
            continue_flag: false,
            exiting: false,
            exit_code: None,
            regex_cache: HashMap::new(),
        };
        vm.set_fs(" ".to_string());
        vm
    }

    fn set_fs(&mut self, fs: String) {
        self.fs_gen = self.fs_gen.wrapping_add(1);
        if fs == " " {
            self.fs_mode = FsMode::White;
            self.fs_char = ' ';
            self.fs_re = None;
        } else if fs.chars().count() == 1 {
            self.fs_mode = FsMode::Char;
            self.fs_char = fs.chars().next().unwrap_or(' ');
            self.fs_re = None;
        } else if let Ok(rm) = RegexMatcherBuilder::new().build(&fs) {
            self.fs_mode = FsMode::Regex;
            self.fs_re = Some(rm);
        } else {
            self.fs_mode = FsMode::Literal;
            self.fs_re = None;
        }
        self.fs = fs;
    }

    fn snap_fs(&mut self) {
        if self.fs_snap_gen == self.fs_gen {
            return;
        }
        self.fs_snap_mode = self.fs_mode;
        self.fs_snap_char = self.fs_char;
        self.fs_snap_lit.clone_from(&self.fs);
        self.fs_snap_re.clone_from(&self.fs_re);
        self.fs_snap_gen = self.fs_gen;
    }

    fn begin_line(&mut self, line: &str) {
        self.line.clear();
        self.line.push_str(line);
        self.spans.clear();
        self.spans_ready = false;
        self.owned = None;
        self.nr_over = None;
        self.fnr_over = None;
        self.nf_over = None;
        self.snap_fs();
    }

    fn ensure_spans(&mut self) {
        if self.owned.is_some() || self.spans_ready {
            return;
        }
        let spans = compute_spans(
            &self.line,
            self.fs_snap_mode,
            self.fs_snap_char,
            &self.fs_snap_lit,
            self.fs_snap_re.as_ref(),
        );
        self.nf = spans.len() as f64;
        self.spans = spans;
        self.spans_ready = true;
    }

    fn copy_field(&mut self, idx: usize) -> String {
        if let Some(owned) = &self.owned {
            return owned.get(idx).cloned().unwrap_or_default();
        }
        if idx == 0 {
            return self.line.clone();
        }
        self.ensure_spans();
        match self.spans.get(idx - 1).copied() {
            Some((a, b)) => self.line[a..b].to_string(),
            None => String::new(),
        }
    }

    fn append_field(&mut self, idx: usize) {
        if self.owned.is_some() {
            let s = self.copy_field(idx);
            self.out.push_str(&s);
            return;
        }
        if idx == 0 {
            buf_push(&mut self.out, &self.line);
            return;
        }
        self.ensure_spans();
        let range = self.spans.get(idx - 1).copied();
        if let Some((a, b)) = range {
            buf_push(&mut self.out, &self.line[a..b]);
        }
    }

    fn append_val(&mut self, v: &AwkVal) {
        match v {
            AwkVal::Num(n) => {
                let s = fmt_awk_num(*n);
                self.out.push_str(&s);
            }
            AwkVal::Str(s) => self.out.push_str(s),
        }
    }

    fn ensure_owned(&mut self) {
        if self.owned.is_some() {
            return;
        }
        self.ensure_spans();
        let mut owned = Vec::with_capacity(self.spans.len() + 1);
        owned.push(self.line.clone());
        for &(a, b) in &self.spans {
            owned.push(self.line[a..b].to_string());
        }
        self.nf = self.spans.len() as f64;
        self.owned = Some(owned);
    }

    fn set_record(&mut self, val: &str) {
        self.line.clear();
        self.line.push_str(val);
        self.spans.clear();
        self.spans_ready = false;
        self.owned = None;
        self.nr_over = None;
        self.fnr_over = None;
        self.nf_over = None;
        self.fs_snap_gen = self.fs_gen.wrapping_sub(1);
        self.snap_fs();
    }

    fn set_field(&mut self, idx: usize, val: String) {
        if idx == 0 {
            self.set_record(&val);
            return;
        }
        self.ensure_owned();
        let ofs = self.ofs.clone();
        let nf = {
            let owned = self.owned.as_mut().unwrap();
            if idx >= owned.len() {
                owned.resize(idx + 1, String::new());
            }
            owned[idx] = val;
            let rebuilt = owned[1..].join(&ofs);
            owned[0] = rebuilt;
            owned.len().saturating_sub(1) as f64
        };
        self.nf = nf;
        self.nf_over = None;
        self.spans_ready = true;
    }

    fn field(&self, idx: usize) -> &str {
        if let Some(owned) = &self.owned {
            return owned.get(idx).map(String::as_str).unwrap_or("");
        }
        if idx == 0 {
            self.line.as_str()
        } else {
            ""
        }
    }

    fn assign_nf(&mut self, val: AwkVal) {
        let n = val.as_num();
        let new_nf = if !n.is_finite() || n <= 0.0 {
            0usize
        } else if n >= usize::MAX as f64 {
            usize::MAX
        } else {
            n.trunc() as usize
        };
        self.ensure_owned();
        let ofs = self.ofs.clone();
        let owned = self.owned.as_mut().unwrap();
        let want = new_nf.saturating_add(1);
        if owned.len() > want {
            owned.truncate(want);
        } else if owned.len() < want {
            owned.resize(want, String::new());
        }
        owned[0] = if new_nf == 0 {
            String::new()
        } else {
            owned[1..].join(&ofs)
        };
        self.nf = new_nf as f64;
        self.nf_over = None;
        self.spans_ready = true;
    }

    fn get_var(&mut self, name: &str) -> AwkVal {
        match name {
            "NR" => self.nr_over.clone().unwrap_or(AwkVal::Num(self.nr)),
            "FNR" => self.fnr_over.clone().unwrap_or(AwkVal::Num(self.fnr)),
            "NF" => {
                if let Some(v) = self.nf_over.clone() {
                    v
                } else {
                    self.ensure_spans();
                    AwkVal::Num(self.nf)
                }
            }
            _ => self.vars.get(name).cloned().unwrap_or(AwkVal::Str(String::new())),
        }
    }

    fn assign_plain(&mut self, name: &str, val: AwkVal) {
        match name {
            "NR" => self.nr_over = Some(val),
            "FNR" => self.fnr_over = Some(val),
            "NF" => self.assign_nf(val),
            _ => {
                self.vars.insert(name.to_string(), val);
            }
        }
    }

    fn assign_stmt(&mut self, name: &str, val: AwkVal) {
        match name {
            "FS" => {
                let s = val.into_string();
                self.set_fs(s.clone());
                self.vars.insert(name.to_string(), AwkVal::Str(s));
            }
            "OFS" => {
                let s = val.into_string();
                self.ofs.clone_from(&s);
                self.vars.insert(name.to_string(), AwkVal::Str(s));
            }
            _ => self.assign_plain(name, val),
        }
    }

    fn get_arr(&self, name: &str, key: &str) -> AwkVal {
        self.arrays
            .get(name)
            .and_then(|m| m.get(key))
            .cloned()
            .unwrap_or(AwkVal::Str(String::new()))
    }

    fn put_arr(&mut self, name: &str, key: String, val: AwkVal) {
        if let Some(map) = self.arrays.get_mut(name) {
            map.insert(key, val);
            return;
        }
        let mut map = HashMap::new();
        map.insert(key, val);
        self.arrays.insert(name.to_string(), map);
    }

    fn inc_arr(&mut self, name: &str, key: &str, delta: f64) {
        if let Some(map) = self.arrays.get_mut(name) {
            if let Some(v) = map.get_mut(key) {
                let n = v.as_num() + delta;
                *v = AwkVal::Num(n);
                return;
            }
            map.insert(key.to_string(), AwkVal::Num(delta));
            return;
        }
        let mut map = HashMap::new();
        map.insert(key.to_string(), AwkVal::Num(delta));
        self.arrays.insert(name.to_string(), map);
    }

    fn assign_arr(&mut self, name: &str, key: String, op: AssignOp, rhs: AwkVal) {
        let new_val = if op == AssignOp::Set {
            rhs
        } else {
            let cur = self.get_arr(name, &key).as_num();
            AwkVal::Num(arith_assign(cur, op, rhs.as_num()))
        };
        self.put_arr(name, key, new_val);
    }

    fn inc_scalar(&mut self, name: &str, delta: f64) {
        if matches!(name, "NR" | "FNR" | "NF") {
            let n = self.get_var(name).as_num() + delta;
            self.assign_plain(name, AwkVal::Num(n));
            return;
        }
        if let Some(v) = self.vars.get_mut(name) {
            let n = v.as_num() + delta;
            *v = AwkVal::Num(n);
        } else {
            self.vars.insert(name.to_string(), AwkVal::Num(delta));
        }
    }

    fn record_is_match(&self, re: &Option<grep_regex::RegexMatcher>) -> bool {
        if let Some(owned) = &self.owned {
            re_match(re, owned.first().map(String::as_str).unwrap_or(""))
        } else {
            re_match(re, &self.line)
        }
    }

    fn cached_is_match(&mut self, pat: &str, hay: &str) -> bool {
        if !self.regex_cache.contains_key(pat) {
            let compiled = RegexMatcherBuilder::new().build(pat).ok();
            self.regex_cache.insert(pat.to_string(), compiled);
        }
        self.regex_cache
            .get(pat)
            .and_then(|c| c.as_ref())
            .and_then(|rm| rm.is_match(hay.as_bytes()).ok())
            .unwrap_or(false)
    }

    fn pat_match(&mut self, pat: &AwkExpr, hay: &str) -> bool {
        if let AwkExpr::Regex(re) = pat {
            return re_match(&re.re, hay);
        }
        let p = self.eval(pat).into_string();
        self.cached_is_match(&p, hay)
    }

    fn eval(&mut self, expr: &AwkExpr) -> AwkVal {
        match expr {
            AwkExpr::Str(s) => AwkVal::Str(s.clone()),
            AwkExpr::Num(n) => AwkVal::Num(*n),
            AwkExpr::Var(name) => self.get_var(name),
            AwkExpr::Field(inner) => {
                let idx = self.eval(inner).field_index();
                AwkVal::Str(self.copy_field(idx))
            }
            AwkExpr::Index { name, key } => {
                let k = self.eval(key).into_key();
                self.get_arr(name, &k)
            }
            AwkExpr::Not(inner) => {
                let t = self.eval(inner).is_truthy();
                AwkVal::Num(if t { 0.0 } else { 1.0 })
            }
            AwkExpr::Neg(inner) => AwkVal::Num(-self.eval(inner).as_num()),
            AwkExpr::Pow(lhs, rhs) => {
                let a = self.eval(lhs).as_num();
                let b = self.eval(rhs).as_num();
                AwkVal::Num(a.powf(b))
            }
            AwkExpr::Or(l, r) => {
                if self.eval(l).is_truthy() || self.eval(r).is_truthy() {
                    AwkVal::Num(1.0)
                } else {
                    AwkVal::Num(0.0)
                }
            }
            AwkExpr::And(l, r) => {
                if self.eval(l).is_truthy() && self.eval(r).is_truthy() {
                    AwkVal::Num(1.0)
                } else {
                    AwkVal::Num(0.0)
                }
            }
            AwkExpr::Match { lhs, pat, neg } => {
                let hay = self.eval(lhs).into_string();
                let matched = self.pat_match(pat, &hay);
                let ok = if *neg { !matched } else { matched };
                AwkVal::Num(if ok { 1.0 } else { 0.0 })
            }
            AwkExpr::Cmp { op, lhs, rhs } => {
                let l = self.eval(lhs);
                let r = self.eval(rhs);
                AwkVal::Num(if cmp_vals(*op, &l, &r) { 1.0 } else { 0.0 })
            }
            AwkExpr::Arith { op, lhs, rhs } => {
                let a = self.eval(lhs).as_num();
                let b = self.eval(rhs).as_num();
                AwkVal::Num(arith(*op, a, b))
            }
            AwkExpr::Concat(parts) => {
                let mut acc = String::new();
                for p in parts {
                    let v = self.eval(p);
                    match v {
                        AwkVal::Str(s) => acc.push_str(&s),
                        AwkVal::Num(n) => acc.push_str(&fmt_awk_num(n)),
                    }
                }
                AwkVal::Str(acc)
            }
            AwkExpr::Call { name, args } => self.call_builtin(name, args),
            AwkExpr::Regex(re) => {
                let m = self.record_is_match(&re.re);
                AwkVal::Num(if m { 1.0 } else { 0.0 })
            }
        }
    }

    fn store_match(&mut self, found: Option<(usize, usize)>) -> AwkVal {
        if let Some((rstart, rlen)) = found {
            self.assign_plain("RSTART", AwkVal::Num(rstart as f64));
            self.assign_plain("RLENGTH", AwkVal::Num(rlen as f64));
            AwkVal::Num(rstart as f64)
        } else {
            self.assign_plain("RSTART", AwkVal::Num(0.0));
            self.assign_plain("RLENGTH", AwkVal::Num(-1.0));
            AwkVal::Num(0.0)
        }
    }

    fn match_with_rm(&mut self, hay: &str, rm: Option<&grep_regex::RegexMatcher>) -> AwkVal {
        let found = rm.and_then(|rm| match rm.find(hay.as_bytes()) {
            Ok(Some(m)) if hay.is_char_boundary(m.start()) && hay.is_char_boundary(m.end()) => {
                Some((hay[..m.start()].chars().count() + 1, hay[m.start()..m.end()].chars().count()))
            }
            _ => None,
        });
        self.store_match(found)
    }

    fn cached_note_match(&mut self, pat: &str, hay: &str) -> AwkVal {
        if !self.regex_cache.contains_key(pat) {
            let compiled = RegexMatcherBuilder::new().build(pat).ok();
            self.regex_cache.insert(pat.to_string(), compiled);
        }
        let found = match self.regex_cache.get(pat).and_then(|c| c.as_ref()) {
            Some(rm) => match rm.find(hay.as_bytes()) {
                Ok(Some(m)) if hay.is_char_boundary(m.start()) && hay.is_char_boundary(m.end()) => {
                    Some((hay[..m.start()].chars().count() + 1, hay[m.start()..m.end()].chars().count()))
                }
                _ => None,
            },
            None => None,
        };
        self.store_match(found)
    }

    fn call_substr(&mut self, args: &[AwkExpr]) -> AwkVal {
        let s = args.first().map(|a| self.eval(a).into_string()).unwrap_or_default();
        let raw_start = args.get(1).map(|a| self.eval(a).as_num()).unwrap_or(1.0) as isize;
        let start = raw_start.max(1) as usize - 1;
        let len = args.get(2).map(|a| (self.eval(a).as_num() as isize).max(0) as usize);
        let chars: Vec<char> = s.chars().collect();
        let out = if start >= chars.len() {
            String::new()
        } else if let Some(l) = len {
            let end = start.saturating_add(l).min(chars.len());
            chars[start..end].iter().collect()
        } else {
            chars[start..].iter().collect()
        };
        AwkVal::Str(out)
    }

    fn call_split(&mut self, args: &[AwkExpr]) -> AwkVal {
        let s = args.first().map(|a| self.eval(a).into_string()).unwrap_or_default();
        let arr_name = match args.get(1) {
            Some(AwkExpr::Var(n)) => n.clone(),
            Some(AwkExpr::Index { name, .. }) => name.clone(),
            _ => return AwkVal::Num(0.0),
        };
        let sep = args.get(2).map(|a| self.eval(a).into_string()).unwrap_or_else(|| self.fs.clone());
        let parts: Vec<String> = if sep == " " {
            s.split_whitespace().map(|x| x.to_string()).collect()
        } else {
            s.split(&sep).map(|x| x.to_string()).collect()
        };
        let count = parts.len();
        let map = self.arrays.entry(arr_name).or_default();
        map.clear();
        for (idx, part) in parts.into_iter().enumerate() {
            map.insert((idx + 1).to_string(), AwkVal::Str(part));
        }
        AwkVal::Num(count as f64)
    }

    fn sub_dest(&mut self, target: Option<&AwkExpr>) -> (String, SubDest) {
        match target {
            None => (self.copy_field(0), SubDest::Whole),
            Some(AwkExpr::Var(name)) => {
                let orig = self.get_var(name).into_string();
                (orig, SubDest::Var(name.clone()))
            }
            Some(AwkExpr::Index { name, key }) => {
                let k = self.eval(key).into_key();
                let orig = self.get_arr(name, &k).into_string();
                (orig, SubDest::Arr(name.clone(), k))
            }
            Some(AwkExpr::Field(idx_e)) => {
                let idx = self.eval(idx_e).field_index();
                (self.copy_field(idx), SubDest::Field(idx))
            }
            Some(other) => (self.eval(other).into_string(), SubDest::None),
        }
    }

    fn store_sub(&mut self, dest: SubDest, res: String) {
        match dest {
            SubDest::Whole => self.set_record(&res),
            SubDest::Var(name) => self.assign_plain(&name, AwkVal::Str(res)),
            SubDest::Arr(name, key) => self.put_arr(&name, key, AwkVal::Str(res)),
            SubDest::Field(idx) => self.set_field(idx, res),
            SubDest::None => {}
        }
    }

    fn cached_apply(&mut self, pat: &str, repl: &str, orig: &str, global: bool) -> (String, usize) {
        if !self.regex_cache.contains_key(pat) {
            let compiled = RegexMatcherBuilder::new().build(pat).ok();
            self.regex_cache.insert(pat.to_string(), compiled);
        }
        match self.regex_cache.get(pat).and_then(|c| c.as_ref()) {
            Some(rm) => apply_sub(rm, repl, orig, global),
            None => (orig.to_string(), 0),
        }
    }

    fn call_sub(&mut self, global: bool, args: &[AwkExpr]) -> AwkVal {
        let pat_owned = match args.first() {
            Some(AwkExpr::Regex(_)) | None => None,
            Some(e) => Some(self.eval(e).into_string()),
        };
        let repl = args.get(1).map(|e| self.eval(e).into_string()).unwrap_or_default();
        let (orig, dest) = self.sub_dest(args.get(2));
        let (res, count) = match args.first() {
            Some(AwkExpr::Regex(re)) => match re.re.as_ref() {
                Some(rm) => apply_sub(rm, &repl, &orig, global),
                None => (orig, 0),
            },
            Some(_) => self.cached_apply(pat_owned.as_deref().unwrap_or(""), &repl, &orig, global),
            None => (orig, 0),
        };
        self.store_sub(dest, res);
        AwkVal::Num(count as f64)
    }

    fn call_builtin(&mut self, name: &str, args: &[AwkExpr]) -> AwkVal {
        match name {
            "length" => {
                let s = args
                    .first()
                    .map(|a| self.eval(a).into_string())
                    .unwrap_or_else(|| self.copy_field(0));
                AwkVal::Num(s.chars().count() as f64)
            }
            "tolower" => AwkVal::Str(
                args.first().map(|a| self.eval(a).into_string().to_lowercase()).unwrap_or_default(),
            ),
            "toupper" => AwkVal::Str(
                args.first().map(|a| self.eval(a).into_string().to_uppercase()).unwrap_or_default(),
            ),
            "int" => {
                let v = args.first().map(|a| self.eval(a).as_num()).unwrap_or(0.0);
                AwkVal::Num(v as i64 as f64)
            }
            "substr" => self.call_substr(args),
            "index" => {
                let hay = args.first().map(|a| self.eval(a).into_string()).unwrap_or_default();
                let needle = args.get(1).map(|a| self.eval(a).into_string()).unwrap_or_default();
                let pos = hay.find(&needle).map(|b| hay[..b].chars().count() + 1).unwrap_or(0);
                AwkVal::Num(pos as f64)
            }
            "match" => {
                let hay = args.first().map(|a| self.eval(a).into_string()).unwrap_or_default();
                match args.get(1) {
                    Some(AwkExpr::Regex(re)) => self.match_with_rm(&hay, re.re.as_ref()),
                    Some(e) => {
                        let pat = self.eval(e).into_string();
                        self.cached_note_match(&pat, &hay)
                    }
                    None => self.store_match(None),
                }
            }
            "split" => self.call_split(args),
            "gsub" => self.call_sub(true, args),
            "sub" => self.call_sub(false, args),
            _ => AwkVal::Str(String::new()),
        }
    }

    fn exec_print(&mut self, exprs: &[AwkExpr]) {
        if exprs.is_empty() {
            self.append_field(0);
            self.out.push('\n');
            return;
        }
        let ofs = self.ofs.clone();
        for (i, e) in exprs.iter().enumerate() {
            if i > 0 {
                self.out.push_str(&ofs);
            }
            let v = self.eval(e);
            self.append_val(&v);
        }
        self.out.push('\n');
    }

    fn exec_printf(&mut self, exprs: &[AwkExpr]) {
        if exprs.is_empty() {
            return;
        }
        let fmt = self.eval(&exprs[0]).into_string();
        let mut vals = Vec::with_capacity(exprs.len().saturating_sub(1));
        for e in &exprs[1..] {
            vals.push(self.eval(e).into_string());
        }
        self.out.push_str(&format_printf_inner(&fmt, &vals, false));
    }

    fn exec_assign(&mut self, name: &str, idx: Option<&AwkExpr>, op: AssignOp, rhs: &AwkExpr) {
        let rhs_v = self.eval(rhs);
        if let Some(key_e) = idx {
            let key = self.eval(key_e).into_key();
            self.assign_arr(name, key, op, rhs_v);
        } else if op == AssignOp::Set {
            self.assign_stmt(name, rhs_v);
        } else {
            let cur = self.get_var(name).as_num();
            self.assign_stmt(name, AwkVal::Num(arith_assign(cur, op, rhs_v.as_num())));
        }
    }

    fn exec_assign_field(&mut self, idx_e: &AwkExpr, op: AssignOp, rhs: &AwkExpr) {
        let idx = self.eval(idx_e).field_index();
        let rhs_v = self.eval(rhs);
        let new_val = if op == AssignOp::Set {
            rhs_v.into_string()
        } else {
            let cur_n = AwkVal::Str(self.copy_field(idx)).as_num();
            fmt_awk_num(arith_assign(cur_n, op, rhs_v.as_num()))
        };
        self.set_field(idx, new_val);
    }

    fn halted(&self) -> bool {
        self.next_flag || self.exiting || self.break_flag || self.continue_flag
    }

    fn exec_for_in(&mut self, var: &str, arr: &str, body: &[AwkStmt]) {
        let mut keys: Vec<String> = self
            .arrays
            .get(arr)
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        keys.sort();
        for k in keys {
            self.assign_plain(var, AwkVal::Str(k));
            self.exec_block(body);
            if self.break_flag {
                self.break_flag = false;
                break;
            }
            if self.continue_flag {
                self.continue_flag = false;
            }
            if self.next_flag || self.exiting {
                break;
            }
        }
    }

    fn exec_for_c(
        &mut self,
        init: Option<&AwkStmt>,
        cond: Option<&AwkExpr>,
        step: Option<&AwkStmt>,
        body: &[AwkStmt],
    ) {
        if let Some(init_stmt) = init {
            self.exec_block(std::slice::from_ref(init_stmt));
        }
        let mut guard = 0usize;
        while guard < 1_000_000 {
            if self.next_flag || self.exiting {
                break;
            }
            if let Some(c) = cond {
                if !self.eval(c).is_truthy() {
                    break;
                }
            }
            self.exec_block(body);
            if self.break_flag {
                self.break_flag = false;
                break;
            }
            if self.continue_flag {
                self.continue_flag = false;
            }
            if self.next_flag || self.exiting {
                break;
            }
            if let Some(step_stmt) = step {
                self.exec_block(std::slice::from_ref(step_stmt));
            }
            guard += 1;
        }
    }

    fn exec_while(&mut self, cond: &AwkExpr, body: &[AwkStmt]) {
        let mut guard = 0usize;
        while guard < 1_000_000 {
            if self.next_flag || self.exiting {
                break;
            }
            if !self.eval(cond).is_truthy() {
                break;
            }
            self.exec_block(body);
            if self.break_flag {
                self.break_flag = false;
                break;
            }
            if self.continue_flag {
                self.continue_flag = false;
            }
            guard += 1;
        }
    }

    fn exec_block(&mut self, stmts: &[AwkStmt]) {
        for stmt in stmts {
            if self.halted() {
                break;
            }
            match stmt {
                AwkStmt::Print(exprs) => self.exec_print(exprs),
                AwkStmt::Printf(exprs) => self.exec_printf(exprs),
                AwkStmt::Assign { name, idx, op, rhs } => self.exec_assign(name, idx.as_ref(), *op, rhs),
                AwkStmt::AssignField { idx, op, rhs } => self.exec_assign_field(idx, *op, rhs),
                AwkStmt::Inc { name, idx, delta } => {
                    if let Some(key_e) = idx {
                        let key = self.eval(key_e).into_key();
                        self.inc_arr(name, &key, *delta);
                    } else {
                        self.inc_scalar(name, *delta);
                    }
                }
                AwkStmt::If { cond, then_b, else_b } => {
                    if self.eval(cond).is_truthy() {
                        self.exec_block(then_b);
                    } else {
                        self.exec_block(else_b);
                    }
                }
                AwkStmt::ForIn { var, arr, body } => self.exec_for_in(var, arr, body),
                AwkStmt::ForC { init, cond, step, body } => {
                    self.exec_for_c(init.as_deref(), cond.as_ref(), step.as_deref(), body);
                }
                AwkStmt::While { cond, body } => self.exec_while(cond, body),
                AwkStmt::Delete { arr, idx } => {
                    if let Some(key_e) = idx {
                        let key = self.eval(key_e).into_key();
                        if let Some(m) = self.arrays.get_mut(arr) {
                            m.remove(&key);
                        }
                    } else {
                        self.arrays.remove(arr);
                    }
                }
                AwkStmt::Break => self.break_flag = true,
                AwkStmt::Continue => self.continue_flag = true,
                AwkStmt::Next => self.next_flag = true,
                AwkStmt::Exit(code) => {
                    if let Some(e) = code {
                        self.exit_code = Some(self.eval(e).as_num() as i32);
                    } else if self.exit_code.is_none() {
                        self.exit_code = Some(0);
                    }
                    self.exiting = true;
                }
                AwkStmt::ExprStmt(e) => {
                    let _ = self.eval(e);
                }
            }
        }
    }

    fn run_begin(&mut self, rules: &[AwkRule]) {
        for r in rules {
            if self.exiting {
                break;
            }
            if matches!(r.pat, AwkPat::Begin) {
                self.exec_block(&r.body);
            }
        }
    }

    fn finish(&mut self, rules: &[AwkRule]) -> i32 {
        self.exiting = false;
        for r in rules {
            if self.exiting {
                break;
            }
            if matches!(r.pat, AwkPat::End) {
                self.exec_block(&r.body);
            }
        }
        self.exit_code.unwrap_or(0)
    }

    fn apply_rules(&mut self, rules: &[AwkRule]) {
        for r in rules {
            if self.next_flag || self.exiting {
                break;
            }
            let matched = match &r.pat {
                AwkPat::Always => true,
                AwkPat::Begin | AwkPat::End => false,
                AwkPat::Regex(rm) => rm.is_match(self.field(0).as_bytes()).unwrap_or(false),
                AwkPat::Expr(e) => self.eval(e).is_truthy(),
            };
            if matched {
                self.exec_block(&r.body);
            }
        }
    }

    fn feed_str(&mut self, rules: &[AwkRule], text: &str) {
        self.fnr = 0.0;
        self.out.reserve(text.len());
        for raw in text.lines() {
            if self.exiting {
                break;
            }
            let line = raw.trim_end_matches('\r');
            self.nr += 1.0;
            self.fnr += 1.0;
            self.next_flag = false;
            self.begin_line(line);
            self.apply_rules(rules);
        }
    }

    fn feed(&mut self, rules: &[AwkRule], data: &[u8]) {
        if self.exiting {
            return;
        }
        match std::str::from_utf8(data) {
            Ok(text) => self.feed_str(rules, text),
            Err(_) => {
                let text = String::from_utf8_lossy(data);
                self.feed_str(rules, &text);
            }
        }
    }
}

fn compile_atom(tok: &AwkTok) -> AwkExpr {
    match tok {
        AwkTok::Str(s) => AwkExpr::Str(s.clone()),
        AwkTok::Num(n) => AwkExpr::Num(*n),
        AwkTok::Regex(r) => AwkExpr::Regex(Box::new(compile_re(r))),
        AwkTok::Ident(id) => AwkExpr::Var(id.clone()),
        AwkTok::Field(inner) => AwkExpr::Field(Box::new(compile_expr(std::slice::from_ref(inner)))),
        AwkTok::Sym(_) | AwkTok::Newline => AwkExpr::Str(String::new()),
    }
}

fn compile_call(name: &str, inner: &[AwkTok]) -> AwkExpr {
    let args = split_top_commas(inner).into_iter().map(|g| compile_expr(&g)).collect();
    AwkExpr::Call { name: name.to_string(), args }
}

fn compile_parts(toks: &[AwkTok]) -> Vec<AwkExpr> {
    let mut parts = Vec::new();
    let mut idx = 0;
    while idx < toks.len() {
        if matches!(toks.get(idx), Some(AwkTok::Sym(s)) if s == "(") {
            if let Some(end) = matching_close(toks, idx, "(", ")") {
                parts.push(compile_expr(&toks[idx + 1..end]));
                idx = end + 1;
                continue;
            }
        }
        if matches!(toks.get(idx), Some(AwkTok::Sym(s)) if s == "$") {
            if matches!(toks.get(idx + 1), Some(AwkTok::Sym(s)) if s == "(") {
                if let Some(end) = matching_close(toks, idx + 1, "(", ")") {
                    parts.push(AwkExpr::Field(Box::new(compile_expr(&toks[idx + 2..end]))));
                    idx = end + 1;
                    continue;
                }
            } else if idx + 1 < toks.len() {
                parts.push(AwkExpr::Field(Box::new(compile_expr(&toks[idx + 1..idx + 2]))));
                idx += 2;
                continue;
            }
        }
        if let Some(AwkTok::Ident(name)) = toks.get(idx) {
            if matches!(toks.get(idx + 1), Some(AwkTok::Sym(s)) if s == "(") {
                if let Some(end) = matching_close(toks, idx + 1, "(", ")") {
                    parts.push(compile_call(name, &toks[idx + 2..end]));
                    idx = end + 1;
                    continue;
                }
            }
            if matches!(toks.get(idx + 1), Some(AwkTok::Sym(s)) if s == "[") {
                if let Some(end) = matching_close(toks, idx + 1, "[", "]") {
                    parts.push(AwkExpr::Index {
                        name: name.clone(),
                        key: Box::new(compile_expr(&toks[idx + 2..end])),
                    });
                    idx = end + 1;
                    continue;
                }
            }
        }
        parts.push(compile_atom(&toks[idx]));
        idx += 1;
    }
    parts
}

fn tok_sym(toks: &[AwkTok], idx: usize) -> Option<&str> {
    match toks.get(idx) {
        Some(AwkTok::Sym(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn skip_primary(toks: &[AwkTok], i: usize) -> usize {
    if i >= toks.len() {
        return i;
    }
    match &toks[i] {
        AwkTok::Sym(s) if s == "(" => matching_close(toks, i, "(", ")").map(|e| e + 1).unwrap_or(toks.len()),
        AwkTok::Sym(s) if s == "$" => {
            if tok_sym(toks, i + 1) == Some("(") {
                matching_close(toks, i + 1, "(", ")").map(|e| e + 1).unwrap_or(toks.len())
            } else {
                (i + 2).min(toks.len())
            }
        }
        AwkTok::Ident(_) => {
            if tok_sym(toks, i + 1) == Some("(") {
                matching_close(toks, i + 1, "(", ")").map(|e| e + 1).unwrap_or(toks.len())
            } else if tok_sym(toks, i + 1) == Some("[") {
                matching_close(toks, i + 1, "[", "]").map(|e| e + 1).unwrap_or(toks.len())
            } else {
                i + 1
            }
        }
        AwkTok::Sym(_) => i,
        _ => i + 1,
    }
}

fn split_concat_exprs(toks: &[AwkTok]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    let mut expect_operand = true;
    while i < toks.len() {
        if expect_operand {
            if matches!(tok_sym(toks, i), Some("!" | "+" | "-")) {
                i += 1;
                continue;
            }
            let next = skip_primary(toks, i);
            if next == i {
                i += 1;
            } else {
                i = next;
            }
            expect_operand = false;
        } else if matches!(tok_sym(toks, i), Some("+" | "-" | "*" | "/" | "%" | "^")) {
            i += 1;
            expect_operand = true;
        } else if matches!(tok_sym(toks, i), Some("++" | "--")) {
            i += 1;
        } else {
            ranges.push((seg_start, i));
            seg_start = i;
            expect_operand = true;
        }
    }
    if seg_start < toks.len() || ranges.is_empty() {
        ranges.push((seg_start, toks.len()));
    }
    ranges
}

fn compile_arith(toks: &[AwkTok]) -> AwkExpr {
    if toks.is_empty() {
        return AwkExpr::Str(String::new());
    }
    if let Some(pos) = find_top_add_sub_rev(toks) {
        let op = if matches!(&toks[pos], AwkTok::Sym(s) if s == "+") {
            ArithOp::Add
        } else {
            ArithOp::Sub
        };
        return AwkExpr::Arith {
            op,
            lhs: Box::new(compile_arith(&toks[..pos])),
            rhs: Box::new(compile_arith(&toks[pos + 1..])),
        };
    }
    if let Some(pos) = find_top_sym_rev(toks, &["*", "/", "%"]) {
        let op = match &toks[pos] {
            AwkTok::Sym(s) if s == "/" => ArithOp::Div,
            AwkTok::Sym(s) if s == "%" => ArithOp::Mod,
            _ => ArithOp::Mul,
        };
        return AwkExpr::Arith {
            op,
            lhs: Box::new(compile_arith(&toks[..pos])),
            rhs: Box::new(compile_arith(&toks[pos + 1..])),
        };
    }
    if let Some(AwkTok::Sym(s)) = toks.first() {
        if s == "!" {
            return AwkExpr::Not(Box::new(compile_arith(&toks[1..])));
        }
        if s == "-" && toks.len() > 1 {
            return AwkExpr::Neg(Box::new(compile_arith(&toks[1..])));
        }
        if s == "+" && toks.len() > 1 {
            return compile_arith(&toks[1..]);
        }
    }
    if let Some(pos) = find_top_sym(toks, "^") {
        return AwkExpr::Pow(
            Box::new(compile_arith(&toks[..pos])),
            Box::new(compile_arith(&toks[pos + 1..])),
        );
    }
    compile_primary(toks)
}

fn compile_primary(toks: &[AwkTok]) -> AwkExpr {
    if toks.is_empty() {
        return AwkExpr::Str(String::new());
    }
    if matches!(toks.first(), Some(AwkTok::Sym(s)) if s == "(")
        && matching_close(toks, 0, "(", ")") == Some(toks.len() - 1)
    {
        return compile_expr(&toks[1..toks.len() - 1]);
    }
    if matches!(toks.first(), Some(AwkTok::Sym(s)) if s == "$") {
        if matches!(toks.get(1), Some(AwkTok::Sym(s)) if s == "(")
            && matching_close(toks, 1, "(", ")") == Some(toks.len() - 1)
        {
            return AwkExpr::Field(Box::new(compile_expr(&toks[2..toks.len() - 1])));
        }
        if toks.len() == 2 {
            return AwkExpr::Field(Box::new(compile_expr(&toks[1..2])));
        }
    }
    if toks.len() >= 3 {
        if let AwkTok::Ident(name) = &toks[0] {
            if matches!(toks.get(1), Some(AwkTok::Sym(s)) if s == "(")
                && matches!(toks.last(), Some(AwkTok::Sym(s)) if s == ")")
                && matching_close(toks, 1, "(", ")") == Some(toks.len() - 1)
            {
                return compile_call(name, &toks[2..toks.len() - 1]);
            }
            if matches!(toks.get(1), Some(AwkTok::Sym(s)) if s == "[")
                && matches!(toks.last(), Some(AwkTok::Sym(s)) if s == "]")
                && matching_close(toks, 1, "[", "]") == Some(toks.len() - 1)
            {
                return AwkExpr::Index {
                    name: name.clone(),
                    key: Box::new(compile_expr(&toks[2..toks.len() - 1])),
                };
            }
        }
    }
    if toks.len() == 1 {
        return compile_atom(&toks[0]);
    }
    let parts = compile_parts(toks);
    match parts.len() {
        0 => AwkExpr::Str(String::new()),
        1 => parts.into_iter().next().unwrap_or(AwkExpr::Str(String::new())),
        _ => AwkExpr::Concat(parts),
    }
}

fn compile_bin(lhs: &[AwkTok], rhs: &[AwkTok], make: impl FnOnce(Box<AwkExpr>, Box<AwkExpr>) -> AwkExpr) -> AwkExpr {
    make(Box::new(compile_expr(lhs)), Box::new(compile_expr(rhs)))
}

fn compile_expr(toks: &[AwkTok]) -> AwkExpr {
    if toks.is_empty() {
        return AwkExpr::Str(String::new());
    }
    if let Some(pos) = find_top_sym(toks, "||") {
        return compile_bin(&toks[..pos], &toks[pos + 1..], AwkExpr::Or);
    }
    if let Some(pos) = find_top_sym(toks, "&&") {
        return compile_bin(&toks[..pos], &toks[pos + 1..], AwkExpr::And);
    }
    for (sym, neg) in [("!~", true), ("~", false)] {
        if let Some(pos) = find_top_sym(toks, sym) {
            let lhs = Box::new(compile_expr(&toks[..pos]));
            let pat = if let Some(AwkTok::Regex(r)) = toks.get(pos + 1) {
                Box::new(AwkExpr::Regex(Box::new(compile_re(r))))
            } else {
                Box::new(compile_expr(&toks[pos + 1..]))
            };
            return AwkExpr::Match { lhs, pat, neg };
        }
    }
    let cmps = [("==", CmpOp::Eq), ("!=", CmpOp::Ne), ("<=", CmpOp::Le), (">=", CmpOp::Ge), ("<", CmpOp::Lt), (">", CmpOp::Gt)];
    for (sym, op) in cmps {
        if let Some(pos) = find_top_sym(toks, sym) {
            return AwkExpr::Cmp {
                op,
                lhs: Box::new(compile_expr(&toks[..pos])),
                rhs: Box::new(compile_expr(&toks[pos + 1..])),
            };
        }
    }
    let parts = split_concat_exprs(toks);
    if parts.len() > 1 {
        return AwkExpr::Concat(parts.into_iter().map(|(a, b)| compile_arith(&toks[a..b])).collect());
    }
    compile_arith(toks)
}

fn compile_groups(groups: Vec<Vec<AwkTok>>) -> Vec<AwkExpr> {
    groups.into_iter().map(|g| compile_expr(&g)).collect()
}

fn compile_opt(toks: Option<Vec<AwkTok>>) -> Option<AwkExpr> {
    toks.map(|t| compile_expr(&t))
}

fn parse_awk_program(src: &str) -> Result<Vec<AwkRule>, String> {
    let toks = tokenize_awk(src)?;
    let mut rules = Vec::new();
    let mut i = 0;

    while i < toks.len() {
        while matches!(toks.get(i), Some(AwkTok::Sym(s)) if s == ";")
            || matches!(toks.get(i), Some(AwkTok::Newline))
        {
            i += 1;
        }
        if i >= toks.len() {
            break;
        }

        let pat = if matches!(toks.get(i), Some(AwkTok::Ident(id)) if id == "BEGIN") {
            i += 1;
            while matches!(toks.get(i), Some(AwkTok::Newline)) {
                i += 1;
            }
            AwkPat::Begin
        } else if matches!(toks.get(i), Some(AwkTok::Ident(id)) if id == "END") {
            i += 1;
            while matches!(toks.get(i), Some(AwkTok::Newline)) {
                i += 1;
            }
            AwkPat::End
        } else if matches!(toks.get(i), Some(AwkTok::Sym(s)) if s == "{") {
            AwkPat::Always
        } else {
            let mut pat_toks = Vec::new();
            while i < toks.len() && !matches!(&toks[i], AwkTok::Sym(s) if s == "{") {
                if matches!(&toks[i], AwkTok::Sym(s) if s == ";") || matches!(&toks[i], AwkTok::Newline) {
                    break;
                }
                pat_toks.push(toks[i].clone());
                i += 1;
            }
            if pat_toks.len() == 1 {
                if let AwkTok::Regex(r) = &pat_toks[0] {
                    let rm = RegexMatcherBuilder::new()
                        .build(r)
                        .map_err(|e| format!("awk: invalid regex /{r}/: {e}"))?;
                    AwkPat::Regex(rm)
                } else {
                    AwkPat::Expr(compile_expr(&pat_toks))
                }
            } else {
                AwkPat::Expr(compile_expr(&pat_toks))
            }
        };

        if matches!(toks.get(i), Some(AwkTok::Sym(s)) if s == "{") {
            let end = matching_close(&toks, i, "{", "}").ok_or("awk: unmatched '{'")?;
            let body = parse_awk_stmts(&toks[i + 1..end])?;
            rules.push(AwkRule { pat, body });
            i = end + 1;
        } else {
            rules.push(AwkRule {
                pat,
                body: vec![AwkStmt::Print(Vec::new())],
            });
            if matches!(toks.get(i), Some(AwkTok::Sym(s)) if s == ";")
                || matches!(toks.get(i), Some(AwkTok::Newline))
            {
                i += 1;
            }
        }
    }
    Ok(rules)
}

fn parse_awk_stmts(toks: &[AwkTok]) -> Result<Vec<AwkStmt>, String> {
    let mut stmts = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        while matches!(toks.get(i), Some(AwkTok::Sym(s)) if s == ";")
            || matches!(toks.get(i), Some(AwkTok::Newline))
        {
            i += 1;
        }
        if i >= toks.len() {
            break;
        }
        let (stmt, next_i) = parse_one_awk_stmt(toks, i)?;
        stmts.push(stmt);
        i = next_i;
    }
    Ok(stmts)
}

fn parse_one_awk_stmt(toks: &[AwkTok], i: usize) -> Result<(AwkStmt, usize), String> {
    if matches!(&toks[i], AwkTok::Ident(id) if id == "if") {
        if !matches!(toks.get(i + 1), Some(AwkTok::Sym(s)) if s == "(") {
            return Err("awk: expected '(' after if".into());
        }
        let c_end = matching_close(toks, i + 1, "(", ")").ok_or("awk: unmatched '(' in if")?;
        let cond = compile_expr(&strip_awk_newlines(&toks[i + 2..c_end]));
        let (then_b, mut after) = parse_single_or_block(toks, c_end + 1)?;
        let mut lookahead = after;
        while matches!(toks.get(lookahead), Some(AwkTok::Sym(s)) if s == ";")
            || matches!(toks.get(lookahead), Some(AwkTok::Newline))
        {
            lookahead += 1;
        }
        let mut else_b = Vec::new();
        if matches!(toks.get(lookahead), Some(AwkTok::Ident(id)) if id == "else") {
            let (eb, e_after) = parse_single_or_block(toks, lookahead + 1)?;
            else_b = eb;
            after = e_after;
        }
        return Ok((AwkStmt::If { cond, then_b, else_b }, after));
    }

    if matches!(&toks[i], AwkTok::Ident(id) if id == "while") {
        if !matches!(toks.get(i + 1), Some(AwkTok::Sym(s)) if s == "(") {
            return Err("awk: expected '(' after while".into());
        }
        let c_end = matching_close(toks, i + 1, "(", ")").ok_or("awk: unmatched '(' in while")?;
        let cond = compile_expr(&strip_awk_newlines(&toks[i + 2..c_end]));
        let (body, after) = parse_single_or_block(toks, c_end + 1)?;
        return Ok((AwkStmt::While { cond, body }, after));
    }

    if matches!(&toks[i], AwkTok::Ident(id) if id == "for") {
        if !matches!(toks.get(i + 1), Some(AwkTok::Sym(s)) if s == "(") {
            return Err("awk: expected '(' after for".into());
        }
        let c_end = matching_close(toks, i + 1, "(", ")").ok_or("awk: unmatched '(' in for")?;
        let header = strip_awk_newlines(&toks[i + 2..c_end]);
        let (body, after) = parse_single_or_block(toks, c_end + 1)?;
        if header.len() == 3 {
            if let (AwkTok::Ident(v), AwkTok::Ident(kw), AwkTok::Ident(arr)) = (&header[0], &header[1], &header[2]) {
                if kw == "in" {
                    return Ok((
                        AwkStmt::ForIn { var: v.clone(), arr: arr.clone(), body },
                        after,
                    ));
                }
            }
        }
        let parts = split_top_semicolons(&header);
        if parts.len() != 3 {
            return Err("awk: malformed for(...) header".into());
        }
        let init = if parts[0].is_empty() {
            None
        } else {
            Some(Box::new(parse_awk_simple(&parts[0])?))
        };
        let cond = if parts[1].is_empty() { None } else { Some(compile_expr(&parts[1])) };
        let step = if parts[2].is_empty() {
            None
        } else {
            Some(Box::new(parse_awk_simple(&parts[2])?))
        };
        return Ok((AwkStmt::ForC { init, cond, step, body }, after));
    }

    let mut end = i;
    let mut paren = 0i32;
    let mut brack = 0i32;
    while end < toks.len() {
        match &toks[end] {
            AwkTok::Sym(s) if s == "(" => paren += 1,
            AwkTok::Sym(s) if s == ")" => paren -= 1,
            AwkTok::Sym(s) if s == "[" => brack += 1,
            AwkTok::Sym(s) if s == "]" => brack -= 1,
            AwkTok::Sym(s) if (s == ";" || s == "}") && paren <= 0 && brack <= 0 => break,
            AwkTok::Newline if paren <= 0 && brack <= 0 => {
                let cont = end > i
                    && matches!(
                        toks.get(end - 1),
                        Some(AwkTok::Sym(s)) if matches!(s.as_str(), "," | "&&" | "||")
                    );
                if !cont {
                    break;
                }
            }
            _ => {}
        }
        end += 1;
    }
    if end == i {
        return Ok((AwkStmt::ExprStmt(AwkExpr::Str(String::new())), (end + 1).min(toks.len())));
    }
    let clean_stmt_toks = strip_awk_newlines(&toks[i..end]);
    let stmt = if clean_stmt_toks.is_empty() {
        AwkStmt::ExprStmt(AwkExpr::Str(String::new()))
    } else {
        parse_awk_simple(&clean_stmt_toks)?
    };
    let next_i = if matches!(toks.get(end), Some(AwkTok::Sym(s)) if s == ";")
        || matches!(toks.get(end), Some(AwkTok::Newline))
    {
        end + 1
    } else {
        end
    };
    Ok((stmt, next_i))
}

fn parse_single_or_block(toks: &[AwkTok], mut idx: usize) -> Result<(Vec<AwkStmt>, usize), String> {
    while matches!(toks.get(idx), Some(AwkTok::Newline)) {
        idx += 1;
    }
    if matches!(toks.get(idx), Some(AwkTok::Sym(s)) if s == "{") {
        let end = matching_close(toks, idx, "{", "}").ok_or("awk: unmatched '{'")?;
        Ok((parse_awk_stmts(&toks[idx + 1..end])?, end + 1))
    } else if idx < toks.len() {
        let (stmt, next_i) = parse_one_awk_stmt(toks, idx)?;
        Ok((vec![stmt], next_i))
    } else {
        Ok((Vec::new(), idx))
    }
}

fn parse_awk_simple(toks: &[AwkTok]) -> Result<AwkStmt, String> {
    match &toks[0] {
        AwkTok::Ident(id) if id == "break" => Ok(AwkStmt::Break),
        AwkTok::Ident(id) if id == "continue" => Ok(AwkStmt::Continue),
        AwkTok::Ident(id) if id == "next" => Ok(AwkStmt::Next),
        AwkTok::Ident(id) if id == "delete" => {
            let Some(AwkTok::Ident(arr)) = toks.get(1) else {
                return Err("awk: delete requires an array or element".into());
            };
            let idx_opt = if matches!(toks.get(2), Some(AwkTok::Sym(s)) if s == "[") {
                let end = matching_close(toks, 2, "[", "]").ok_or("awk: unmatched '[' in delete")?;
                Some(toks[3..end].to_vec())
            } else {
                None
            };
            Ok(AwkStmt::Delete { arr: arr.clone(), idx: compile_opt(idx_opt) })
        }
        AwkTok::Sym(op) if (op == "++" || op == "--") && toks.len() >= 2 => {
            if let AwkTok::Ident(name) = &toks[1] {
                let idx_opt = if matches!(toks.get(2), Some(AwkTok::Sym(s)) if s == "[") {
                    matching_close(toks, 2, "[", "]").map(|end| toks[3..end].to_vec())
                } else {
                    None
                };
                return Ok(AwkStmt::Inc {
                    name: name.clone(),
                    idx: compile_opt(idx_opt),
                    delta: if op == "++" { 1.0 } else { -1.0 },
                });
            }
            if let AwkTok::Field(inner) = &toks[1] {
                return Ok(AwkStmt::AssignField {
                    idx: compile_expr(std::slice::from_ref(inner.as_ref())),
                    op: if op == "++" { AssignOp::Add } else { AssignOp::Sub },
                    rhs: AwkExpr::Num(1.0),
                });
            }
            Ok(AwkStmt::ExprStmt(compile_expr(toks)))
        }
        AwkTok::Ident(id) if id == "exit" => {
            let expr = if toks.len() > 1 { Some(compile_expr(&toks[1..])) } else { None };
            Ok(AwkStmt::Exit(expr))
        }
        AwkTok::Ident(id) if id == "print" => {
            let arg_toks = &toks[1..];
            let exprs = if arg_toks.is_empty() {
                Vec::new()
            } else {
                compile_groups(split_top_commas(arg_toks))
            };
            Ok(AwkStmt::Print(exprs))
        }
        AwkTok::Ident(id) if id == "printf" => {
            let arg_toks = &toks[1..];
            let trimmed = if matches!(arg_toks.first(), Some(AwkTok::Sym(s)) if s == "(")
                && matching_close(arg_toks, 0, "(", ")") == Some(arg_toks.len() - 1)
            {
                &arg_toks[1..arg_toks.len() - 1]
            } else {
                arg_toks
            };
            Ok(AwkStmt::Printf(compile_groups(split_top_commas(trimmed))))
        }
        AwkTok::Field(inner) => {
            if let Some(AwkTok::Sym(op)) = toks.get(1) {
                if op == "++" || op == "--" {
                    return Ok(AwkStmt::AssignField {
                        idx: compile_expr(std::slice::from_ref(inner.as_ref())),
                        op: if op == "++" { AssignOp::Add } else { AssignOp::Sub },
                        rhs: AwkExpr::Num(1.0),
                    });
                }
                if matches!(op.as_str(), "=" | "+=" | "-=" | "*=" | "/=") {
                    return Ok(AwkStmt::AssignField {
                        idx: compile_expr(std::slice::from_ref(inner.as_ref())),
                        op: assign_op_from(op),
                        rhs: compile_expr(&toks[2..]),
                    });
                }
            }
            Ok(AwkStmt::ExprStmt(compile_expr(toks)))
        }
        AwkTok::Sym(s) if s == "$" && matches!(toks.get(1), Some(AwkTok::Sym(p)) if p == "(") => {
            let end = matching_close(toks, 1, "(", ")").ok_or("awk: unmatched '(' in $()")?;
            let idx = compile_expr(&toks[2..end]);
            if let Some(AwkTok::Sym(op)) = toks.get(end + 1) {
                if op == "++" || op == "--" {
                    return Ok(AwkStmt::AssignField {
                        idx,
                        op: if op == "++" { AssignOp::Add } else { AssignOp::Sub },
                        rhs: AwkExpr::Num(1.0),
                    });
                }
                if matches!(op.as_str(), "=" | "+=" | "-=" | "*=" | "/=") {
                    return Ok(AwkStmt::AssignField {
                        idx,
                        op: assign_op_from(op),
                        rhs: compile_expr(&toks[end + 2..]),
                    });
                }
            }
            Ok(AwkStmt::ExprStmt(compile_expr(toks)))
        }
        AwkTok::Ident(name) => {
            let (idx_opt, after_lhs) = if matches!(toks.get(1), Some(AwkTok::Sym(s)) if s == "[") {
                let end = matching_close(toks, 1, "[", "]").ok_or("awk: unmatched '['")?;
                (Some(compile_expr(&toks[2..end])), end + 1)
            } else {
                (None, 1)
            };
            if let Some(AwkTok::Sym(op)) = toks.get(after_lhs) {
                if op == "++" || op == "--" {
                    return Ok(AwkStmt::Inc {
                        name: name.clone(),
                        idx: idx_opt,
                        delta: if op == "++" { 1.0 } else { -1.0 },
                    });
                }
                if matches!(op.as_str(), "=" | "+=" | "-=" | "*=" | "/=") {
                    return Ok(AwkStmt::Assign {
                        name: name.clone(),
                        idx: idx_opt,
                        op: assign_op_from(op),
                        rhs: compile_expr(&toks[after_lhs + 1..]),
                    });
                }
            }
            Ok(AwkStmt::ExprStmt(compile_expr(toks)))
        }
        _ => Ok(AwkStmt::ExprStmt(compile_expr(toks))),
    }
}

#[cfg(test)]
fn awk_run_memory(program: &str, input: &str) -> Result<(i32, String), String> {
    let rules = parse_awk_program(program)?;
    let mut vm = AwkVm::new();
    vm.run_begin(&rules);
    let has_non_begin = rules.iter().any(|r| !matches!(r.pat, AwkPat::Begin));
    if !vm.exiting && has_non_begin {
        vm.feed(&rules, input.as_bytes());
    }
    let code = vm.finish(&rules);
    Ok((code, vm.out))
}

pub(crate) fn run_awk_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut vm = AwkVm::new();
    let mut program: Option<String> = None;
    let mut files = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            i += 1;
            continue;
        }
        if !after_dashdash {
            match a.as_str() {
                "-F" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        let _ = stderr.write_line("awk: -F requires a separator");
                        return 2;
                    };
                    vm.set_fs(v.clone());
                }
                "-v" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        if let Some((k, val)) = v.split_once('=') {
                            vm.vars.insert(k.to_string(), AwkVal::Str(val.to_string()));
                        }
                    }
                }
                s if s.starts_with("-F") && s.len() > 2 => {
                    vm.set_fs(s[2..].to_string());
                }
                s if s.starts_with("-v") && s.len() > 2 => {
                    if let Some((k, val)) = s[2..].split_once('=') {
                        vm.vars.insert(k.to_string(), AwkVal::Str(val.to_string()));
                    }
                }
                s if s.starts_with('-') && s.len() > 1 => {
                    let _ = stderr.write_line(&format!("awk: unsupported flag '{s}'"));
                    return 2;
                }
                _ => {
                    if program.is_none() {
                        program = Some(a.clone());
                    } else {
                        files.push(a.clone());
                    }
                }
            }
        } else if program.is_none() {
            program = Some(a.clone());
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    let Some(prog_src) = program else {
        let _ = stderr.write_line("awk: missing program");
        return 2;
    };
    let rules = match parse_awk_program(&prog_src) {
        Ok(r) => r,
        Err(e) => {
            let _ = stderr.write_line(&e);
            return 2;
        }
    };

    vm.run_begin(&rules);
    let has_non_begin = rules.iter().any(|r| !matches!(r.pat, AwkPat::Begin));
    if !vm.exiting && has_non_begin {
        let targets = if files.is_empty() { vec!["-".to_string()] } else { files };
        for f in targets {
            if vm.exiting {
                break;
            }
            let data_arc: Arc<Vec<u8>> = if f == "-" {
                let mut raw = Vec::new();
                if let Err(e) = stdin.clone().pipe_to(&mut raw) {
                    let _ = stderr.write_line(&format!("awk: {f}: {e}"));
                    return 2;
                }
                Arc::new(raw)
            } else {
                let full = match ctx.resolve_path(cwd, &f, PathAccess::Read) {
                    Ok(p) => p,
                    Err(msg) => {
                        let _ = stderr.write_line(&msg);
                        return 1;
                    }
                };
                match workspace_cache::global().read_file_verified(&full) {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = stderr.write_line(&format!("awk: {f}: {e}"));
                        return 2;
                    }
                }
            };
            vm.feed(&rules, &data_arc);
        }
    }

    let code = vm.finish(&rules);
    pipe_bytes(stdout, stderr, vm.out.as_bytes(), b"");
    code
}

fn matching_close(toks: &[AwkTok], open_idx: usize, open_sym: &str, close_sym: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate().skip(open_idx) {
        if let AwkTok::Sym(s) = tok {
            if s == open_sym {
                depth += 1;
            } else if s == close_sym {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
        }
    }
    None
}

fn find_top_sym(toks: &[AwkTok], target: &str) -> Option<usize> {
    let mut paren = 0i32;
    let mut brack = 0i32;
    for (idx, tok) in toks.iter().enumerate() {
        if let AwkTok::Sym(s) = tok {
            match s.as_str() {
                "(" => paren += 1,
                ")" => paren -= 1,
                "[" => brack += 1,
                "]" => brack -= 1,
                other if paren == 0 && brack == 0 && other == target => return Some(idx),
                _ => {}
            }
        }
    }
    None
}

fn expand_awk_sub_repl(repl: &str, matched: &str) -> String {
    let mut out = String::with_capacity(repl.len());
    let mut chars = repl.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&n) = chars.peek() {
                if n == '&' || n == '\\' {
                    out.push(n);
                    chars.next();
                    continue;
                }
            }
            out.push('\\');
        } else if c == '&' {
            out.push_str(matched);
        } else {
            out.push(c);
        }
    }
    out
}

fn find_top_add_sub_rev(toks: &[AwkTok]) -> Option<usize> {
    let mut paren = 0i32;
    let mut brack = 0i32;
    for (idx, tok) in toks.iter().enumerate().rev() {
        if let AwkTok::Sym(s) = tok {
            match s.as_str() {
                ")" => paren += 1,
                "(" => paren -= 1,
                "]" => brack += 1,
                "[" => brack -= 1,
                "+" | "-" if paren == 0 && brack == 0 => {
                    if idx == 0 {
                        continue;
                    }
                    let unary = matches!(
                        toks.get(idx - 1),
                        Some(AwkTok::Sym(prev)) if !matches!(prev.as_str(), ")" | "]")
                    );
                    if !unary {
                        return Some(idx);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn strip_awk_newlines(toks: &[AwkTok]) -> Vec<AwkTok> {
    toks.iter()
        .filter(|t| !matches!(t, AwkTok::Newline))
        .cloned()
        .collect()
}

fn find_top_sym_rev(toks: &[AwkTok], targets: &[&str]) -> Option<usize> {
    let mut paren = 0i32;
    let mut brack = 0i32;
    for (idx, tok) in toks.iter().enumerate().rev() {
        if let AwkTok::Sym(s) = tok {
            match s.as_str() {
                ")" => paren += 1,
                "(" => paren -= 1,
                "]" => brack += 1,
                "[" => brack -= 1,
                other if paren == 0 && brack == 0 && targets.contains(&other) => return Some(idx),
                _ => {}
            }
        }
    }
    None
}

fn split_top_commas(toks: &[AwkTok]) -> Vec<Vec<AwkTok>> {
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut paren = 0i32;
    let mut brack = 0i32;
    for tok in toks {
        if let AwkTok::Sym(s) = tok {
            match s.as_str() {
                "(" => paren += 1,
                ")" => paren -= 1,
                "[" => brack += 1,
                "]" => brack -= 1,
                "," if paren == 0 && brack == 0 => {
                    out.push(std::mem::take(&mut cur));
                    continue;
                }
                _ => {}
            }
        }
        cur.push(tok.clone());
    }
    out.push(cur);
    out
}

fn split_top_semicolons(toks: &[AwkTok]) -> Vec<Vec<AwkTok>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    for tok in toks {
        if let AwkTok::Sym(s) = tok {
            match s.as_str() {
                "(" => paren += 1,
                ")" => paren -= 1,
                "[" => brack += 1,
                "]" => brack -= 1,
                "{" => brace += 1,
                "}" => brace -= 1,
                ";" if paren == 0 && brack == 0 && brace == 0 => {
                    out.push(std::mem::take(&mut cur));
                    continue;
                }
                _ => {}
            }
        }
        cur.push(tok.clone());
    }
    out.push(cur);
    out
}

fn tokenize_awk(src: &str) -> Result<Vec<AwkTok>, String> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut expect_regex = true;

    while i < bytes.len() {
        let ch = src[i..].chars().next().unwrap();
        if ch == '\n' {
            toks.push(AwkTok::Newline);
            i += 1;
            expect_regex = true;
            continue;
        }
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if ch == '#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if ch == '"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() {
                let c = src[i..].chars().next().unwrap();
                i += c.len_utf8();
                if c == '"' {
                    break;
                } else if c == '\\' && i < bytes.len() {
                    let n = src[i..].chars().next().unwrap();
                    i += n.len_utf8();
                    match n {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        '\\' => {
                            // Preserve \\ so subsequent chars aren't treated as escaped, and avoid double-unescaping
                            s.push('\\');
                        }
                        other => s.push(other),
                    }
                } else {
                    s.push(c);
                }
            }
            toks.push(AwkTok::Str(s));
            expect_regex = false;
            continue;
        }
        if ch == '/' && expect_regex {
            i += 1;
            let mut r = String::new();
            while i < bytes.len() {
                let c = src[i..].chars().next().unwrap();
                i += c.len_utf8();
                if c == '/' {
                    break;
                } else if c == '\\' && i < bytes.len() {
                    let n = src[i..].chars().next().unwrap();
                    i += n.len_utf8();
                    if n != '/' {
                        r.push('\\');
                    }
                    r.push(n);
                } else {
                    r.push(c);
                }
            }
            toks.push(AwkTok::Regex(r));
            expect_regex = false;
            continue;
        }
        if ch == '$' {
            i += 1;
            if i < bytes.len() && bytes[i].is_ascii_digit() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let n: f64 = src[start..i].parse().unwrap_or(0.0);
                toks.push(AwkTok::Field(Box::new(AwkTok::Num(n))));
            } else if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                toks.push(AwkTok::Field(Box::new(AwkTok::Ident(src[start..i].to_string()))));
            } else {
                toks.push(AwkTok::Sym("$".to_string()));
            }
            expect_regex = false;
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let n: f64 = src[start..i].parse().unwrap_or(0.0);
            toks.push(AwkTok::Num(n));
            expect_regex = false;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let id = src[start..i].to_string();
            expect_regex = matches!(id.as_str(), "print" | "printf" | "return" | "in");
            toks.push(AwkTok::Ident(id));
            continue;
        }

        if ch == '^' {
            toks.push(AwkTok::Sym("^".to_string()));
            i += 1;
            expect_regex = true;
            continue;
        }

        let two = src.get(i..i + 2).unwrap_or("");
        if matches!(two, "==" | "!=" | "<=" | ">=" | "&&" | "||" | "++" | "--" | "+=" | "-=" | "*=" | "/=" | "!~") {
            toks.push(AwkTok::Sym(two.to_string()));
            i += 2;
            expect_regex = !matches!(two, "++" | "--");
            continue;
        }

        let sym = ch.to_string();
        i += ch.len_utf8();
        expect_regex = !matches!(sym.as_str(), ")" | "]");
        toks.push(AwkTok::Sym(sym));
    }
    Ok(toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printf_formatting_reuse_and_no_arg_unescaping() {
        let out = format_printf(
            "%-5s %03d %x\\n",
            &["hi".into(), "7".into(), "255".into()],
        );
        assert_eq!(out, "hi    007 ff\n");

        let reused = format_printf("%s,", &["a".into(), "b".into(), "c".into()]);
        assert_eq!(reused, "a,b,c,");

        // In awk printf (unescape_fmt = false), %s values must never be escape-decoded.
        let awk_out = format_printf_inner("%s\n", &[r"a\nb".into()], false);
        assert_eq!(awk_out, "a\\nb\n");
    }

    #[test]
    fn fold_wraps_spaces_and_multibyte_utf8() {
        let mut out = String::new();
        wrap_fold_line("hello world again", 10, true, false, &mut out);
        assert_eq!(out, "hello \nworld \nagain\n");

        let mut utf = String::new();
        wrap_fold_line("αβγδεζ", 3, false, false, &mut utf);
        assert_eq!(utf, "αβγ\nδεζ\n");
    }

    fn awk_mem(prog: &str, input: &str) -> (i32, String) {
        awk_run_memory(prog, input).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn awk_aggregates_fields_for_and_numeric_counters() {
        let input = "\
ts=1 status=500 ip=10.0.0.2 path=/checkout
ts=2 status=200 ip=10.0.0.1 path=/health
ts=3 ip=10.0.0.1 status=500 path=/orders
ts=4 path=/checkout status=500 ip=10.0.0.2
";
        let prog = r#"/status=500/ { t++; for (i=1; i<=NF; i++) { if ($i ~ /^ip=/) ips[substr($i,4)]++; else if ($i ~ /^path=/) paths[substr($i,6)]++ } } END { print "total:", t; for (k in ips) print "ip", k, ips[k]; for (k in paths) print "path", k, paths[k] }"#;
        let (code, out) = awk_mem(prog, input);
        assert_eq!(code, 0);
        assert_eq!(
            out.lines().collect::<Vec<_>>(),
            vec![
                "total: 3",
                "ip 10.0.0.1 1",
                "ip 10.0.0.2 2",
                "path /checkout 2",
                "path /orders 1",
            ]
        );

        let (wcode, wout) = awk_mem(
            "BEGIN { i=0; while (i<5) { i++; if (i==2) continue; if (i==4) break; s+=i } print s }",
            "",
        );
        assert_eq!(wcode, 0);
        assert_eq!(wout, "4\n");
    }

    #[test]
    fn awk_end_nr_exit_delete_field_gsub_and_arith() {
        let (code, out) = awk_mem(
            "{ c[$1] += $2 } END { delete c[\"a\"]; for (k in c) print k, c[k] }",
            "a 1\nb 2\n",
        );
        assert_eq!(code, 0);
        assert_eq!(out, "b 2\n");

        let (ncode, nout) = awk_mem("END { print NR }", "same\nextra\n");
        assert_eq!(ncode, 0);
        assert_eq!(nout, "2\n");

        let (ecode, eout) = awk_mem(r#"BEGIN { exit 3 } END { print "end_ran" }"#, "");
        assert_eq!(ecode, 3);
        assert_eq!(eout, "end_ran\n");

        let (fcode, fout) = awk_mem(r#"{ $1 = "X"; gsub(/bar/, "[&]"); print $0 }"#, "foo bar\n");
        assert_eq!(fcode, 0);
        assert_eq!(fout, "X [bar]\n");

        let (acode, aout) = awk_mem("BEGIN { print 8/4/2; print 1-2-3; print (1+2)*3; print \"a\" \"b\" }", "");
        assert_eq!(acode, 0);
        assert_eq!(aout, "1\n-4\n9\nab\n");
    }

    #[test]
    fn awk_lazy_record_next_match_and_split() {
        let (code, out) = awk_mem("/nope/ { c++ } END { print $0; print NR }", "hello\nworld\n");
        assert_eq!(code, 0);
        assert_eq!(out, "world\n2\n");

        let (ncode, nout) = awk_mem("{ if (NR==1) next; print }", "a\nb\n");
        assert_eq!(ncode, 0);
        assert_eq!(nout, "b\n");

        let (mcode, mout) = awk_mem(
            r#"BEGIN { print match("abc", /b/); print RSTART; print RLENGTH; print index("αβ", "β"); print int(-3.9); print length("αβ") }"#,
            "",
        );
        assert_eq!(mcode, 0);
        assert_eq!(mout, "2\n2\n1\n2\n-3\n2\n");

        let (scode, sout) = awk_mem(
            r#"BEGIN { n = split("a:b:c", a, ":"); print n; for (k in a) print k, a[k] }"#,
            "",
        );
        assert_eq!(scode, 0);
        assert_eq!(sout, "3\n1 a\n2 b\n3 c\n");
    }

    #[test]
    fn awk_sixty_k_log_analytics_is_correct_and_fast() {
        let mut big = String::with_capacity(60_000 * 48);
        let mut expect_c = 0usize;
        let mut expect_ip0 = 0usize;
        let mut expect_path0 = 0usize;
        for i in 0..60_000 {
            let status = if i % 17 == 0 { 500 } else { 200 };
            let n = i % 50;
            big.push_str(&format!("ip=10.0.0.{n} status={status} path=/p{n}\n"));
            if status == 500 {
                expect_c += 1;
                if n == 0 {
                    expect_ip0 += 1;
                    expect_path0 += 1;
                }
            }
        }
        let prog = r#"/status=500/ { c++; ip[$1]++; path[$3]++ } END { print c; print ip["ip=10.0.0.0"]; print path["path=/p0"] }"#;
        let started = std::time::Instant::now();
        let (code, out) = awk_mem(prog, &big);
        let elapsed = started.elapsed();
        assert_eq!(code, 0, "{out}");
        assert_eq!(
            out,
            format!("{expect_c}\n{expect_ip0}\n{expect_path0}\n"),
            "elapsed {elapsed:?}"
        );
        assert!(
            elapsed.as_millis() < 2500,
            "awk 60000-line aggregation took {elapsed:?}"
        );
    }

    #[test]
    fn xargs_split_fast_path_matches_quoted_items() {
        assert_eq!(
            split_xargs_items(b"a b\tc", false, false),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
        assert_eq!(
            split_xargs_items(b"a 'b c' d", false, false),
            vec!["a".to_string(), "b c".to_string(), "d".to_string()]
        );
        assert_eq!(
            split_xargs_items(br#"a\ b c"#, false, false),
            vec!["a b".to_string(), "c".to_string()]
        );
    }

    fn awk_mem_v(prog: &str, input: &str, vars: &[(&str, &str)]) -> (i32, String) {
        let rules = parse_awk_program(prog).unwrap_or_else(|e| panic!("{e}"));
        let mut vm = AwkVm::new();
        for (k, v) in vars {
            vm.vars.insert((*k).to_string(), AwkVal::Str((*v).to_string()));
        }
        vm.run_begin(&rules);
        let has_non_begin = rules.iter().any(|r| !matches!(r.pat, AwkPat::Begin));
        if !vm.exiting && has_non_begin {
            vm.feed(&rules, input.as_bytes());
        }
        (vm.finish(&rules), vm.out)
    }

    #[test]
    fn awk_invariant8_regex_nf_exit_pow_and_concat() {
        let (c_hit, o_hit) = awk_mem("{ $1 = 1 } /1/ { print 1 }", "xy\n");
        assert_eq!((c_hit, o_hit.as_str()), (0, "1\n"));
        let (c_miss, o_miss) = awk_mem("{ $1 = 2 } /1/ { print 1 }", "1x\n");
        assert_eq!((c_miss, o_miss.as_str()), (0, ""));
        let (c_sub, o_sub) = awk_mem("{ sub(/xy/, \"1\") } /1/ { print 1 }", "xy\n");
        assert_eq!((c_sub, o_sub.as_str()), (0, "1\n"));
        let (c_gsub, o_gsub) = awk_mem("{ gsub(/1/, \"z\") } /1/ { print 1 }", "1x\n");
        assert_eq!((c_gsub, o_gsub.as_str()), (0, ""));

        let (c_nf, o_nf) = awk_mem("{ NF=2; print NF; print $0; print $3 }", "a b c\n");
        assert_eq!((c_nf, o_nf.as_str()), (0, "2\na b\n\n"));
        let (c_dec, o_dec) = awk_mem("{ NF--; print NF; print $0 }", "a b c\n");
        assert_eq!((c_dec, o_dec.as_str()), (0, "2\na b\n"));
        let (c_inc, o_inc) = awk_mem("{ NF++; print NF; print $0 }", "a b c\n");
        assert_eq!((c_inc, o_inc.as_str()), (0, "4\na b c \n"));

        assert_eq!(awk_mem("BEGIN { exit 3 } END { exit }", "").0, 3);
        assert_eq!(awk_mem("BEGIN { exit 3 } END { exit 7 }", "").0, 7);
        assert_eq!(awk_mem("END { exit }", "x\n").0, 0);

        let (c_pow, o_pow) = awk_mem("BEGIN { print -2^2; print 2^3; print 2^3^2 }", "");
        assert_eq!((c_pow, o_pow.as_str()), (0, "-4\n8\n512\n"));

        let (c_cat, o_cat) = awk_mem_v(
            r#"BEGIN { print s 1 + 2; print "a" "b"; print 1-2-3; print 8/4/2; print (1+2)*3 }"#,
            "",
            &[("s", "abc")],
        );
        assert_eq!((c_cat, o_cat.as_str()), (0, "abc3\nab\n-4\n1\n9\n"));
    }
}
