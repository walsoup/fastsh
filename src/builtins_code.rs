use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use deno_task_shell::{ExecuteResult, ShellCommand, ShellCommandContext, ShellPipeReader, ShellPipeWriter};
use futures::future::LocalBoxFuture;
use futures::FutureExt;
use grep_matcher::Matcher;
use grep_regex::RegexMatcherBuilder;
use ignore::WalkBuilder;
use serde_json::{Map, Number, Value};

use crate::shell::{arg_strings, format_path_display, check_path_within_root_access, ExecCtx, PathAccess};
use crate::workspace_cache;

const MAX_JQ_DEPTH: usize = 128;
const MAX_OUTLINE_FILE_BYTES: u64 = 2 * 1024 * 1024;

// ============================================================================
// Built-in: `jq` (pure Rust on serde_json)
// ============================================================================

pub struct JqCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for JqCommand {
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
                run_jq_sync(&args, &cwd, &ctx, stdin, &mut stdout, &mut stderr)
            })
            .await
            .unwrap_or(2);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn run_jq_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
    stdin: ShellPipeReader,
    stdout: &mut ShellPipeWriter,
    stderr: &mut ShellPipeWriter,
) -> i32 {
    let mut raw_out = false;
    let mut compact = false;
    let mut slurp = false;
    let mut exit_status = false;
    let mut expr: Option<String> = None;
    let mut files = Vec::new();
    let mut after_dashdash = false;

    for a in args {
        if !after_dashdash && a == "--" {
            after_dashdash = true;
            continue;
        }
        if !after_dashdash && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "--raw-output" => raw_out = true,
                "--compact-output" => compact = true,
                "--slurp" => slurp = true,
                "--exit-status" => exit_status = true,
                "-M" | "--monochrome-output" | "-S" | "--sort-keys" => {}
                s if !s.starts_with("--") => {
                    for ch in s[1..].chars() {
                        match ch {
                            'r' => raw_out = true,
                            'c' => compact = true,
                            's' => slurp = true,
                            'e' => exit_status = true,
                            'M' | 'S' => {}
                            other => {
                                let _ = stderr.write_line(&format!("jq: unsupported flag '-{other}'"));
                                return 2;
                            }
                        }
                    }
                }
                _ => {
                    let _ = stderr.write_line(&format!("jq: unsupported flag '{a}'"));
                    return 2;
                }
            }
        } else if expr.is_none() {
            expr = Some(a.clone());
        } else {
            files.push(a.clone());
        }
    }

    let expr_str = expr.unwrap_or_else(|| ".".to_string());
    let ast = match parse_jq_expr(&expr_str) {
        Ok(a) => a,
        Err(e) => {
            let _ = stderr.write_line(&e);
            return 3;
        }
    };

    let targets = if files.is_empty() {
        vec!["-".to_string()]
    } else {
        files
    };

    let mut inputs: Vec<Value> = Vec::new();
    for t in targets {
        let raw_bytes = if t == "-" {
            let mut b = Vec::new();
            if let Err(e) = stdin.clone().pipe_to(&mut b) {
                let _ = stderr.write_line(&format!("jq: {e}"));
                return 2;
            }
            b
        } else {
            let full = match ctx.resolve_path(cwd, &t, PathAccess::Read) {
                Ok(p) => p,
                Err(msg) => {
                    let _ = stderr.write_line(&msg);
                    return 1;
                }
            };
            match workspace_cache::global().read_file_verified(&full) {
                Ok(b) => (*b).clone(),
                Err(e) => {
                    let _ = stderr.write_line(&format!("jq: {t}: {e}"));
                    return 2;
                }
            }
        };
        let raw_text = String::from_utf8_lossy(&raw_bytes);
        let text = raw_text.strip_prefix('\u{feff}').unwrap_or(&raw_text);
        let de = serde_json::Deserializer::from_str(text).into_iter::<Value>();
        for item in de {
            match item {
                Ok(v) => inputs.push(v),
                Err(e) => {
                    let _ = stderr.write_line(&format!("jq: JSON parse error: {e}"));
                    return 4;
                }
            }
        }
    }

    let roots = if slurp { vec![Value::Array(inputs)] } else { inputs };
    let mut results = Vec::new();
    for root in roots {
        match eval_jq(&ast, &root) {
            Ok(mut vals) => results.append(&mut vals),
            Err(e) => {
                let _ = stderr.write_line(&e);
                return 5;
            }
        }
    }

    let mut out = String::new();
    let mut last_truthy = false;
    for v in &results {
        last_truthy = !matches!(v, Value::Null | Value::Bool(false));
        if raw_out {
            if let Value::String(s) = v {
                out.push_str(s);
                out.push('\n');
                continue;
            }
        }
        let s = if compact {
            serde_json::to_string(v).unwrap_or_default()
        } else {
            serde_json::to_string_pretty(v).unwrap_or_default()
        };
        out.push_str(&s);
        out.push('\n');
    }
    if !out.is_empty() {
        let _ = stdout.write_all(out.as_bytes());
    }
    if exit_status && (!last_truthy || results.is_empty()) {
        1
    } else {
        0
    }
}

#[derive(Clone, Debug)]
enum JqExpr {
    Identity,
    Empty,
    Literal(Value),
    Pipe(Box<JqExpr>, Box<JqExpr>),
    Comma(Box<JqExpr>, Box<JqExpr>),
    Field(String, bool),
    Index(isize, bool),
    Slice(Option<isize>, Option<isize>, bool),
    Iter(bool),
    Builtin(String, Option<Box<JqExpr>>),
    BinOp(String, Box<JqExpr>, Box<JqExpr>),
    ArrayCtor(Option<Box<JqExpr>>),
    ObjCtor(Vec<(JqKey, JqExpr)>),
}

#[derive(Clone, Debug)]
enum JqKey {
    Static(String),
    Dynamic(JqExpr),
}

fn split_top_level(s: &str, sep: char) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut quote = false;
    let mut esc = false;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    for ch in s.chars() {
        if esc {
            cur.push(ch);
            esc = false;
            continue;
        }
        if quote {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
            cur.push(ch);
            continue;
        }
        match ch {
            '"' => quote = true,
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => brack += 1,
            ']' => brack -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            c if c == sep && paren == 0 && brack == 0 && brace == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    if paren != 0 || brack != 0 || brace != 0 {
        return None;
    }
    if parts.is_empty() {
        None
    } else {
        parts.push(cur);
        Some(parts)
    }
}

fn find_top_any_op_rev<'a>(s: &'a str, ops: &[&'static str]) -> Option<(&'a str, &'a str, &'a str)> {
    let bytes = s.as_bytes();
    let mut quote = false;
    let mut esc = false;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    let mut last_match: Option<(usize, &'static str)> = None;

    for (i, ch) in s.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if quote {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
            continue;
        }
        match ch {
            '"' => quote = true,
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => brack += 1,
            ']' => brack -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        if paren != 0 || brack != 0 || brace != 0 {
            continue;
        }
        for &op in ops {
            let ob = op.as_bytes();
            if !bytes[i..].starts_with(ob) {
                continue;
            }
            if op == "-" || op == "+" {
                let before_trimmed = s[..i].trim_end();
                if before_trimmed.is_empty() {
                    continue;
                }
                let prev_byte = bytes.get(i.saturating_sub(1)).copied().unwrap_or(0);
                if (prev_byte == b'e' || prev_byte == b'E')
                    && i >= 2
                    && (bytes[i - 2].is_ascii_digit() || bytes[i - 2] == b'.')
                {
                    continue;
                }
                let Some(last_nonws) = before_trimmed.as_bytes().last().copied() else {
                    continue;
                };
                let is_operand_end = last_nonws.is_ascii_alphanumeric()
                    || matches!(last_nonws, b'_' | b')' | b']' | b'}' | b'"' | b'?' | b'.');
                if !is_operand_end {
                    continue;
                }
            }
            last_match = Some((i, op));
            break;
        }
    }
    last_match.map(|(i, op)| (&s[..i], op, &s[i + op.len()..]))
}

fn find_top_kw_or_op<'a>(s: &'a str, op: &str, right_to_left: bool) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let ob = op.as_bytes();
    let mut quote = false;
    let mut esc = false;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    let is_word = ob[0].is_ascii_alphabetic();
    let mut last_match: Option<usize> = None;

    for (i, ch) in s.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if quote {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
            continue;
        }
        match ch {
            '"' => quote = true,
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => brack += 1,
            ']' => brack -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        if paren == 0 && brack == 0 && brace == 0 && bytes[i..].starts_with(ob) {
            if is_word {
                let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let right_ok = i + ob.len() >= bytes.len()
                    || !(bytes[i + ob.len()].is_ascii_alphanumeric() || bytes[i + ob.len()] == b'_');
                if !(left_ok && right_ok) {
                    continue;
                }
            }
            // Do not split scientific notation exponent (`1e-5`, `1E+3`) or unary `-`/`+`.
            if op == "-" || op == "+" {
                let before_trimmed = s[..i].trim_end();
                if before_trimmed.is_empty() {
                    continue;
                }
                let prev_byte = bytes.get(i.saturating_sub(1)).copied().unwrap_or(0);
                if (prev_byte == b'e' || prev_byte == b'E')
                    && i >= 2
                    && (bytes[i - 2].is_ascii_digit() || bytes[i - 2] == b'.')
                {
                    continue;
                }
                let Some(last_nonws) = before_trimmed.as_bytes().last().copied() else {
                    continue;
                };
                let is_operand_end = last_nonws.is_ascii_alphanumeric()
                    || matches!(last_nonws, b'_' | b')' | b']' | b'}' | b'"' | b'?' | b'.');
                if !is_operand_end {
                    continue;
                }
            }
            if right_to_left {
                last_match = Some(i);
            } else {
                return Some((&s[..i], &s[i + ob.len()..]));
            }
        }
    }
    last_match.map(|i| (&s[..i], &s[i + ob.len()..]))
}

fn parse_jq_expr(raw: &str) -> Result<JqExpr, String> {
    parse_jq_expr_depth(raw, 0)
}

fn parse_jq_expr_depth(raw: &str, depth: usize) -> Result<JqExpr, String> {
    if depth > MAX_JQ_DEPTH {
        return Err("jq: filter nesting exceeds maximum depth".into());
    }
    let s = raw.trim();
    if s.is_empty() {
        return Err("jq: empty filter".into());
    }
    if let Some(parts) = split_top_level(s, '|') {
        let mut iter = parts.into_iter();
        let mut expr = parse_jq_expr_depth(&iter.next().unwrap(), depth + 1)?;
        for p in iter {
            expr = JqExpr::Pipe(
                Box::new(expr),
                Box::new(parse_jq_expr_depth(&p, depth + 1)?),
            );
        }
        return Ok(expr);
    }
    if let Some(parts) = split_top_level(s, ',') {
        let mut iter = parts.into_iter();
        let mut expr = parse_jq_expr_depth(&iter.next().unwrap(), depth + 1)?;
        for p in iter {
            expr = JqExpr::Comma(
                Box::new(expr),
                Box::new(parse_jq_expr_depth(&p, depth + 1)?),
            );
        }
        return Ok(expr);
    }
    for kw in ["or", "and"] {
        if let Some((l, r)) = find_top_kw_or_op(s, kw, true) {
            return Ok(JqExpr::BinOp(
                kw.into(),
                Box::new(parse_jq_expr_depth(l, depth + 1)?),
                Box::new(parse_jq_expr_depth(r, depth + 1)?),
            ));
        }
    }
    for op in ["==", "!=", "<=", ">=", "<", ">"] {
        if let Some((l, r)) = find_top_kw_or_op(s, op, false) {
            if !l.trim().is_empty() && !r.trim().is_empty() {
                return Ok(JqExpr::BinOp(
                    op.into(),
                    Box::new(parse_jq_expr_depth(l, depth + 1)?),
                    Box::new(parse_jq_expr_depth(r, depth + 1)?),
                ));
            }
        }
    }
    if let Some((l, op, r)) = find_top_any_op_rev(s, &["+", "-"]) {
        if !l.trim().is_empty() && !r.trim().is_empty() {
            return Ok(JqExpr::BinOp(
                op.into(),
                Box::new(parse_jq_expr_depth(l, depth + 1)?),
                Box::new(parse_jq_expr_depth(r, depth + 1)?),
            ));
        }
    }
    if let Some((l, op, r)) = find_top_any_op_rev(s, &["*", "/", "%"]) {
        if !l.trim().is_empty() && !r.trim().is_empty() {
            return Ok(JqExpr::BinOp(
                op.into(),
                Box::new(parse_jq_expr_depth(l, depth + 1)?),
                Box::new(parse_jq_expr_depth(r, depth + 1)?),
            ));
        }
    }
    if let Some(rest) = s.strip_prefix('-') {
        let rest_t = rest.trim();
        if !rest_t.is_empty() && s.parse::<f64>().is_err() {
            return Ok(JqExpr::BinOp(
                "-".into(),
                Box::new(JqExpr::Literal(Value::Number(Number::from(0)))),
                Box::new(parse_jq_expr_depth(rest_t, depth + 1)?),
            ));
        }
    }

    if s.starts_with('(') && s.ends_with(')') && find_matching_delim(s, '(', ')') == Some(s.len() - 1) {
        return parse_jq_expr_depth(&s[1..s.len() - 1], depth + 1);
    }

    if s.starts_with('[') && s.ends_with(']') && find_matching_delim(s, '[', ']') == Some(s.len() - 1) {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(JqExpr::ArrayCtor(None));
        }
        return Ok(JqExpr::ArrayCtor(Some(Box::new(parse_jq_expr_depth(inner, depth + 1)?))));
    }

    if s.starts_with('{') && s.ends_with('}') && find_matching_delim(s, '{', '}') == Some(s.len() - 1) {
        let inner = s[1..s.len() - 1].trim();
        let mut entries = Vec::new();
        if !inner.is_empty() {
            let parts = split_top_level(inner, ',').unwrap_or_else(|| vec![inner.to_string()]);
            for part in parts {
                let p = part.trim();
                if let Some((k_raw, v_raw)) = find_top_kw_or_op(p, ":", false) {
                    let kt = k_raw.trim();
                    let key = if kt.starts_with('(') && kt.ends_with(')') {
                        JqKey::Dynamic(parse_jq_expr_depth(&kt[1..kt.len() - 1], depth + 1)?)
                    } else {
                        JqKey::Static(kt.trim_matches('"').to_string())
                    };
                    entries.push((key, parse_jq_expr_depth(v_raw, depth + 1)?));
                } else {
                    let name = p.trim_matches('"').to_string();
                    entries.push((JqKey::Static(name.clone()), JqExpr::Field(name, false)));
                }
            }
        }
        return Ok(JqExpr::ObjCtor(entries));
    }

    // Literals
    if s == "null" {
        return Ok(JqExpr::Literal(Value::Null));
    }
    if s == "true" {
        return Ok(JqExpr::Literal(Value::Bool(true)));
    }
    if s == "false" {
        return Ok(JqExpr::Literal(Value::Bool(false)));
    }
    if s.starts_with('"') && s.ends_with('"') {
        if let Ok(v) = serde_json::from_str::<Value>(s) {
            return Ok(JqExpr::Literal(v));
        }
    }
    if let Ok(n) = s.parse::<i64>() {
        return Ok(JqExpr::Literal(Value::Number(Number::from(n))));
    }
    if let Ok(f) = s.parse::<f64>() {
        if let Some(num) = Number::from_f64(f) {
            return Ok(JqExpr::Literal(Value::Number(num)));
        }
    }

    // Function calls with (...)
    if let Some(open) = s.find('(') {
        if s.ends_with(')') {
            let fname = s[..open].trim();
            if !fname.is_empty() && fname.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                let inner = &s[open + 1..s.len() - 1];
                return Ok(JqExpr::Builtin(
                    fname.to_string(),
                    Some(Box::new(parse_jq_expr_depth(inner, depth + 1)?)),
                ));
            }
        }
    }

    if s == "." {
        return Ok(JqExpr::Identity);
    }
    if s == "empty" {
        return Ok(JqExpr::Empty);
    }
    if matches!(
        s,
        "length"
            | "keys"
            | "keys_unsorted"
            | "values"
            | "type"
            | "reverse"
            | "unique"
            | "add"
            | "min"
            | "max"
            | "flatten"
            | "to_entries"
            | "from_entries"
            | "tonumber"
            | "tostring"
            | "not"
            | "sort"
    ) {
        return Ok(JqExpr::Builtin(s.to_string(), None));
    }

    // Path chain starting with '.' e.g. .foo.bar[0][]?.baz
    if s.starts_with('.') {
        return parse_jq_path_chain(s);
    }

    Err(format!("jq: unsupported filter '{s}'"))
}

fn find_matching_delim(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote = false;
    let mut esc = false;
    for (idx, ch) in s.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if quote {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
            continue;
        }
        if ch == '"' {
            quote = true;
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn parse_jq_path_chain(s: &str) -> Result<JqExpr, String> {
    let bytes = s.as_bytes();
    let mut stages: Vec<JqExpr> = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'.' {
            i += 1;
            if i >= bytes.len() {
                if stages.is_empty() {
                    stages.push(JqExpr::Identity);
                }
                break;
            }
            if bytes[i] == b'[' {
                continue;
            }
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-') {
                i += 1;
            }
            let name = s[start..i].to_string();
            let opt = if i < bytes.len() && bytes[i] == b'?' {
                i += 1;
                true
            } else {
                false
            };
            if name.is_empty() {
                return Err(format!("jq: invalid path '{s}'"));
            }
            stages.push(JqExpr::Field(name, opt));
        } else if bytes[i] == b'[' {
            let rel_end = find_matching_delim(&s[i..], '[', ']').ok_or("jq: unmatched '['")?;
            let inner = s[i + 1..i + rel_end].trim();
            i = i + rel_end + 1;
            let opt = if i < bytes.len() && bytes[i] == b'?' {
                i += 1;
                true
            } else {
                false
            };
            if inner.is_empty() {
                stages.push(JqExpr::Iter(opt));
            } else if inner.starts_with('"') && inner.ends_with('"') {
                let name = serde_json::from_str::<String>(inner).map_err(|e| format!("jq: {e}"))?;
                stages.push(JqExpr::Field(name, opt));
            } else if let Some((a, b)) = inner.split_once(':') {
                let start = if a.trim().is_empty() { None } else { Some(a.trim().parse::<isize>().map_err(|_| "jq: bad slice")?) };
                let end = if b.trim().is_empty() { None } else { Some(b.trim().parse::<isize>().map_err(|_| "jq: bad slice")?) };
                stages.push(JqExpr::Slice(start, end, opt));
            } else if let Ok(idx) = inner.parse::<isize>() {
                stages.push(JqExpr::Index(idx, opt));
            } else {
                return Err(format!("jq: unsupported index '[{inner}]'"));
            }
        } else {
            return Err(format!("jq: unexpected char in path '{s}' at '{0}'", &s[i..]));
        }
    }

    let mut iter = stages.into_iter();
    let mut cur = iter.next().unwrap_or(JqExpr::Identity);
    for next in iter {
        cur = JqExpr::Pipe(Box::new(cur), Box::new(next));
    }
    Ok(cur)
}

fn jq_truthy(v: &Value) -> bool {
    !matches!(v, Value::Null | Value::Bool(false))
}

fn jq_val_cmp(a: &Value, b: &Value) -> std::cmp::Ordering {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            x.as_f64().unwrap_or(0.0).total_cmp(&y.as_f64().unwrap_or(0.0))
        }
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Null, Value::Null) => std::cmp::Ordering::Equal,
        _ => serde_json::to_string(a).unwrap_or_default().cmp(&serde_json::to_string(b).unwrap_or_default()),
    }
}

fn jq_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            x.as_f64().unwrap_or(f64::NAN) == y.as_f64().unwrap_or(f64::NAN)
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(ax), Value::Array(ay)) => {
            ax.len() == ay.len() && ax.iter().zip(ay.iter()).all(|(x, y)| jq_eq(x, y))
        }
        (Value::Object(ox), Value::Object(oy)) => {
            ox.len() == oy.len()
                && ox
                    .iter()
                    .all(|(k, vx)| oy.get(k).is_some_and(|vy| jq_eq(vx, vy)))
        }
        _ => false,
    }
}

fn jq_contains(hay: &Value, needle: &Value) -> bool {
    match (hay, needle) {
        (Value::String(h), Value::String(n)) => h.contains(n.as_str()),
        (Value::Array(ha), Value::Array(na)) => na
            .iter()
            .all(|n_elem| ha.iter().any(|h_elem| jq_contains(h_elem, n_elem))),
        (Value::Object(ho), Value::Object(no)) => no
            .iter()
            .all(|(k, nv)| ho.get(k).is_some_and(|hv| jq_contains(hv, nv))),
        _ => jq_eq(hay, needle),
    }
}

fn eval_jq(expr: &JqExpr, input: &Value) -> Result<Vec<Value>, String> {
    eval_jq_depth(expr, input, 0)
}

fn eval_jq_depth(expr: &JqExpr, input: &Value, depth: usize) -> Result<Vec<Value>, String> {
    if depth > MAX_JQ_DEPTH {
        return Err("jq: evaluation exceeded maximum recursion depth".into());
    }
    match expr {
        JqExpr::Identity => Ok(vec![input.clone()]),
        JqExpr::Empty => Ok(Vec::new()),
        JqExpr::Literal(v) => Ok(vec![v.clone()]),
        JqExpr::Pipe(l, r) => {
            let mid = eval_jq_depth(l, input, depth + 1)?;
            if mid.len() == 1 {
                return eval_jq_depth(r, &mid[0], depth + 1);
            }
            let mut out = Vec::with_capacity(mid.len());
            for m in mid {
                out.append(&mut eval_jq_depth(r, &m, depth + 1)?);
            }
            Ok(out)
        }
        JqExpr::Comma(l, r) => {
            let mut out = eval_jq_depth(l, input, depth + 1)?;
            out.append(&mut eval_jq_depth(r, input, depth + 1)?);
            Ok(out)
        }
        JqExpr::Field(name, opt) => match input {
            Value::Object(m) => Ok(vec![m.get(name).cloned().unwrap_or(Value::Null)]),
            Value::Null => Ok(vec![Value::Null]),
            _ if *opt => Ok(Vec::new()),
            _ => Err(format!("jq: cannot index {} with string \"{name}\"", jq_type_name(input))),
        },
        JqExpr::Index(idx, opt) => match input {
            Value::Array(arr) => {
                let len = arr.len() as isize;
                let norm = if *idx < 0 { len + *idx } else { *idx };
                if norm >= 0 && (norm as usize) < arr.len() {
                    Ok(vec![arr[norm as usize].clone()])
                } else {
                    Ok(vec![Value::Null])
                }
            }
            Value::Null => Ok(vec![Value::Null]),
            _ if *opt => Ok(Vec::new()),
            _ => Err(format!("jq: cannot index {} with number", jq_type_name(input))),
        },
        JqExpr::Slice(s, e, opt) => match input {
            Value::Array(arr) => {
                let len = arr.len() as isize;
                let a = s.map(|x| if x < 0 { (len + x).max(0) } else { x.min(len) }).unwrap_or(0) as usize;
                let b = e.map(|x| if x < 0 { (len + x).max(0) } else { x.min(len) }).unwrap_or(len) as usize;
                Ok(vec![Value::Array(if a < b { arr[a..b].to_vec() } else { Vec::new() })])
            }
            Value::String(st) => Ok(vec![Value::String(slice_jq_string(st, *s, *e))]),
            Value::Null => Ok(vec![Value::Null]),
            _ if *opt => Ok(Vec::new()),
            _ => Err(format!("jq: cannot slice {}", jq_type_name(input))),
        },
        JqExpr::Iter(opt) => match input {
            Value::Array(arr) => Ok(arr.clone()),
            Value::Object(m) => {
                let mut out = Vec::with_capacity(m.len());
                out.extend(m.values().cloned());
                Ok(out)
            }
            _ if *opt => Ok(Vec::new()),
            _ => Err(format!("jq: cannot iterate over {}", jq_type_name(input))),
        },
        JqExpr::ArrayCtor(inner) => {
            let Some(sub) = inner else {
                return Ok(vec![Value::Array(Vec::new())]);
            };
            Ok(vec![Value::Array(eval_jq_depth(sub, input, depth + 1)?)])
        }
        JqExpr::ObjCtor(fields) => {
            let mut m = Map::new();
            for (k, v_expr) in fields {
                let k_str = match k {
                    JqKey::Static(s) => s.clone(),
                    JqKey::Dynamic(ke) => eval_jq_depth(ke, input, depth + 1)?
                        .into_iter()
                        .next()
                        .and_then(|v| v.as_str().map(|s| s.to_string()))
                        .unwrap_or_default(),
                };
                let val = eval_jq_depth(v_expr, input, depth + 1)?
                    .into_iter()
                    .next()
                    .unwrap_or(Value::Null);
                m.insert(k_str, val);
            }
            Ok(vec![Value::Object(m)])
        }
        JqExpr::BinOp(op, l, r) => {
            if op == "and" {
                let lv = eval_jq_depth(l, input, depth + 1)?
                    .into_iter()
                    .next()
                    .unwrap_or(Value::Null);
                if !jq_truthy(&lv) {
                    return Ok(vec![Value::Bool(false)]);
                }
                let rv = eval_jq_depth(r, input, depth + 1)?
                    .into_iter()
                    .next()
                    .unwrap_or(Value::Null);
                return Ok(vec![Value::Bool(jq_truthy(&rv))]);
            }
            if op == "or" {
                let lv = eval_jq_depth(l, input, depth + 1)?
                    .into_iter()
                    .next()
                    .unwrap_or(Value::Null);
                if jq_truthy(&lv) {
                    return Ok(vec![Value::Bool(true)]);
                }
                let rv = eval_jq_depth(r, input, depth + 1)?
                    .into_iter()
                    .next()
                    .unwrap_or(Value::Null);
                return Ok(vec![Value::Bool(jq_truthy(&rv))]);
            }
            let lv = eval_jq_depth(l, input, depth + 1)?
                .into_iter()
                .next()
                .unwrap_or(Value::Null);
            let rv = eval_jq_depth(r, input, depth + 1)?
                .into_iter()
                .next()
                .unwrap_or(Value::Null);
            let res = match op.as_str() {
                "==" => Value::Bool(jq_eq(&lv, &rv)),
                "!=" => Value::Bool(!jq_eq(&lv, &rv)),
                "<" => Value::Bool(jq_val_cmp(&lv, &rv) == std::cmp::Ordering::Less),
                "<=" => Value::Bool(jq_val_cmp(&lv, &rv) != std::cmp::Ordering::Greater),
                ">" => Value::Bool(jq_val_cmp(&lv, &rv) == std::cmp::Ordering::Greater),
                ">=" => Value::Bool(jq_val_cmp(&lv, &rv) != std::cmp::Ordering::Less),
                "+" => match (&lv, &rv) {
                    (Value::Number(a), Value::Number(b)) => {
                        if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                            if let Some(s) = ia.checked_add(ib) {
                                Value::Number(Number::from(s))
                            } else {
                                Number::from_f64(ia as f64 + ib as f64).map(Value::Number).unwrap_or(Value::Null)
                            }
                        } else {
                            Number::from_f64(a.as_f64().unwrap_or(0.0) + b.as_f64().unwrap_or(0.0))
                                .map(Value::Number)
                                .unwrap_or(Value::Null)
                        }
                    }
                    (Value::String(a), Value::String(b)) => Value::String(format!("{a}{b}")),
                    (Value::Array(a), Value::Array(b)) => {
                        let mut c = a.clone();
                        c.extend(b.clone());
                        Value::Array(c)
                    }
                    (Value::Object(a), Value::Object(b)) => {
                        let mut c = a.clone();
                        for (k, v) in b {
                            c.insert(k.clone(), v.clone());
                        }
                        Value::Object(c)
                    }
                    (Value::Null, x) | (x, Value::Null) => x.clone(),
                    _ => Value::Null,
                },
                "-" => match (&lv, &rv) {
                    (Value::Number(a), Value::Number(b)) => {
                        if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                            if let Some(s) = ia.checked_sub(ib) {
                                Value::Number(Number::from(s))
                            } else {
                                Number::from_f64(ia as f64 - ib as f64).map(Value::Number).unwrap_or(Value::Null)
                            }
                        } else {
                            Number::from_f64(a.as_f64().unwrap_or(0.0) - b.as_f64().unwrap_or(0.0))
                                .map(Value::Number)
                                .unwrap_or(Value::Null)
                        }
                    }
                    _ => Value::Null,
                },
                "*" => match (&lv, &rv) {
                    (Value::Number(a), Value::Number(b)) => {
                        if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                            if let Some(s) = ia.checked_mul(ib) {
                                Value::Number(Number::from(s))
                            } else {
                                Number::from_f64(ia as f64 * ib as f64).map(Value::Number).unwrap_or(Value::Null)
                            }
                        } else {
                            Number::from_f64(a.as_f64().unwrap_or(0.0) * b.as_f64().unwrap_or(0.0))
                                .map(Value::Number)
                                .unwrap_or(Value::Null)
                        }
                    }
                    _ => Value::Null,
                },
                "/" => match (&lv, &rv) {
                    (Value::Number(a), Value::Number(b)) => {
                        let d = b.as_f64().unwrap_or(0.0);
                        if d == 0.0 {
                            return Err("jq: division by zero".into());
                        }
                        Number::from_f64(a.as_f64().unwrap_or(0.0) / d)
                            .map(Value::Number)
                            .unwrap_or(Value::Null)
                    }
                    _ => Value::Null,
                },
                "%" => match (&lv, &rv) {
                    (Value::Number(a), Value::Number(b)) => {
                        let ia = a.as_i64().or_else(|| a.as_f64().map(|f| f as i64)).unwrap_or(0);
                        let ib = b.as_i64().or_else(|| b.as_f64().map(|f| f as i64)).unwrap_or(0);
                        if ib == 0 {
                            return Err("jq: modulo by zero".into());
                        }
                        Value::Number(Number::from(ia % ib))
                    }
                    _ => Value::Null,
                },
                _ => Value::Null,
            };
            Ok(vec![res])
        }
        JqExpr::Builtin(name, arg) => match name.as_str() {
            "length" => {
                let n = match input {
                    Value::String(s) => s.chars().count(),
                    Value::Array(a) => a.len(),
                    Value::Object(m) => m.len(),
                    Value::Null => 0,
                    _ => 0,
                };
                Ok(vec![Value::Number(Number::from(n))])
            }
            "keys" => match input {
                Value::Object(m) => {
                    let mut ks: Vec<String> = m.keys().cloned().collect();
                    ks.sort();
                    Ok(vec![Value::Array(ks.into_iter().map(Value::String).collect())])
                }
                Value::Array(a) => Ok(vec![Value::Array((0..a.len()).map(|i| Value::Number(Number::from(i))).collect())]),
                _ => Err("jq: keys requires array or object".into()),
            },
            "keys_unsorted" => match input {
                Value::Object(m) => Ok(vec![Value::Array(m.keys().cloned().map(Value::String).collect())]),
                Value::Array(a) => Ok(vec![Value::Array((0..a.len()).map(|i| Value::Number(Number::from(i))).collect())]),
                _ => Err("jq: keys_unsorted requires array or object".into()),
            },
            "values" => Ok(if input.is_null() { Vec::new() } else { vec![input.clone()] }),
            "type" => Ok(vec![Value::String(jq_type_name(input).into())]),
            "not" => Ok(vec![Value::Bool(!jq_truthy(input))]),
            "tostring" => Ok(vec![Value::String(match input {
                Value::String(s) => s.clone(),
                _ => serde_json::to_string(input).unwrap_or_default(),
            })]),
            "tonumber" => match input {
                Value::Number(_) => Ok(vec![input.clone()]),
                Value::String(s) => s
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .and_then(Number::from_f64)
                    .map(|n| vec![Value::Number(n)])
                    .ok_or_else(|| format!("jq: cannot convert '{s}' to number")),
                _ => Err("jq: tonumber failed".into()),
            },
            "reverse" => match input {
                Value::Array(a) => {
                    let mut r = a.clone();
                    r.reverse();
                    Ok(vec![Value::Array(r)])
                }
                _ => Ok(vec![input.clone()]),
            },
            "sort" => match input {
                Value::Array(a) => {
                    let mut r = a.clone();
                    r.sort_by(jq_val_cmp);
                    Ok(vec![Value::Array(r)])
                }
                _ => Ok(vec![input.clone()]),
            },
            "unique" => match input {
                Value::Array(a) => {
                    let mut r = a.clone();
                    r.sort_by(jq_val_cmp);
                    r.dedup_by(|x, y| jq_eq(x, y));
                    Ok(vec![Value::Array(r)])
                }
                _ => Ok(vec![input.clone()]),
            },
            "flatten" => match input {
                Value::Array(a) => {
                    let mut out = Vec::new();
                    for item in a {
                        if let Value::Array(sub) = item {
                            out.extend(sub.clone());
                        } else {
                            out.push(item.clone());
                        }
                    }
                    Ok(vec![Value::Array(out)])
                }
                _ => Ok(vec![input.clone()]),
            },
            "add" => match input {
                Value::Array(a) => {
                    if a.is_empty() {
                        return Ok(vec![Value::Null]);
                    }
                    if a.iter().all(|v| v.is_number()) {
                        let sum: f64 = a.iter().filter_map(|v| v.as_f64()).sum();
                        Ok(vec![Number::from_f64(sum).map(Value::Number).unwrap_or(Value::Null)])
                    } else if a.iter().all(|v| v.is_string()) {
                        let s: String = a.iter().filter_map(|v| v.as_str()).collect();
                        Ok(vec![Value::String(s)])
                    } else {
                        Ok(vec![Value::Null])
                    }
                }
                _ => Ok(vec![Value::Null]),
            },
            "min" => match input {
                Value::Array(a) => Ok(vec![a.iter().min_by(|x, y| jq_val_cmp(x, y)).cloned().unwrap_or(Value::Null)]),
                _ => Ok(vec![Value::Null]),
            },
            "max" => match input {
                Value::Array(a) => Ok(vec![a.iter().max_by(|x, y| jq_val_cmp(x, y)).cloned().unwrap_or(Value::Null)]),
                _ => Ok(vec![Value::Null]),
            },
            "to_entries" => match input {
                Value::Object(m) => {
                    let items = m
                        .iter()
                        .map(|(k, v)| {
                            let mut obj = Map::new();
                            obj.insert("key".into(), Value::String(k.clone()));
                            obj.insert("value".into(), v.clone());
                            Value::Object(obj)
                        })
                        .collect();
                    Ok(vec![Value::Array(items)])
                }
                _ => Err("jq: to_entries requires object".into()),
            },
            "from_entries" => match input {
                Value::Array(a) => {
                    let mut m = Map::new();
                    for item in a {
                        if let Value::Object(obj) = item {
                            let k = obj.get("key").or_else(|| obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                            let v = obj.get("value").cloned().unwrap_or(Value::Null);
                            m.insert(k.to_string(), v);
                        }
                    }
                    Ok(vec![Value::Object(m)])
                }
                _ => Err("jq: from_entries requires array".into()),
            },
            "select" => {
                let Some(cond) = arg else { return Ok(vec![input.clone()]); };
                let ok = eval_jq_depth(cond, input, depth + 1)?.into_iter().any(|v| jq_truthy(&v));
                Ok(if ok { vec![input.clone()] } else { Vec::new() })
            }
            "map" => {
                let Some(sub) = arg else { return Ok(vec![input.clone()]); };
                let Value::Array(arr) = input else { return Err("jq: map requires array".into()); };
                let mut out = Vec::new();
                for item in arr {
                    out.append(&mut eval_jq_depth(sub, item, depth + 1)?);
                }
                Ok(vec![Value::Array(out)])
            }
            "sort_by" => {
                let Some(sub) = arg else { return Ok(vec![input.clone()]); };
                let Value::Array(arr) = input else { return Err("jq: sort_by requires array".into()); };
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr {
                    let k = eval_jq_depth(sub, item, depth + 1)?.into_iter().next().unwrap_or(Value::Null);
                    keyed.push((k, item.clone()));
                }
                keyed.sort_by(|a, b| jq_val_cmp(&a.0, &b.0));
                Ok(vec![Value::Array(keyed.into_iter().map(|p| p.1).collect())])
            }
            "group_by" => {
                let Some(sub) = arg else { return Ok(vec![input.clone()]); };
                let Value::Array(arr) = input else { return Err("jq: group_by requires array".into()); };
                let mut groups: BTreeMap<String, Vec<Value>> = BTreeMap::new();
                for item in arr {
                    let k = eval_jq_depth(sub, item, depth + 1)?.into_iter().next().unwrap_or(Value::Null);
                    let key_s = serde_json::to_string(&k).unwrap_or_default();
                    groups.entry(key_s).or_default().push(item.clone());
                }
                Ok(vec![Value::Array(groups.into_values().map(Value::Array).collect())])
            }
            "has" => {
                let Some(sub) = arg else { return Ok(vec![Value::Bool(false)]); };
                let k = eval_jq_depth(sub, input, depth + 1)?.into_iter().next().unwrap_or(Value::Null);
                let res = match (input, &k) {
                    (Value::Object(m), Value::String(s)) => m.contains_key(s),
                    (Value::Array(a), Value::Number(n)) => n.as_u64().map(|u| (u as usize) < a.len()).unwrap_or(false),
                    _ => false,
                };
                Ok(vec![Value::Bool(res)])
            }
            "contains" | "startswith" | "endswith" | "test" => {
                let Some(sub) = arg else { return Ok(vec![Value::Bool(false)]); };
                let needle = eval_jq_depth(sub, input, depth + 1)?.into_iter().next().unwrap_or(Value::Null);
                if name == "contains" {
                    return Ok(vec![Value::Bool(jq_contains(input, &needle))]);
                }
                let hay = input.as_str().unwrap_or("");
                let nd = needle.as_str().unwrap_or("");
                let ok = match name.as_str() {
                    "startswith" => hay.starts_with(nd),
                    "endswith" => hay.ends_with(nd),
                    "test" => RegexMatcherBuilder::new()
                        .build(nd)
                        .ok()
                        .and_then(|rm| rm.is_match(hay.as_bytes()).ok())
                        .unwrap_or(false),
                    _ => false,
                };
                Ok(vec![Value::Bool(ok)])
            }
            _ => Err(format!("jq: unsupported function '{name}'")),
        },
    }
}

fn jq_slice_bounds(len: isize, start: Option<isize>, end: Option<isize>) -> (usize, usize) {
    let a = start
        .map(|x| if x < 0 { (len + x).max(0) } else { x.min(len) })
        .unwrap_or(0) as usize;
    let b = end
        .map(|x| if x < 0 { (len + x).max(0) } else { x.min(len) })
        .unwrap_or(len) as usize;
    (a, b)
}

fn slice_jq_string(st: &str, start: Option<isize>, end: Option<isize>) -> String {
    if st.is_ascii() {
        let (a, b) = jq_slice_bounds(st.len() as isize, start, end);
        return if a < b { st[a..b].to_string() } else { String::new() };
    }
    let len = st.chars().count() as isize;
    let (a, b) = jq_slice_bounds(len, start, end);
    if a >= b {
        return String::new();
    }
    let mut start_b = st.len();
    let mut end_b = st.len();
    for (i, (byte_i, _)) in st.char_indices().enumerate() {
        if i == a {
            start_b = byte_i;
        }
        if i == b {
            end_b = byte_i;
            break;
        }
    }
    st[start_b..end_b].to_string()
}

fn jq_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// ============================================================================
// Built-in: `outline` (multi-language structural code skeleton)
// ============================================================================

pub struct OutlineCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for OutlineCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                let (c, out, err) = run_outline_sync(&args, &cwd, &ctx);
                if !out.is_empty() {
                    let _ = stdout.write_all(out.as_bytes());
                }
                if !err.is_empty() {
                    let _ = stderr.write_all(err.as_bytes());
                }
                c
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

pub(crate) fn is_outline_line(ext: &str, line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with("--") {
        return false;
    }
    let indent = line.len() - trimmed.len();
    match ext {
        "rs" => {
            indent <= 4
                && (trimmed.starts_with("pub ")
                    || trimmed.starts_with("fn ")
                    || trimmed.starts_with("async fn ")
                    || trimmed.starts_with("struct ")
                    || trimmed.starts_with("enum ")
                    || trimmed.starts_with("trait ")
                    || trimmed.starts_with("impl ")
                    || trimmed.starts_with("impl<")
                    || trimmed.starts_with("mod ")
                    || trimmed.starts_with("const ")
                    || trimmed.starts_with("static ")
                    || trimmed.starts_with("type "))
                && !trimmed.starts_with("pub use ")
        }
        "py" | "pyi" => {
            indent <= 4
                && (trimmed.starts_with("def ")
                    || trimmed.starts_with("async def ")
                    || trimmed.starts_with("class "))
        }
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => {
            indent <= 4
                && (trimmed.starts_with("export ")
                    || trimmed.starts_with("function ")
                    || trimmed.starts_with("async function ")
                    || trimmed.starts_with("class ")
                    || trimmed.starts_with("interface ")
                    || trimmed.starts_with("type ")
                    || trimmed.starts_with("enum ")
                    || trimmed.starts_with("const ") && trimmed.contains("=>"))
        }
        "luau" | "lua" => {
            indent <= 4
                && (trimmed.starts_with("local function ")
                    || trimmed.starts_with("function ")
                    || trimmed.starts_with("export type ")
                    || trimmed.starts_with("type "))
        }
        "go" => {
            indent == 0 && (trimmed.starts_with("func ") || trimmed.starts_with("type "))
        }
        "c" | "cpp" | "cc" | "h" | "hpp" => {
            indent == 0
                && (trimmed.starts_with("class ")
                    || trimmed.starts_with("struct ")
                    || trimmed.starts_with("enum ")
                    || trimmed.starts_with("namespace ")
                    || (!trimmed.starts_with('#') && trimmed.contains('(') && (trimmed.ends_with('{') || trimmed.ends_with(')'))))
        }
        _ => {
            indent == 0
                && (trimmed.starts_with("fn ")
                    || trimmed.starts_with("def ")
                    || trimmed.starts_with("class ")
                    || trimmed.starts_with("function ")
                    || trimmed.starts_with("struct "))
        }
    }
}

pub(crate) fn looks_like_code_symbol(line: &str) -> bool {
    is_outline_line("rs", line)
        || is_outline_line("py", line)
        || is_outline_line("ts", line)
        || is_outline_line("go", line)
        || is_outline_line("luau", line)
}

fn outline_within_root(ctx: &ExecCtx, path: &Path) -> bool {
    ctx.root
        .as_ref()
        .is_none_or(|r| check_path_within_root_access(r, path, PathAccess::Read).is_ok())
}

fn push_outline_tree_entry(
    entries: &mut Vec<workspace_cache::CachedFileEntry>,
    root: &Path,
    path: &Path,
    depth: usize,
    is_file: bool,
    is_dir: bool,
    is_symlink: bool,
) {
    if !(is_file || (is_dir && depth > 0)) {
        return;
    }
    entries.push(workspace_cache::CachedFileEntry {
        abs_path: path.to_path_buf(),
        rel_path: format_path_display(root, path),
        file_name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        ext_lower: if is_file {
            path.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default()
        } else {
            String::new()
        },
        is_dir,
        is_file,
        is_symlink,
    });
}

/// Single-directory outline listing. Uses a watched tree when `--root` does not
/// disagree with `dir` (resolve already rejected paths outside the fence).
fn collect_outline_dir_cached(dir: &Path, ctx: &ExecCtx) -> (Vec<PathBuf>, bool) {
    let cache = workspace_cache::global();
    if let Some(tree) = cache.get_tree(dir, false, false, None) {
        let mut files = Vec::new();
        for e in tree.entries.iter() {
            if e.is_file && outline_within_root(ctx, &e.abs_path) {
                files.push(e.abs_path.clone());
            }
        }
        return (files, true);
    }

    let ticket = cache.begin_watched_walk(dir);
    let mut entries = Vec::new();
    let mut files = Vec::new();
    for ent in WalkBuilder::new(dir).require_git(false).threads(4).build().flatten() {
        let ft = ent.file_type();
        let is_file = ft.map(|t| t.is_file()).unwrap_or(false);
        let is_dir = ft.map(|t| t.is_dir()).unwrap_or(false);
        let is_symlink = ft.map(|t| t.is_symlink()).unwrap_or(false);
        let path = ent.path();
        if ticket.is_some() {
            push_outline_tree_entry(
                &mut entries,
                dir,
                path,
                ent.depth(),
                is_file,
                is_dir,
                is_symlink,
            );
        }
        if is_file && outline_within_root(ctx, path) {
            files.push(path.to_path_buf());
        }
    }
    let watched = ticket.is_some();
    if let Some(ticket) = ticket {
        cache.put_tree(dir, false, false, None, entries, 0, Some(ticket));
    }
    (files, watched)
}

fn load_outline_bytes(file: &Path, watched: bool) -> Option<std::sync::Arc<Vec<u8>>> {
    let cache = workspace_cache::global();
    if watched {
        if let Some(hit) = cache.get_cached_bytes(file) {
            return Some(hit);
        }
    }
    if let Ok(meta) = std::fs::metadata(file) {
        if meta.len() > MAX_OUTLINE_FILE_BYTES {
            return None;
        }
    }
    if watched {
        cache.read_file_for_watched_walk(file).ok()
    } else {
        cache.read_file_verified(file).ok()
    }
}

pub(crate) fn run_outline_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
) -> (i32, String, String) {
    let mut max_lines: usize = 200;
    let mut targets = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;
    while i < args.len() {
        if !after_dashdash && args[i] == "--" {
            after_dashdash = true;
        } else if !after_dashdash && (args[i] == "--max-lines" || args[i] == "-n") {
            i += 1;
            if let Some(v) = args.get(i) {
                max_lines = v.parse().unwrap_or(200);
            }
        } else if !after_dashdash && args[i].starts_with("--max-lines=") {
            max_lines = args[i][12..].parse().unwrap_or(200);
        } else if after_dashdash || !args[i].starts_with('-') {
            targets.push(args[i].clone());
        } else {
            return (1, String::new(), format!("outline: unsupported flag '{}'\n", args[i]));
        }
        i += 1;
    }
    if targets.is_empty() {
        targets.push(".".to_string());
    }

    let mut files = Vec::new();
    let mut watched_reads = false;
    if targets.len() == 1 {
        let full = match ctx.resolve_path(cwd, &targets[0], PathAccess::Read) {
            Ok(p) => p,
            Err(msg) => return (1, String::new(), format!("{msg}\n")),
        };
        if full.is_file() {
            files.push(full);
        } else if full.is_dir() {
            let root_mismatch = ctx.root.as_ref().is_some_and(|r| {
                check_path_within_root_access(r, &full, PathAccess::Read).is_err()
            });
            if root_mismatch {
                for e in WalkBuilder::new(&full).require_git(false).threads(4).build().flatten() {
                    if e.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                        let p = e.into_path();
                        if outline_within_root(ctx, &p) {
                            files.push(p);
                        }
                    }
                }
            } else {
                let (found, watched) = collect_outline_dir_cached(&full, ctx);
                files = found;
                watched_reads = watched;
            }
        } else {
            return (1, String::new(), format!("outline: {}: not found\n", targets[0]));
        }
    } else {
        for t in &targets {
            let full = match ctx.resolve_path(cwd, t, PathAccess::Read) {
                Ok(p) => p,
                Err(msg) => return (1, String::new(), format!("{msg}\n")),
            };
            if full.is_file() {
                files.push(full);
            } else if full.is_dir() {
                for e in WalkBuilder::new(&full).require_git(false).threads(4).build().flatten() {
                    if e.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                        let p = e.into_path();
                        if outline_within_root(ctx, &p) {
                            files.push(p);
                        }
                    }
                }
            } else {
                return (1, String::new(), format!("outline: {t}: not found\n"));
            }
        }
    }
    files.sort();

    let mut out = String::new();
    let mut emitted = 0usize;
    let mut truncated = false;
    'files: for file in files {
        if max_lines > 0 && emitted >= max_lines {
            truncated = true;
            break;
        }
        let Some(bytes) = load_outline_bytes(&file, watched_reads) else { continue };
        let ext = file
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if memchr::memchr(0, &bytes[..bytes.len().min(8192)]).is_some() {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let disp = format_path_display(cwd, &file);
        for (idx, line) in text.lines().enumerate() {
            if is_outline_line(&ext, line) {
                let sig = line.trim_end().trim_end_matches('{').trim_end();
                let _ = writeln!(out, "{disp}:{}: {sig}", idx + 1);
                emitted += 1;
                if max_lines > 0 && emitted >= max_lines {
                    truncated = true;
                    break 'files;
                }
            }
        }
    }
    if truncated {
        out.push_str(&format!(
            "... [truncated at {max_lines} outline lines — pass --max-lines 0 for all]\n"
        ));
    }
    (0, out, String::new())
}

// ============================================================================
// Built-in: `slice` (multi-file ranged line viewer in 1 call)
// ============================================================================

pub struct SliceCommand {
    pub(crate) ctx: ExecCtx,
}

impl ShellCommand for SliceCommand {
    fn execute(&self, context: ShellCommandContext) -> LocalBoxFuture<'static, ExecuteResult> {
        self.ctx.stats.used_builtin.store(true, Ordering::Relaxed);
        let ctx = self.ctx.clone();
        async move {
            let args = arg_strings(&context.args);
            let cwd = context.state.cwd().clone();
            let mut stdout = context.stdout;
            let mut stderr = context.stderr;
            let code = tokio::task::spawn_blocking(move || {
                let (c, out, err) = run_slice_sync(&args, &cwd, &ctx);
                if !out.is_empty() {
                    let _ = stdout.write_all(out.as_bytes());
                }
                if !err.is_empty() {
                    let _ = stderr.write_all(err.as_bytes());
                }
                c
            })
            .await
            .unwrap_or(1);
            ExecuteResult::from_exit_code(code)
        }
        .boxed_local()
    }
}

fn count_text_lines(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let n = memchr::memchr_iter(b'\n', bytes).count();
    if bytes.last() == Some(&b'\n') { n } else { n + 1 }
}

fn append_slice_view(
    out: &mut String,
    bytes: &[u8],
    file_str: &str,
    start_l: usize,
    end_l: usize,
    show_nums: bool,
) {
    let text = String::from_utf8_lossy(bytes);
    let nlines = count_text_lines(&text);
    if nlines == 0 || start_l > nlines {
        let _ = writeln!(out, "==> {file_str}:{start_l}-{end_l} (of {nlines}, past EOF) <==");
        return;
    }
    let s = start_l;
    let e = end_l.min(nlines);
    let _ = writeln!(out, "==> {file_str}:{s}-{e} (of {nlines}) <==");
    let mut lnum = 0usize;
    for line in text.lines() {
        lnum += 1;
        if lnum < s {
            continue;
        }
        if lnum > e {
            break;
        }
        let line = line.trim_end_matches('\r');
        if show_nums {
            let _ = writeln!(out, "{lnum}: {line}");
        } else {
            let _ = writeln!(out, "{line}");
        }
    }
}

fn parse_slice_spec(spec: &str, default_ctx: usize) -> Option<(&str, usize, usize)> {
    // Handles Windows paths like `C:/foo/bar.rs:10-20` by scanning from the right!
    let colon = spec.rfind(':')?;
    let path_part = &spec[..colon];
    let range_part = &spec[colon + 1..];
    if range_part.is_empty() || path_part.is_empty() {
        return None;
    }
    if let Some((a, b)) = range_part.split_once('-') {
        let s = a.trim().parse::<usize>().ok()?.max(1);
        let e = if b.trim().is_empty() {
            s.saturating_add(50)
        } else {
            b.trim().parse::<usize>().ok()?.max(s)
        };
        Some((path_part, s, e))
    } else {
        let center = range_part.trim().parse::<usize>().ok()?.max(1);
        Some((
            path_part,
            center.saturating_sub(default_ctx).max(1),
            center.saturating_add(default_ctx),
        ))
    }
}

pub(crate) fn run_slice_sync(
    args: &[String],
    cwd: &Path,
    ctx: &ExecCtx,
) -> (i32, String, String) {
    let mut context = 10usize;
    let mut show_nums = true;
    let mut specs = Vec::new();
    let mut after_dashdash = false;
    let mut i = 0;

    while i < args.len() {
        if !after_dashdash && args[i] == "--" {
            after_dashdash = true;
        } else if !after_dashdash && (args[i] == "--context" || args[i] == "-C") {
            i += 1;
            if let Some(v) = args.get(i) {
                context = v.parse().unwrap_or(10);
            }
        } else if !after_dashdash && (args[i] == "-N" || args[i] == "--no-line-number") {
            show_nums = false;
        } else if !after_dashdash && args[i].starts_with('-') && args[i].len() > 1 {
            return (1, String::new(), format!("slice: unsupported flag '{}'\n", args[i]));
        } else {
            specs.push(args[i].clone());
        }
        i += 1;
    }

    if specs.is_empty() {
        return (
            1,
            String::new(),
            "slice: usage: slice <file:start-end | file:line> [...]\n".to_string(),
        );
    }

    let mut out = String::new();
    let mut err = String::new();
    let mut code = 0;
    for (idx, raw) in specs.iter().enumerate() {
        let Some((file_str, start_l, end_l)) = parse_slice_spec(raw, context) else {
            err.push_str(&format!(
                "slice: invalid spec '{raw}' (expected file:start-end or file:line)\n"
            ));
            code = 1;
            continue;
        };
        let full = match ctx.resolve_path(cwd, file_str, PathAccess::Read) {
            Ok(p) => p,
            Err(msg) => {
                err.push_str(&format!("{msg}\n"));
                code = 1;
                continue;
            }
        };
        match workspace_cache::global().read_file_verified(&full) {
            Ok(bytes) => {
                if idx > 0 {
                    out.push('\n');
                }
                append_slice_view(&mut out, &bytes, file_str, start_l, end_l, show_nums);
            }
            Err(e) => {
                err.push_str(&format!("slice: {file_str}: {e}\n"));
                code = 1;
            }
        }
    }
    (code, out, err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;

    #[test]
    fn jq_precedence_unary_recursion_and_values() {
        let doc = serde_json::json!({"a": 5, "arr": [1, null, "x"]});

        let mul_mod = parse_jq_expr("10 * 2 % 6").unwrap();
        assert_eq!(eval_jq(&mul_mod, &doc).unwrap(), vec![serde_json::json!(2)]);

        let sub_add = parse_jq_expr("10 - 3 + 2").unwrap();
        assert_eq!(eval_jq(&sub_add, &doc).unwrap(), vec![serde_json::json!(9)]);

        let neg_field = parse_jq_expr("-.a").unwrap();
        assert_eq!(eval_jq(&neg_field, &doc).unwrap(), vec![serde_json::json!(-5)]);

        let sci = parse_jq_expr("1e-5").unwrap();
        let sci_res = eval_jq(&sci, &doc).unwrap();
        assert!((sci_res[0].as_f64().unwrap() - 1e-5).abs() < 1e-12);

        let vals = parse_jq_expr(".arr[] | values").unwrap();
        assert_eq!(
            eval_jq(&vals, &doc).unwrap(),
            vec![serde_json::json!(1), serde_json::json!("x")]
        );

        let deep = format!("{}.{}", "(".repeat(200), ")".repeat(200));
        assert!(parse_jq_expr(&deep).is_err());

        // UTF-8 BOM + jq filter
        let bom_raw = "\u{FEFF}{\"k\":\"ok\"}";
        let clean_raw = bom_raw.strip_prefix('\u{FEFF}').unwrap_or(bom_raw);
        let parsed_doc: Value = serde_json::from_str(clean_raw).unwrap();
        let k_expr = parse_jq_expr(".k").unwrap();
        assert_eq!(
            eval_jq(&k_expr, &parsed_doc).unwrap(),
            vec![serde_json::json!("ok")]
        );
    }

    #[test]
    fn outline_max_lines_zero_and_slice_past_eof() {
        let base = std::env::temp_dir().join(format!("fastsh_code_tests_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let rs = base.join("m.rs");
        fs::write(
            &rs,
            "pub fn f1() {}\npub fn f2() {}\npub fn f3() {}\npub fn f4() {}\n",
        )
        .unwrap();

        let ctx = ExecCtx {
            stats: Arc::new(crate::shell::ExecStats::default()),
            root: None,
            abort_event: None,
        };
        let (c, out, err) = run_outline_sync(
            &["--max-lines".into(), "0".into(), "m.rs".into()],
            &base,
            &ctx,
        );
        assert_eq!(c, 0, "err: {err}");
        assert!(out.contains("f1"));
        assert!(out.contains("f4"));
        assert!(!out.contains("truncated at"));

        let (sc, sout, serr) = run_slice_sync(&["m.rs:10-20".into()], &base, &ctx);
        assert_eq!(sc, 0, "err: {serr}");
        assert!(sout.contains("past EOF"));

        let _ = fs::remove_dir_all(&base);
    }
}
