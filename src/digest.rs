use std::collections::{HashMap, HashSet};

use grep_matcher::Matcher;
use grep_regex::RegexMatcherBuilder;
use serde_json::{Map, Value};

use crate::builtins_code;
use crate::output;

// ============================================================================
// 1. CommonMark FenceTracker & UTF-8 Fence-Safe Cutting
// ============================================================================

pub(crate) fn fence_marker(line: &str) -> Option<(u8, usize)> {
    let trimmed = line.trim_start_matches(' ');
    let indent = line.len() - trimmed.len();
    if indent > 3 {
        return None;
    }
    let first = *trimmed.as_bytes().first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let count = trimmed.bytes().take_while(|&b| b == first).count();
    if count >= 3 {
        Some((first, count))
    } else {
        None
    }
}

#[derive(Default, Clone, Debug)]
pub(crate) struct FenceTracker {
    active: Option<(u8, usize)>,
}

impl FenceTracker {
    /// Updates fence state for `line`. Returns `true` if `line` is a fence line or inside a fence.
    pub(crate) fn feed_line(&mut self, line: &str) -> bool {
        let clean = line.trim_end_matches('\r');
        if let Some((fc, flen)) = self.active {
            if let Some((c, len)) = fence_marker(clean) {
                let after = clean.trim_start_matches(' ')[len..].trim();
                if c == fc && len >= flen && after.is_empty() {
                    self.active = None;
                }
            }
            return true;
        }
        if let Some((fc, flen)) = fence_marker(clean) {
            if fc == b'`' && clean.trim_start_matches(' ')[flen..].contains('`') {
                return false;
            }
            self.active = Some((fc, flen));
            return true;
        }
        false
    }

    pub(crate) fn closing_fence(&self) -> Option<String> {
        self.active
            .map(|(fc, flen)| std::iter::repeat_n(fc as char, flen).collect())
    }
}

pub(crate) fn truncate_utf8_fence_safe(text: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || text.len() <= max_bytes {
        return text.to_string();
    }
    let mut limit = max_bytes;
    for _ in 0..3 {
        let cut = output::floor_char_boundary(text, limit);
        let snapped = if let Some(nl) = text[..cut].rfind('\n') {
            if nl >= cut / 3 {
                nl
            } else {
                cut
            }
        } else {
            cut
        };
        let prefix = text[..snapped].trim_end_matches('\r');
        let mut ft = FenceTracker::default();
        for line in prefix.lines() {
            ft.feed_line(line);
        }
        if let Some(close) = ft.closing_fence() {
            let need = close.len() + 1;
            if prefix.len() + need <= max_bytes {
                return format!("{prefix}\n{close}");
            }
            if max_bytes > need {
                limit = max_bytes - need;
                continue;
            }
            return text[..output::floor_char_boundary(text, max_bytes)].to_string();
        }
        return prefix.to_string();
    }
    text[..output::floor_char_boundary(text, max_bytes)].to_string()
}

// ============================================================================
// 2. Unified Single-Pass Document Structure Classifier & Chunk Index
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocKind {
    Json,
    Table,
    BuildLog,
    Markdown,
    Code,
    Diff,
    Flat,
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub start_line: usize,
    pub end_line: usize,
    pub level: u8,
    pub heading: String,
    pub breadcrumb: String,
    pub preview: String,
    pub is_boilerplate: bool,
    pub has_code: bool,
    pub byte_start: usize,
    pub byte_end: usize,
}

fn atx_heading(line: &str) -> Option<(u8, &str)> {
    let trimmed = line.trim_end_matches('\r').trim_start_matches(' ');
    if line.len() - line.trim_start_matches(' ').len() > 3 {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some((hashes as u8, title))
}

fn parse_atx_heading(line: &str) -> Option<(u8, String)> {
    atx_heading(line).map(|(level, title)| (level, title.to_string()))
}

fn is_atx_heading(line: &str) -> bool {
    atx_heading(line).is_some()
}

struct ClassTally {
    non_empty_cnt: usize,
    chatter_or_pass: usize,
    crit_cnt: usize,
    heading_cnt: usize,
    code_sym_cnt: usize,
    pipe_rows: usize,
    has_diff_git: bool,
    has_diff_minus: bool,
    has_diff_plus: bool,
    has_diff_hunk: bool,
}

/// True once further lines cannot change `classify_doc`'s result.
/// Counters that feed BuildLog / Diff / table / code are frozen after line index 399,
/// except `non_empty_cnt` (capped at 200) which can still pull a table ratio under 60%.
fn kind_settled(idx: usize, t: &ClassTally, max_csv: usize, kind_hint: Option<&str>) -> bool {
    if idx < 399 {
        return false;
    }
    if t.chatter_or_pass >= 5 || (t.crit_cnt >= 2 && t.chatter_or_pass >= 2) {
        return true;
    }
    if t.has_diff_git || (t.has_diff_minus && t.has_diff_plus && t.has_diff_hunk) {
        return true;
    }
    if kind_hint == Some("csv") {
        return true;
    }
    let sample = t.non_empty_cnt.min(200);
    let table = sample >= 4
        && (t.pipe_rows * 100 / sample >= 60 || max_csv * 100 / sample >= 60);
    if table && t.non_empty_cnt < 200 {
        return false;
    }
    table || t.heading_cnt >= 2
}

fn is_boilerplate_heading(heading_text: &str) -> bool {
    let low = heading_text.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "trait implementations"
            | "auto trait implementations"
            | "blanket implementations"
            | "references"
            | "bibliography"
            | "footnotes"
            | "see also"
            | "external links"
    ) || low.starts_with("trait implementations")
        || low.starts_with("blanket implementations")
        || low.starts_with("auto trait implementations")
}

pub(crate) fn classify_doc(text: &str, kind_hint: Option<&str>) -> DocKind {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return DocKind::Flat;
    }

    if kind_hint == Some("json") && trimmed.starts_with(['{', '[']) {
        return DocKind::Json;
    }
    if trimmed.starts_with(['{', '[']) {
        if serde_json::from_str::<Value>(trimmed).is_ok() {
            return DocKind::Json;
        }
        // Check NDJSON or huge single-line truncated JSON
        let mut non_empty = trimmed.lines().filter(|l| !l.trim().is_empty());
        let first_two_ok = matches!(
            (non_empty.next(), non_empty.next()),
            (Some(l1), Some(l2))
                if serde_json::from_str::<Value>(l1.trim()).is_ok()
                    && serde_json::from_str::<Value>(l2.trim()).is_ok()
        );
        if first_two_ok {
            return DocKind::Json;
        }
        if text.lines().count() <= 2 && text.len() > 1024 && trimmed.contains("\":") {
            return DocKind::Json;
        }
    }

    let mut t = ClassTally {
        non_empty_cnt: 0,
        chatter_or_pass: 0,
        crit_cnt: 0,
        heading_cnt: 0,
        code_sym_cnt: 0,
        pipe_rows: 0,
        has_diff_git: false,
        has_diff_minus: false,
        has_diff_plus: false,
        has_diff_hunk: false,
    };
    let mut csv_cols: HashMap<usize, usize> = HashMap::new();

    let mut ft = FenceTracker::default();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        let tr = line.trim();
        if tr.is_empty() {
            ft.feed_line(line);
        } else {
            t.non_empty_cnt += 1;

            if idx < 400 {
                if output::is_build_chatter(tr) || output::is_passing_test_line(tr) {
                    t.chatter_or_pass += 1;
                } else if output::is_critical_signal_line(tr) {
                    t.crit_cnt += 1;
                }
                if tr.starts_with("diff --git ") {
                    t.has_diff_git = true;
                } else if tr.starts_with("--- ") {
                    t.has_diff_minus = true;
                } else if tr.starts_with("+++ ") {
                    t.has_diff_plus = true;
                } else if tr.starts_with("@@ ") {
                    t.has_diff_hunk = true;
                }
            }

            let in_fence = ft.feed_line(line);
            if !in_fence {
                if is_atx_heading(line) {
                    t.heading_cnt += 1;
                } else if idx < 300 && builtins_code::looks_like_code_symbol(line) {
                    t.code_sym_cnt += 1;
                }
                if idx < 200 {
                    if tr.starts_with('|') && tr.ends_with('|') && tr.matches('|').count() >= 3 {
                        t.pipe_rows += 1;
                    } else {
                        let commas = tr.matches(',').count();
                        if commas >= 2 {
                            *csv_cols.entry(commas).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        if kind_settled(
            idx,
            &t,
            csv_cols.values().copied().max().unwrap_or(0),
            kind_hint,
        ) {
            break;
        }
    }

    if t.chatter_or_pass >= 5 || (t.crit_cnt >= 2 && t.chatter_or_pass >= 2) {
        return DocKind::BuildLog;
    }
    if t.has_diff_git || (t.has_diff_minus && t.has_diff_plus && t.has_diff_hunk) {
        return DocKind::Diff;
    }

    let sample_non_empty = t.non_empty_cnt.min(200);
    let max_csv = csv_cols.values().copied().max().unwrap_or(0);
    if kind_hint == Some("csv")
        || (sample_non_empty >= 4
            && (t.pipe_rows * 100 / sample_non_empty >= 60
                || max_csv * 100 / sample_non_empty >= 60))
    {
        return DocKind::Table;
    }
    if t.heading_cnt >= 2 {
        return DocKind::Markdown;
    }
    if t.code_sym_cnt >= 3 && kind_hint != Some("md") {
        return DocKind::Code;
    }
    DocKind::Flat
}

fn is_anchor_glyph(s: &str) -> bool {
    matches!(s.trim(), "§" | "¶" | "#" | "🔗")
}

/// Strips inline Markdown links `[label](url) -> label` (handling backtick labels and balanced
/// parens/brackets) and optionally removes bare anchor glyph links such as `[§](#...)`.
fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut first = true;
    for part in s.split_whitespace() {
        if !first {
            out.push(' ');
        }
        first = false;
        out.push_str(part);
    }
    out
}

fn strip_trailing_anchor_glyphs(collapsed: &mut String) {
    loop {
        let end = collapsed.trim_end().len();
        collapsed.truncate(end);
        let rest_len = collapsed
            .strip_suffix(" §")
            .or_else(|| collapsed.strip_suffix(" ¶"))
            .map(|rest| rest.len());
        if let Some(rest_len) = rest_len {
            collapsed.truncate(rest_len);
        } else if is_anchor_glyph(collapsed) {
            collapsed.clear();
            break;
        } else {
            break;
        }
    }
}

fn strip_md_links_inline(s: &str, drop_bare_anchors: bool) -> String {
    if !s.contains('[') {
        let mut collapsed = collapse_whitespace(s);
        if drop_bare_anchors {
            strip_trailing_anchor_glyphs(&mut collapsed);
        }
        return collapsed;
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'!' && bytes.get(i + 1) == Some(&b'[') {
            if let Some((_alt, next_i)) = parse_md_link_at(s, i + 1) {
                i = next_i;
                continue;
            }
        }
        if bytes[i] == b'[' {
            if let Some((label, next_i)) = parse_md_link_at(s, i) {
                if drop_bare_anchors && is_anchor_glyph(label) {
                    i = next_i;
                    continue;
                }
                if label.contains("](") {
                    out.push_str(&strip_md_links_inline(label, drop_bare_anchors));
                } else {
                    out.push_str(label);
                }
                i = next_i;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    let mut collapsed = collapse_whitespace(&out);
    if drop_bare_anchors {
        strip_trailing_anchor_glyphs(&mut collapsed);
    }
    collapsed
}

fn parse_md_link_at(s: &str, start_bracket: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(start_bracket) != Some(&b'[') {
        return None;
    }
    let mut depth = 1usize;
    let mut inner_tick = 0usize;
    let mut j = start_bracket + 1;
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
    if inner_tick != 0 || depth != 0 || bytes.get(j + 1) != Some(&b'(') {
        return None;
    }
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
    if p_depth != 0 {
        return None;
    }
    Some((&s[start_bracket + 1..j], k + 1))
}

fn is_preview_noise_line(raw_trimmed: &str, cleaned: &str) -> bool {
    if cleaned.is_empty() {
        return true;
    }
    let c_low = cleaned.to_ascii_lowercase();
    if matches!(
        c_low.as_str(),
        "run" | "source" | "src" | "copy" | "expand" | "collapse" | "show declaration" | "read"
    ) {
        return true;
    }
    if raw_trimmed.contains("play.rust-lang.org") {
        return true;
    }
    let pct_count = raw_trimmed.bytes().filter(|&b| b == b'%').count();
    if pct_count >= 4
        && (raw_trimmed.contains("%0A")
            || raw_trimmed.contains("%0a")
            || raw_trimmed.contains("%5D")
            || raw_trimmed.contains("%5d")
            || raw_trimmed.contains("fn+main")
            || raw_trimmed.len() > 140)
    {
        return true;
    }
    cleaned.bytes().filter(|&b| b == b'%').count() >= 4
}

fn extract_preview(slice: &str, skip_first_line: bool) -> String {
    let mut ft = FenceTracker::default();
    let mut started = !skip_first_line;
    for raw in slice.lines() {
        let line = raw.trim_end_matches('\r');
        if !started {
            started = true;
            ft.feed_line(line);
            continue;
        }
        if ft.feed_line(line) {
            continue;
        }
        let tr = line.trim();
        if tr.is_empty()
            || tr.chars().all(|c| matches!(c, '-' | '=' | '*' | '_' | ' '))
            || tr.starts_with("![")
        {
            continue;
        }
        let stripped_prefix = tr.trim_start_matches(['>', '*', '-', '+', ' ']);
        let cleaned = strip_md_links_inline(stripped_prefix, true);
        if is_preview_noise_line(tr, &cleaned) {
            continue;
        }
        let clipped = if cleaned.len() > 110 {
            let b = output::floor_char_boundary(&cleaned, 109);
            format!("{}…", cleaned[..b].trim_end())
        } else {
            cleaned
        };
        return clipped;
    }
    String::new()
}

pub(crate) fn parse_chunks(text: &str, kind: DocKind) -> Vec<Chunk> {
    if text.is_empty() {
        return Vec::new();
    }
    let segments: Vec<&str> = text.split_inclusive('\n').collect();
    if segments.is_empty() {
        return Vec::new();
    }
    let mut line_starts = Vec::with_capacity(segments.len() + 1);
    let mut pos = 0usize;
    for seg in &segments {
        line_starts.push(pos);
        pos += seg.len();
    }
    line_starts.push(pos);

    let mut chunks = Vec::new();
    match kind {
        DocKind::Markdown => {
            struct SecStart {
                line_idx: usize,
                level: u8,
                heading: String,
                breadcrumb: String,
                is_boilerplate: bool,
                has_code: bool,
            }
            let mut stack: Vec<(u8, String, bool)> = Vec::new();
            let mut cur: Option<SecStart> = None;
            let mut intro_has_code = false;
            let mut ft = FenceTracker::default();

            for (idx, seg) in segments.iter().enumerate() {
                let line = seg.trim_end_matches(['\n', '\r']);
                let in_fence = ft.feed_line(line);
                if in_fence {
                    if let Some(ref mut c) = cur {
                        c.has_code = true;
                    } else {
                        intro_has_code = true;
                    }
                    continue;
                }
                if let Some((lvl, title)) = parse_atx_heading(line) {
                    if let Some(prev) = cur.take() {
                        let bs = line_starts[prev.line_idx];
                        let be = line_starts[idx];
                        chunks.push(Chunk {
                            start_line: prev.line_idx + 1,
                            end_line: idx,
                            level: prev.level,
                            heading: prev.heading,
                            breadcrumb: prev.breadcrumb,
                            preview: extract_preview(&text[bs..be], true),
                            is_boilerplate: prev.is_boilerplate,
                            has_code: prev.has_code,
                            byte_start: bs,
                            byte_end: be,
                        });
                    } else if idx > 0 {
                        let bs = 0;
                        let be = line_starts[idx];
                        if !text[bs..be].trim().is_empty() {
                            chunks.push(Chunk {
                                start_line: 1,
                                end_line: idx,
                                level: 0,
                                heading: "(intro)".to_string(),
                                breadcrumb: "(intro)".to_string(),
                                preview: extract_preview(&text[bs..be], false),
                                is_boilerplate: false,
                                has_code: intro_has_code,
                                byte_start: bs,
                                byte_end: be,
                            });
                        }
                    }
                    while stack.last().is_some_and(|(l, _, _)| *l >= lvl) {
                        stack.pop();
                    }
                    let cleaned_title = strip_md_links_inline(&title, true);
                    let display_title = if cleaned_title.is_empty() {
                        title
                    } else {
                        cleaned_title
                    };
                    let label = format!("{} {}", "#".repeat(lvl as usize), display_title);
                    let parent_bp = stack.last().is_some_and(|(_, _, bp)| *bp);
                    let bp = parent_bp || is_boilerplate_heading(&display_title);
                    stack.push((lvl, label.clone(), bp));
                    let breadcrumb = stack
                        .iter()
                        .map(|(_, t, _)| {
                            if t.len() <= 72 {
                                t.clone()
                            } else {
                                let b = output::floor_char_boundary(t, 71);
                                format!("{}…", &t[..b])
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" > ");
                    cur = Some(SecStart {
                        line_idx: idx,
                        level: lvl,
                        heading: label,
                        breadcrumb,
                        is_boilerplate: bp,
                        has_code: false,
                    });
                }
            }
            if let Some(prev) = cur {
                let bs = line_starts[prev.line_idx];
                let be = text.len();
                chunks.push(Chunk {
                    start_line: prev.line_idx + 1,
                    end_line: segments.len(),
                    level: prev.level,
                    heading: prev.heading,
                    breadcrumb: prev.breadcrumb,
                    preview: extract_preview(&text[bs..be], true),
                    is_boilerplate: prev.is_boilerplate,
                    has_code: prev.has_code,
                    byte_start: bs,
                    byte_end: be,
                });
            }
        }
        DocKind::Code => {
            let mut cur_start: Option<(usize, String)> = None;
            for (idx, seg) in segments.iter().enumerate() {
                let line = seg.trim_end_matches(['\n', '\r']);
                if builtins_code::looks_like_code_symbol(line) {
                    if let Some((s_idx, head)) = cur_start.take() {
                        let bs = line_starts[s_idx];
                        let be = line_starts[idx];
                        chunks.push(Chunk {
                            start_line: s_idx + 1,
                            end_line: idx,
                            level: 1,
                            heading: head.clone(),
                            breadcrumb: head,
                            preview: extract_preview(&text[bs..be], true),
                            is_boilerplate: false,
                            has_code: true,
                            byte_start: bs,
                            byte_end: be,
                        });
                    } else if idx > 0 && !text[0..line_starts[idx]].trim().is_empty() {
                        chunks.push(Chunk {
                            start_line: 1,
                            end_line: idx,
                            level: 0,
                            heading: "(imports/header)".into(),
                            breadcrumb: "(imports/header)".into(),
                            preview: extract_preview(&text[0..line_starts[idx]], false),
                            is_boilerplate: false,
                            has_code: true,
                            byte_start: 0,
                            byte_end: line_starts[idx],
                        });
                    }
                    let trimmed = line.trim();
                    let label = if trimmed.len() > 80 {
                        format!("{}…", &trimmed[..output::floor_char_boundary(trimmed, 79)])
                    } else {
                        trimmed.to_string()
                    };
                    cur_start = Some((idx, label));
                }
            }
            if let Some((s_idx, head)) = cur_start {
                let bs = line_starts[s_idx];
                chunks.push(Chunk {
                    start_line: s_idx + 1,
                    end_line: segments.len(),
                    level: 1,
                    heading: head.clone(),
                    breadcrumb: head,
                    preview: extract_preview(&text[bs..], true),
                    is_boilerplate: false,
                    has_code: true,
                    byte_start: bs,
                    byte_end: text.len(),
                });
            }
        }
        DocKind::Diff => {
            let mut cur: Option<(usize, u8, String, String)> = None;
            let mut cur_file = String::new();
            for (idx, seg) in segments.iter().enumerate() {
                let line = seg.trim_end_matches(['\n', '\r']);
                let header_opt = if line.starts_with("diff --git ") {
                    cur_file = line.split_whitespace().last().unwrap_or(line).to_string();
                    Some((1u8, line.to_string(), cur_file.clone()))
                } else if line.starts_with("--- ") && cur_file.is_empty() {
                    cur_file = line.trim_start_matches("--- ").to_string();
                    Some((1u8, line.to_string(), cur_file.clone()))
                } else if line.starts_with("@@ ") {
                    let bc = if cur_file.is_empty() {
                        line.to_string()
                    } else {
                        format!("{cur_file} > {line}")
                    };
                    Some((2u8, line.to_string(), bc))
                } else {
                    None
                };
                if let Some((lvl, hd, bc)) = header_opt {
                    if let Some((s_idx, plvl, phd, pbc)) = cur.take() {
                        let bs = line_starts[s_idx];
                        let be = line_starts[idx];
                        chunks.push(Chunk {
                            start_line: s_idx + 1,
                            end_line: idx,
                            level: plvl,
                            heading: phd,
                            breadcrumb: pbc,
                            preview: extract_preview(&text[bs..be], true),
                            is_boilerplate: false,
                            has_code: true,
                            byte_start: bs,
                            byte_end: be,
                        });
                    }
                    cur = Some((idx, lvl, hd, bc));
                }
            }
            if let Some((s_idx, plvl, phd, pbc)) = cur {
                let bs = line_starts[s_idx];
                chunks.push(Chunk {
                    start_line: s_idx + 1,
                    end_line: segments.len(),
                    level: plvl,
                    heading: phd,
                    breadcrumb: pbc,
                    preview: extract_preview(&text[bs..], true),
                    is_boilerplate: false,
                    has_code: true,
                    byte_start: bs,
                    byte_end: text.len(),
                });
            }
        }
        _ => {}
    }

    // Fallback or Flat / Table / BuildLog / Json -> paragraph-aware blocks (~15-30 lines)
    if chunks.is_empty() {
        let mut ft = FenceTracker::default();
        let mut cur_start = 0usize;
        let mut cur_has_code = false;
        for (idx, seg) in segments.iter().enumerate() {
            let line = seg.trim_end_matches(['\n', '\r']);
            let in_fence = ft.feed_line(line);
            if in_fence {
                cur_has_code = true;
            }
            let tr = line.trim();
            let is_break = !in_fence && (tr.is_empty() || tr == "---");
            let cur_len = idx.saturating_sub(cur_start) + 1;
            let at_eof = idx + 1 == segments.len();
            if (is_break && cur_len >= 12) || cur_len >= 32 || at_eof {
                let end_idx = idx + 1;
                let bs = line_starts[cur_start];
                let be = line_starts[end_idx];
                if !text[bs..be].trim().is_empty() {
                    let prev = extract_preview(&text[bs..be], false);
                    chunks.push(Chunk {
                        start_line: cur_start + 1,
                        end_line: end_idx,
                        level: 0,
                        heading: String::new(),
                        breadcrumb: String::new(),
                        preview: prev,
                        is_boilerplate: false,
                        has_code: cur_has_code,
                        byte_start: bs,
                        byte_end: be,
                    });
                }
                cur_start = end_idx;
                cur_has_code = false;
            }
        }
    }
    chunks
}

pub(crate) fn split_for_bm25(text: &str, chunks: &[Chunk]) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(chunks.len());
    for c in chunks {
        if c.end_line.saturating_sub(c.start_line) < 35 {
            out.push(c.clone());
            continue;
        }
        let slice = &text[c.byte_start..c.byte_end];
        let segs: Vec<&str> = slice.split_inclusive('\n').collect();
        let mut offsets = Vec::with_capacity(segs.len() + 1);
        let mut off = c.byte_start;
        for s in &segs {
            offsets.push(off);
            off += s.len();
        }
        offsets.push(off);

        let mut ft = FenceTracker::default();
        let mut sub_start = 0usize;
        for (i, s) in segs.iter().enumerate() {
            let line = s.trim_end_matches(['\n', '\r']);
            let in_fence = ft.feed_line(line);
            let sub_len = i.saturating_sub(sub_start) + 1;
            let is_blank = !in_fence && line.trim().is_empty();
            let at_eof = i + 1 == segs.len();
            if (is_blank && sub_len >= 16) || sub_len >= 35 || at_eof {
                let end_i = i + 1;
                let bs = offsets[sub_start];
                let be = offsets[end_i];
                if !text[bs..be].trim().is_empty() {
                    out.push(Chunk {
                        start_line: c.start_line + sub_start,
                        end_line: c.start_line + i,
                        level: c.level,
                        heading: c.heading.clone(),
                        breadcrumb: c.breadcrumb.clone(),
                        preview: extract_preview(&text[bs..be], sub_start == 0 && !c.heading.is_empty()),
                        is_boilerplate: c.is_boilerplate,
                        has_code: c.has_code,
                        byte_start: bs,
                        byte_end: be,
                    });
                }
                sub_start = end_i;
            }
        }
    }
    out
}

// ============================================================================
// 3. Identifier-Aware Pure-Rust BM25 + Breadcrumbs
// ============================================================================

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "how", "what",
    "does", "into", "your", "have", "can", "not", "use", "using", "about", "when", "where",
    "which", "but", "all", "any", "its", "our", "out",
];

fn is_stopword(t: &str) -> bool {
    STOPWORDS.contains(&t)
}

fn push_ident_parts(raw: &str, out: &mut Vec<String>) {
    let lower_full = raw.to_lowercase();
    let has_non_ascii = !raw.is_ascii();
    if lower_full.chars().count() >= 2 || has_non_ascii {
        out.push(lower_full.clone());
    }
    if !raw.contains('_') && !raw.chars().any(|c| c.is_ascii_uppercase()) {
        return;
    }

    let chars: Vec<char> = raw.chars().collect();
    let mut part = String::new();
    let flush_part = |p: &mut String, out: &mut Vec<String>| {
        if !p.is_empty() {
            let lp = p.to_lowercase();
            if lp.chars().count() >= 2 && lp != lower_full {
                out.push(lp);
            }
            p.clear();
        }
    };

    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            flush_part(&mut part, out);
            continue;
        }
        if idx > 0 && !part.is_empty() {
            let prev = chars[idx - 1];
            let next_lower = chars.get(idx + 1).is_some_and(|n| n.is_lowercase());
            let camel_split = (prev.is_lowercase() && ch.is_uppercase())
                || (prev.is_uppercase() && ch.is_uppercase() && next_lower)
                || (prev.is_alphabetic() != ch.is_alphabetic());
            if camel_split {
                flush_part(&mut part, out);
            }
        }
        part.push(ch);
    }
    flush_part(&mut part, out);
}

pub(crate) fn tokenize_bm25(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut run = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            run.push(ch);
        } else if !run.is_empty() {
            push_ident_parts(&run, &mut tokens);
            run.clear();
        }
    }
    if !run.is_empty() {
        push_ident_parts(&run, &mut tokens);
    }
    tokens
}

fn query_terms(query: &str) -> Vec<String> {
    let raw = tokenize_bm25(query);
    let filtered: Vec<String> = raw
        .iter()
        .filter(|t| !is_stopword(t))
        .cloned()
        .collect();
    let mut base = if filtered.is_empty() { raw } else { filtered };
    let mut seen = HashSet::new();
    base.retain(|t| seen.insert(t.clone()));
    base
}

fn find_chunk_breadcrumb(chunks: &[Chunk], line_1based: usize) -> Option<&str> {
    let pos = chunks.partition_point(|c| c.end_line < line_1based);
    let c = chunks.get(pos)?;
    if c.start_line <= line_1based && line_1based <= c.end_line && !c.breadcrumb.is_empty() {
        Some(c.breadcrumb.as_str())
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub enum JumpHint {
    Web { url: String, compact_only: bool },
    SpillFile { path: String, is_batch: bool },
    None,
}

fn format_jump_line(
    hint: &JumpHint,
    budget_bytes: usize,
    sample_range: Option<(usize, usize)>,
    sample_section: Option<&str>,
    is_json: bool,
) -> String {
    let (s, e) = sample_range.unwrap_or((1, 80));
    match hint {
        JumpHint::None => String::new(),
        JumpHint::Web { url, compact_only } => {
            if *compact_only || budget_bytes < 1_500 {
                if is_json {
                    "[re-run with --query \"...\" | --find \"...\"]".to_string()
                } else if let Some(sec) = sample_section {
                    format!("[re-run with --lines {s}-{e} | --section \"{sec}\" | --query \"...\"]")
                } else {
                    format!("[re-run with --lines {s}-{e} | --query \"...\"]")
                }
            } else if is_json {
                format!("[inspect with `fetch \"{url}\" --find \"...\"` or pipe to `jq`]")
            } else if let Some(sec) = sample_section {
                format!("[jump: `fetch \"{url}\" --lines {s}-{e}` | `--section \"{sec}\"` | `--query \"...\"`]")
            } else {
                format!("[jump: `fetch \"{url}\" --lines {s}-{e}` | `--query \"...\"`]")
            }
        }
        JumpHint::SpillFile { path, is_batch } => {
            if *is_batch {
                if budget_bytes < 1_500 {
                    format!("[see batch spill L{s}-{e}]")
                } else {
                    format!("[see full batch file below (L{s}-{e})]")
                }
            } else if is_json {
                format!("[full output saved to: {path} — inspect with `jq` / `rg`]")
            } else {
                format!("[full output saved to: {path} — inspect with `slice <path>:{s}-{e}` or `rg`]")
            }
        }
    }
}

fn format_section_index(
    chunks: &[Chunk],
    excluded_starts: &HashSet<usize>,
    line_offset: usize,
    max_bytes: usize,
) -> String {
    if max_bytes < 48 || chunks.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    let mut used = "Unshown: ".len();
    for c in chunks {
        if c.heading.is_empty() || c.is_boilerplate || excluded_starts.contains(&c.start_line) {
            continue;
        }
        let s = c.start_line + line_offset;
        let e = c.end_line + line_offset;
        let item = format!("L{s}-{e} {}", c.heading);
        let sep = if parts.is_empty() { 0 } else { 3 };
        if used + sep + item.len() > max_bytes {
            break;
        }
        used += sep + item.len();
        parts.push(item);
        if parts.len() >= 8 {
            break;
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("Unshown: {}", parts.join(" | "))
    }
}

struct QueryTfScratch {
    raw: String,
    full: String,
    part: String,
    low: String,
}

fn bump_query_tf(token: &str, index: &HashMap<&str, usize>, tf: &mut [f64], weight: f64) {
    if let Some(&i) = index.get(token) {
        tf[i] += weight;
    }
}

fn lower_into(raw: &str, dest: &mut String) {
    dest.clear();
    if raw.is_ascii() {
        dest.extend(raw.bytes().map(|b| b.to_ascii_lowercase() as char));
    } else {
        for ch in raw.chars() {
            for c in ch.to_lowercase() {
                dest.push(c);
            }
        }
    }
}

fn char_len_fast(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.chars().count()
    }
}

fn flush_ident_part(
    part: &mut String,
    low: &mut String,
    full_lower: &str,
    index: &HashMap<&str, usize>,
    tf: &mut [f64],
    weight: f64,
) -> usize {
    if part.is_empty() {
        return 0;
    }
    lower_into(part, low);
    part.clear();
    if char_len_fast(low) >= 2 && low.as_str() != full_lower {
        bump_query_tf(low, index, tf, weight);
        1
    } else {
        0
    }
}

fn feed_ident(
    scratch: &mut QueryTfScratch,
    index: &HashMap<&str, usize>,
    tf: &mut [f64],
    weight: f64,
) -> usize {
    let raw_is_ascii = scratch.raw.is_ascii();
    let has_underscore = scratch.raw.as_bytes().contains(&b'_');
    let has_upper = scratch.raw.bytes().any(|b| b.is_ascii_uppercase());
    if raw_is_ascii && !has_upper && !has_underscore {
        if scratch.raw.len() >= 2 {
            bump_query_tf(&scratch.raw, index, tf, weight);
            return 1;
        }
        return 0;
    }

    lower_into(&scratch.raw, &mut scratch.full);
    let mut emitted = 0usize;
    if char_len_fast(&scratch.full) >= 2 || !raw_is_ascii {
        emitted += 1;
        bump_query_tf(&scratch.full, index, tf, weight);
    }
    if !has_underscore && !has_upper {
        return emitted;
    }

    scratch.part.clear();
    let mut chars = scratch.raw.chars().peekable();
    let mut prev: Option<char> = None;
    while let Some(ch) = chars.next() {
        if ch == '_' {
            emitted += flush_ident_part(
                &mut scratch.part,
                &mut scratch.low,
                &scratch.full,
                index,
                tf,
                weight,
            );
            prev = Some(ch);
            continue;
        }
        if let Some(p) = prev {
            if !scratch.part.is_empty() {
                let next_lower = chars.peek().is_some_and(|n| n.is_lowercase());
                let camel_split = (p.is_lowercase() && ch.is_uppercase())
                    || (p.is_uppercase() && ch.is_uppercase() && next_lower)
                    || (p.is_alphabetic() != ch.is_alphabetic());
                if camel_split {
                    emitted += flush_ident_part(
                        &mut scratch.part,
                        &mut scratch.low,
                        &scratch.full,
                        index,
                        tf,
                        weight,
                    );
                }
            }
        }
        scratch.part.push(ch);
        prev = Some(ch);
    }
    emitted += flush_ident_part(
        &mut scratch.part,
        &mut scratch.low,
        &scratch.full,
        index,
        tf,
        weight,
    );
    emitted
}

fn accumulate_query_tf(
    text: &str,
    index: &HashMap<&str, usize>,
    tf: &mut [f64],
    weight: f64,
    scratch: &mut QueryTfScratch,
) -> usize {
    let mut emitted = 0usize;
    scratch.raw.clear();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            scratch.raw.push(ch);
        } else if !scratch.raw.is_empty() {
            emitted += feed_ident(scratch, index, tf, weight);
            scratch.raw.clear();
        }
    }
    if !scratch.raw.is_empty() {
        emitted += feed_ident(scratch, index, tf, weight);
        scratch.raw.clear();
    }
    emitted
}

fn contains_query_phrase(hay: &str, query: &str) -> bool {
    let q = query.trim();
    if q.is_ascii() {
        if q.len() < 3 || hay.len() < q.len() {
            return false;
        }
        let nb = q.as_bytes();
        return hay
            .as_bytes()
            .windows(nb.len())
            .any(|w| w.eq_ignore_ascii_case(nb));
    }
    let q_low = q.to_lowercase();
    q_low.len() >= 3 && hay.to_lowercase().contains(&q_low)
}

pub(crate) fn extract_query_chunks(
    text: &str,
    query: &str,
    budget_bytes: usize,
    kind_hint: Option<&str>,
    line_offset: usize,
    jump_hint: &JumpHint,
) -> String {
    let kind = classify_doc(text, kind_hint);
    let base_chunks = parse_chunks(text, kind);
    let sub_chunks = split_for_bm25(text, &base_chunks);
    let terms = query_terms(query);

    if sub_chunks.is_empty() || terms.is_empty() {
        let mut res = format!("[no searchable query terms for '{query}']\n");
        if budget_bytes > 0 {
            res.push_str(&smart_digest(
                text,
                budget_bytes.saturating_sub(res.len()),
                kind_hint,
                line_offset,
                jump_hint,
            ));
            return truncate_utf8_fence_safe(&res, budget_bytes);
        }
        return res;
    }

    let k = terms.len();
    let n_docs_usize = sub_chunks.len();
    let n_docs = n_docs_usize as f64;
    let mut term_index: HashMap<&str, usize> = HashMap::with_capacity(k);
    for (i, term) in terms.iter().enumerate() {
        term_index.insert(term.as_str(), i);
    }
    let mut tf = vec![0.0f64; n_docs_usize * k];
    let mut doc_lens = Vec::with_capacity(n_docs_usize);
    let mut df = vec![0usize; k];
    let mut total_len = 0usize;
    let mut scratch = QueryTfScratch {
        raw: String::new(),
        full: String::new(),
        part: String::new(),
        low: String::new(),
    };

    for (ci, c) in sub_chunks.iter().enumerate() {
        let slot = &mut tf[ci * k..(ci + 1) * k];
        let doc_len = accumulate_query_tf(
            &text[c.byte_start..c.byte_end],
            &term_index,
            slot,
            1.0,
            &mut scratch,
        )
        .max(1);
        if !c.breadcrumb.is_empty() {
            accumulate_query_tf(&c.breadcrumb, &term_index, slot, 2.5, &mut scratch);
        }
        total_len += doc_len;
        for (i, &count) in slot.iter().enumerate() {
            if count > 0.0 {
                df[i] += 1;
            }
        }
        doc_lens.push(doc_len);
    }

    let avg_len = (total_len as f64 / n_docs).max(1.0);
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n_docs_usize);

    for (idx, &doc_len) in doc_lens.iter().enumerate() {
        let slot = &tf[idx * k..(idx + 1) * k];
        let mut score = 0.0f64;
        for ti in 0..k {
            let tfv = slot[ti];
            if tfv <= 0.0 {
                continue;
            }
            let term_df = if df[ti] == 0 { 1.0 } else { df[ti] as f64 };
            let idf = ((n_docs - term_df + 0.5) / (term_df + 0.5) + 1.0).ln().max(0.1);
            let k1 = 1.2;
            let b = 0.75;
            let denom = tfv + k1 * (1.0 - b + b * (doc_len as f64 / avg_len));
            score += idf * (tfv * (k1 + 1.0)) / denom;
        }
        if score > 0.0 {
            if contains_query_phrase(
                &text[sub_chunks[idx].byte_start..sub_chunks[idx].byte_end],
                query,
            ) {
                score += 2.0;
            }
            if sub_chunks[idx].is_boilerplate {
                score *= 0.65;
            }
            scored.push((idx, score));
        }
    }

    if scored.is_empty() {
        let header = format!("[no matches for query '{query}' — showing document map]\n");
        let digest = smart_digest(
            text,
            if budget_bytes == 0 {
                4096
            } else {
                budget_bytes.saturating_sub(header.len()).max(128)
            },
            kind_hint,
            line_offset,
            jump_hint,
        );
        let out = format!("{header}{digest}");
        return if budget_bytes > 0 {
            truncate_utf8_fence_safe(&out, budget_bytes)
        } else {
            out
        };
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| sub_chunks[a.0].start_line.cmp(&sub_chunks[b.0].start_line))
    });

    let eff_budget = if budget_bytes == 0 { 12_000 } else { budget_bytes };
    let jump_str = format_jump_line(jump_hint, eff_budget, None, None, kind == DocKind::Json);
    let reserved_footer = jump_str.len() + 260;
    let body_budget = eff_budget.saturating_sub(reserved_footer).max(eff_budget / 2);

    let mut chosen_indices = Vec::new();
    let mut used_bytes = 0usize;
    for &(idx, _) in &scored {
        let c = &sub_chunks[idx];
        let raw_slice = text[c.byte_start..c.byte_end].trim();
        let hdr_len = c.breadcrumb.len() + 32;
        if chosen_indices.is_empty() {
            chosen_indices.push(idx);
            used_bytes += (raw_slice.len() + hdr_len).min(body_budget);
        } else if used_bytes + raw_slice.len() + hdr_len + 4 <= body_budget {
            chosen_indices.push(idx);
            used_bytes += raw_slice.len() + hdr_len + 4;
        }
        if chosen_indices.len() >= 8 {
            break;
        }
    }

    // Re-sort top-K hits into document reading order
    chosen_indices.sort_unstable_by_key(|&idx| sub_chunks[idx].start_line);

    let mut excluded = HashSet::new();
    let mut out = String::new();
    let per_hit_fallback_cap = body_budget.max(180);

    for (pos, &idx) in chosen_indices.iter().enumerate() {
        if pos > 0 {
            out.push_str("\n---\n");
        }
        let c = &sub_chunks[idx];
        excluded.insert(c.start_line);
        let s = c.start_line + line_offset;
        let e = c.end_line + line_offset;
        let tag = if c.breadcrumb.is_empty() {
            format!("[in: L{s}-{e}]\n")
        } else {
            format!("[in: {} (L{s}-{e})]\n", c.breadcrumb)
        };
        out.push_str(&tag);
        let raw_slice = text[c.byte_start..c.byte_end].trim();
        let avail = eff_budget
            .saturating_sub(out.len() + jump_str.len() + 32)
            .min(per_hit_fallback_cap);
        let snippet = if raw_slice.len() <= avail {
            let mut ft = FenceTracker::default();
            for l in raw_slice.lines() {
                ft.feed_line(l);
            }
            if let Some(close) = ft.closing_fence() {
                format!("{raw_slice}\n{close}")
            } else {
                raw_slice.to_string()
            }
        } else {
            truncate_utf8_fence_safe(raw_slice, avail)
        };
        out.push_str(&snippet);
        out.push('\n');
    }

    let rem_space = eff_budget.saturating_sub(out.len() + jump_str.len() + 8);
    let index_line = format_section_index(&base_chunks, &excluded, line_offset, rem_space);
    if !index_line.is_empty() {
        out.push('\n');
        out.push_str(&index_line);
    }
    if !jump_str.is_empty() && out.len() + jump_str.len() + 2 <= eff_budget {
        out.push('\n');
        out.push_str(&jump_str);
    }

    if budget_bytes > 0 && out.len() > budget_bytes {
        truncate_utf8_fence_safe(&out, budget_bytes)
    } else {
        out
    }
}

pub(crate) fn extract_find_with_breadcrumbs(
    text: &str,
    pattern: &str,
    line_offset: usize,
) -> Result<String, (i32, String)> {
    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(true)
        .build(pattern)
        .map_err(|e| (2, format!("fetch --find: invalid regex '{pattern}': {e}")))?;

    let kind = classify_doc(text, None);
    let chunks = parse_chunks(text, kind);
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Ok(format!("[no matches for '{pattern}']"));
    }

    let mut windows: Vec<(usize, usize)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if matcher.is_match(line.as_bytes()).unwrap_or(false) {
            let lo = idx.saturating_sub(2);
            let hi = (idx + 2).min(lines.len() - 1);
            if let Some(last) = windows.last_mut() {
                if lo <= last.1 + 1 {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            windows.push((lo, hi));
        }
    }

    if windows.is_empty() {
        return Ok(format!("[no matches for '{pattern}']"));
    }

    let mut out = String::new();
    for (pos, (lo, hi)) in windows.into_iter().enumerate() {
        if pos > 0 {
            out.push_str("\n---\n");
        }
        let s = lo + 1 + line_offset;
        let e = hi + 1 + line_offset;
        if let Some(bc) = find_chunk_breadcrumb(&chunks, lo + 1) {
            out.push_str(&format!("[in: {bc} (L{s}-{e})]\n"));
        } else {
            out.push_str(&format!("[in: L{s}-{e}]\n"));
        }
        for line in &lines[lo..=hi] {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

// ============================================================================
// 4. Unified Budget-Adaptive `smart_digest` (Zoom 0-3 + 4 Detectors)
// ============================================================================

fn json_skeleton(val: &Value, depth: usize) -> Value {
    const MAX_DEPTH: usize = 4;
    const MAX_KEYS: usize = 12;
    const MAX_STR_BYTES: usize = 80;

    match val {
        Value::Null | Value::Bool(_) | Value::Number(_) => val.clone(),
        Value::String(s) => {
            if s.len() <= MAX_STR_BYTES {
                Value::String(s.clone())
            } else {
                let cut = output::floor_char_boundary(s, MAX_STR_BYTES - 1);
                Value::String(format!("{}…", &s[..cut]))
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Value::Array(Vec::new());
            }
            if depth >= MAX_DEPTH {
                return Value::String(format!("[array: {} items]", arr.len()));
            }
            let sample_count = if arr[0].is_object() || arr[0].is_array() { 1 } else { arr.len().min(3) };
            let mut out: Vec<Value> = arr[..sample_count]
                .iter()
                .map(|item| json_skeleton(item, depth + 1))
                .collect();
            if arr.len() > sample_count {
                out.push(Value::String(format!("… (+{} more items)", arr.len() - sample_count)));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            if depth >= MAX_DEPTH {
                return Value::String(format!("{{object: {} keys}}", map.len()));
            }
            let mut out = Map::new();
            for (k, v) in map.iter().take(MAX_KEYS) {
                out.insert(k.clone(), json_skeleton(v, depth + 1));
            }
            if map.len() > MAX_KEYS {
                out.insert(
                    "…".to_string(),
                    Value::String(format!("+{} more keys", map.len() - MAX_KEYS)),
                );
            }
            Value::Object(out)
        }
    }
}

fn digest_json(text: &str, budget_bytes: usize, jump_hint: &JumpHint) -> String {
    let trimmed = text.trim();
    let total_bytes = text.len();
    let total_lines = text.lines().count().max(1);
    let jump = format_jump_line(jump_hint, budget_bytes, None, None, true);

    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        let shape = match &val {
            Value::Array(a) => format!("array({} items)", a.len()),
            Value::Object(m) => format!("object({} keys)", m.len()),
            _ => "value".to_string(),
        };
        let skel = json_skeleton(&val, 0);
        let pretty = serde_json::to_string_pretty(&skel).unwrap_or_else(|_| skel.to_string());
        let hdr = format!("[json {shape} · {total_bytes}B, {total_lines} lines]\n");
        let max_body = budget_bytes.saturating_sub(hdr.len() + jump.len() + 4);
        let body = if pretty.len() <= max_body {
            pretty
        } else {
            truncate_utf8_fence_safe(&pretty, max_body)
        };
        return if jump.is_empty() {
            format!("{hdr}{body}")
        } else {
            format!("{hdr}{body}\n{jump}")
        };
    }

    // Try NDJSON
    let lines: Vec<&str> = trimmed.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() >= 2 {
        if let Ok(first_v) = serde_json::from_str::<Value>(lines[0].trim()) {
            let skel = json_skeleton(&first_v, 0);
            let p1 = serde_json::to_string_pretty(&skel).unwrap_or_default();
            let hdr = format!("[ndjson: {} records · {total_bytes}B]\nfirst record:\n", lines.len());
            let mut body = hdr + &p1;
            if let Ok(last_v) = serde_json::from_str::<Value>(lines.last().unwrap().trim()) {
                let sk_last = json_skeleton(&last_v, 0);
                let plast = serde_json::to_string(&sk_last).unwrap_or_default();
                body.push_str(&format!("\nlast record: {plast}"));
            }
            let max_body = budget_bytes.saturating_sub(jump.len() + 2);
            let capped = truncate_utf8_fence_safe(&body, max_body);
            return if jump.is_empty() {
                capped
            } else {
                format!("{capped}\n{jump}")
            };
        }
    }

    // Truncated / malformed JSON fallback
    let hdr = format!("[json preview · {total_bytes}B (incomplete or invalid JSON)]\n");
    let avail = budget_bytes.saturating_sub(hdr.len() + jump.len() + 2);
    let preview = truncate_utf8_fence_safe(trimmed, avail);
    if jump.is_empty() {
        format!("{hdr}{preview}")
    } else {
        format!("{hdr}{preview}\n{jump}")
    }
}

fn digest_table(text: &str, budget_bytes: usize, line_offset: usize, jump_hint: &JumpHint) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let jump = format_jump_line(
        jump_hint,
        budget_bytes,
        Some((1 + line_offset, total.min(40) + line_offset)),
        None,
        false,
    );
    if total == 0 {
        return String::new();
    }

    let mut out = format!("[table: {total} rows]\n");
    let header_end = if total >= 2 && lines[1].trim().starts_with('|') && lines[1].contains("---") {
        2
    } else {
        1
    };
    for l in &lines[..header_end] {
        out.push_str(l);
        out.push('\n');
    }

    let tail_row = lines.last().copied().unwrap_or("");
    let reserve = tail_row.len() + jump.len() + 64;
    let body_cap = budget_bytes.saturating_sub(reserve);
    let mut kept_rows = header_end;
    for l in lines.iter().take(total.saturating_sub(1)).skip(header_end) {
        if kept_rows - header_end >= 8 || out.len() + l.len() + 1 > body_cap {
            break;
        }
        out.push_str(l);
        out.push('\n');
        kept_rows += 1;
    }

    let omitted = total.saturating_sub(kept_rows + 1);
    if omitted > 0 {
        out.push_str(&format!(
            "... (+{omitted} rows omitted; lines L{}-L{}) ...\n",
            kept_rows + 1 + line_offset,
            total.saturating_sub(1) + line_offset
        ));
    }
    if total > kept_rows {
        out.push_str(tail_row);
        out.push('\n');
    }
    if !jump.is_empty() {
        out.push_str(&jump);
    }
    truncate_utf8_fence_safe(&out, budget_bytes)
}

fn digest_build_log(
    text: &str,
    budget_bytes: usize,
    line_offset: usize,
    jump_hint: &JumpHint,
) -> String {
    let folded = output::fold_compact(text);
    let total_lines = text.lines().count().max(1);
    let jump = format_jump_line(
        jump_hint,
        budget_bytes,
        Some((total_lines.saturating_sub(60).max(1) + line_offset, total_lines + line_offset)),
        None,
        false,
    );
    if folded.len() + jump.len() + 2 <= budget_bytes {
        return if jump.is_empty() {
            folded
        } else if folded.ends_with('\n') {
            format!("{folded}{jump}")
        } else {
            format!("{folded}\n{jump}")
        };
    }

    let lines: Vec<&str> = text.lines().collect();
    let mut crit_lines = Vec::new();
    let mut folded_progress = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let tr = line.trim();
        if output::is_build_chatter(tr) || output::is_passing_test_line(tr) {
            folded_progress += 1;
        } else if output::is_critical_signal_line(tr) {
            crit_lines.push(format!("L{}: {}", idx + 1 + line_offset, line.trim_end()));
        }
    }

    let mut out = format!(
        "[build/test log: {} lines, {} folded progress, {} diagnostic lines]\n",
        lines.len(),
        folded_progress,
        crit_lines.len()
    );
    let tail_budget = (budget_bytes / 3).max(160);
    let crit_cap = budget_bytes.saturating_sub(tail_budget + jump.len() + 24);
    for c in crit_lines {
        if out.len() + c.len() + 1 > crit_cap {
            out.push_str("... [more diagnostics omitted]\n");
            break;
        }
        out.push_str(&c);
        out.push('\n');
    }
    let tail_lines: Vec<&str> = lines.iter().rev().take(12).copied().collect();
    let mut tail_str = String::new();
    for l in tail_lines.into_iter().rev() {
        tail_str.push_str(l);
        tail_str.push('\n');
    }
    let rem = budget_bytes.saturating_sub(out.len() + jump.len() + 8);
    if !tail_str.is_empty() && rem > 32 {
        out.push_str("--- tail ---\n");
        out.push_str(&truncate_utf8_fence_safe(&tail_str, rem.saturating_sub(14)));
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    if !jump.is_empty() {
        out.push_str(&jump);
    }
    truncate_utf8_fence_safe(&out, budget_bytes)
}

fn sibling_prefix_key(heading: &str) -> Option<String> {
    let stripped = heading.trim().trim_start_matches('#').trim();
    if stripped.is_empty() {
        return None;
    }
    if let Some(first) = stripped.split_whitespace().next() {
        let low = first.to_ascii_lowercase();
        if low.starts_with("v0.")
            || low.starts_with("v1.")
            || low.starts_with("v2.")
            || low.starts_with("[0.")
            || low.starts_with("[1.")
            || low.starts_with("[2.")
            || low.starts_with("202")
        {
            return Some("__version_entry__".to_string());
        }
        return Some(low);
    }
    None
}

struct MapItem<'a> {
    start_line: usize,
    end_line: usize,
    level: u8,
    heading: &'a str,
    preview: &'a str,
    folded_boilerplate: usize,
    hidden_sub: usize,
}

fn render_map_pass(
    chunks: &[Chunk],
    start_idx: usize,
    line_offset: usize,
    max_level: u8,
    include_previews: bool,
) -> Vec<String> {
    let mut items: Vec<MapItem<'_>> = Vec::new();
    let mut i = start_idx;
    while i < chunks.len() {
        let c = &chunks[i];
        if c.level > max_level {
            if let Some(last) = items.last_mut() {
                if last.folded_boilerplate == 0 {
                    last.end_line = last.end_line.max(c.end_line);
                    last.hidden_sub += 1;
                }
            }
            i += 1;
            continue;
        }
        if c.is_boilerplate {
            let mut end_line = c.end_line;
            let mut sub_count = 0usize;
            let mut j = i + 1;
            while j < chunks.len()
                && chunks[j].is_boilerplate
                && (c.level == 0 || chunks[j].level == 0 || chunks[j].level > c.level)
            {
                end_line = chunks[j].end_line;
                sub_count += 1;
                j += 1;
            }
            items.push(MapItem {
                start_line: c.start_line,
                end_line,
                level: c.level,
                heading: &c.heading,
                preview: "",
                folded_boilerplate: sub_count.max(1),
                hidden_sub: 0,
            });
            i = j;
            continue;
        }

        let mut end_line = c.end_line;
        let mut hidden_sub = 0usize;
        let mut j = i + 1;
        while j < chunks.len() && chunks[j].level > max_level {
            end_line = chunks[j].end_line;
            hidden_sub += 1;
            j += 1;
        }
        items.push(MapItem {
            start_line: c.start_line,
            end_line,
            level: c.level,
            heading: &c.heading,
            preview: &c.preview,
            folded_boilerplate: 0,
            hidden_sub,
        });
        i = j;
    }

    let format_item = |item: &MapItem<'_>| -> String {
        let s = item.start_line + line_offset;
        let e = item.end_line + line_offset;
        if item.folded_boilerplate > 0 {
            return format!(
                "L{s}-{e} {} [{} subheadings folded]",
                item.heading, item.folded_boilerplate
            );
        }
        let mut line = format!("L{s}-{e} {}", item.heading);
        if item.hidden_sub > 0 {
            line.push_str(&format!(" [+{} subsections]", item.hidden_sub));
        }
        if include_previews
            && !item.preview.is_empty()
            && !item.preview.eq_ignore_ascii_case(item.heading)
        {
            line.push_str(&format!(" — {}", item.preview));
        }
        line
    };

    let mut lines: Vec<String> = Vec::with_capacity(items.len());
    let mut k = 0usize;
    while k < items.len() {
        let it = &items[k];
        if it.folded_boilerplate > 0 {
            lines.push(format_item(it));
            k += 1;
            continue;
        }
        if let Some(ref key) = sibling_prefix_key(it.heading) {
            let mut end_run = k + 1;
            while end_run < items.len()
                && items[end_run].level == it.level
                && items[end_run].folded_boilerplate == 0
                && sibling_prefix_key(items[end_run].heading).as_deref() == Some(key.as_str())
            {
                end_run += 1;
            }
            let run_len = end_run - k;
            if run_len >= 5 {
                let keep_head = if key == "__version_entry__" { 2 } else { 3 };
                for sub in &items[k..k + keep_head] {
                    lines.push(format_item(sub));
                }
                let mid_s = items[k + keep_head].start_line + line_offset;
                let mid_e = items[end_run - 2].end_line + line_offset;
                let folded_cnt = run_len - keep_head - 1;
                lines.push(format!(
                    "  [+{folded_cnt} more '{}' sibling sections, L{mid_s}-{mid_e}]",
                    if key == "__version_entry__" { "version" } else { key.as_str() }
                ));
                let last = &items[end_run - 1];
                lines.push(format_item(last));
                k = end_run;
                continue;
            }
        }
        lines.push(format_item(it));
        k += 1;
    }
    lines
}

fn format_gist_map(
    chunks: &[Chunk],
    start_idx: usize,
    kind: DocKind,
    line_offset: usize,
    map_budget: usize,
) -> (String, Option<u8>) {
    if chunks.len() <= start_idx || map_budget < 40 {
        return (String::new(), None);
    }

    let passes: &[(u8, bool)] = match kind {
        DocKind::Code => &[(6, true), (2, true), (1, true), (1, false)],
        _ => &[(6, true), (4, true), (3, true), (2, true), (2, false)],
    };

    let mut fallback_lines = Vec::new();
    let mut fallback_level: Option<u8> = None;

    for &(max_lvl, inc_prev) in passes {
        let lines = render_map_pass(chunks, start_idx, line_offset, max_lvl, inc_prev);
        let total_len: usize = lines.iter().map(|l| l.len()).sum::<usize>()
            + lines.len().saturating_sub(1);
        let lvl_tag = if max_lvl < 6 { Some(max_lvl) } else { None };
        if total_len <= map_budget {
            return (lines.join("\n"), lvl_tag);
        }
        fallback_lines = lines;
        fallback_level = lvl_tag;
    }

    let mut out = String::new();
    for (shown, l) in fallback_lines.iter().enumerate() {
        let need = l.len() + usize::from(!out.is_empty());
        if out.len() + need > map_budget.saturating_sub(28) {
            let remaining = fallback_lines.len() - shown;
            if remaining > 0 {
                let note = format!("\n... (+{remaining} more sections)");
                if out.len() + note.len() <= map_budget {
                    out.push_str(&note);
                }
            }
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(l);
    }
    (out, fallback_level)
}

fn digest_flat_thread(
    text: &str,
    chunks: &[Chunk],
    budget_bytes: usize,
    line_offset: usize,
    jump_hint: &JumpHint,
) -> String {
    let total_lines = text.lines().count().max(1);
    let est_lead_cap = (budget_bytes * 36) / 100;
    let est_lead = truncate_utf8_fence_safe(text.trim_start(), est_lead_cap);
    let est_lead_end = est_lead.lines().count().max(1);
    let js = (est_lead_end + 1).min(total_lines);
    let je = (est_lead_end + 60).min(total_lines);
    let jump = format_jump_line(
        jump_hint,
        budget_bytes,
        Some((js + line_offset, je + line_offset)),
        None,
        false,
    );
    let avail = budget_bytes.saturating_sub(jump.len() + 48);
    let lead_budget = (avail * 36) / 100;
    let tail_budget = (avail * 32) / 100;
    let mid_budget = avail.saturating_sub(lead_budget + tail_budget);

    let lead = truncate_utf8_fence_safe(text.trim_start(), lead_budget);

    // Pick closing/latest block ending cleanly at EOF
    let tail_raw_start = text.len().saturating_sub(tail_budget);
    let mut tail_start = output::ceil_char_boundary(text, tail_raw_start);
    if let Some(nl) = text[tail_start..].find('\n') {
        if tail_start + nl + 1 < text.len() {
            tail_start += nl + 1;
        }
    }
    while tail_start < text.len() && text.as_bytes()[tail_start].is_ascii_whitespace() {
        if text.as_bytes()[tail_start] == b'\n' {
            tail_start += 1;
        } else {
            let line_end = text[tail_start..]
                .find('\n')
                .map(|n| tail_start + n)
                .unwrap_or(text.len());
            if text[tail_start..line_end].trim().is_empty() {
                tail_start = (line_end + 1).min(text.len());
            } else {
                break;
            }
        }
    }
    let tail_slice = text[tail_start..].trim_end();
    let tail_start_line = text[..tail_start]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1
        + line_offset;
    let tail_end_line = total_lines + line_offset;

    // Pick up to 4 high-signal middle anchors between lead and tail
    let lead_end_line = lead.lines().count().max(1);
    let tail_rel_start_line = tail_start_line.saturating_sub(line_offset);
    let mid_candidates: Vec<&Chunk> = chunks
        .iter()
        .filter(|c| c.start_line > lead_end_line + 1 && c.end_line < tail_rel_start_line)
        .collect();

    let mut anchors = String::new();
    if !mid_candidates.is_empty() && mid_budget >= 120 {
        let max_anchors = if mid_budget < 520 { 2 } else { 4 };
        let mut chosen: Vec<&Chunk> = Vec::new();
        // Priority pass 1: blocks with code fences or explicit fix:/solution:
        for c in &mid_candidates {
            let raw_low = text[c.byte_start..c.byte_end].to_ascii_lowercase();
            if (c.has_code || raw_low.contains("fix:") || raw_low.contains("solution:"))
                && chosen.len() < max_anchors
            {
                chosen.push(*c);
            }
        }
        // Priority pass 2: remaining named chapter/comment markers if slots left
        if chosen.is_empty() {
            for c in &mid_candidates {
                let p_low = c.preview.to_ascii_lowercase();
                if (p_low.starts_with("chapter ") || p_low.starts_with("comment "))
                    && chosen.len() < max_anchors
                {
                    chosen.push(*c);
                }
            }
        }
        if chosen.is_empty() {
            let step = (mid_candidates.len() / 3).max(1);
            for c in mid_candidates.iter().step_by(step).take(max_anchors.min(3)) {
                chosen.push(*c);
            }
        }
        chosen.sort_by_key(|c| c.start_line);
        let per_anchor = (mid_budget / chosen.len().max(1)).saturating_sub(24);
        for c in chosen {
            if anchors.len() + 32 >= mid_budget {
                break;
            }
            let max_snip = per_anchor.min(mid_budget - anchors.len() - 24);
            let raw_full = text[c.byte_start..c.byte_end].trim();
            let mut slice_start = 0usize;
            if raw_full.len() > max_snip {
                if let Some(hit_off) = raw_full
                    .find("```")
                    .or_else(|| raw_full.to_ascii_lowercase().find("fix:"))
                    .or_else(|| raw_full.to_ascii_lowercase().find("solution:"))
                {
                    // Walk back to start of the paragraph/line just before the signal
                    let line_start = raw_full[..hit_off].rfind('\n').map(|p| p + 1).unwrap_or(0);
                    let prev_para = raw_full[..line_start.saturating_sub(1)]
                        .rfind('\n')
                        .map(|p| p + 1)
                        .unwrap_or(line_start);
                    slice_start = prev_para;
                }
            }
            let skipped_lines = raw_full[..slice_start].bytes().filter(|&b| b == b'\n').count();
            let snip = truncate_utf8_fence_safe(&raw_full[slice_start..], max_snip);
            if !snip.is_empty() {
                anchors.push_str(&format!(
                    "\n[L{}-{}]\n{}\n",
                    c.start_line + line_offset + skipped_lines,
                    c.end_line + line_offset,
                    snip
                ));
            }
        }
    }

    let mut out = String::new();
    out.push_str(&lead);
    if !anchors.is_empty() {
        out.push_str("\n\n--- middle anchors ---");
        out.push_str(&anchors);
    } else {
        out.push_str(&format!("\n\n... [middle omitted; lines L1-L{tail_end_line}] ...\n"));
    }
    if !tail_slice.is_empty() && tail_start > lead.len() {
        out.push_str(&format!("\n--- closing (L{tail_start_line}-L{tail_end_line}) ---\n"));
        out.push_str(&truncate_utf8_fence_safe(
            tail_slice,
            budget_bytes.saturating_sub(out.len() + jump.len() + 4),
        ));
    }
    if !jump.is_empty() && out.len() + jump.len() + 2 <= budget_bytes {
        out.push('\n');
        out.push_str(&jump);
    }
    truncate_utf8_fence_safe(&out, budget_bytes)
}

fn compact_landmarks(chunks: &[Chunk], kind: DocKind, line_offset: usize, max_bytes: usize) -> String {
    if chunks.is_empty() || max_bytes < 20 {
        return String::new();
    }
    let label = match kind {
        DocKind::Code => "Symbols: ",
        DocKind::Diff => "Files: ",
        _ => "Sections: ",
    };
    let mut parts = Vec::new();
    let mut used = label.len();
    for c in chunks {
        if c.heading.is_empty() || c.is_boilerplate {
            continue;
        }
        let clean_hd = c.heading.trim_start_matches('#').trim();
        let entry = format!("{clean_hd}(L{})", c.start_line + line_offset);
        let sep = if parts.is_empty() { 0 } else { 2 };
        if used + sep + entry.len() > max_bytes {
            break;
        }
        used += sep + entry.len();
        parts.push(entry);
        if parts.len() >= 6 {
            break;
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("{label}{}", parts.join(", "))
    }
}

fn pick_jump_target(
    chunks: &[Chunk],
    start_idx: usize,
    lead_end_line: usize,
    total_lines: usize,
    line_offset: usize,
) -> (Option<(usize, usize)>, Option<&str>) {
    let search_from = if start_idx > 0 {
        start_idx
    } else if chunks.len() > 1 {
        1
    } else {
        0
    };
    let subtree_end = |idx: usize| -> usize {
        let lvl = chunks[idx].level;
        for next in &chunks[idx + 1..] {
            if next.level > 0 && next.level <= lvl {
                return next.start_line.saturating_sub(1).max(chunks[idx].end_line);
            }
        }
        chunks.last().map(|c| c.end_line).unwrap_or(chunks[idx].end_line)
    };
    let picked = chunks
        .iter()
        .enumerate()
        .skip(search_from)
        .find(|(idx, c)| {
            !c.heading.is_empty()
                && !c.is_boilerplate
                && c.level > 0
                && c.start_line > 1
                && subtree_end(*idx).saturating_sub(c.start_line) >= 3
        })
        .or_else(|| {
            chunks
                .iter()
                .enumerate()
                .skip(search_from)
                .find(|(_, c)| !c.heading.is_empty() && !c.is_boilerplate && c.level > 0 && c.start_line > 1)
        });

    if let Some((idx, c)) = picked {
        let end = subtree_end(idx).min(c.start_line + 80);
        let sec = Some(c.heading.trim_start_matches('#').trim())
            .filter(|s| !s.is_empty() && s.len() <= 40 && !s.contains('"'));
        return (
            Some((c.start_line + line_offset, end + line_offset)),
            sec,
        );
    }

    let start = (lead_end_line + 1).min(total_lines).max(1);
    let end = (start + 79).min(total_lines);
    (Some((start + line_offset, end + line_offset)), None)
}

/// Content-aware budget-adaptive digest (Zoom 0..3) strictly bounded by `budget_bytes`.
pub fn smart_digest(
    text: &str,
    budget_bytes: usize,
    kind_hint: Option<&str>,
    line_offset: usize,
    jump_hint: &JumpHint,
) -> String {
    if budget_bytes == 0 || text.len() <= budget_bytes {
        return text.to_string();
    }

    let kind = classify_doc(text, kind_hint);
    let chunks = parse_chunks(text, kind);
    let total_lines = text.lines().count().max(1);
    let first_line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .map(|l| strip_md_links_inline(l.trim(), true))
        .unwrap_or_else(|| "(empty)".to_string());
    let title = if first_line.is_empty() {
        "(empty)".to_string()
    } else if first_line.len() > 72 {
        format!("{}…", &first_line[..output::floor_char_boundary(&first_line, 71)])
    } else {
        first_line
    };

    let approx_lead_end = ((budget_bytes * 36 / 100) / 80).clamp(1, total_lines);
    let (sample_range, sample_sec) =
        pick_jump_target(&chunks, 0, approx_lead_end, total_lines, line_offset);
    let jump = format_jump_line(
        jump_hint,
        budget_bytes,
        sample_range,
        sample_sec,
        kind == DocKind::Json,
    );

    // Zoom 3: ultra-tight micro-budget (< 300 B)
    if budget_bytes < 300 {
        let card = if jump.is_empty() {
            format!("[{total_lines} lines · {}B] {title}", text.len())
        } else {
            format!("[{total_lines} lines · {}B] {title}\n{jump}", text.len())
        };
        if card.len() <= budget_bytes {
            return card;
        }
        return truncate_utf8_fence_safe(&card, budget_bytes);
    }

    // Zoom 2: compact Micro-Card (300..1200 B, typical 10-17 job run_batch)
    if budget_bytes < 1_200 {
        let landmarks = if kind == DocKind::Json {
            digest_json(text, (budget_bytes / 2).max(160), &JumpHint::None)
        } else {
            compact_landmarks(&chunks, kind, line_offset, (budget_bytes / 3).max(80))
        };
        let overhead = jump.len() + landmarks.len() + 6;
        let lead_cap = budget_bytes.saturating_sub(overhead);
        let lead = if kind == DocKind::Json || lead_cap < 40 {
            String::new()
        } else {
            truncate_utf8_fence_safe(text.trim_start(), lead_cap)
        };
        let mut out = String::new();
        if !lead.is_empty() {
            out.push_str(&lead);
            out.push('\n');
        }
        if !landmarks.is_empty() {
            out.push_str(&landmarks);
            out.push('\n');
        }
        if !jump.is_empty() {
            out.push_str(&jump);
        }
        return truncate_utf8_fence_safe(out.trim_end(), budget_bytes);
    }

    // Zoom 1 (>= 1200 B): Specialized structure-preserving digests
    let raw = match kind {
        DocKind::Json => digest_json(text, budget_bytes, jump_hint),
        DocKind::Table => digest_table(text, budget_bytes, line_offset, jump_hint),
        DocKind::BuildLog => digest_build_log(text, budget_bytes, line_offset, jump_hint),
        DocKind::Markdown | DocKind::Code | DocKind::Diff => {
            let lead_budget = ((budget_bytes * 36) / 100).min(5_500);
            let mut lead_source_end = text.len();
            let mut map_start_idx = 0usize;
            if let Some(second) = chunks.get(1) {
                lead_source_end = second.byte_start;
                map_start_idx = 1;
            }
            let lead_raw = text[..lead_source_end].trim();
            let lead = truncate_utf8_fence_safe(lead_raw, lead_budget);
            let lead_end_line = lead.lines().count().max(1);
            let (z1_range, z1_sec) =
                pick_jump_target(&chunks, map_start_idx, lead_end_line, total_lines, line_offset);
            let z1_jump = format_jump_line(jump_hint, budget_bytes, z1_range, z1_sec, false);

            let map_budget = budget_bytes.saturating_sub(lead.len() + z1_jump.len() + 48);
            let (gist_map, depth_note) =
                format_gist_map(&chunks, map_start_idx, kind, line_offset, map_budget);

            let mut out = String::new();
            out.push_str(&lead);
            if !gist_map.is_empty() {
                out.push_str("\n\n--- map (");
                out.push_str(&format!("{total_lines} lines · {}B", text.len()));
                if let Some(lvl) = depth_note {
                    out.push_str(&format!(" · headings <= H{lvl}"));
                }
                out.push_str(") ---\n");
                out.push_str(&gist_map);
            }
            if !z1_jump.is_empty() {
                out.push('\n');
                out.push_str(&z1_jump);
            }
            out
        }
        DocKind::Flat => digest_flat_thread(text, &chunks, budget_bytes, line_offset, jump_hint),
    };

    if raw.len() > budget_bytes {
        truncate_utf8_fence_safe(&raw, budget_bytes)
    } else {
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_tracker_ignores_hashes_inside_code_and_closes_cut_fences() {
        let md = "# Title\n\nIntro\n\n## Code\n```python\n# not a heading\nprint(1)\nprint(2)\nprint(3)\n```\n\n## Next\nDone\n";
        let kind = classify_doc(md, Some("md"));
        assert_eq!(kind, DocKind::Markdown);
        let chunks = parse_chunks(md, kind);
        let headings: Vec<&str> = chunks.iter().map(|c| c.heading.as_str()).collect();
        assert_eq!(headings, vec!["# Title", "## Code", "## Next"]);

        // Cut mid-fence must close the fence and stay <= budget
        let cut = truncate_utf8_fence_safe(md, 42);
        assert!(cut.len() <= 42, "got {} bytes: {cut}", cut.len());
        let opens = cut.matches("```").count();
        assert_eq!(opens % 2, 0, "unbalanced fence in `{cut}`");
    }

    #[test]
    fn bm25_splits_identifiers_and_unicode_tokens_in_reading_order() {
        let toks = tokenize_bm25("ReadDirectoryChangesW max_output_bytes 测试中文");
        assert!(toks.contains(&"readdirectorychangesw".to_string()));
        assert!(toks.contains(&"directory".to_string()));
        assert!(toks.contains(&"changes".to_string()));
        assert!(toks.contains(&"max_output_bytes".to_string()));
        assert!(toks.contains(&"output".to_string()));
        assert!(toks.contains(&"bytes".to_string()));
        assert!(toks.contains(&"测试中文".to_string()));

        let doc = "# Sys\n\nIntro filler.\n\n## Watcher\nCalls ReadDirectoryChangesW cleanly.\n\n## Limits\nCaps max_output_bytes at 16KB.\n\n## CJK\n支持测试中文检索。\n";
        let out = extract_query_chunks(
            doc,
            "directory changes output bytes",
            1200,
            Some("md"),
            0,
            &JumpHint::None,
        );
        assert!(out.contains("[in: # Sys > ## Watcher"));
        assert!(out.contains("[in: # Sys > ## Limits"));
        let p1 = out.find("## Watcher").unwrap();
        let p2 = out.find("## Limits").unwrap();
        assert!(p1 < p2, "chunks must be sorted in document order");

        let cjk_out = extract_query_chunks(doc, "测试中文", 1000, Some("md"), 0, &JumpHint::None);
        assert!(cjk_out.contains("支持测试中文检索"));

        let miss = extract_query_chunks(doc, "nonexistentterm", 800, Some("md"), 0, &JumpHint::None);
        assert!(miss.contains("no matches for query"));
    }

    #[test]
    fn json_500kb_ndjson_and_truncated_json_digest_cleanly() {
        let mut items = Vec::new();
        for i in 0..4500 {
            items.push(format!("{{\"id\":{i},\"name\":\"item_{i}\",\"payload\":\"{}\"}}", "x".repeat(80)));
        }
        let minified = format!("{{\"meta\":{{\"total\":4500}},\"items\":[{}]}}", items.join(","));
        assert!(minified.len() > 500_000);

        let d = smart_digest(&minified, 2000, Some("json"), 0, &JumpHint::Web {
            url: "https://api.test/big.json".into(),
            compact_only: false,
        });
        assert!(d.len() <= 2000, "got {}B", d.len());
        assert!(d.contains("object(2 keys)"));
        assert!(d.contains("total"));
        assert!(d.contains("4499 more items"));
        assert!(d.contains("jq"));

        let ndjson = "{\"id\":1,\"ok\":true}\n{\"id\":2,\"ok\":false}\n".repeat(100);
        let dn = smart_digest(&ndjson, 1400, Some("json"), 0, &JumpHint::None);
        assert!(dn.len() <= 1400);
        assert!(dn.contains("ndjson: 200 records"));

        let broken = format!("{{\"key\":\"val\",\"long\":\"{}\"", "a".repeat(2500));
        let db = smart_digest(&broken, 1300, Some("json"), 0, &JumpHint::None);
        assert!(db.len() <= 1300);
        assert!(db.contains("incomplete or invalid JSON"));
    }

    #[test]
    fn rust_docs_200_trait_impls_fold_with_exact_lines() {
        let mut doc = String::from("# Struct Vec\n\nA contiguous growable array.\n\n## Methods\n\n### fn push\nAppends an element.\n\n## Trait Implementations\n\n");
        for i in 0..210 {
            doc.push_str(&format!("### impl Trait{i} for Vec\n\n#### fn method_{i}\nBody {i}.\n\n"));
        }
        doc.push_str("## Blanket Implementations\n\n### impl From<T> for T\nBlanket.\n");

        let d = smart_digest(
            &doc,
            2400,
            Some("md"),
            0,
            &JumpHint::Web {
                url: "https://doc.rust-lang.org/std/vec/struct.Vec.html".into(),
                compact_only: false,
            },
        );
        assert!(d.len() <= 2400);
        assert!(d.contains("Trait Implementations [420 subheadings folded]"));
        assert!(d.contains("Blanket Implementations"));
        assert!(!d.contains("impl Trait150"));
        let doc_lines: Vec<&str> = doc.lines().collect();
        for map_line in d.lines() {
            if let Some(rest) = map_line.strip_prefix('L') {
                if let Some((range, heading)) = rest.split_once(' ') {
                    if let Some((s, _e)) = range.split_once('-') {
                        if let Ok(line_no) = s.parse::<usize>() {
                            let hd = heading.split(" — ").next().unwrap_or(heading).trim();
                            let hd_clean = hd.split(" [").next().unwrap_or(hd).trim();
                            if !hd_clean.is_empty() && hd_clean != "(intro)" {
                                assert_eq!(doc_lines[line_no - 1].trim(), hd_clean);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn arxiv_180kb_paper_folds_references_and_maps_exact_lines() {
        let mut paper = String::from("# Attention Compression Study\n\n## Abstract\n");
        for i in 0..16 {
            paper.push_str(&format!("Abstract finding {i} demonstrates bounded KV budget behavior cleanly.\n"));
        }
        paper.push('\n');
        for sec in 1..=7 {
            paper.push_str(&format!("## {sec}. Section Title {sec}\n\n"));
            for p in 0..115 {
                paper.push_str(&format!(
                    "Paragraph {sec}.{p}: Empirical scaling across hierarchical document retrieval and citation verification shows strong recall across long contexts. Extra experimental token padding number {sec}_{p}.\n\n"
                ));
            }
        }
        paper.push_str("## References\n\n");
        for r in 1..=140 {
            paper.push_str(&format!(
                "[{r}] Author et al. (2025). Long Paper Reference Entry Number {r} on Hierarchical Compression. Proceedings of Conference {r}.\n\n"
            ));
        }
        assert!(paper.len() > 170_000, "paper only {}B", paper.len());

        let d = smart_digest(
            &paper,
            8_800,
            Some("md"),
            0,
            &JumpHint::Web {
                url: "https://arxiv.org/html/2401.99999v1".into(),
                compact_only: false,
            },
        );
        assert!(d.len() <= 8_800, "got {}B", d.len());
        assert!(d.contains("References"));
        assert!(d.contains("folded"));
        assert!(!d.contains("Reference Entry Number 139"));

        let paper_lines: Vec<&str> = paper.lines().collect();
        let mut verified_headings = 0usize;
        for map_line in d.lines() {
            if let Some(rest) = map_line.strip_prefix('L') {
                if let Some((range, heading)) = rest.split_once(' ') {
                    if let Some((s, _e)) = range.split_once('-') {
                        if let Ok(line_no) = s.parse::<usize>() {
                            let hd = heading.split(" — ").next().unwrap_or(heading).trim();
                            let hd_clean = hd.split(" [").next().unwrap_or(hd).trim();
                            if hd_clean.starts_with('#') {
                                assert_eq!(
                                    paper_lines[line_no - 1].trim(),
                                    hd_clean,
                                    "heading mismatch at L{line_no}"
                                );
                                verified_headings += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(verified_headings >= 6, "expected mapped headings, got {verified_headings}:\n{d}");
    }

    #[test]
    fn utf8_all_zoom_levels_and_compact_urls() {
        let body = "# αβγ Title\n\n".to_string()
            + &"αβγδεζηθικλμνξοπρστυφχψω line\n\n## Sec A\nContent αβ.\n\n".repeat(80);
        let long_url = format!("https://example.test/{}", "very_long_segment_".repeat(8));

        for budget in [200usize, 500, 1400, 8800, 16384] {
            let out = smart_digest(
                &body,
                budget,
                Some("md"),
                0,
                &JumpHint::Web {
                    url: long_url.clone(),
                    compact_only: false,
                },
            );
            assert!(out.len() <= budget, "budget {budget} exceeded: {}", out.len());
            if budget < 1_500 {
                assert!(
                    !out.contains(&long_url),
                    "long URL repeated in <1500B card ({budget}B)"
                );
            }
        }
    }

    #[test]
    fn rustdoc_deep_headings_step_down_clean_links_previews_and_jump_target() {
        let mut doc = String::from(
            "# Struct [String](https://doc.rust-lang.org/std/string/struct.String.html) [§](#top)\n\nA UTF-8–encoded, growable string buffer.\n\n## [Implementations](#implementations) [§](#implementations)\n\n### impl [`String`](https://doc.rust-lang.org/std/string/struct.String.html)\n\nCore inherent methods.\n\n",
        );
        for i in 0..120 {
            doc.push_str(&format!(
                "#### [`fn_{i:03}_push_str`](https://doc.rust-lang.org/std/string/struct.String.html#method.push_str)(&mut self, s: [`&str`](https://doc.rust-lang.org/std/primitive.str.html)) -> [`Result`](https://doc.rust-lang.org/std/result/enum.Result.html)<[`usize`](https://doc.rust-lang.org/std/primitive.usize.html)> [§](#method.fn_{i:03})\n\nMethod {i} appends a string slice onto this buffer.\n\n##### Examples [§](#examples.{i})\n\n[Run](https://play.rust-lang.org/?version=stable&mode=debug&edition=2021&code=%5D%0Afn+main%28%29+%7B+let+s+%3D+String%3A%3Anew%28%29%3B+%7D)\n\nReal usage guidance for method {i} starts right here.\n\n```rust\nlet mut s = String::new();\n```\n\n##### Panics [§](#panics.{i})\n\nPanics if capacity exceeds isize::MAX on method_{i:03}.\n\n##### Safety [§](#safety.{i})\n\nCaller preserves UTF-8 invariants.\n\n"
            ));
        }
        doc.push_str("## [Trait Implementations](#trait-implementations) [§](#trait-implementations)\n\n");
        for t in 0..80 {
            doc.push_str(&format!(
                "### impl Trait{t:02} for [`String`](https://doc.rust-lang.org/std/string/struct.String.html)\n\nTrait body {t}.\n\n"
            ));
        }
        doc.push_str("## [Blanket Implementations](#blanket-implementations) [§](#blanket-implementations)\n\n");
        for b in 0..10 {
            doc.push_str(&format!(
                "### impl Blanket{b:02}<T> for [`String`](https://doc.rust-lang.org/std/string/struct.String.html)\n\nBlanket body {b}.\n\n"
            ));
        }

        let target_url = "https://doc.rust-lang.org/std/string/struct.String.html";
        let out = smart_digest(
            &doc,
            8_800,
            Some("md"),
            0,
            &JumpHint::Web {
                url: target_url.into(),
                compact_only: false,
            },
        );
        assert!(out.len() <= 8_800, "exceeded 8800B: {}", out.len());
        assert!(out.contains("Trait Implementations"), "missing Trait Implementations:\n{out}");
        assert!(out.contains("Blanket Implementations"), "missing Blanket Implementations:\n{out}");
        assert!(!out.contains("more sections)"), "map cut off early instead of stepping depth:\n{out}");
        assert!(out.contains("headings <= H"), "expected depth step-down header:\n{out}");

        // Strip trailing [jump: ...] before asserting no doc.rust-lang.org URLs or anchors in map
        let map_part = out.split("[jump:").next().unwrap_or(&out);
        let after_lead = map_part.split("--- map (").nth(1).unwrap_or(map_part);
        assert!(!after_lead.contains("https://doc.rust-lang.org/"), "URL leaked into map:\n{after_lead}");
        assert!(!after_lead.contains('§'), "anchor glyph leaked into map:\n{after_lead}");
        assert!(!after_lead.contains("%5D%0A") && !after_lead.contains("fn+main"), "playground fragment leaked into previews:\n{after_lead}");

        let jump_part = out.split("[jump:").nth(1).expect("expected [jump: line");
        assert!(!jump_part.contains("--lines 1-"), "jump should not target L1 title: {jump_part}");
        assert!(!jump_part.contains("--section \"Struct String\""), "jump should not target top title: {jump_part}");
        assert!(jump_part.contains("--section \"Implementations\""), "expected body jump target: {jump_part}");

        // Check BM25 breadcrumbs on deep headings with links
        let q = extract_query_chunks(&doc, "panics method_050", 2_000, Some("md"), 0, &JumpHint::None);
        assert!(q.contains("[in: "));
        for line in q.lines().filter(|l| l.starts_with("[in: ")) {
            assert!(!line.contains("https://doc.rust-lang.org/"), "URL leaked into breadcrumb: {line}");
            assert!(!line.contains('§'), "anchor glyph leaked into breadcrumb: {line}");
            assert!(line.len() < 180, "breadcrumb too long ({}B): {line}", line.len());
        }
    }
}
