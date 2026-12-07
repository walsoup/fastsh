/// Linear-space Myers diff algorithm for arbitrary-size files without O(M*N) DP memory blowup.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

use std::borrow::Cow;
use std::collections::HashMap;

pub fn normalize_diff_line(s: &str, ignore_case: bool, ignore_ws: bool) -> String {
    let mut res = if ignore_ws {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        s.to_string()
    };
    if ignore_case {
        res.make_ascii_lowercase();
    }
    res
}

fn intern_line<'a>(map: &mut HashMap<Cow<'a, str>, u32>, line: Cow<'a, str>) -> u32 {
    if let Some(&id) = map.get(line.as_ref()) {
        return id;
    }
    let id = map.len() as u32;
    map.insert(line, id);
    id
}

pub fn compute_diff_ops(
    a: &[String],
    b: &[String],
    ignore_case: bool,
    ignore_ws: bool,
) -> Vec<DiffOp> {
    let mut intern: HashMap<Cow<'_, str>, u32> = HashMap::with_capacity(a.len() + b.len());
    let mut na = Vec::with_capacity(a.len());
    let mut nb = Vec::with_capacity(b.len());
    if !ignore_case && !ignore_ws {
        for s in a {
            na.push(intern_line(&mut intern, Cow::Borrowed(s.as_str())));
        }
        for s in b {
            nb.push(intern_line(&mut intern, Cow::Borrowed(s.as_str())));
        }
    } else {
        for s in a {
            na.push(intern_line(
                &mut intern,
                Cow::Owned(normalize_diff_line(s, ignore_case, ignore_ws)),
            ));
        }
        for s in b {
            nb.push(intern_line(
                &mut intern,
                Cow::Owned(normalize_diff_line(s, ignore_case, ignore_ws)),
            ));
        }
    }

    let mut prefix = 0usize;
    while prefix < na.len() && prefix < nb.len() && na[prefix] == nb[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (na.len() - prefix)
        && suffix < (nb.len() - prefix)
        && na[na.len() - 1 - suffix] == nb[nb.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut ops = Vec::with_capacity(a.len() + b.len());
    for k in 0..prefix {
        ops.push(DiffOp::Equal(k, k));
    }

    let mid_a = &na[prefix..na.len() - suffix];
    let mid_b = &nb[prefix..nb.len() - suffix];
    if !mid_a.is_empty() || !mid_b.is_empty() {
        let mut vf = Vec::new();
        let mut vb = Vec::new();
        if mid_a.len().checked_mul(mid_b.len()).is_none_or(|p| p > 4096) {
            let offset = mid_a.len() + mid_b.len() + 1;
            let vec_len = offset * 2 + 3;
            vf.resize(vec_len, 0);
            vb.resize(vec_len, 0);
        }
        myers_hirschberg(mid_a, mid_b, prefix, prefix, &mut ops, &mut vf, &mut vb);
    }

    for k in 0..suffix {
        ops.push(DiffOp::Equal(na.len() - suffix + k, nb.len() - suffix + k));
    }
    ops
}

fn myers_hirschberg(
    a: &[u32],
    b: &[u32],
    off_a: usize,
    off_b: usize,
    ops: &mut Vec<DiffOp>,
    vf: &mut [isize],
    vb: &mut [isize],
) {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        for j in 0..m {
            ops.push(DiffOp::Insert(off_b + j));
        }
        return;
    }
    if m == 0 {
        for i in 0..n {
            ops.push(DiffOp::Delete(off_a + i));
        }
        return;
    }

    // Small-slice fast path using compact DP (at most 64x64 = 4KB)
    if n.checked_mul(m).is_some_and(|p| p <= 4096) {
        let mut dp = vec![0usize; (n + 1) * (m + 1)];
        let stride = m + 1;
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i * stride + j] = if a[i] == b[j] {
                    dp[(i + 1) * stride + j + 1] + 1
                } else {
                    dp[(i + 1) * stride + j].max(dp[i * stride + j + 1])
                };
            }
        }
        let mut i = 0;
        let mut j = 0;
        while i < n && j < m {
            if a[i] == b[j] {
                ops.push(DiffOp::Equal(off_a + i, off_b + j));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * stride + j] >= dp[i * stride + j + 1] {
                ops.push(DiffOp::Delete(off_a + i));
                i += 1;
            } else {
                ops.push(DiffOp::Insert(off_b + j));
                j += 1;
            }
        }
        while i < n {
            ops.push(DiffOp::Delete(off_a + i));
            i += 1;
        }
        while j < m {
            ops.push(DiffOp::Insert(off_b + j));
            j += 1;
        }
        return;
    }

    // Linear-space Myers middle snake
    if let Some((x, y, u, v)) = find_middle_snake(a, b, vf, vb) {
        if x > 0 || y > 0 {
            myers_hirschberg(&a[..x], &b[..y], off_a, off_b, ops, vf, vb);
        }
        let mut sx = x;
        let mut sy = y;
        while sx < u && sy < v {
            ops.push(DiffOp::Equal(off_a + sx, off_b + sy));
            sx += 1;
            sy += 1;
        }
        if u < n || v < m {
            myers_hirschberg(&a[u..], &b[v..], off_a + u, off_b + v, ops, vf, vb);
        }
    } else {
        // Fallback when edit distance exceeds practical Myers bound
        for i in 0..n {
            ops.push(DiffOp::Delete(off_a + i));
        }
        for j in 0..m {
            ops.push(DiffOp::Insert(off_b + j));
        }
    }
}

fn find_middle_snake(
    a: &[u32],
    b: &[u32],
    vf: &mut [isize],
    vb: &mut [isize],
) -> Option<(usize, usize, usize, usize)> {
    let n = a.len() as isize;
    let m = b.len() as isize;
    let delta = n - m;
    let odd = (delta & 1) != 0;
    let max_d = ((n + m + 1) / 2).min(16_384);
    let offset = (n + m + 1) as usize;
    let vec_len = offset * 2 + 3;
    if vf.len() < vec_len || vb.len() < vec_len {
        return None;
    }
    vf[..vec_len].fill(0);
    vb[..vec_len].fill(0);

    vf[offset + 1] = 0;
    vb[offset + 1] = 0;

    for d in 0..=max_d {
        // Forward pass
        let mut k = -d;
        while k <= d {
            let idx = (offset as isize + k) as usize;
            let mut x = if k == -d || (k != d && vf[idx - 1] < vf[idx + 1]) {
                vf[idx + 1]
            } else {
                vf[idx - 1] + 1
            };
            let mut y = x - k;
            let start_x = x;
            let start_y = y;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            vf[idx] = x;

            if odd && k >= delta - (d - 1) && k <= delta + (d - 1) {
                let bk = delta - k;
                let b_idx = (offset as isize + bk) as usize;
                let bx = n - vb[b_idx];
                if x >= bx {
                    return Some((start_x as usize, start_y as usize, x as usize, y as usize));
                }
            }
            k += 2;
        }

        // Backward pass
        let mut bk = -d;
        while bk <= d {
            let idx = (offset as isize + bk) as usize;
            let mut bx_rev = if bk == -d || (bk != d && vb[idx - 1] < vb[idx + 1]) {
                vb[idx + 1]
            } else {
                vb[idx - 1] + 1
            };
            let mut by_rev = bx_rev - bk;
            let end_x = n - bx_rev;
            let end_y = m - by_rev;
            while bx_rev < n && by_rev < m && a[(n - 1 - bx_rev) as usize] == b[(m - 1 - by_rev) as usize] {
                bx_rev += 1;
                by_rev += 1;
            }
            vb[idx] = bx_rev;

            if !odd && bk >= -d + delta && bk <= d + delta {
                let fk = delta - bk;
                let f_idx = (offset as isize + fk) as usize;
                let fx = vf[f_idx];
                let x = n - bx_rev;
                if fx >= x {
                    let y = m - by_rev;
                    return Some((x as usize, y as usize, end_x as usize, end_y as usize));
                }
            }
            bk += 2;
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn myers_handles_large_files_with_scattered_edits() {
        let a: Vec<String> = (0..1200).map(|i| format!("line_{i:04}")).collect();
        let mut b = a.clone();
        b[100] = "CHANGED_100".to_string();
        b.insert(500, "INSERTED_500".to_string());
        b.remove(900);
        b[1150] = "CHANGED_END".to_string();

        let ops = compute_diff_ops(&a, &b, false, false);
        let dels = ops.iter().filter(|o| matches!(o, DiffOp::Delete(_))).count();
        let ins = ops.iter().filter(|o| matches!(o, DiffOp::Insert(_))).count();
        assert_eq!(dels, 3);
        assert_eq!(ins, 3);
    }
}
