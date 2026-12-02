//! Pure-Rust Myers unified line diff and address-normalized pseudocode comparison.

use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Strips raw address-derived identifiers (`sub_140001000` -> `sub_ADDR`, `g_140005000` -> `g_ADDR`)
/// and leading address/banner comments so relocated identical functions compare equal.
pub fn normalize_pseudocode(code: &str) -> String {
    let body = strip_leading_banner(code);
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let norm = normalize_line(line);
        out.push_str(&norm);
        out.push('\n');
    }
    out
}

/// Drops leading `// ...` or `/* ... */` banner comment blocks at the top of decompiled output.
pub fn strip_leading_banner(code: &str) -> &str {
    let mut rest = code;
    loop {
        rest = rest.trim_start_matches([' ', '\t', '\r', '\n']);
        if let Some(after) = rest.strip_prefix("/*") {
            if let Some(end) = after.find("*/") {
                rest = &after[end + 2..];
                continue;
            }
            break;
        }
        if rest.starts_with("//") {
            match rest.find('\n') {
                Some(nl) => {
                    rest = &rest[nl + 1..];
                    continue;
                }
                None => return "",
            }
        }
        break;
    }
    rest
}

fn normalize_line(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // Check identifier boundary before prefix.
        let at_word_start = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_word_start && let Some((prefix, end)) = match_addr_ident(bytes, i) {
            out.push_str(prefix);
            out.push_str("ADDR");
            i = end;
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn match_addr_ident(bytes: &[u8], start: usize) -> Option<(&'static str, usize)> {
    const PREFIXES: &[&str] = &["sub_", "g_", "off_", "loc_", "lbl_", "unk_", "qword_", "dword_"];
    for &p in PREFIXES {
        let pb = p.as_bytes();
        if bytes.get(start..start + pb.len()) == Some(pb) {
            let mut j = start + pb.len();
            let hex_start = j;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            // Must have at least 4 hex digits and end at a word boundary.
            if j - hex_start >= 4 && (j == bytes.len() || !is_ident_char(bytes[j])) {
                return Some((p, j));
            }
        }
    }
    None
}

/// Computes a shortest edit script between `a` and `b` using Myers O(ND) algorithm.
/// Falls back to simple prefix/suffix diff if edit distance exceeds `max_d` (for huge functions).
pub fn diff_lines(a: &[&str], b: &[&str]) -> Vec<EditOp> {
    // Strip common prefix and suffix first for O(1) fast-path on small patches!
    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (a.len() - prefix)
        && suffix < (b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut ops = Vec::with_capacity(a.len() + b.len());
    for i in 0..prefix {
        ops.push(EditOp::Equal(i, i));
    }

    let mid_a = &a[prefix..a.len() - suffix];
    let mid_b = &b[prefix..b.len() - suffix];
    if !mid_a.is_empty() || !mid_b.is_empty() {
        let mid_ops = myers(mid_a, mid_b, 2048);
        for op in mid_ops {
            match op {
                EditOp::Equal(i, j) => ops.push(EditOp::Equal(prefix + i, prefix + j)),
                EditOp::Delete(i) => ops.push(EditOp::Delete(prefix + i)),
                EditOp::Insert(j) => ops.push(EditOp::Insert(prefix + j)),
            }
        }
    }

    for k in 0..suffix {
        ops.push(EditOp::Equal(a.len() - suffix + k, b.len() - suffix + k));
    }
    ops
}

fn myers(a: &[&str], b: &[&str], max_d: usize) -> Vec<EditOp> {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return (0..m).map(EditOp::Insert).collect();
    }
    if m == 0 {
        return (0..n).map(EditOp::Delete).collect();
    }

    let limit = (n + m).min(max_d);
    let offset = limit as isize;
    let width = 2 * limit + 1;
    let mut v = vec![0isize; width];
    let mut trace: Vec<Vec<isize>> = Vec::new();

    let mut found_d = None;
    'outer: for d in 0..=limit {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x =
                if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) { v[idx + 1] } else { v[idx - 1] + 1 };
            let mut y = x - k;
            while (x as usize) < n && (y as usize) < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x as usize >= n && y as usize >= m {
                found_d = Some(d);
                break 'outer;
            }
            k += 2;
        }
    }

    let Some(d_end) = found_d else {
        // Fallback when edit distance exceeds cap: delete old block, insert new block.
        let mut fallback = Vec::with_capacity(n + m);
        for i in 0..n {
            fallback.push(EditOp::Delete(i));
        }
        for j in 0..m {
            fallback.push(EditOp::Insert(j));
        }
        return fallback;
    };

    // Backtrack through trace.
    let mut x = n as isize;
    let mut y = m as isize;
    let mut rev_ops = Vec::new();
    for d in (1..=d_end).rev() {
        let prev_v = &trace[d];
        let d_i = d as isize;
        let k = x - y;
        let idx = (k + offset) as usize;
        let prev_k = if k == -d_i || (k != d_i && prev_v[idx - 1] < prev_v[idx + 1]) { k + 1 } else { k - 1 };
        let prev_x = prev_v[(prev_k + offset) as usize];
        let prev_y = prev_x - prev_k;

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            rev_ops.push(EditOp::Equal(x as usize, y as usize));
        }
        if x == prev_x {
            y -= 1;
            rev_ops.push(EditOp::Insert(y as usize));
        } else {
            x -= 1;
            rev_ops.push(EditOp::Delete(x as usize));
        }
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        rev_ops.push(EditOp::Equal(x as usize, y as usize));
    }
    rev_ops.reverse();
    rev_ops
}

/// Produces a standard unified diff between `text_a` and `text_b`, returning
/// `(unified_diff_text, added_lines, removed_lines)`.
pub fn unified_diff(
    label_a: &str,
    label_b: &str,
    text_a: &str,
    text_b: &str,
    context: usize,
) -> (String, usize, usize) {
    let lines_a: Vec<&str> = text_a.lines().collect();
    let lines_b: Vec<&str> = text_b.lines().collect();
    let ops = diff_lines(&lines_a, &lines_b);

    let mut added = 0usize;
    let mut removed = 0usize;
    for op in &ops {
        match op {
            EditOp::Insert(_) => added += 1,
            EditOp::Delete(_) => removed += 1,
            EditOp::Equal(_, _) => {}
        }
    }
    if added == 0 && removed == 0 {
        return (String::new(), 0, 0);
    }

    // Group edits into hunks separated by more than 2 * context equal lines.
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < ops.len() {
        if matches!(ops[i], EditOp::Equal(_, _)) {
            i += 1;
            continue;
        }
        let start = i.saturating_sub(context);
        let mut end = i;
        while end < ops.len() {
            if !matches!(ops[end], EditOp::Equal(_, _)) {
                end += 1;
                continue;
            }
            // Count consecutive equals.
            let eq_start = end;
            while end < ops.len() && matches!(ops[end], EditOp::Equal(_, _)) {
                end += 1;
            }
            let eq_len = end - eq_start;
            if end < ops.len() && eq_len <= context * 2 {
                continue;
            }
            end = (eq_start + context).min(ops.len());
            break;
        }
        hunks.push((start, end));
        i = end;
    }

    let mut out = String::new();
    let _ = writeln!(out, "--- a/{label_a}");
    let _ = writeln!(out, "+++ b/{label_b}");

    for (h_start, h_end) in hunks {
        let slice = &ops[h_start..h_end];
        let mut a_start = None;
        let mut b_start = None;
        let mut a_count = 0usize;
        let mut b_count = 0usize;
        for &op in slice {
            match op {
                EditOp::Equal(ai, bi) => {
                    a_start.get_or_insert(ai + 1);
                    b_start.get_or_insert(bi + 1);
                    a_count += 1;
                    b_count += 1;
                }
                EditOp::Delete(ai) => {
                    a_start.get_or_insert(ai + 1);
                    a_count += 1;
                }
                EditOp::Insert(bi) => {
                    b_start.get_or_insert(bi + 1);
                    b_count += 1;
                }
            }
        }
        let a_s = a_start.unwrap_or(0);
        let b_s = b_start.unwrap_or(0);
        let _ = writeln!(out, "@@ -{a_s},{a_count} +{b_s},{b_count} @@");
        for &op in slice {
            match op {
                EditOp::Equal(ai, _) => {
                    let _ = writeln!(out, " {}", lines_a[ai]);
                }
                EditOp::Delete(ai) => {
                    let _ = writeln!(out, "-{}", lines_a[ai]);
                }
                EditOp::Insert(bi) => {
                    let _ = writeln!(out, "+{}", lines_b[bi]);
                }
            }
        }
    }

    (out, added, removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_replaces_address_identifiers() {
        let a = "// 0x401000\nint sub_401000(int x) {\n    return sub_402000(g_405000 + x);\n}\n";
        let b = "// 0x409000\nint sub_409000(int x) {\n    return sub_40a000(g_40d000 + x);\n}\n";
        assert_eq!(normalize_pseudocode(a), normalize_pseudocode(b));
    }

    #[test]
    fn unified_diff_produces_clean_hunk() {
        let a = "int f(int x) {\n    int limit = 100;\n    return x + limit;\n}\n";
        let b = "int f(int x) {\n    int limit = 256;\n    return x + limit;\n}\n";
        let (diff, add, rem) = unified_diff("f", "f", a, b, 3);
        assert_eq!(add, 1);
        assert_eq!(rem, 1);
        assert!(diff.contains("-    int limit = 100;"));
        assert!(diff.contains("+    int limit = 256;"));
        assert!(diff.contains("@@ -1,4 +1,4 @@"));
    }
}
