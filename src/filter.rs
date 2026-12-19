use std::collections::HashSet;
use std::sync::Mutex;

/// Minimum non-whitespace byte span for a sliding multi-line block to be eligible for
/// cross-file/intra-file byte-exact boilerplate deduplication (catches 4-line Apache/MIT
/// license banners while skipping routine short code idioms).
pub const DEFAULT_MIN_BLOCK_BYTES: usize = 160;

/// Hard cap per shard (`64 * 32_768 = 2,097,152` hashes ≈ 16 MiB) so boilerplate
/// deduplication stays strictly constant-memory even on gigantic multi-repo archives.
const MAX_ENTRIES_PER_SHARD: usize = 32_768;

/// Sharded constant-memory byte-exact repeated multi-line block stripper.
///
/// Slides a `window_lines`-line window across each file (requiring at least
/// `min_window_bytes` bytes in the window). The first verbatim occurrence of each
/// byte-exact window is kept; every subsequent byte-exact repeat across files (e.g.
/// copy-pasted license banners or boilerplate headers) or within a file is stripped,
/// while returning contiguous surviving slices with their exact original 1-based line numbers.
pub struct RepeatedBlockStripper {
    window_lines: usize,
    min_window_bytes: usize,
    shards: [Mutex<HashSet<u64>>; 64],
}

impl RepeatedBlockStripper {
    pub fn new(window_lines: usize, min_window_bytes: usize) -> Self {
        Self {
            window_lines,
            min_window_bytes,
            shards: std::array::from_fn(|_| Mutex::new(HashSet::new())),
        }
    }

    #[inline]
    fn check_and_insert(&self, hash: u64) -> bool {
        let shard_idx = (hash as usize) & 63;
        let mut set = self.shards[shard_idx].lock().unwrap();
        if set.contains(&hash) {
            return true;
        }
        if set.len() < MAX_ENTRIES_PER_SHARD {
            set.insert(hash);
        }
        false
    }

    /// Strip repeated byte-exact multi-line blocks from `text`, returning:
    /// - `None` on the zero-copy fast path when no lines were stripped (caller uses `text` verbatim at line 1),
    /// - `Some((cleaned_text, orig_line_numbers, stripped_count))` when repeated blocks were removed,
    ///   where `orig_line_numbers[i]` is the exact 1-based original line number of line `i` in `cleaned_text`.
    ///
    /// Keeping surviving lines contiguous (rather than fragmenting a file at every stripped block)
    /// preserves rich up-to-4K calibration contexts while keeping `start_line`/`end_line` exact.
    pub fn strip_text(&self, text: &str) -> Option<(String, Vec<usize>, usize)> {
        if self.window_lines == 0 || text.is_empty() {
            return None;
        }

        // Collect byte spans `(start, end_incl_nl)` of every line in one fast memchr scan.
        let bytes = text.as_bytes();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut pos = 0usize;
        for nl in memchr::memchr_iter(b'\n', bytes) {
            spans.push((pos, nl + 1));
            pos = nl + 1;
        }
        if pos < bytes.len() {
            spans.push((pos, bytes.len()));
        }

        let w = self.window_lines;
        if spans.len() < w {
            return None;
        }

        let mut line_nonws: Vec<usize> = Vec::with_capacity(spans.len());
        for &(s, e) in &spans {
            let nonws = bytes[s..e]
                .iter()
                .filter(|&&b| !b.is_ascii_whitespace())
                .count();
            line_nonws.push(nonws);
        }

        let mut drop_line = vec![false; spans.len()];
        let mut any_dropped = false;

        let mut win_nonws: usize = line_nonws[..w].iter().sum();
        for start_idx in 0..=(spans.len() - w) {
            if start_idx > 0 {
                win_nonws = win_nonws + line_nonws[start_idx + w - 1] - line_nonws[start_idx - 1];
            }
            if win_nonws < self.min_window_bytes {
                continue;
            }
            let byte_start = spans[start_idx].0;
            let byte_end = spans[start_idx + w - 1].1;
            let h = hash_bytes_exact(&bytes[byte_start..byte_end]);
            if self.check_and_insert(h) {
                for slot in &mut drop_line[start_idx..start_idx + w] {
                    *slot = true;
                }
                any_dropped = true;
            }
        }

        if !any_dropped {
            return None;
        }

        let mut cleaned = String::with_capacity(text.len());
        let mut orig_lines = Vec::with_capacity(spans.len());
        let mut stripped = 0usize;
        for (idx, &(s, e)) in spans.iter().enumerate() {
            if drop_line[idx] {
                stripped += 1;
            } else {
                cleaned.push_str(&text[s..e]);
                orig_lines.push(idx + 1);
            }
        }

        Some((cleaned, orig_lines, stripped))
    }
}

#[inline]
fn hash_bytes_exact(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= bytes.len() as u64;
    h.wrapping_mul(0x0100_0000_01b3)
}

/// Fast, stack-allocated 8-byte LZ77 novelty ratio (`(len - repeated_bytes) / len`).
///
/// Runs in strict `O(n)` time with zero heap allocations (`16 KiB` L1-resident hash table).
/// Requiring an 8-byte minimum match ignores short language keywords and indentation while
/// aggressively catching ultra-repetitive hex/zero/JSON/table fixtures (`0.01–0.12`) versus
/// ordinary source code and documentation (`0.35–0.85`).
pub fn lz_novel_ratio(bytes: &[u8]) -> f32 {
    let n = bytes.len();
    if n < 64 {
        return 1.0;
    }

    const TABLE_BITS: usize = 12;
    const TABLE_SIZE: usize = 1 << TABLE_BITS;
    const WINDOW: usize = 4096;
    const MAX_MATCH: usize = 256;

    let mut table = [u32::MAX; TABLE_SIZE];
    let mut i = 0usize;
    let mut repeated = 0usize;

    while i + 8 <= n {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let h = (word.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - TABLE_BITS)) as usize;
        let prev = table[h];
        table[h] = i as u32;

        if prev != u32::MAX {
            let p = prev as usize;
            if i > p && i - p <= WINDOW && bytes[p..p + 8] == bytes[i..i + 8] {
                let mut m = 8usize;
                let max_m = (n - i).min(MAX_MATCH);
                while m < max_m && bytes[p + m] == bytes[i + m] {
                    m += 1;
                }
                repeated += m;
                i += m;
                continue;
            }
        }
        i += 1;
    }

    (n - repeated) as f32 / n as f32
}

/// Compute ratio of unique non-empty trimmed lines to total non-empty lines.
/// Returns `1.0` for short chunks (`< 12` non-empty lines).
pub fn unique_line_ratio(text: &str) -> f32 {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut nonempty = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        nonempty += 1;
        seen.insert(hash_bytes_exact(trimmed.as_bytes()));
    }
    if nonempty < 12 {
        return 1.0;
    }
    seen.len() as f32 / nonempty as f32
}

/// Detect extreme consecutive repetition runs inside a chunk:
/// - `>= 16` consecutive identical non-empty trimmed lines, OR
/// - `>= 24` consecutive identical delimiter-separated tokens (e.g. `"00000000"` repeated dozens/hundreds of times).
pub fn has_excessive_repeat_run(text: &str) -> bool {
    // 1. Consecutive identical non-empty lines.
    let mut prev_line_hash: Option<u64> = None;
    let mut line_run = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let h = hash_bytes_exact(trimmed.as_bytes());
        if prev_line_hash == Some(h) {
            line_run += 1;
            if line_run >= 16 {
                return true;
            }
        } else {
            prev_line_hash = Some(h);
            line_run = 1;
        }
    }

    // 2. Consecutive identical non-trivial tokens (`>= 2` bytes, split on whitespace/JSON/array punctuation).
    let mut prev_tok: Option<&str> = None;
    let mut tok_run = 0usize;
    for tok in text.split(|c: char| {
        c.is_whitespace() || matches!(c, ',' | '"' | '\'' | '[' | ']' | '{' | '}' | ':' | ';')
    }) {
        if tok.len() < 2 {
            continue;
        }
        if prev_tok == Some(tok) {
            tok_run += 1;
            if tok_run >= 24 {
                return true;
            }
        } else {
            prev_tok = Some(tok);
            tok_run = 1;
        }
    }

    false
}

/// Combined fast intra-chunk repetitive-junk predicate.
///
/// Rejects chunks that are mostly repeated filler/fixture data (hex zeros, benchmark JSON dumps,
/// generated constant tables) while keeping ordinary source code, scripts, docs, and chats.
pub fn is_repetitive_junk(text: &str, min_novel_ratio: f32, min_unique_line_ratio: f32) -> bool {
    if text.len() < 256 {
        return false;
    }
    if min_novel_ratio > 0.0 && lz_novel_ratio(text.as_bytes()) < min_novel_ratio {
        return true;
    }
    if min_unique_line_ratio > 0.0 && unique_line_ratio(text) < min_unique_line_ratio {
        return true;
    }
    if min_novel_ratio > 0.0 && has_excessive_repeat_run(text) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_block_stripper_keeps_first_and_different_dates_while_preserving_line_numbers() {
        let stripper = RepeatedBlockStripper::new(4, 120);
        let license_2025 = concat!(
            "// Copyright 2025 Example Contributors. All rights reserved.\n",
            "// Licensed under the Apache License, Version 2.0 (the \"License\");\n",
            "// you may not use this file except in compliance with the License.\n",
            "// Unless required by applicable law or agreed to in writing, software is AS IS.\n",
        );
        let license_2026 = concat!(
            "// Copyright 2026 Example Contributors. All rights reserved.\n",
            "// Licensed under the Apache License, Version 2.0 (the \"License\");\n",
            "// you may not use this file except in compliance with the License.\n",
            "// Unless required by applicable law or agreed to in writing, software is AS IS.\n",
        );

        let file_a = format!("{license_2025}\npub fn alpha() -> u32 {{ 1 }}\n");
        let file_b = format!("{license_2025}\npub fn beta() -> u32 {{ 2 }}\n");
        let file_c = format!("{license_2026}\npub fn gamma() -> u32 {{ 3 }}\n");

        // File A: first occurrence kept intact (zero-copy None fast path).
        assert!(stripper.strip_text(&file_a).is_none());

        // File B: identical 2025 license (lines 1..=4) + shared blank separator (line 5)
        // are stripped; surviving code keeps exact original line 6!
        let (cleaned_b, lines_b, stripped_b) = stripper.strip_text(&file_b).unwrap();
        assert_eq!(stripped_b, 5);
        assert_eq!(lines_b, vec![6]);
        assert!(!cleaned_b.contains("Apache License"));
        assert!(cleaned_b.contains("pub fn beta()"));

        // File C: different-year 2026 copyright line is byte-distinct and kept at line 1,
        // while the repeated 3-line Apache body + blank line (lines 2..=5) are stripped and
        // `pub fn gamma()` stays anchored at exact original line 6!
        let (cleaned_c, lines_c, stripped_c) = stripper.strip_text(&file_c).unwrap();
        assert_eq!(stripped_c, 4);
        assert_eq!(lines_c, vec![1, 6]);
        assert!(cleaned_c.contains("Copyright 2026"));
        assert!(cleaned_c.contains("pub fn gamma()"));
    }

    #[test]
    fn repetitive_junk_rejects_zero_hex_fixtures_and_keeps_real_code() {
        let zeros_fixture = format!(
            "{{\n  \"kv_fixture\": [\n{}\n  ]\n}}\n",
            "    \"00000000\",\n".repeat(120)
        );
        assert!(lz_novel_ratio(zeros_fixture.as_bytes()) < 0.05);
        assert!(is_repetitive_junk(&zeros_fixture, 0.12, 0.35));

        let inline_zeros = format!(
            "const FIXTURE: &str = \"{}\";\n// normal commentary follows\n",
            "00000000 ".repeat(40)
        );
        assert!(has_excessive_repeat_run(&inline_zeros));
        assert!(is_repetitive_junk(&inline_zeros, 0.12, 0.35));

        let real_rust = concat!(
            "use std::collections::HashMap;\n",
            "pub struct ReservoirConfig {\n",
            "    pub code_budget: usize,\n",
            "    pub convo_budget: usize,\n",
            "    pub max_chunk_tokens: usize,\n",
            "}\n",
            "pub fn rebalance_budgets(c: usize, p: usize, have_c: usize, have_p: usize) -> (usize, usize) {\n",
            "    let short_p = p.saturating_sub(have_p);\n",
            "    let short_c = c.saturating_sub(have_c);\n",
            "    let target_c = c.saturating_add(short_p).min(have_c);\n",
            "    let target_p = p.saturating_add(short_c).min(have_p);\n",
            "    (target_c, target_p)\n",
            "}\n",
        );
        assert!(lz_novel_ratio(real_rust.as_bytes()) > 0.45);
        assert!(!is_repetitive_junk(real_rust, 0.12, 0.35));
    }
}
