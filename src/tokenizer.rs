use anyhow::{Context, Result};
use hf_hub::api::sync::Api;
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokenizers::Tokenizer;

/// Abstraction over fast approximate token counting (`chars / 4`) and exact
/// HuggingFace Rust tokenizer counting.
pub trait TokenCounter: Send + Sync {
    /// Human-readable description for summary logs.
    fn label(&self) -> &str;

    /// Count tokens in a single text slice.
    fn count_tokens(&self, text: &str) -> usize;

    /// Count tokens in a batch of text slices.
    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<usize> {
        texts.iter().map(|t| self.count_tokens(t)).collect()
    }

    /// Split `text` into line-aligned chunks of at most `max_chunk_tokens`.
    /// Returns `(start_line_1based, end_line_1based, slice_text, token_count)`.
    fn split_line_aligned<'a>(
        &self,
        text: &'a str,
        max_chunk_tokens: usize,
    ) -> Vec<(usize, usize, &'a str, usize)>;
}

/// Fast default token counter: `ceil(chars / 4)` with O(1) ASCII fast-path.
#[derive(Debug, Default, Clone)]
pub struct FastCharsCounter;

impl FastCharsCounter {
    #[inline]
    pub fn count_str(text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let chars = if text.is_ascii() {
            text.len()
        } else {
            text.chars().count()
        };
        chars.div_ceil(4)
    }
}

impl TokenCounter for FastCharsCounter {
    fn label(&self) -> &str {
        "fast (chars/4)"
    }

    #[inline]
    fn count_tokens(&self, text: &str) -> usize {
        Self::count_str(text)
    }

    fn split_line_aligned<'a>(
        &self,
        text: &'a str,
        max_chunk_tokens: usize,
    ) -> Vec<(usize, usize, &'a str, usize)> {
        if text.is_empty() || max_chunk_tokens == 0 {
            return Vec::new();
        }
        let total = Self::count_str(text);
        let line_spans = compute_line_spans(text);
        if line_spans.is_empty() {
            return Vec::new();
        }
        if total <= max_chunk_tokens {
            return vec![(1, line_spans.len(), text, total)];
        }

        let mut out = Vec::new();
        let mut chunk_start_idx = 0usize;
        let mut chunk_chars = 0usize;
        let max_chars = max_chunk_tokens.saturating_mul(4);

        for (i, &(start, end)) in line_spans.iter().enumerate() {
            let line = &text[start..end];
            let line_chars = if line.is_ascii() {
                line.len()
            } else {
                line.chars().count()
            };

            if i > chunk_start_idx && chunk_chars + line_chars > max_chars {
                let slice_start = line_spans[chunk_start_idx].0;
                let slice_end = line_spans[i - 1].1;
                let slice = &text[slice_start..slice_end];
                let tokens = Self::count_str(slice);
                out.push((chunk_start_idx + 1, i, slice, tokens));
                chunk_start_idx = i;
                chunk_chars = 0;
            }
            chunk_chars += line_chars;
        }

        if chunk_start_idx < line_spans.len() {
            let slice_start = line_spans[chunk_start_idx].0;
            let slice_end = line_spans[line_spans.len() - 1].1;
            let slice = &text[slice_start..slice_end];
            let tokens = Self::count_str(slice);
            // If a single line itself exceeds max_chunk_tokens, split it by char boundary.
            if tokens > max_chunk_tokens && chunk_start_idx + 1 == line_spans.len() {
                split_single_long_span(slice, chunk_start_idx + 1, max_chunk_tokens, &mut out);
            } else {
                out.push((chunk_start_idx + 1, line_spans.len(), slice, tokens));
            }
        }
        out
    }
}

/// Exact HuggingFace Rust `tokenizers` counter supporting parallel batch encoding
/// and single-pass offset-guided line-aligned chunking.
///
/// Shards independent `Tokenizer` clones across worker threads so concurrent BPE
/// cache lookups avoid contending on a single internal `RwLock`.
pub struct HfTokenCounter {
    shards: Vec<Tokenizer>,
    label: String,
}

fn current_shard_index(num_shards: usize) -> usize {
    static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SLOT: usize = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    }
    if num_shards <= 1 {
        0
    } else {
        SLOT.with(|&s| s % num_shards)
    }
}

impl HfTokenCounter {
    /// Load a tokenizer from a local `tokenizer.json` file, local directory
    /// containing `tokenizer.json`, or a HuggingFace Hub repository ID.
    pub fn load(spec: &str) -> Result<Self> {
        let candidate = Path::new(spec);
        let mut tokenizer = if candidate.is_file() {
            Tokenizer::from_file(candidate).map_err(|e| {
                anyhow::anyhow!("failed to load tokenizer file {}: {e}", candidate.display())
            })?
        } else if candidate.is_dir() && candidate.join("tokenizer.json").is_file() {
            let path = candidate.join("tokenizer.json");
            Tokenizer::from_file(&path).map_err(|e| {
                anyhow::anyhow!("failed to load tokenizer file {}: {e}", path.display())
            })?
        } else {
            let api = Api::new().context("failed to initialize HuggingFace Hub API")?;
            let path = api
                .model(spec.to_string())
                .get("tokenizer.json")
                .with_context(|| format!("failed to fetch tokenizer.json for HF model `{spec}`"))?;
            Tokenizer::from_file(&path).map_err(|e| {
                anyhow::anyhow!(
                    "failed to load downloaded tokenizer {}: {e}",
                    path.display()
                )
            })?
        };

        // Ensure true unclipped token counting.
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);

        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let shard_count = cores.clamp(1, 16);
        let mut shards = Vec::with_capacity(shard_count);
        for _ in 1..shard_count {
            shards.push(tokenizer.clone());
        }
        shards.push(tokenizer);

        Ok(Self {
            shards,
            label: format!("hf-tokenizer ({spec})"),
        })
    }

    /// Construct directly from an already-instantiated `Tokenizer` (useful in tests).
    pub fn from_tokenizer(mut tokenizer: Tokenizer, label: impl Into<String>) -> Self {
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);
        Self {
            shards: vec![tokenizer],
            label: label.into(),
        }
    }

    #[inline]
    fn shard(&self) -> &Tokenizer {
        &self.shards[current_shard_index(self.shards.len())]
    }
}

impl TokenCounter for HfTokenCounter {
    fn label(&self) -> &str {
        &self.label
    }

    fn count_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        self.shard()
            .encode_fast(text, false)
            .map(|enc| enc.len())
            .unwrap_or_else(|_| FastCharsCounter::count_str(text))
    }

    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<usize> {
        if texts.is_empty() {
            return Vec::new();
        }
        // Encode in parallel across Rayon threads for maximum throughput.
        texts.par_iter().map(|&t| self.count_tokens(t)).collect()
    }

    fn split_line_aligned<'a>(
        &self,
        text: &'a str,
        max_chunk_tokens: usize,
    ) -> Vec<(usize, usize, &'a str, usize)> {
        if text.is_empty() || max_chunk_tokens == 0 {
            return Vec::new();
        }
        let line_spans = compute_line_spans(text);
        if line_spans.is_empty() {
            return Vec::new();
        }

        // Fast path for typical files (~85%+ of code files): `encode_fast` skips building
        // offset/word/string-token vectors, cutting RAM ~10x and CPU ~3-4x.
        if text.len() <= max_chunk_tokens.saturating_mul(5) {
            let fast_tokens = self.count_tokens(text);
            if fast_tokens == 0 {
                return Vec::new();
            }
            if fast_tokens <= max_chunk_tokens {
                return vec![(1, line_spans.len(), text, fast_tokens)];
            }
        }

        let tokenizer = self.shard();
        // Windowed offset-guided splitting: never allocate a multi-megabyte `Encoding` for a
        // giant file at once. Each window spans roughly ~6 * max_chunk_tokens bytes (~24 KB
        // for 4K chunks), growing only if needed (e.g. highly compressible whitespace/ASCII).
        let mut out = Vec::new();
        let mut start_line_idx = 0usize;
        let base_window_bytes = max_chunk_tokens.saturating_mul(6).max(4096);

        while start_line_idx < line_spans.len() {
            let chunk_start_byte = line_spans[start_line_idx].0;

            // Choose a bounded line-aligned window starting at `start_line_idx`.
            let mut target_bytes = base_window_bytes;
            let (win_end_line, encoding) = loop {
                let mut end_l = start_line_idx;
                while end_l + 1 < line_spans.len()
                    && line_spans[end_l + 1].1 - chunk_start_byte <= target_bytes
                {
                    end_l += 1;
                }
                let win_slice = &text[chunk_start_byte..line_spans[end_l].1];
                let Ok(enc) = tokenizer.encode(win_slice, false) else {
                    return FastCharsCounter.split_line_aligned(text, max_chunk_tokens);
                };
                if enc.len() > max_chunk_tokens || end_l + 1 >= line_spans.len() {
                    break (end_l, enc);
                }
                // Window held <= max_chunk_tokens and more lines exist: grow window cleanly.
                target_bytes = target_bytes.saturating_mul(2);
            };

            let total_win_tokens = encoding.len();
            if total_win_tokens == 0 {
                start_line_idx = win_end_line + 1;
                continue;
            }

            if total_win_tokens <= max_chunk_tokens {
                let slice = &text[chunk_start_byte..line_spans[win_end_line].1];
                out.push((
                    start_line_idx + 1,
                    win_end_line + 1,
                    slice,
                    total_win_tokens,
                ));
                start_line_idx = win_end_line + 1;
                continue;
            }

            // Cut cleanly on the furthest line boundary inside this window that fits `<= max_chunk_tokens`.
            let offsets = encoding.get_offsets();
            let rel_limit_byte = offsets[max_chunk_tokens]
                .0
                .max(offsets[max_chunk_tokens - 1].1);

            let mut end_line_idx = start_line_idx;
            while end_line_idx < win_end_line
                && line_spans[end_line_idx + 1].1 - chunk_start_byte <= rel_limit_byte
            {
                end_line_idx += 1;
            }

            if line_spans[end_line_idx].1 - chunk_start_byte > rel_limit_byte
                && end_line_idx == start_line_idx
            {
                // Single oversized line exceeding `max_chunk_tokens`: slice directly on token boundaries.
                let line_slice = &text[chunk_start_byte..line_spans[start_line_idx].1];
                let mut tok_cursor = 0usize;
                let mut byte_cursor = 0usize;
                while tok_cursor < offsets.len() && byte_cursor < line_slice.len() {
                    let next_tok = (tok_cursor + max_chunk_tokens).min(offsets.len());
                    let next_byte = if next_tok == offsets.len() {
                        line_slice.len()
                    } else {
                        snap_to_char_boundary(
                            line_slice,
                            offsets[next_tok].0.max(offsets[next_tok - 1].1),
                        )
                    };
                    let next_byte = next_byte.max(snap_next_char_boundary(line_slice, byte_cursor));
                    let sub = &line_slice[byte_cursor..next_byte.min(line_slice.len())];
                    if !sub.is_empty() {
                        out.push((
                            start_line_idx + 1,
                            start_line_idx + 1,
                            sub,
                            next_tok - tok_cursor,
                        ));
                    }
                    byte_cursor = next_byte;
                    tok_cursor = next_tok;
                }
                start_line_idx += 1;
                continue;
            }

            let rel_slice_end = line_spans[end_line_idx].1 - chunk_start_byte;
            let slice = &text[chunk_start_byte..line_spans[end_line_idx].1];
            // Exact token count from already-computed offsets (zero second encode!).
            let exact_tokens =
                offsets.partition_point(|&(s, e)| e <= rel_slice_end && s < rel_slice_end);
            let exact_tokens = exact_tokens.clamp(1, max_chunk_tokens);
            out.push((start_line_idx + 1, end_line_idx + 1, slice, exact_tokens));
            start_line_idx = end_line_idx + 1;
        }

        out
    }
}

/// Build a boxed `TokenCounter` from an optional `--tokenizer` argument.
pub fn build_token_counter(tokenizer_spec: Option<&str>) -> Result<Box<dyn TokenCounter>> {
    match tokenizer_spec {
        None => Ok(Box::new(FastCharsCounter)),
        Some(spec) => Ok(Box::new(HfTokenCounter::load(spec)?)),
    }
}

/// Compute `(start_byte, end_byte)` for every line in `text` (including trailing newline if present).
pub fn compute_line_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut start = 0usize;
    for pos in memchr::memchr_iter(b'\n', bytes) {
        spans.push((start, pos + 1));
        start = pos + 1;
    }
    if start < bytes.len() {
        spans.push((start, bytes.len()));
    }
    spans
}

fn split_single_long_span<'a>(
    slice: &'a str,
    line_num: usize,
    max_chunk_tokens: usize,
    out: &mut Vec<(usize, usize, &'a str, usize)>,
) {
    let max_chars = max_chunk_tokens.saturating_mul(4).max(1);
    let mut start = 0usize;
    while start < slice.len() {
        let mut end = slice.len();
        for (count, (rel_idx, _)) in slice[start..].char_indices().enumerate() {
            if count == max_chars {
                end = start + rel_idx;
                break;
            }
        }
        let sub = &slice[start..end];
        out.push((line_num, line_num, sub, FastCharsCounter::count_str(sub)));
        start = end;
    }
}

fn snap_to_char_boundary(s: &str, mut byte_idx: usize) -> usize {
    byte_idx = byte_idx.min(s.len());
    while byte_idx > 0 && !s.is_char_boundary(byte_idx) {
        byte_idx -= 1;
    }
    byte_idx
}

fn snap_next_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut idx = (byte_idx + 1).min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_counter_splits_on_line_boundaries() {
        let counter = FastCharsCounter;
        let mut text = String::new();
        for i in 0..20 {
            text.push_str(&format!("line {i:02} with twenty chars!\n"));
        }
        let chunks = counter.split_line_aligned(&text, 30);
        assert!(chunks.len() > 2);
        let mut reconstructed = String::new();
        let mut expected_start = 1;
        for (start, end, slice, tokens) in &chunks {
            assert_eq!(*start, expected_start);
            assert!(*end >= *start);
            assert!(*tokens <= 30);
            reconstructed.push_str(slice);
            expected_start = end + 1;
        }
        assert_eq!(reconstructed, text);
        assert_eq!(expected_start, 21);
    }

    #[test]
    fn hf_tokenizer_splits_exact_line_aligned_chunks_offline() {
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "alpha": 1,
                    "beta": 2,
                    "gamma": 3,
                    "delta": 4
                },
                "unk_token": "[UNK]"
            }
        }"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
        let counter = HfTokenCounter::from_tokenizer(tok, "synthetic-wordlevel");
        let text = "alpha beta gamma\ndelta alpha beta\ngamma delta alpha\nbeta gamma delta\n";
        assert_eq!(counter.count_tokens(text), 12);

        let chunks = counter.split_line_aligned(text, 6);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, 1);
        assert_eq!(chunks[0].1, 2);
        assert_eq!(chunks[0].3, 6);
        assert_eq!(chunks[1].0, 3);
        assert_eq!(chunks[1].1, 4);
        assert_eq!(chunks[1].3, 6);
    }
}
