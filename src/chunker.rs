use crate::tokenizer::TokenCounter;
use crate::types::{Chunk, SourceKind};

/// A single extracted user + assistant exchange with exact 1-based source line/row bounds.
#[derive(Debug, Clone)]
pub struct TurnPair {
    pub start_line: usize,
    pub end_line: usize,
    pub user: String,
    pub assistant: String,
}

impl TurnPair {
    pub fn format_turn(&self) -> String {
        format!("{}\n\n{}", self.user.trim(), self.assistant.trim())
    }
}

/// Chunk a source code file's full UTF-8 text into line-aligned chunks of at most
/// `max_chunk_tokens`, dropping chunks below `min_chunk_tokens`.
pub fn chunk_code_text(
    text: &str,
    source_path: &str,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> (Vec<Chunk>, usize) {
    let raw_chunks = counter.split_line_aligned(text, max_chunk_tokens);
    let mut out = Vec::with_capacity(raw_chunks.len());
    let mut dropped_short = 0usize;

    for (start_line, end_line, slice, tokens) in raw_chunks {
        let trimmed = slice.trim();
        if trimmed.is_empty() || tokens < min_chunk_tokens {
            dropped_short += 1;
            continue;
        }
        out.push(Chunk {
            text: slice.to_string(),
            source_path: source_path.to_string(),
            start_line,
            end_line,
            tokens,
            source_kind: SourceKind::Code,
        });
    }

    (out, dropped_short)
}

/// Pack ordered conversation/mail turn pairs from a single session or thread into
/// chunks of at most `max_chunk_tokens` tokens, preserving exact `start_line` and
/// `end_line` provenance from the original log file / SQLite table.
pub fn chunk_turn_pairs(
    turns: &[TurnPair],
    source_path: &str,
    source_kind: SourceKind,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> (Vec<Chunk>, usize) {
    if turns.is_empty() || max_chunk_tokens == 0 {
        return (Vec::new(), 0);
    }

    let mut out = Vec::new();
    let mut dropped_short = 0usize;

    let mut buf = String::new();
    let mut buf_tokens = 0usize;
    let mut buf_turns = 0usize;
    let mut buf_start_line = 0usize;
    let mut buf_end_line = 0usize;

    let flush = |buf: &mut String,
                 buf_tokens: &mut usize,
                 buf_turns: &mut usize,
                 buf_start: &mut usize,
                 buf_end: &mut usize,
                 out: &mut Vec<Chunk>,
                 dropped_short: &mut usize| {
        if buf.is_empty() {
            return;
        }
        // Single-turn buffers already have an exact token count from the turn itself.
        let tokens = if *buf_turns == 1 {
            *buf_tokens
        } else {
            counter.count_tokens(buf)
        };
        if tokens < min_chunk_tokens {
            *dropped_short += 1;
        } else {
            out.push(Chunk {
                text: std::mem::take(buf),
                source_path: source_path.to_string(),
                start_line: *buf_start,
                end_line: *buf_end,
                tokens,
                source_kind,
            });
        }
        buf.clear();
        *buf_tokens = 0;
        *buf_turns = 0;
        *buf_start = 0;
        *buf_end = 0;
    };

    // For very large transcripts (hundreds or thousands of turns in one file), compute
    // formatted turn strings and token counts across a small scoped worker group so exact
    // HF BPE tokenizers don't serialize on a single giant session log.
    let formatted_turns: Vec<(String, usize)> = if turns.len() >= 128 {
        let num_workers = 8.min(turns.len());
        let chunk_sz = turns.len().div_ceil(num_workers);
        std::thread::scope(|s| {
            let handles: Vec<_> = turns
                .chunks(chunk_sz)
                .map(|slice| {
                    s.spawn(move || {
                        slice
                            .iter()
                            .map(|t| {
                                let f = t.format_turn();
                                let tok = counter.count_tokens(&f);
                                (f, tok)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        })
    } else {
        turns
            .iter()
            .map(|t| {
                let f = t.format_turn();
                let tok = counter.count_tokens(&f);
                (f, tok)
            })
            .collect()
    };

    for (turn, (formatted, turn_tokens)) in turns.iter().zip(formatted_turns) {
        if turn_tokens == 0 {
            continue;
        }

        // Single oversized turn: flush current buffer, then split this turn cleanly.
        if turn_tokens > max_chunk_tokens {
            flush(
                &mut buf,
                &mut buf_tokens,
                &mut buf_turns,
                &mut buf_start_line,
                &mut buf_end_line,
                &mut out,
                &mut dropped_short,
            );
            for (_sub_s, _sub_e, slice, sub_tokens) in
                counter.split_line_aligned(&formatted, max_chunk_tokens)
            {
                if slice.trim().is_empty() || sub_tokens < min_chunk_tokens {
                    dropped_short += 1;
                    continue;
                }
                out.push(Chunk {
                    text: slice.to_string(),
                    source_path: source_path.to_string(),
                    start_line: turn.start_line,
                    end_line: turn.end_line,
                    tokens: sub_tokens,
                    source_kind,
                });
            }
            continue;
        }

        // Check whether adding this turn fits within max_chunk_tokens.
        let sep_tokens = if buf.is_empty() { 0 } else { 2 };
        if !buf.is_empty() && buf_tokens + sep_tokens + turn_tokens > max_chunk_tokens {
            flush(
                &mut buf,
                &mut buf_tokens,
                &mut buf_turns,
                &mut buf_start_line,
                &mut buf_end_line,
                &mut out,
                &mut dropped_short,
            );
        }

        if buf.is_empty() {
            buf_start_line = turn.start_line;
        } else {
            buf.push_str("\n\n---\n\n");
        }
        buf.push_str(&formatted);
        buf_end_line = turn.end_line;
        buf_tokens = buf_tokens.saturating_add(sep_tokens + turn_tokens);
        buf_turns += 1;
    }

    flush(
        &mut buf,
        &mut buf_tokens,
        &mut buf_turns,
        &mut buf_start_line,
        &mut buf_end_line,
        &mut out,
        &mut dropped_short,
    );

    (out, dropped_short)
}

/// Strip inline base64 data URIs (e.g., pasted screenshots in chat transcripts)
/// so embedded blobs don't distort embeddings or inflate token counts.
pub fn sanitize_embedded_blobs(text: &str) -> String {
    if !text.contains("base64,") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len().min(16_384));
    let mut rest = text;
    while let Some(pos) = rest.find("data:") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        if let Some(b64_pos) = after.find("base64,")
            && b64_pos < 64
        {
            // Consume base64 payload until whitespace or delimiter.
            let payload_start = b64_pos + "base64,".len();
            let payload_end = after[payload_start..]
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '>' | ']'))
                .map(|p| payload_start + p)
                .unwrap_or(after.len());
            out.push_str("[omitted-base64-blob]");
            rest = &after[payload_end..];
            continue;
        }
        out.push_str("data:");
        rest = &after["data:".len()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::FastCharsCounter;

    #[test]
    fn packs_multiple_turns_up_to_budget_and_tracks_line_span() {
        let counter = FastCharsCounter;
        let turns = vec![
            TurnPair {
                start_line: 10,
                end_line: 14,
                user: "Explain how SIMD dot products work in Rust.".repeat(4),
                assistant: "Use fixed-width chunks_exact(8) accumulators for auto-vectorization."
                    .repeat(4),
            },
            TurnPair {
                start_line: 20,
                end_line: 28,
                user: "How do I benchmark it cleanly?".repeat(4),
                assistant: "Use release builds with black_box and warm caches.".repeat(4),
            },
        ];
        let (chunks, dropped) = chunk_turn_pairs(
            &turns,
            "/tmp/session.jsonl",
            SourceKind::Codex,
            &counter,
            500,
            16,
        );
        assert_eq!(dropped, 0);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 10);
        assert_eq!(chunks[0].end_line, 28);
        assert_eq!(chunks[0].source_kind, SourceKind::Codex);
        assert!(!chunks[0].text.contains("User:"));
        assert!(!chunks[0].text.contains("Assistant:"));
    }

    #[test]
    fn strips_base64_data_uris() {
        let s = "Look at data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA== please.";
        assert_eq!(
            sanitize_embedded_blobs(s),
            "Look at [omitted-base64-blob] please."
        );
    }
}
