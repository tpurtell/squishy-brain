use crate::chunker::{TurnPair, chunk_turn_pairs, sanitize_embedded_blobs};
use crate::tokenizer::TokenCounter;
use crate::types::{Chunk, SourceKind};
use aho_corasick::AhoCorasick;
use memchr::memmem;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;

/// Skip single JSONL lines larger than 1 MiB (almost always giant base64 media or raw tool dumps).
const MAX_JSONL_LINE_BYTES: usize = 1024 * 1024;

/// JSONL files larger than 64 MiB are scanned across multiple parallel byte-range slices
/// to avoid single-file tail stragglers on multi-hundred-MB or multi-GB transcripts.
const PARALLEL_SLICE_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;
const TARGET_SLICE_BYTES: u64 = 32 * 1024 * 1024;

/// Extracted chunks and turn count from a single session log file.
pub struct SessionFileResult {
    pub chunks: Vec<Chunk>,
    pub turns_extracted: usize,
    pub chunks_dropped_short: usize,
}

enum RawEvent {
    User(String),
    Assistant(String),
}

fn codex_matcher() -> &'static AhoCorasick {
    static MATCHER: OnceLock<AhoCorasick> = OnceLock::new();
    MATCHER.get_or_init(|| {
        AhoCorasick::new([
            "\"input_text\"",
            "\"output_text\"",
            "\"user_message\"",
            "\"agent_message\"",
        ])
        .expect("valid static codex prefilter patterns")
    })
}

fn claude_role_matcher() -> &'static AhoCorasick {
    static MATCHER: OnceLock<AhoCorasick> = OnceLock::new();
    MATCHER.get_or_init(|| {
        AhoCorasick::new([
            "\"type\":\"user\"",
            "\"type\": \"user\"",
            "\"type\":\"assistant\"",
            "\"type\": \"assistant\"",
        ])
        .expect("valid static claude prefilter patterns")
    })
}

fn claude_text_matcher() -> &'static AhoCorasick {
    static MATCHER: OnceLock<AhoCorasick> = OnceLock::new();
    MATCHER.get_or_init(|| {
        AhoCorasick::new(["\"type\":\"text\"", "\"type\": \"text\""])
            .expect("valid static claude text patterns")
    })
}

fn agy_matcher() -> &'static AhoCorasick {
    static MATCHER: OnceLock<AhoCorasick> = OnceLock::new();
    MATCHER.get_or_init(|| {
        AhoCorasick::new(["\"USER_INPUT\"", "\"PLANNER_RESPONSE\""])
            .expect("valid static agy prefilter patterns")
    })
}

/// Extract clean user + assistant conversation chunks from a Codex session JSONL file.
pub fn extract_codex_file(
    path: &Path,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> SessionFileResult {
    let turns = extract_jsonl_turns(path, parse_codex_line, PARALLEL_SLICE_THRESHOLD_BYTES);
    finalize_session_turns(
        turns,
        path,
        SourceKind::Codex,
        counter,
        max_chunk_tokens,
        min_chunk_tokens,
    )
}

/// Extract clean user + assistant conversation chunks from a Claude Code JSONL file.
pub fn extract_claude_file(
    path: &Path,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> SessionFileResult {
    let turns = extract_jsonl_turns(path, parse_claude_line, PARALLEL_SLICE_THRESHOLD_BYTES);
    finalize_session_turns(
        turns,
        path,
        SourceKind::Claude,
        counter,
        max_chunk_tokens,
        min_chunk_tokens,
    )
}

/// Extract clean user + assistant conversation chunks from an Antigravity `transcript*.jsonl` file.
pub fn extract_agy_file(
    path: &Path,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> SessionFileResult {
    let turns = extract_jsonl_turns(path, parse_agy_line, PARALLEL_SLICE_THRESHOLD_BYTES);
    finalize_session_turns(
        turns,
        path,
        SourceKind::Agy,
        counter,
        max_chunk_tokens,
        min_chunk_tokens,
    )
}

fn parse_codex_line(raw: &[u8]) -> Option<RawEvent> {
    if raw.len() > MAX_JSONL_LINE_BYTES || codex_matcher().find(raw).is_none() {
        return None;
    }
    let val = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
    let top_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let pl = val.get("payload")?;

    if top_type == "response_item" && pl.get("type").and_then(|v| v.as_str()) == Some("message") {
        let role = pl.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" {
            let u_raw = extract_typed_text_array(pl.get("content"), "input_text")?;
            return clean_user_prompt(&u_raw).map(RawEvent::User);
        }
        if role == "assistant" {
            let a_raw = extract_typed_text_array(pl.get("content"), "output_text")?;
            let cleaned = sanitize_embedded_blobs(a_raw.trim());
            return (!cleaned.is_empty()).then_some(RawEvent::Assistant(cleaned));
        }
    } else if top_type == "event_msg" {
        let pt = pl.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if pt == "user_message" {
            let u_raw = pl.get("message").and_then(|v| v.as_str())?;
            return clean_user_prompt(u_raw).map(RawEvent::User);
        }
        if pt == "agent_message" {
            let a_raw = pl.get("message").and_then(|v| v.as_str())?;
            let cleaned = sanitize_embedded_blobs(a_raw.trim());
            return (!cleaned.is_empty()).then_some(RawEvent::Assistant(cleaned));
        }
    }
    None
}

fn parse_claude_line(raw: &[u8]) -> Option<RawEvent> {
    if raw.len() > MAX_JSONL_LINE_BYTES {
        return None;
    }
    // Single-pass SIMD Teddy prefilter rejects ~95%+ of Claude logs in one read.
    let m = claude_role_matcher().find(raw)?;
    let is_user_cand = m.pattern().as_usize() < 2;
    let is_asst_cand = !is_user_cand;

    if memmem::find(raw, b"\"type\":\"api-request").is_some()
        || memmem::find(raw, b"\"isMeta\":true").is_some()
    {
        return None;
    }
    if is_user_cand
        && memmem::find(raw, b"\"type\":\"tool_result\"").is_some()
        && claude_text_matcher().find(raw).is_none()
    {
        return None;
    }
    if is_asst_cand && claude_text_matcher().find(raw).is_none() {
        return None;
    }

    let val = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
    if val.get("isMeta").and_then(|v| v.as_bool()).unwrap_or(false) {
        return None;
    }
    let top_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");

    if top_type == "user" {
        if let Some(origin) = val.get("turnOrigin").and_then(|v| v.as_str())
            && matches!(origin, "task_notification" | "peer")
        {
            return None;
        }
        if val.get("promptSource").and_then(|v| v.as_str()) == Some("system") {
            return None;
        }
        let content = val.get("message").and_then(|m| m.get("content"))?;
        let raw_text = match content {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(_) => extract_typed_text_array(Some(content), "text"),
            _ => None,
        }?;
        return clean_user_prompt(&raw_text).map(RawEvent::User);
    }

    if top_type == "assistant" {
        let content = val.get("message").and_then(|m| m.get("content"))?;
        let raw_text = match content {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(_) => extract_typed_text_array(Some(content), "text"),
            _ => None,
        }?;
        let cleaned = sanitize_embedded_blobs(raw_text.trim());
        return (!cleaned.is_empty()).then_some(RawEvent::Assistant(cleaned));
    }

    None
}

fn parse_agy_line(raw: &[u8]) -> Option<RawEvent> {
    if raw.len() > MAX_JSONL_LINE_BYTES
        || agy_matcher().find(raw).is_none()
        || memmem::find(raw, b"\"content\"").is_none()
    {
        return None;
    }
    let val = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
    let top_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let content = val.get("content").and_then(|v| v.as_str())?;

    if top_type == "USER_INPUT" {
        let unwrapped = unwrap_user_request(content);
        return clean_user_prompt(unwrapped).map(RawEvent::User);
    }
    if top_type == "PLANNER_RESPONSE" {
        let cleaned = sanitize_embedded_blobs(content.trim());
        return (!cleaned.is_empty()).then_some(RawEvent::Assistant(cleaned));
    }
    None
}

/// Scan a JSONL file into chronological user + assistant turn pairs with exact 1-based line
/// numbers. Files exceeding `parallel_threshold` bytes are scanned across parallel byte-range
/// slices and stitched via exact line-count prefix sums.
fn extract_jsonl_turns<F>(path: &Path, parse_line: F, parallel_threshold: u64) -> Vec<TurnPair>
where
    F: Fn(&[u8]) -> Option<RawEvent> + Send + Sync + Copy,
{
    let file_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if file_len == 0 {
        return Vec::new();
    }

    if file_len <= parallel_threshold {
        let (_, events) = scan_byte_slice(path, 0, file_len, parse_line);
        return pair_events(events);
    }

    let num_slices = (file_len / TARGET_SLICE_BYTES).clamp(2, 8) as usize;
    let slice_size = file_len.div_ceil(num_slices as u64);

    let slice_outputs: Vec<(usize, Vec<(usize, RawEvent)>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_slices);
        for idx in 0..num_slices {
            let start = (idx as u64) * slice_size;
            let end = ((idx as u64 + 1) * slice_size).min(file_len);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || scan_byte_slice(path, start, end, parse_line)));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    // Prefix-sum line counts across slices to recover exact global 1-based line numbers.
    let total_events: usize = slice_outputs.iter().map(|(_, evs)| evs.len()).sum();
    let mut merged = Vec::with_capacity(total_events);
    let mut line_offset = 0usize;
    for (slice_lines, events) in slice_outputs {
        for (local_line, ev) in events {
            merged.push((line_offset + local_line, ev));
        }
        line_offset += slice_lines;
    }

    pair_events(merged)
}

/// Scan all complete lines whose starting byte offset lies in `[start, end)`.
/// Returns `(lines_owned_by_slice, Vec<(1_based_local_line_no, RawEvent)>)`.
fn scan_byte_slice<F>(
    path: &Path,
    start: u64,
    end: u64,
    parse_line: F,
) -> (usize, Vec<(usize, RawEvent)>)
where
    F: Fn(&[u8]) -> Option<RawEvent>,
{
    let Ok(mut file) = File::open(path) else {
        return (0, Vec::new());
    };
    let mut pos = start;
    if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
        return (0, Vec::new());
    }

    let mut reader = BufReader::with_capacity(128 * 1024, file);
    let mut raw = Vec::with_capacity(16 * 1024);

    // Slice `start > 0`: skip the partial tail of the line owned by the previous slice.
    if start > 0 {
        raw.clear();
        let Ok(skipped) = reader.read_until(b'\n', &mut raw) else {
            return (0, Vec::new());
        };
        if skipped == 0 {
            return (0, Vec::new());
        }
        pos += skipped as u64;
    }

    let mut local_line = 0usize;
    let mut events = Vec::new();

    while pos < end {
        raw.clear();
        let Ok(n) = reader.read_until(b'\n', &mut raw) else {
            break;
        };
        if n == 0 {
            break;
        }
        pos += n as u64;
        local_line += 1;

        if let Some(ev) = parse_line(&raw) {
            events.push((local_line, ev));
        }
    }

    (local_line, events)
}

fn pair_events(events: Vec<(usize, RawEvent)>) -> Vec<TurnPair> {
    let mut turns = Vec::new();
    let mut pending_user: Option<(usize, String)> = None;
    let mut pending_asst_parts: Vec<String> = Vec::new();
    let mut pending_asst_end = 0usize;

    for (line_no, ev) in events {
        match ev {
            RawEvent::User(u_text) => {
                flush_pending_turn(
                    &mut turns,
                    &mut pending_user,
                    &mut pending_asst_parts,
                    &mut pending_asst_end,
                );
                pending_user = Some((line_no, u_text));
            }
            RawEvent::Assistant(a_text) => {
                if pending_user.is_some() {
                    pending_asst_parts.push(a_text);
                    pending_asst_end = line_no;
                }
            }
        }
    }

    flush_pending_turn(
        &mut turns,
        &mut pending_user,
        &mut pending_asst_parts,
        &mut pending_asst_end,
    );
    turns
}

fn unwrap_user_request(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(start) = trimmed.find("<USER_REQUEST>") {
        let after = &trimmed[start + "<USER_REQUEST>".len()..];
        if let Some(end) = after.find("</USER_REQUEST>") {
            return after[..end].trim();
        }
        return after.trim();
    }
    trimmed
}

fn extract_typed_text_array(
    content: Option<&serde_json::Value>,
    expected_type: &str,
) -> Option<String> {
    let arr = content?.as_array()?;
    let mut parts = Vec::new();
    for item in arr {
        if item.get("type").and_then(|v| v.as_str()) == Some(expected_type)
            && let Some(t) = item.get("text").and_then(|v| v.as_str())
        {
            let s = t.trim();
            if !s.is_empty() {
                parts.push(s);
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Filter out system boilerplate, compaction summaries, harness injections, and empty prompts.
pub fn clean_user_prompt(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }

    const BOILERPLATE_PREFIXES: &[&str] = &[
        "# AGENTS.md",
        "<SYSTEM_MESSAGE>",
        "<CONTEXT_SUMMARY>",
        "<task-notification>",
        "<local-command",
        "<command-name>",
        "<command-message>",
        "<environment_context>",
        "<INSTRUCTIONS>",
        "<permissions",
        "<turn_aborted>",
        "<subagent_notification>",
        "<codex_internal_context",
        "<external_codex_apps_",
        "<fork-boilerplate>",
        "This session is being continued from a previous conversation",
        "[Request interrupted",
        "Base directory for this skill:",
        "activate peerswarm",
    ];

    for prefix in BOILERPLATE_PREFIXES {
        if t.starts_with(prefix) {
            return None;
        }
    }

    let sanitized = sanitize_embedded_blobs(t);
    let trimmed = sanitized.trim();
    if trimmed.len() < 4 {
        return None;
    }
    Some(trimmed.to_string())
}

fn flush_pending_turn(
    turns: &mut Vec<TurnPair>,
    pending_user: &mut Option<(usize, String)>,
    pending_asst_parts: &mut Vec<String>,
    pending_asst_end: &mut usize,
) {
    if let Some((start_line, user)) = pending_user.take()
        && !pending_asst_parts.is_empty()
    {
        let assistant = pending_asst_parts.join("\n\n");
        let end_line = (*pending_asst_end).max(start_line);
        turns.push(TurnPair {
            start_line,
            end_line,
            user,
            assistant,
        });
    }
    pending_asst_parts.clear();
    *pending_asst_end = 0;
}

fn finalize_session_turns(
    turns: Vec<TurnPair>,
    path: &Path,
    kind: SourceKind,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> SessionFileResult {
    let turns_extracted = turns.len();
    if turns.is_empty() {
        return empty_result();
    }
    let source_path = path.to_string_lossy();
    let (chunks, chunks_dropped_short) = chunk_turn_pairs(
        &turns,
        &source_path,
        kind,
        counter,
        max_chunk_tokens,
        min_chunk_tokens,
    );
    SessionFileResult {
        chunks,
        turns_extracted,
        chunks_dropped_short,
    }
}

fn empty_result() -> SessionFileResult {
    SessionFileResult {
        chunks: Vec::new(),
        turns_extracted: 0,
        chunks_dropped_short: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::FastCharsCounter;
    use tempfile::TempDir;

    #[test]
    fn extracts_codex_claude_and_agy_and_skips_boilerplate() {
        let tmp = TempDir::new().unwrap();
        let counter = FastCharsCounter;

        let codex = tmp.path().join("codex.jsonl");
        fs::write(
            &codex,
            concat!(
                "{\"type\":\"session_meta\",\"payload\":{\"cwd\":\"/tmp/demo\"}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"# AGENTS.md instructions boilerplate\"}]}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"How do we optimize quantized GEMM warp tiling for SM120 shared memory banks?\"}]}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"custom_tool_call_output\",\"output\":\"huge tool dump\"}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"assistant\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"Use swizzled 128-byte shared memory layouts and double-buffered cp.async tiles to eliminate bank conflicts and hide global latency.\"}]}}\n"
            ),
        )
        .unwrap();
        let res = extract_codex_file(&codex, &counter, 4096, 16);
        assert_eq!(res.turns_extracted, 1);
        assert_eq!(res.chunks.len(), 1);
        assert_eq!(res.chunks[0].start_line, 3);
        assert_eq!(res.chunks[0].end_line, 5);
        assert_eq!(res.chunks[0].source_kind, SourceKind::Codex);
        assert!(!res.chunks[0].text.contains("AGENTS.md"));

        let claude = tmp.path().join("claude.jsonl");
        fs::write(
            &claude,
            concat!(
                "{\"type\":\"user\",\"isMeta\":true,\"message\":{\"role\":\"user\",\"content\":\"meta boilerplate\"}}\n",
                "{\"type\":\"user\",\"turnOrigin\":\"task_notification\",\"message\":{\"role\":\"user\",\"content\":\"<task-notification>done</task-notification>\"}}\n",
                "{\"type\":\"user\",\"turnOrigin\":\"human\",\"message\":{\"role\":\"user\",\"content\":\"Why does our streaming reservoir use second-nearest similarity as its density tie-breaker?\"}}\n",
                "{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":\"raw tool output\"}]}}\n",
                "{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"internal chain\"},{\"type\":\"text\",\"text\":\"Evicting the item with higher second-nearest similarity thins dense clusters while preserving outer boundary samples.\"}]}}\n"
            ),
        )
        .unwrap();
        let res = extract_claude_file(&claude, &counter, 4096, 16);
        assert_eq!(res.turns_extracted, 1);
        assert_eq!(res.chunks.len(), 1);
        assert_eq!(res.chunks[0].start_line, 3);
        assert_eq!(res.chunks[0].end_line, 5);
        assert_eq!(res.chunks[0].source_kind, SourceKind::Claude);
        assert!(!res.chunks[0].text.contains("internal chain"));

        let agy = tmp.path().join("transcript_full.jsonl");
        fs::write(
            &agy,
            concat!(
                "{\"type\":\"SYSTEM_MESSAGE\",\"content\":\"system boot\"}\n",
                "{\"type\":\"USER_INPUT\",\"content\":\"<USER_REQUEST>Design a constant-memory calibration sampler that merges code and conversation pools cleanly.</USER_REQUEST>\"}\n",
                "{\"type\":\"GENERIC\",\"content\":\"giant tool log\"}\n",
                "{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Maintain two streaming pools each capped at C + P, then trim both to shared final targets after scanning finishes.\"}\n"
            ),
        )
        .unwrap();
        let res = extract_agy_file(&agy, &counter, 4096, 16);
        assert_eq!(res.turns_extracted, 1);
        assert_eq!(res.chunks.len(), 1);
        assert_eq!(res.chunks[0].start_line, 2);
        assert_eq!(res.chunks[0].end_line, 4);
        assert_eq!(res.chunks[0].source_kind, SourceKind::Agy);
        assert!(!res.chunks[0].text.contains("<USER_REQUEST>"));
    }

    #[test]
    fn parallel_byte_slice_scanner_matches_single_pass_exact_lines() {
        let tmp = TempDir::new().unwrap();
        let p = tmp.path().join("multi.jsonl");
        let mut buf = String::new();
        for i in 0..40 {
            buf.push_str(&format!(
                "{{\"type\":\"GENERIC\",\"content\":\"noise-{i}\"}}\n"
            ));
            buf.push_str(&format!(
                "{{\"type\":\"USER_INPUT\",\"content\":\"<USER_REQUEST>Question number {i} about quantized calibration.</USER_REQUEST>\"}}\n"
            ));
            buf.push_str(&format!(
                "{{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Answer number {i} describing streaming diversity.\"}}\n"
            ));
        }
        fs::write(&p, &buf).unwrap();

        let single = extract_jsonl_turns(&p, parse_agy_line, u64::MAX);
        // Force multi-slice mode with tiny threshold = 1 byte (hits 2 slices via clamp).
        let sliced = extract_jsonl_turns(&p, parse_agy_line, 1);
        assert_eq!(single.len(), 40);
        assert_eq!(single.len(), sliced.len());
        for (a, b) in single.iter().zip(sliced.iter()) {
            assert_eq!(a.start_line, b.start_line);
            assert_eq!(a.end_line, b.end_line);
            assert_eq!(a.user, b.user);
            assert_eq!(a.assistant, b.assistant);
        }
    }
}
