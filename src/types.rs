use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Origin category of a calibration chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Code,
    Codex,
    Claude,
    Agy,
    PeerswarmMail,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Agy => "agy",
            Self::PeerswarmMail => "peerswarm_mail",
        }
    }
}

/// A line-aligned text chunk ready for embedding and diversity selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub text: String,
    pub source_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub tokens: usize,
    pub source_kind: SourceKind,
}

/// Fast 64-bit FNV-1a hash of chunk text used for exact-duplicate suppression
/// before embedding (exact duplicates have cosine similarity 1.0 and would
/// always be immediately evicted by the closest-pair reservoir).
#[inline]
pub fn hash_chunk_text(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    // Fold length to reduce trivial collision risk on identical prefixes.
    hash ^= text.len() as u64;
    hash.wrapping_mul(0x0100_0000_01b3)
}

#[derive(Debug, Default, Clone)]
pub struct CodeScanStats {
    pub files_walked: usize,
    pub files_accepted: usize,
    pub files_skipped_ext: usize,
    pub files_skipped_size: usize,
    pub files_skipped_binary: usize,
    pub files_cut_long_lines: usize,
    pub boilerplate_lines_stripped: usize,
    pub chunks_emitted: usize,
    pub chunks_dropped_short: usize,
    pub chunks_dropped_repetitive: usize,
}

#[derive(Debug, Default, Clone)]
pub struct SessionScanStats {
    pub codex_files: usize,
    pub claude_files: usize,
    pub agy_files: usize,
    pub peerswarm_dbs: usize,
    pub turns_extracted: usize,
    pub chunks_emitted: usize,
    pub chunks_dropped_short: usize,
    pub chunks_dropped_repetitive: usize,
    pub chunks_by_kind: BTreeMap<SourceKind, usize>,
}

#[derive(Debug, Default, Clone)]
pub struct PoolStats {
    pub seen_chunks: usize,
    pub seen_tokens: usize,
    pub duplicates_skipped: usize,
    pub zero_norm_skipped: usize,
    pub evictions_streaming: usize,
    pub evictions_finalize: usize,
    pub pre_finalize_chunks: usize,
    pub pre_finalize_tokens: usize,
    pub final_chunks: usize,
    pub final_tokens: usize,
    pub final_by_kind: BTreeMap<SourceKind, (usize, usize)>,
}

#[derive(Debug, Default, Clone)]
pub struct TimingStats {
    pub discovery_secs: f64,
    pub code_scan_and_embed_secs: f64,
    pub convo_scan_and_embed_secs: f64,
    pub embed_only_secs: f64,
    pub pool_insert_only_secs: f64,
    pub finalize_secs: f64,
    pub write_secs: f64,
    pub total_secs: f64,
    pub total_embedded_chunks: usize,
    pub peak_rss_bytes: Option<u64>,
}

#[derive(Debug, Default, Clone)]
pub struct RunSummary {
    pub discovered_source_roots: Vec<PathBuf>,
    pub discovered_peerswarm_dbs: Vec<PathBuf>,
    pub code_scan: CodeScanStats,
    pub session_scan: SessionScanStats,
    pub code_pool: PoolStats,
    pub convo_pool: PoolStats,
    pub code_target_tokens: usize,
    pub convo_target_tokens: usize,
    pub code_out_path: PathBuf,
    pub convo_out_path: PathBuf,
    pub timings: TimingStats,
}
