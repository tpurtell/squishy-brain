use clap::Parser;
use std::path::PathBuf;

/// Default deterministic seed for path-randomized streaming insertion order.
pub const DEFAULT_SHUFFLE_SEED: u64 = 0x5351_5549_5348_5901;

/// Constant-memory streaming diversity sampler for personal LLM calibration sets.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "squishy-brain",
    version,
    about = "Distill local codebases and AI coding sessions into maximally diverse, fixed-token LLM calibration datasets at constant memory."
)]
pub struct Cli {
    /// Output directory where `code.jsonl` and `convo.jsonl` are written.
    #[arg(long, default_value = "output")]
    pub out_dir: PathBuf,

    /// Target token budget for the code calibration split (`C`).
    #[arg(long, default_value_t = 350_000)]
    pub code_tokens: usize,

    /// Target token budget for the conversation/mail calibration split (`P`).
    #[arg(long, default_value_t = 150_000)]
    pub convo_tokens: usize,

    /// Maximum tokens per individual chunk (aligned cleanly on line boundaries).
    #[arg(long, default_value_t = 4_096)]
    pub max_chunk_tokens: usize,

    /// Minimum tokens required to keep a chunk (drops trivial micro-snippets).
    #[arg(long, default_value_t = 64)]
    pub min_chunk_tokens: usize,

    /// Maximum line length in characters; code files with any line exceeding this are skipped.
    #[arg(long, default_value_t = 2_000)]
    pub max_line_len: usize,

    /// Maximum file size in bytes considered by the code scanner.
    #[arg(long, default_value_t = 2 * 1024 * 1024)]
    pub max_file_bytes: u64,

    /// Model2Vec HuggingFace repo ID or local model directory.
    #[arg(long, default_value = "minishlab/potion-retrieval-32M")]
    pub model: String,

    /// Maximum tokens passed to the embedding model per chunk (0 = unlimited).
    #[arg(long, default_value_t = 4_096)]
    pub embed_max_length: usize,

    /// Optional HuggingFace tokenizer repo ID or local path to `tokenizer.json`.
    /// When omitted, token costs are estimated with fast `chars / 4`.
    #[arg(long)]
    pub tokenizer: Option<String>,

    /// Explicit Codex session directories (repeatable; defaults to auto-discovering `~/.codex*/sessions`).
    #[arg(long)]
    pub codex_dir: Vec<PathBuf>,

    /// Explicit Claude Code project directories (repeatable; defaults to auto-discovering `~/.claude*/projects`).
    #[arg(long)]
    pub claude_dir: Vec<PathBuf>,

    /// Explicit Antigravity root directories containing `brain/` (repeatable; defaults to `~/.gemini/antigravity*`).
    #[arg(long)]
    pub agy_dir: Vec<PathBuf>,

    /// Explicit PeerSwarm SQLite database paths (repeatable; also auto-discovered under source roots).
    #[arg(long)]
    pub peerswarm_db: Vec<PathBuf>,

    /// Explicit source repository/code directories to scan (repeatable; added to auto-discovered roots).
    #[arg(long)]
    pub source_dir: Vec<PathBuf>,

    /// Disable automatic discovery of default home session directories and workspace roots.
    #[arg(long, default_value_t = false)]
    pub no_auto_discover: bool,

    /// Number of chunks embedded per streaming batch.
    #[arg(long, default_value_t = 512)]
    pub batch_size: usize,

    /// Override Rayon worker thread count (defaults to available logical CPUs).
    #[arg(long)]
    pub threads: Option<usize>,

    /// Deterministic seed used to randomize file/session insertion order by path
    /// (prevents repo/directory or file-size arrival bias during streaming eviction).
    #[arg(long, default_value_t = DEFAULT_SHUFFLE_SEED)]
    pub seed: u64,
}

impl Cli {
    pub fn total_budget(&self) -> usize {
        self.code_tokens.saturating_add(self.convo_tokens)
    }
}
