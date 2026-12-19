pub mod chunker;
pub mod cli;
pub mod code_scanner;
pub mod discovery;
pub mod embedder;
pub mod peerswarm;
pub mod pool;
pub mod sessions;
pub mod tokenizer;
pub mod types;
pub mod writer;

use anyhow::Result;
use cli::Cli;
use code_scanner::{collect_code_files, scan_single_code_file};
use discovery::discover_all;
use embedder::{Embedder, Model2VecEmbedder};
use peerswarm::extract_peerswarm_db;
use pool::{DiversityPool, compute_shared_targets};
use sessions::{extract_agy_file, extract_claude_file, extract_codex_file};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::time::Instant;
use tokenizer::{TokenCounter, build_token_counter};
use types::{
    Chunk, CodeScanStats, RunSummary, SessionScanStats, SourceKind, TimingStats, hash_chunk_text,
};
use writer::{peak_rss_bytes, write_chunks_jsonl};

/// Low-contention 64-shard exact-text hash set for pre-embedding deduplication across
/// parallel scanner threads.
struct ShardedDeduper {
    shards: [Mutex<HashSet<u64>>; 64],
}

impl ShardedDeduper {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(HashSet::new())),
        }
    }

    #[inline]
    fn insert_if_novel(&self, text: &str) -> bool {
        let h = hash_chunk_text(text);
        let shard = (h as usize) & 63;
        self.shards[shard].lock().unwrap().insert(h)
    }
}

/// Execute the full CLI pipeline with the configured Model2Vec embedder and token counter.
pub fn run_cli(cli: &Cli) -> Result<RunSummary> {
    if let Some(threads) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build_global();
    }

    let counter = build_token_counter(cli.tokenizer.as_deref())?;
    let max_len = if cli.embed_max_length == 0 {
        None
    } else {
        Some(cli.embed_max_length)
    };
    let embedder = Model2VecEmbedder::load(&cli.model, max_len)?;
    run_with_backends(cli, counter.as_ref(), &embedder)
}

/// Execute the full streaming diversity pipeline with pluggable `TokenCounter` and `Embedder`.
/// Used directly by offline integration tests and custom library callers.
pub fn run_with_backends(
    cli: &Cli,
    counter: &dyn TokenCounter,
    embedder: &dyn Embedder,
) -> Result<RunSummary> {
    let wall_start = Instant::now();
    let mut timings = TimingStats::default();

    let num_workers = cli
        .threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        })
        .max(1);

    // Stage 1: Discover session logs, canonical repository roots, and PeerSwarm SQLite DBs.
    let t0 = Instant::now();
    let discovered = discover_all(cli);
    timings.discovery_secs = t0.elapsed().as_secs_f64();

    let total_budget = cli.total_budget();
    let dim = embedder.dim();
    let channel_cap = (num_workers / 2).clamp(16, 48);

    let mut code_pool = DiversityPool::new(dim, total_budget);
    let mut convo_pool = DiversityPool::new(dim, total_budget);

    let embed_cpu_ns = AtomicU64::new(0);
    let embedded_total = AtomicUsize::new(0);

    // Stage 2: Stream code repositories via dedicated scoped worker threads -> per-worker dedupe
    // + zero-clone `embed_one` -> bounded channel -> consumer `DiversityPool::insert`.
    // Producers never touch Rayon, so bounded backpressure is provably deadlock-free.
    let t_code = Instant::now();
    let (code_files, skipped_ext) = collect_code_files(&discovered.source_roots);
    let mut code_scan = CodeScanStats {
        files_skipped_ext: skipped_ext,
        ..Default::default()
    };

    if !code_files.is_empty() {
        let deduper = ShardedDeduper::new();
        let next_idx = AtomicUsize::new(0);
        let worker_count = num_workers.min(code_files.len());
        let (tx, rx) = sync_channel::<(CodeScanStats, usize, Vec<(Chunk, Vec<f32>)>)>(channel_cap);

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                let tx_w = tx.clone();
                let files_ref = &code_files;
                let dedup_ref = &deduper;
                let next_ref = &next_idx;
                let embed_ns_ref = &embed_cpu_ns;
                let embedded_ref = &embedded_total;
                s.spawn(move || {
                    loop {
                        // Claim small chunks of 16 files per atomic fetch for low overhead.
                        let start = next_ref.fetch_add(16, Ordering::Relaxed);
                        if start >= files_ref.len() {
                            break;
                        }
                        let end = (start + 16).min(files_ref.len());
                        let mut batch_stats = CodeScanStats::default();
                        let mut batch_dups = 0usize;
                        let mut embedded_items: Vec<(Chunk, Vec<f32>)> = Vec::new();
                        let mut local_embed_ns = 0u64;

                        for path in &files_ref[start..end] {
                            let res = scan_single_code_file(
                                path,
                                counter,
                                cli.max_file_bytes,
                                cli.max_line_len,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            );
                            batch_stats.files_walked += res.stats.files_walked;
                            batch_stats.files_accepted += res.stats.files_accepted;
                            batch_stats.files_skipped_size += res.stats.files_skipped_size;
                            batch_stats.files_skipped_binary += res.stats.files_skipped_binary;
                            batch_stats.files_cut_long_lines += res.stats.files_cut_long_lines;
                            batch_stats.chunks_emitted += res.stats.chunks_emitted;
                            batch_stats.chunks_dropped_short += res.stats.chunks_dropped_short;

                            for chunk in res.chunks {
                                if dedup_ref.insert_if_novel(&chunk.text) {
                                    let te = Instant::now();
                                    let vec = embedder.embed_one(&chunk.text);
                                    local_embed_ns += te.elapsed().as_nanos() as u64;
                                    embedded_items.push((chunk, vec));
                                } else {
                                    batch_dups += 1;
                                }
                            }
                        }

                        if !embedded_items.is_empty() {
                            embed_ns_ref.fetch_add(local_embed_ns, Ordering::Relaxed);
                            embedded_ref.fetch_add(embedded_items.len(), Ordering::Relaxed);
                        }
                        if tx_w
                            .send((batch_stats, batch_dups, embedded_items))
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
            drop(tx);

            for (stats, dups, items) in rx {
                code_scan.files_walked += stats.files_walked;
                code_scan.files_accepted += stats.files_accepted;
                code_scan.files_skipped_size += stats.files_skipped_size;
                code_scan.files_skipped_binary += stats.files_skipped_binary;
                code_scan.files_cut_long_lines += stats.files_cut_long_lines;
                code_scan.chunks_emitted += stats.chunks_emitted;
                code_scan.chunks_dropped_short += stats.chunks_dropped_short;
                code_pool.record_duplicates_skipped(dups);

                if !items.is_empty() {
                    let ti = Instant::now();
                    for (chunk, vec) in items {
                        code_pool.insert(chunk, &vec);
                    }
                    timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
                }
            }
        });
    }
    timings.code_scan_and_embed_secs = t_code.elapsed().as_secs_f64();

    // Stage 3: Stream Codex, Claude, Antigravity, and PeerSwarm mail -> convo_pool (cap C+P).
    let t_convo = Instant::now();
    let mut session_scan = SessionScanStats {
        codex_files: discovered.codex_files.len(),
        claude_files: discovered.claude_files.len(),
        agy_files: discovered.agy_files.len(),
        peerswarm_dbs: discovered.peerswarm_dbs.len(),
        ..Default::default()
    };

    // Sort session jobs by file size descending (LPT scheduling) and dispatch via an atomic
    // counter across scoped OS threads so every worker starts on the largest logs immediately
    // at t=0, eliminating tail stragglers with zero Rayon deadlock risk.
    let mut session_jobs: Vec<(u64, SourceKind, &PathBuf)> = Vec::with_capacity(
        discovered.codex_files.len() + discovered.claude_files.len() + discovered.agy_files.len(),
    );
    for p in &discovered.codex_files {
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        session_jobs.push((sz, SourceKind::Codex, p));
    }
    for p in &discovered.claude_files {
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        session_jobs.push((sz, SourceKind::Claude, p));
    }
    for p in &discovered.agy_files {
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        session_jobs.push((sz, SourceKind::Agy, p));
    }
    session_jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    let total_sources = session_jobs.len() + discovered.peerswarm_dbs.len();
    if total_sources > 0 {
        let deduper = ShardedDeduper::new();
        let next_db = AtomicUsize::new(0);
        let next_job = AtomicUsize::new(0);
        let worker_count = num_workers.min(total_sources);
        let (tx, rx) = sync_channel::<(usize, usize, usize, Vec<(Chunk, Vec<f32>)>)>(channel_cap);

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                let tx_w = tx.clone();
                let dbs_ref = &discovered.peerswarm_dbs;
                let jobs_ref = &session_jobs;
                let dedup_ref = &deduper;
                let next_db_ref = &next_db;
                let next_job_ref = &next_job;
                let embed_ns_ref = &embed_cpu_ns;
                let embedded_ref = &embedded_total;
                s.spawn(move || {
                    let process_result = |res: sessions::SessionFileResult| -> bool {
                        let mut dups = 0usize;
                        let mut embedded_items: Vec<(Chunk, Vec<f32>)> =
                            Vec::with_capacity(res.chunks.len());
                        let mut local_embed_ns = 0u64;

                        for chunk in res.chunks {
                            if dedup_ref.insert_if_novel(&chunk.text) {
                                let te = Instant::now();
                                let vec = embedder.embed_one(&chunk.text);
                                local_embed_ns += te.elapsed().as_nanos() as u64;
                                embedded_items.push((chunk, vec));
                            } else {
                                dups += 1;
                            }
                        }

                        if !embedded_items.is_empty() {
                            embed_ns_ref.fetch_add(local_embed_ns, Ordering::Relaxed);
                            embedded_ref.fetch_add(embedded_items.len(), Ordering::Relaxed);
                        }
                        tx_w.send((
                            res.turns_extracted,
                            res.chunks_dropped_short,
                            dups,
                            embedded_items,
                        ))
                        .is_ok()
                    };

                    // Claim PeerSwarm SQLite DBs first in parallel with the largest JSONL logs.
                    loop {
                        let di = next_db_ref.fetch_add(1, Ordering::Relaxed);
                        if di >= dbs_ref.len() {
                            break;
                        }
                        let res = extract_peerswarm_db(
                            &dbs_ref[di],
                            counter,
                            cli.max_chunk_tokens,
                            cli.min_chunk_tokens,
                        );
                        if !process_result(res) {
                            return;
                        }
                    }

                    // Pull session logs in strict largest-first LPT order.
                    loop {
                        let ji = next_job_ref.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs_ref.len() {
                            break;
                        }
                        let (_, kind, path) = jobs_ref[ji];
                        let res = match kind {
                            SourceKind::Codex => extract_codex_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            SourceKind::Claude => extract_claude_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            SourceKind::Agy => extract_agy_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            _ => unreachable!(),
                        };
                        if !process_result(res) {
                            return;
                        }
                    }
                });
            }
            drop(tx);

            for (turns, dropped, dups, items) in rx {
                session_scan.turns_extracted += turns;
                session_scan.chunks_dropped_short += dropped;
                session_scan.chunks_emitted += items.len() + dups;
                convo_pool.record_duplicates_skipped(dups);

                if !items.is_empty() {
                    let ti = Instant::now();
                    for (chunk, vec) in items {
                        *session_scan
                            .chunks_by_kind
                            .entry(chunk.source_kind)
                            .or_insert(0) += 1;
                        convo_pool.insert(chunk, &vec);
                    }
                    timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
                }
            }
        });
    }
    timings.convo_scan_and_embed_secs = t_convo.elapsed().as_secs_f64();

    timings.total_embedded_chunks = embedded_total.load(Ordering::Relaxed);
    // Wall-equivalent embedding time across workers (`sum(worker_embed_time) / num_workers`).
    timings.embed_only_secs =
        (embed_cpu_ns.load(Ordering::Relaxed) as f64 / 1e9) / (num_workers as f64);

    // Stage 4: Shared `C + P` finalization.
    let t_fin = Instant::now();
    let (code_target, convo_target) = compute_shared_targets(
        cli.code_tokens,
        cli.convo_tokens,
        code_pool.total_tokens(),
        convo_pool.total_tokens(),
    );
    let code_pool_stats = code_pool.finalize_to(code_target);
    let convo_pool_stats = convo_pool.finalize_to(convo_target);
    timings.finalize_secs = t_fin.elapsed().as_secs_f64();

    // Stage 5: Write `code.jsonl` and `convo.jsonl`.
    let t_write = Instant::now();
    let code_out_path = cli.out_dir.join("code.jsonl");
    let convo_out_path = cli.out_dir.join("convo.jsonl");
    let final_code_chunks = code_pool.into_sorted_chunks();
    let final_convo_chunks = convo_pool.into_sorted_chunks();
    write_chunks_jsonl(&code_out_path, &final_code_chunks)?;
    write_chunks_jsonl(&convo_out_path, &final_convo_chunks)?;
    timings.write_secs = t_write.elapsed().as_secs_f64();

    timings.total_secs = wall_start.elapsed().as_secs_f64();
    timings.peak_rss_bytes = peak_rss_bytes();

    Ok(RunSummary {
        discovered_source_roots: discovered.source_roots,
        discovered_peerswarm_dbs: discovered.peerswarm_dbs,
        code_scan,
        session_scan,
        code_pool: code_pool_stats,
        convo_pool: convo_pool_stats,
        code_target_tokens: code_target,
        convo_target_tokens: convo_target,
        code_out_path,
        convo_out_path,
        timings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::HashEmbedder;
    use crate::tokenizer::FastCharsCounter;
    use rusqlite::Connection;
    use std::fs;
    use tempfile::TempDir;

    fn base_cli(out_dir: PathBuf) -> Cli {
        Cli {
            out_dir,
            code_tokens: 700,
            convo_tokens: 300,
            max_chunk_tokens: 200,
            min_chunk_tokens: 20,
            max_line_len: 500,
            max_file_bytes: 1_000_000,
            model: "synthetic".to_string(),
            embed_max_length: 512,
            tokenizer: None,
            codex_dir: Vec::new(),
            claude_dir: Vec::new(),
            agy_dir: Vec::new(),
            peerswarm_db: Vec::new(),
            source_dir: Vec::new(),
            no_auto_discover: true,
            batch_size: 8,
            threads: Some(2),
        }
    }

    #[test]
    fn end_to_end_offline_pipeline_across_all_five_sources_and_shortfall_redistribution() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        // 1. Synthetic git repository + linked worktree + minified file.
        let repo = root.join("demo_repo");
        fs::create_dir_all(repo.join(".git/worktrees/feat")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        for idx in 0..8 {
            let mut body = String::new();
            for line in 0..24 {
                body.push_str(&format!(
                    "pub fn kernel_variant_{idx}_step_{line}(x: f32) -> f32 {{ x * {idx}.5 + {line}.0 }}\n"
                ));
            }
            fs::write(repo.join(format!("src/mod_{idx}.rs")), body).unwrap();
        }
        // Ultra-long single-line file that MUST be cut.
        fs::write(repo.join("src/minified.js"), "x".repeat(800)).unwrap();

        let worktree = root.join("demo_worktree");
        fs::create_dir_all(&worktree).unwrap();
        fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", repo.join(".git/worktrees/feat").display()),
        )
        .unwrap();

        // 2. PeerSwarm DB inside `<repo>/peerswarm.state/work/peerswarm.db`.
        let ps_dir = repo.join("peerswarm.state/work");
        fs::create_dir_all(&ps_dir).unwrap();
        let db_path = ps_dir.join("peerswarm.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    from_peer TEXT NOT NULL,
                    to_peer TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL
                );
                INSERT INTO messages (thread_id, from_peer, to_peer, kind, subject, body) VALUES
                    ('op-main', 'operator', 'agent-a', 'chat', 'Budget check', 'Ensure the streaming diversity pool honors C plus P strictly even when one modality runs short of its nominal allocation.'),
                    ('op-main', 'agent-a', 'operator', 'chat', 'Re: Budget check', 'Confirmed: both pools accumulate up to C plus P and jointly redistribute shortfall during finalization.');
                ",
            )
            .unwrap();
        }

        // 3. Codex log pointing at the worktree (must collapse to main repo!).
        let codex_dir = root.join("codex_sessions");
        fs::create_dir_all(&codex_dir).unwrap();
        fs::write(
            codex_dir.join("s1.jsonl"),
            format!(
                concat!(
                    "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":{:?}}}}}\n",
                    "{{\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"Explain warp-level reductions for quantization scale estimation in FP8 kernels.\"}}]}}}}\n",
                    "{{\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"Use shfl_xor_sync butterfly trees across 32 lanes to compute per-group max absolute values without shared memory round-trips.\"}}]}}}}\n"
                ),
                worktree.to_string_lossy()
            ),
        )
        .unwrap();

        // 4. Claude log
        let claude_dir = root.join("claude_projects/proj");
        fs::create_dir_all(&claude_dir).unwrap();
        fs::write(
            claude_dir.join("c1.jsonl"),
            format!(
                concat!(
                    "{{\"type\":\"user\",\"cwd\":{:?},\"turnOrigin\":\"human\",\"message\":{{\"role\":\"user\",\"content\":\"How should we verify incremental nearest-neighbor caches stay exact after swap-remove?\"}}}}\n",
                    "{{\"type\":\"assistant\",\"cwd\":{:?},\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Run a deterministic randomized differential test comparing the incremental reservoir against a brute-force quadratic oracle at every single insertion step.\"}}]}}}}\n"
                ),
                repo.to_string_lossy(),
                repo.to_string_lossy()
            ),
        )
        .unwrap();

        // 5. Antigravity log
        let agy_logs = root.join("agy/brain/conv-1/.system_generated/logs");
        fs::create_dir_all(&agy_logs).unwrap();
        fs::write(
            agy_logs.join("transcript_full.jsonl"),
            concat!(
                "{\"type\":\"USER_INPUT\",\"content\":\"<USER_REQUEST>How do we avoid parsing gigabytes of tool dumps inside agent JSONL transcripts?</USER_REQUEST>\"}\n",
                "{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Apply SIMD memmem byte prefilters on raw line buffers before invoking serde_json so non-conversation records skip UTF-8 validation and JSON parsing completely.\"}\n"
            ),
        )
        .unwrap();

        let out_dir = root.join("out");
        let mut cli = base_cli(out_dir.clone());
        cli.codex_dir = vec![codex_dir];
        cli.claude_dir = vec![root.join("claude_projects")];
        cli.agy_dir = vec![root.join("agy")];

        let summary = run_with_backends(&cli, &FastCharsCounter, &HashEmbedder::new(64)).unwrap();

        assert_eq!(summary.discovered_source_roots.len(), 1);
        assert_eq!(
            summary.discovered_source_roots[0],
            fs::canonicalize(&repo).unwrap()
        );
        assert_eq!(summary.discovered_peerswarm_dbs.len(), 1);
        assert_eq!(summary.code_scan.files_cut_long_lines, 1);

        assert!(summary.convo_pool.final_tokens < 300);
        assert!(summary.code_target_tokens > 700);
        assert_eq!(
            summary.code_target_tokens + summary.convo_target_tokens,
            1000.min(
                summary.code_pool.pre_finalize_tokens + summary.convo_pool.pre_finalize_tokens
            )
        );
        assert!(summary.code_pool.final_tokens + summary.convo_pool.final_tokens <= 1000);

        let code_lines: Vec<Chunk> = fs::read_to_string(&summary.code_out_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let convo_lines: Vec<Chunk> = fs::read_to_string(&summary.convo_out_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(!code_lines.is_empty());
        assert_eq!(convo_lines.len(), 4);
        assert!(
            convo_lines
                .iter()
                .any(|c| c.source_kind == SourceKind::Codex)
        );
        assert!(
            convo_lines
                .iter()
                .any(|c| c.source_kind == SourceKind::Claude)
        );
        assert!(convo_lines.iter().any(|c| c.source_kind == SourceKind::Agy));
        assert!(
            convo_lines
                .iter()
                .any(|c| c.source_kind == SourceKind::PeerswarmMail)
        );
        assert!(
            code_lines
                .iter()
                .all(|c| c.start_line >= 1 && c.end_line >= c.start_line)
        );
    }
}
