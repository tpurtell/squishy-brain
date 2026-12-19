pub mod chunker;
pub mod cli;
pub mod code_scanner;
pub mod discovery;
pub mod embedder;
pub mod filter;
pub mod peerswarm;
pub mod pool;
pub mod sessions;
pub mod tokenizer;
pub mod types;
pub mod writer;

use anyhow::Result;
use cli::Cli;
use code_scanner::{CodeScanOptions, collect_code_files, scan_single_code_file};
use discovery::discover_all;
use embedder::{Embedder, Model2VecEmbedder};
use filter::{DEFAULT_MIN_BLOCK_BYTES, RepeatedBlockStripper, is_repetitive_junk};
use peerswarm::extract_peerswarm_db;
use pool::{DiversityPool, compute_shared_targets};
use sessions::{extract_agy_file, extract_claude_file, extract_codex_file};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::time::Instant;
use tokenizer::{TokenCounter, build_token_counter};
use types::{
    Chunk, CodeScanStats, RunSummary, SessionScanStats, SourceKind, TimingStats, hash_chunk_text,
};
use writer::{peak_rss_bytes, write_chunks_jsonl};

/// Bounded constant-memory mixing window (`O(1)`, < 2 MiB) used before `DiversityPool::insert`
/// so bursts from a single large file or parallel worker never flood the reservoir consecutively.
const STREAM_MIX_WINDOW: usize = 256;

/// Session logs at or above this byte size start immediately on initial worker slots so large
/// logs finish in parallel without creating a straggler tail, while emitting small
/// interleaved batches into the mixed stream.
const HUGE_SESSION_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum embedded chunks sent per channel message in the conversation/mail stage so large logs
/// and SQLite databases stream smoothly interleaved with smaller files.
const CONVO_SEND_BATCH: usize = 16;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic pseudorandom sort key derived from `(seed, path)` so discovered files and
/// sessions from different repositories and directories are uniformly interleaved before scanning.
pub fn path_shuffle_key(seed: u64, path: &Path) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ splitmix64(seed);
    for &b in path.as_os_str().as_encoded_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h)
}

/// Constant-memory seeded mixing buffer (`<= capacity` items) that breaks up bursts from any
/// single file or worker thread before inserting into `DiversityPool`.
struct StreamMixer<T> {
    buf: Vec<T>,
    capacity: usize,
    rng_state: u64,
}

impl<T> StreamMixer<T> {
    fn new(capacity: usize, seed: u64) -> Self {
        let cap = capacity.max(1);
        Self {
            buf: Vec::with_capacity(cap),
            capacity: cap,
            rng_state: splitmix64(seed),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(self.rng_state)
    }

    #[inline]
    fn push(&mut self, item: T) -> Option<T> {
        if self.buf.len() < self.capacity {
            self.buf.push(item);
            None
        } else {
            let slot = (self.next_u64() as usize) % self.buf.len();
            Some(std::mem::replace(&mut self.buf[slot], item))
        }
    }

    fn drain_shuffled(&mut self, mut emit: impl FnMut(T)) {
        while !self.buf.is_empty() {
            let slot = (self.next_u64() as usize) % self.buf.len();
            emit(self.buf.swap_remove(slot));
        }
    }
}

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
    // + zero-clone `embed_one` -> bounded channel -> constant-memory StreamMixer -> DiversityPool.
    // Paths are deterministically shuffled by `(seed, path)` so no single repository or directory
    // dominates early eviction. Producers never touch Rayon, so bounded backpressure is provably
    // deadlock-free.
    let t_code = Instant::now();
    let (mut code_files, skipped_ext) = collect_code_files(&discovered.source_roots);
    code_files.sort_unstable_by_key(|p| path_shuffle_key(cli.seed, p));
    let mut code_scan = CodeScanStats {
        files_skipped_ext: skipped_ext,
        ..Default::default()
    };

    if !code_files.is_empty() {
        let deduper = ShardedDeduper::new();
        let block_stripper = (cli.dedup_block_lines > 0)
            .then(|| RepeatedBlockStripper::new(cli.dedup_block_lines, DEFAULT_MIN_BLOCK_BYTES));
        let scan_opts = CodeScanOptions {
            max_file_bytes: cli.max_file_bytes,
            max_json_bytes: cli.max_json_bytes,
            max_line_len: cli.max_line_len,
            max_chunk_tokens: cli.max_chunk_tokens,
            min_chunk_tokens: cli.min_chunk_tokens,
            min_novel_ratio: cli.min_novel_ratio,
            min_unique_line_ratio: cli.min_unique_line_ratio,
        };
        let next_idx = AtomicUsize::new(0);
        let worker_count = num_workers.min(code_files.len());
        let (tx, rx) = sync_channel::<(CodeScanStats, usize, Vec<(Chunk, Vec<f32>)>)>(channel_cap);
        let mut code_mixer = StreamMixer::new(STREAM_MIX_WINDOW, cli.seed ^ 0xC0DE_0001);

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                let tx_w = tx.clone();
                let files_ref = &code_files;
                let dedup_ref = &deduper;
                let stripper_ref = block_stripper.as_ref();
                let next_ref = &next_idx;
                let embed_ns_ref = &embed_cpu_ns;
                let embedded_ref = &embedded_total;
                s.spawn(move || {
                    loop {
                        // Claim small path-shuffled batches of 4 files so every channel message
                        // interleaves repositories uniformly with negligible atomic contention.
                        let start = next_ref.fetch_add(4, Ordering::Relaxed);
                        if start >= files_ref.len() {
                            break;
                        }
                        let end = (start + 4).min(files_ref.len());
                        let mut batch_stats = CodeScanStats::default();
                        let mut batch_dups = 0usize;
                        let mut embedded_items: Vec<(Chunk, Vec<f32>)> = Vec::new();
                        let mut local_embed_ns = 0u64;

                        for path in &files_ref[start..end] {
                            let res = scan_single_code_file(path, counter, scan_opts, stripper_ref);
                            batch_stats.files_walked += res.stats.files_walked;
                            batch_stats.files_accepted += res.stats.files_accepted;
                            batch_stats.files_skipped_size += res.stats.files_skipped_size;
                            batch_stats.files_skipped_binary += res.stats.files_skipped_binary;
                            batch_stats.files_cut_long_lines += res.stats.files_cut_long_lines;
                            batch_stats.boilerplate_lines_stripped +=
                                res.stats.boilerplate_lines_stripped;
                            batch_stats.chunks_emitted += res.stats.chunks_emitted;
                            batch_stats.chunks_dropped_short += res.stats.chunks_dropped_short;
                            batch_stats.chunks_dropped_repetitive +=
                                res.stats.chunks_dropped_repetitive;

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
                code_scan.boilerplate_lines_stripped += stats.boilerplate_lines_stripped;
                code_scan.chunks_emitted += stats.chunks_emitted;
                code_scan.chunks_dropped_short += stats.chunks_dropped_short;
                code_scan.chunks_dropped_repetitive += stats.chunks_dropped_repetitive;
                code_pool.record_duplicates_skipped(dups);

                if !items.is_empty() {
                    let ti = Instant::now();
                    for item in items {
                        if let Some((chunk, vec)) = code_mixer.push(item) {
                            code_pool.insert(chunk, &vec);
                        }
                    }
                    timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
                }
            }
        });
        let ti = Instant::now();
        code_mixer.drain_shuffled(|(chunk, vec)| {
            code_pool.insert(chunk, &vec);
        });
        timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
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

    // Start the handful of giant logs (>= 64 MiB) immediately on initial worker slots so they
    // never cause a tail straggler, while shuffling all remaining Codex/Claude/Agy logs and
    // PeerSwarm DBs uniformly by `(seed, path)` and streaming all outputs in small interleaved
    // batches through a constant-memory StreamMixer.
    #[derive(Clone, Copy)]
    enum ConvoJob<'a> {
        Session(SourceKind, &'a PathBuf),
        PeerswarmDb(&'a PathBuf),
    }

    let mut huge_jobs: Vec<(u64, ConvoJob<'_>)> = Vec::new();
    let mut regular_jobs: Vec<(u64, ConvoJob<'_>)> = Vec::with_capacity(
        discovered.codex_files.len()
            + discovered.claude_files.len()
            + discovered.agy_files.len()
            + discovered.peerswarm_dbs.len(),
    );
    for (kind, files) in [
        (SourceKind::Codex, &discovered.codex_files),
        (SourceKind::Claude, &discovered.claude_files),
        (SourceKind::Agy, &discovered.agy_files),
    ] {
        for p in files {
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            if sz >= HUGE_SESSION_BYTES {
                huge_jobs.push((sz, ConvoJob::Session(kind, p)));
            } else {
                regular_jobs.push((path_shuffle_key(cli.seed, p), ConvoJob::Session(kind, p)));
            }
        }
    }
    for p in &discovered.peerswarm_dbs {
        regular_jobs.push((path_shuffle_key(cli.seed, p), ConvoJob::PeerswarmDb(p)));
    }
    huge_jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    regular_jobs.sort_unstable_by_key(|a| a.0);

    let mut convo_jobs: Vec<ConvoJob<'_>> =
        Vec::with_capacity(huge_jobs.len() + regular_jobs.len());
    convo_jobs.extend(huge_jobs.into_iter().map(|(_, j)| j));
    convo_jobs.extend(regular_jobs.into_iter().map(|(_, j)| j));

    let total_sources = convo_jobs.len();
    if total_sources > 0 {
        let deduper = ShardedDeduper::new();
        let next_job = AtomicUsize::new(0);
        let worker_count = num_workers.min(total_sources);
        let (tx, rx) =
            sync_channel::<(usize, usize, usize, usize, Vec<(Chunk, Vec<f32>)>)>(channel_cap);
        let mut convo_mixer = StreamMixer::new(STREAM_MIX_WINDOW, cli.seed ^ 0xC040_0002);

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                let tx_w = tx.clone();
                let jobs_ref = &convo_jobs;
                let dedup_ref = &deduper;
                let next_job_ref = &next_job;
                let embed_ns_ref = &embed_cpu_ns;
                let embedded_ref = &embedded_total;
                let min_novel = cli.min_novel_ratio;
                let min_uniq_line = cli.min_unique_line_ratio;
                s.spawn(move || {
                    let process_result = |res: sessions::SessionFileResult| -> bool {
                        let mut turns_rem = res.turns_extracted;
                        let mut dropped_rem = res.chunks_dropped_short;
                        let mut rep_batch = 0usize;
                        let mut dups_batch = 0usize;
                        let mut embedded_batch: Vec<(Chunk, Vec<f32>)> =
                            Vec::with_capacity(CONVO_SEND_BATCH);
                        let mut local_embed_ns = 0u64;

                        for chunk in res.chunks {
                            if is_repetitive_junk(&chunk.text, min_novel, min_uniq_line) {
                                rep_batch += 1;
                                continue;
                            }
                            if dedup_ref.insert_if_novel(&chunk.text) {
                                let te = Instant::now();
                                let vec = embedder.embed_one(&chunk.text);
                                local_embed_ns += te.elapsed().as_nanos() as u64;
                                embedded_batch.push((chunk, vec));
                                if embedded_batch.len() >= CONVO_SEND_BATCH {
                                    embed_ns_ref.fetch_add(local_embed_ns, Ordering::Relaxed);
                                    embedded_ref.fetch_add(embedded_batch.len(), Ordering::Relaxed);
                                    local_embed_ns = 0;
                                    let batch = std::mem::replace(
                                        &mut embedded_batch,
                                        Vec::with_capacity(CONVO_SEND_BATCH),
                                    );
                                    let t = std::mem::take(&mut turns_rem);
                                    let d = std::mem::take(&mut dropped_rem);
                                    let rep = std::mem::take(&mut rep_batch);
                                    let dups = std::mem::take(&mut dups_batch);
                                    if tx_w.send((t, d, rep, dups, batch)).is_err() {
                                        return false;
                                    }
                                }
                            } else {
                                dups_batch += 1;
                            }
                        }

                        if !embedded_batch.is_empty() {
                            embed_ns_ref.fetch_add(local_embed_ns, Ordering::Relaxed);
                            embedded_ref.fetch_add(embedded_batch.len(), Ordering::Relaxed);
                        }
                        if turns_rem > 0
                            || dropped_rem > 0
                            || rep_batch > 0
                            || dups_batch > 0
                            || !embedded_batch.is_empty()
                        {
                            tx_w.send((
                                turns_rem,
                                dropped_rem,
                                rep_batch,
                                dups_batch,
                                embedded_batch,
                            ))
                            .is_ok()
                        } else {
                            true
                        }
                    };

                    loop {
                        let ji = next_job_ref.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs_ref.len() {
                            break;
                        }
                        let res = match jobs_ref[ji] {
                            ConvoJob::PeerswarmDb(path) => extract_peerswarm_db(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            ConvoJob::Session(SourceKind::Codex, path) => extract_codex_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            ConvoJob::Session(SourceKind::Claude, path) => extract_claude_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            ConvoJob::Session(SourceKind::Agy, path) => extract_agy_file(
                                path,
                                counter,
                                cli.max_chunk_tokens,
                                cli.min_chunk_tokens,
                            ),
                            ConvoJob::Session(_, _) => unreachable!(),
                        };
                        if !process_result(res) {
                            return;
                        }
                    }
                });
            }
            drop(tx);

            for (turns, dropped, dropped_rep, dups, items) in rx {
                session_scan.turns_extracted += turns;
                session_scan.chunks_dropped_short += dropped;
                session_scan.chunks_dropped_repetitive += dropped_rep;
                session_scan.chunks_emitted += items.len() + dups;
                convo_pool.record_duplicates_skipped(dups);

                if !items.is_empty() {
                    let ti = Instant::now();
                    for (chunk, vec) in items {
                        *session_scan
                            .chunks_by_kind
                            .entry(chunk.source_kind)
                            .or_insert(0) += 1;
                        if let Some((c, v)) = convo_mixer.push((chunk, vec)) {
                            convo_pool.insert(c, &v);
                        }
                    }
                    timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
                }
            }
        });
        let ti = Instant::now();
        convo_mixer.drain_shuffled(|(chunk, vec)| {
            convo_pool.insert(chunk, &vec);
        });
        timings.pool_insert_only_secs += ti.elapsed().as_secs_f64();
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
            max_json_bytes: 16 * 1024,
            dedup_block_lines: 4,
            min_novel_ratio: 0.12,
            min_unique_line_ratio: 0.35,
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
            seed: cli::DEFAULT_SHUFFLE_SEED,
        }
    }

    #[test]
    fn path_shuffle_key_is_deterministic_and_seed_sensitive() {
        let paths: Vec<PathBuf> = (0..16)
            .map(|i| PathBuf::from(format!("/repo_{}/src/file_{i}.rs", i / 4)))
            .collect();
        let mut order_a = paths.clone();
        order_a.sort_by_key(|p| path_shuffle_key(42, p));
        let mut order_a2 = paths.clone();
        order_a2.sort_by_key(|p| path_shuffle_key(42, p));
        let mut order_b = paths.clone();
        order_b.sort_by_key(|p| path_shuffle_key(99, p));

        assert_eq!(order_a, order_a2);
        assert_ne!(order_a, paths);
        assert_ne!(order_a, order_b);
    }

    #[test]
    fn stream_mixer_preserves_multiset_and_bounds_memory() {
        let mut mixer = StreamMixer::new(16, 12345);
        let mut out = Vec::new();
        for x in 0..200usize {
            assert!(mixer.buf.len() <= 16);
            if let Some(v) = mixer.push(x) {
                out.push(v);
            }
        }
        mixer.drain_shuffled(|v| out.push(v));
        assert_eq!(out.len(), 200);
        // Output should not stay in strict ascending order.
        assert_ne!(out, (0..200).collect::<Vec<_>>());
        out.sort_unstable();
        assert_eq!(out, (0..200).collect::<Vec<_>>());
    }

    #[test]
    fn end_to_end_offline_pipeline_across_all_five_sources_and_shortfall_redistribution() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        // 1. Synthetic git repository + linked worktree + minified file.
        let repo = root.join("demo_repo");
        fs::create_dir_all(repo.join(".git/worktrees/feat")).unwrap();
        fs::create_dir_all(repo.join("src")).unwrap();
        let topics = [
            "quantize_trellis",
            "schedule_prefill",
            "compact_kv_cache",
            "stream_reservoir",
            "collapse_worktree",
            "tokenize_batch",
            "verify_invariant",
            "balance_shards",
        ];
        for (idx, topic) in topics.iter().enumerate() {
            let mut body = String::new();
            for line in 0..24 {
                body.push_str(&format!(
                    "pub fn {topic}_stage_{line}(lhs_{line}: f64, rhs_{line}: f64) -> f64 {{ lhs_{line}.mul_add({}.5, rhs_{line} - {}.125) }}\n",
                    idx * 13 + line,
                    line * 5 + idx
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
