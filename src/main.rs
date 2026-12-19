use anyhow::Result;
use clap::Parser;
use squishy_brain::cli::Cli;
use squishy_brain::run_cli;
use squishy_brain::types::RunSummary;

fn main() -> Result<()> {
    let cli = Cli::parse();
    let summary = run_cli(&cli)?;
    print_summary(&cli, &summary);
    Ok(())
}

fn print_summary(cli: &Cli, s: &RunSummary) {
    let total_budget = cli.total_budget();
    let combined_tokens = s.code_pool.final_tokens + s.convo_pool.final_tokens;
    let combined_chunks = s.code_pool.final_chunks + s.convo_pool.final_chunks;
    let embed_rate = if s.timings.embed_only_secs > 0.0 {
        s.timings.total_embedded_chunks as f64 / s.timings.embed_only_secs
    } else {
        0.0
    };

    println!("=== squishy-brain calibration summary ===");
    println!(
        "Budget:       code={} (C), convo={} (P), total={} (C+P)",
        cli.code_tokens, cli.convo_tokens, total_budget
    );
    println!(
        "Tokenizer:    {}",
        cli.tokenizer.as_deref().unwrap_or("fast (chars/4)")
    );
    println!("Embedder:     {}", cli.model);
    println!();

    println!(
        "Discovered canonical source roots ({}):",
        s.discovered_source_roots.len()
    );
    for root in &s.discovered_source_roots {
        println!("  - {}", root.display());
    }
    if !s.discovered_peerswarm_dbs.is_empty() {
        println!(
            "Discovered PeerSwarm SQLite DBs ({}):",
            s.discovered_peerswarm_dbs.len()
        );
        for db in &s.discovered_peerswarm_dbs {
            println!("  - {}", db.display());
        }
    }
    println!();

    println!("Code scan:");
    println!(
        "  files walked={} accepted={} cut_long_lines={} skipped_ext={} skipped_size={} skipped_binary={}",
        s.code_scan.files_walked,
        s.code_scan.files_accepted,
        s.code_scan.files_cut_long_lines,
        s.code_scan.files_skipped_ext,
        s.code_scan.files_skipped_size,
        s.code_scan.files_skipped_binary
    );
    println!(
        "  chunks emitted={} dropped_short={} dropped_repetitive={} boilerplate_lines_stripped={} deduped={} seen={} evictions(stream={} finalize={})",
        s.code_scan.chunks_emitted,
        s.code_scan.chunks_dropped_short,
        s.code_scan.chunks_dropped_repetitive,
        s.code_scan.boilerplate_lines_stripped,
        s.code_pool.duplicates_skipped,
        s.code_pool.seen_chunks,
        s.code_pool.evictions_streaming,
        s.code_pool.evictions_finalize
    );
    println!();

    println!("Conversation & mail scan:");
    println!(
        "  sources: codex_files={} claude_files={} agy_files={} peerswarm_dbs={}",
        s.session_scan.codex_files,
        s.session_scan.claude_files,
        s.session_scan.agy_files,
        s.session_scan.peerswarm_dbs
    );
    println!(
        "  turns_extracted={} chunks_emitted={} dropped_short={} dropped_repetitive={} deduped={} seen={} evictions(stream={} finalize={})",
        s.session_scan.turns_extracted,
        s.session_scan.chunks_emitted,
        s.session_scan.chunks_dropped_short,
        s.session_scan.chunks_dropped_repetitive,
        s.convo_pool.duplicates_skipped,
        s.convo_pool.seen_chunks,
        s.convo_pool.evictions_streaming,
        s.convo_pool.evictions_finalize
    );
    if !s.session_scan.chunks_by_kind.is_empty() {
        print!("  emitted by kind:");
        for (k, v) in &s.session_scan.chunks_by_kind {
            print!(" {}={}", k.as_str(), v);
        }
        println!();
    }
    println!();

    println!("Final calibration dataset:");
    println!(
        "  code:     {:>7} / {:>7} target tokens ({} chunks) -> {}",
        s.code_pool.final_tokens,
        s.code_target_tokens,
        s.code_pool.final_chunks,
        s.code_out_path.display()
    );
    println!(
        "  convo:    {:>7} / {:>7} target tokens ({} chunks) -> {}",
        s.convo_pool.final_tokens,
        s.convo_target_tokens,
        s.convo_pool.final_chunks,
        s.convo_out_path.display()
    );
    if !s.convo_pool.final_by_kind.is_empty() {
        print!("  convo breakdown:");
        for (k, (cnt, toks)) in &s.convo_pool.final_by_kind {
            print!(" {}={}({}tok)", k.as_str(), cnt, toks);
        }
        println!();
    }
    println!(
        "  combined: {:>7} / {:>7} budget tokens ({} chunks)",
        combined_tokens, total_budget, combined_chunks
    );
    println!();

    println!("Performance & memory:");
    println!(
        "  wall={:.2}s (discover={:.2}s code={:.2}s convo={:.2}s finalize={:.2}s write={:.2}s)",
        s.timings.total_secs,
        s.timings.discovery_secs,
        s.timings.code_scan_and_embed_secs,
        s.timings.convo_scan_and_embed_secs,
        s.timings.finalize_secs,
        s.timings.write_secs
    );
    println!(
        "  embedded={} chunks in {:.2}s ({:.0} chunks/sec), pool_insert={:.2}s",
        s.timings.total_embedded_chunks,
        s.timings.embed_only_secs,
        embed_rate,
        s.timings.pool_insert_only_secs
    );
    if let Some(rss) = s.timings.peak_rss_bytes {
        println!("  peak_rss={:.1} MiB", rss as f64 / (1024.0 * 1024.0));
    }
}
