# squishy-brain — Visual Architecture One-Pager

> **Goal:** Distill arbitrary-scale personal codebases and AI coding session archives into a maximally diverse, fixed-token (`C + P`) LLM calibration set in seconds on CPU at constant O(`C + P`) vector memory.

![squishy-brain architecture one-pager](assets/squishy-brain-one-pager.png)

*Printable / standalone browser version: [`docs/one-pager.html`](one-pager.html) (zero external dependencies).*

---

## 1. Problem Statement & Design Goals

| Pain Point in LLM Quantization Calibration | How `squishy-brain` Solves It |
| --- | --- |
| **Generic web crawls drift from coding workflows.** WikiText, C4, and general chat datasets under-represent systems code, GPU kernels, build scripts, and multi-turn tool-assisted debugging — mis-weighting activation Hessians and quantization scales. | **Calibrates directly on your real engineering distribution:** auto-discovers active repositories and real human+assistant coding transcripts from Codex, Claude Code, Antigravity, and PeerSwarm mail. |
| **Personal dev machines are 90% noise and duplicates.** Workstations hold 10M–100M+ tokens across dozens of linked git worktrees, minified bundles, lockfiles, and repeated agent retries. | **Worktree collapsing + aggressive hygiene:** resolves linked git worktrees back to canonical roots, cuts files containing ultra-long lines (`> 2000` chars), filters system boilerplate, and suppresses exact duplicates before embedding. |
| **Vector DBs & full-corpus clustering blow up memory.** Holding millions of embeddings on disk or in RAM adds heavy infra and O(corpus) memory scaling. | **Pure in-memory O(`C + P`) streaming reservoirs:** zero persistent index, constant vector RAM (~2–16 MiB per reservoir), exact closest-pair pruning on every overflow. |
| **Static splits waste budget when one modality is sparse.** Fixed `C` and `P` caps under-fill the calibration budget if you have plenty of code but fewer conversations (or vice versa). | **Shared `C + P` waterfall:** both reservoirs stream with cap `C + P`, then jointly rebalance during finalization so total tokens still reach `C + P`. |

---

## 2. End-to-End Streaming Architecture

![End-to-end streaming pipeline architecture](assets/architecture-pipeline.svg)

```mermaid
flowchart TD
    subgraph S1["Stage 1 — Auto-Discovery"]
        A1["Codex JSONL<br/>~/.codex*/sessions"] --> W["Extract cwd & workspace_uris<br/>Collapse git worktrees → canonical roots"]
        A2["Claude Code JSONL<br/>~/.claude*/projects"] --> W
        A3["Antigravity Logs + DB<br/>~/.gemini/antigravity*"] --> W
        W --> DB["Auto-discover PeerSwarm DBs<br/>peerswarm.state/work/peerswarm.db"]
    end

    subgraph S2["Stage 2 — Parallel Streaming Ingestion & Embedding"]
        W --> CS["Parallel .gitignore Code Scanner<br/>Ext filter • Binary reject • Long-line cut<br/>Line-aligned ≤ 4K token chunks"]
        A1 & A2 & A3 & DB --> SS["SIMD Byte-Prefiltered Session Extractor<br/>Parallel byte-slicing (>64 MiB) • Boilerplate filter<br/>Turn pairing ≤ 4K token chunks"]
        CS --> DEDUP1["64-Shard Dedupe + model2vec-rs<br/>minishlab/potion-retrieval-32M"]
        SS --> DEDUP2["64-Shard Dedupe + model2vec-rs<br/>minishlab/potion-retrieval-32M"]
    end

    subgraph S3["Stage 3 — Dual Constant-Memory Diversity Reservoirs"]
        DEDUP1 -->|bounded channel| CP["Code Reservoir<br/>hard cap = C + P"]
        DEDUP2 -->|bounded channel| PP["Convo Reservoir<br/>hard cap = C + P"]
    end

    subgraph S4["Stage 4 — Shared C + P Rebalance & Provenance JSONL"]
        CP & PP --> REB["code_target = min(code, C + max(0, P - convo))<br/>convo_target = min(convo, P + max(0, C - code))"]
        REB --> OUT1["code.jsonl<br/>{text, source_path, start_line, end_line, tokens, source_kind}"]
        REB --> OUT2["convo.jsonl<br/>{text, source_path, start_line, end_line, tokens, source_kind}"]
    end
```

---

## 3. Geometric Intuition: Streaming Closest-Pair Diversity Eviction

![Geometric intuition of streaming closest-pair diversity eviction](assets/diversity-eviction.svg)

When a new unit-normalized embedding `v` arrives and pushes `pool.total_tokens > cap`:

1. **Compute exact cosine similarities** `dot(v, u_i)` against all `N` active vectors using runtime-dispatched AVX2+FMA (4×8-wide FMA accumulators) and update the cached `(nearest_idx, nearest_sim)` arrays.
2. **Locate the globally closest pair `(a, b)`**: `a = argmax_i nearest_sim[i]`, `b = nearest_idx[a]`.
3. **Break ties by neighborhood density**: compute exact second-nearest similarity `max_{k ≠ a, b} cos(·, u_k)` for both `a` and `b`. Evict whichever point sits deeper inside a crowded cluster, preserving the outer semantic boundary.
4. **Swap-remove & lazy targeted refresh**: swap-remove the victim in O(1), update the survivor's cached nearest neighbor immediately from step 3, and recompute nearest neighbors **only** for the ~1–2 rows whose cached neighbor was the victim (pure L1-cache row scan when the dense similarity matrix is active for `N ≤ 4096`).

The result is **mathematically identical** to an O(N²) brute-force closest-pair pruner (verified by randomized differential unit tests), while running in microseconds per insert at strictly bounded RAM.

---

## 4. Shared `C + P` Budget Waterfall

![Shared C + P budget waterfall](assets/budget-waterfall.svg)

By capping **both** streaming reservoirs at `C + P` instead of `C` and `P` separately:

- Neither pool prematurely discards diverse samples before knowing whether the other pool will fill its quota.
- Memory stays strictly bounded by `2 × (C + P)` tokens regardless of whether the raw workspace holds 100K tokens or 100M tokens.
- Finalization trims both reservoirs with the **exact same closest-pair diversity eviction** to:

```text
code_target  = min(code_tokens,  C + max(0, P - convo_tokens))
convo_target = min(convo_tokens, P + max(0, C - code_tokens))
```

---

## 5. Typical Performance Profile

On a multi-core Linux engineering workstation scanning **10 active git repositories (~32K files) + 6.3K agent session logs (32+ GB raw JSONL) + a 586 MB SQLite mail archive** for a **500K-token (`350K + 150K`)** target:

- **Default `chars/4` mode:** **~1.9 s** wall time end-to-end (~0.06 s discovery, ~0.7 s code, ~1.1 s conversations/mail, < 0.01 s finalize + write), **~480K chunks/s** embedding throughput, **~785 MiB** peak RSS.
- **Exact HuggingFace BPE `--tokenizer` mode (151K vocab):** **~42 s** wall time across ~72K exact tokenized chunks using sharded parallel `tokenizers` encoding and windowed offset-guided line splitting.
