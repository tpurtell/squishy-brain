# squishy-brain

**Constant-memory streaming diversity sampler that distills local codebases and AI coding sessions into maximally diverse, fixed-token LLM calibration datasets — in seconds on CPU.**

![squishy-brain architecture one-pager](docs/assets/squishy-brain-one-pager.png)

> Want the full visual walkthrough? Read the [Visual Architecture One-Pager (`docs/one-pager.md`)](docs/one-pager.md) or open the self-contained printable poster [`docs/one-pager.html`](docs/one-pager.html) in any browser.

---

## Why `squishy-brain`?

Post-training quantization (GPTQ, AWQ, EXL3, FP8/FP4 scale estimation) calibrates Hessians and activation scales on a small calibration corpus (typically ~500K tokens).

- **Generic web crawls (WikiText / C4 / Pile) drift from real engineering workloads**: systems code, GPU kernels, build manifests, multi-turn debugging, and agentic tool sessions have very different token & activation distributions than encyclopedia prose.
- **Raw personal dev machines are too huge and too redundant**: active workstations accumulate tens of millions of tokens across duplicate git worktrees, minified bundles, boilerplate prompts, and repeated agent retries.

`squishy-brain` turns that entire local archive into two compact, traceable, maximally spread JSONL splits (`code.jsonl` + `convo.jsonl`) hitting an exact `C + P` token budget with **zero vector database** and **O(`C + P`) constant vector RAM**.

---

## Key Features

- **Zero-config session & repository discovery**:
  - Auto-discovers session transcripts from **Codex** (`~/.codex*/sessions/**/*.jsonl`), **Claude Code** (`~/.claude*/projects/**/*.jsonl`), and **Antigravity** (`~/.gemini/antigravity*/brain/*/.system_generated/logs/transcript*.jsonl`).
  - Auto-discovers **PeerSwarm** operator mail & answered asks from `<repo>/peerswarm.state/work/peerswarm.db` (or explicit `--peerswarm-db <path>`), strictly read-only.
  - Extracts referenced `cwd` / `workspace_uris`, canonicalizes paths, and **collapses linked git worktrees and nested subdirectories** to their single canonical repository root.
- **Clean code filtering & line-aligned 4K-token chunking**:
  - Parallel `.gitignore`-aware repository walking via [`ignore`](https://crates.io/crates/ignore).
  - Natural source/script/build/config/documentation filename whitelist (including `.md`, `.mdx`, `.rst`, `.adoc`, `.org`, `.txt` project docs on the code side); skips `.git`, `target`, `node_modules`, vendor dirs, lockfiles, binaries, and minified bundles.
  - **Ultra-long-line cut** (`--max-line-len 2000`): skips entire files containing minified JS, inline base64 blobs, or giant single-line dumps.
- **Fast CPU static embeddings via `model2vec-rs`**:
  - Uses [`model2vec-rs`](https://crates.io/crates/model2vec-rs) with [`minishlab/potion-retrieval-32M`](https://huggingface.co/minishlab/potion-retrieval-32M) by default (configurable via `--model`).
  - Pure CPU embedding at hundreds of thousands of chunks/sec — no GPU required.
- **Pure in-memory constant-memory closest-pair diversity reservoir**:
  - Streams chunks into two bounded pools (`code_pool` and `convo_pool`), each capped at `C + P` tokens.
  - On overflow, finds the globally closest pair `(a, b)` in cosine similarity space and evicts whichever neighbor sits in the denser cluster (higher second-nearest similarity), keeping the outer semantic hull intact.
  - Uses runtime-dispatched AVX2+FMA dot products (`x86_64`) with a portable auto-vectorized fallback and an exact L3-resident pairwise similarity cache (`N ≤ 4096`), verified against an O(N²) brute-force oracle in unit tests.
- **Shared `C + P` budget guarantee**:
  - Accumulates both pools up to `C + P` during streaming, then trims jointly:
    - `code_target  = min(code_tokens,  C + max(0, P - convo_tokens))`
    - `convo_target = min(convo_tokens, P + max(0, C - code_tokens))`
  - Hits exact `(C, P)` when both are abundant, or smoothly absorbs any shortfall so total calibration tokens still reach `C + P`.
- **Flexible token counting**:
  - Default: ultra-fast `ceil(chars / 4)` with an O(1) ASCII fast path.
  - Optional `--tokenizer <hf-repo-or-tokenizer.json>`: exact HuggingFace Rust [`tokenizers`](https://crates.io/crates/tokenizers) with sharded parallel encoding and windowed offset-guided line splitting.

---

## Architecture Overview

![End-to-end streaming architecture](docs/assets/architecture-pipeline.svg)

```mermaid
flowchart LR
    LOGS["Session & Mail Logs<br/>Codex / Claude / Antigravity / SQLite"] -->|extract cwds & collapse worktrees| REPOS["Canonical Git Roots<br/>Parallel .gitignore walk + long-line cut"]
    LOGS -->|SIMD byte prefilter + turn pairing| TCHUNK["Turn & Mail Chunker<br/>≤ 4K tokens"]
    REPOS -->|Line-aligned chunking| CCHUNK["Code Chunker<br/>≤ 4K tokens"]
    CCHUNK --> EMB["model2vec-rs<br/>potion-retrieval-32M"]
    TCHUNK --> EMB
    EMB -->|unit f32 vecs| CPOOL["Code Reservoir<br/>cap = C + P"]
    EMB -->|unit f32 vecs| PPOOL["Convo Reservoir<br/>cap = C + P"]
    CPOOL --> FIN["Shared C + P<br/>Rebalance & Trim"]
    PPOOL --> FIN
    FIN --> COUT["code.jsonl<br/>≤ C (+shortfall)"]
    FIN --> POUT["convo.jsonl<br/>≤ P (+shortfall)"]
```

---

## Quick Start

### Build from source

Requires Rust 1.88+ (Edition 2024):

```bash
cargo build --release
```

### Run with defaults (350K code + 150K convo = 500K tokens)

```bash
./target/release/squishy-brain \
  --out-dir ./local_output \
  --code-tokens 350000 \
  --convo-tokens 150000
```

### Run with an exact HuggingFace tokenizer

Pass either a HuggingFace repo ID (downloads `tokenizer.json` automatically via `hf-hub`) or a local `tokenizer.json` path:

```bash
./target/release/squishy-brain \
  --out-dir ./local_output \
  --code-tokens 350000 \
  --convo-tokens 150000 \
  --tokenizer /path/to/model/tokenizer.json
```

### Run against explicit folders only (no home auto-discovery)

```bash
./target/release/squishy-brain \
  --no-auto-discover \
  --source-dir /path/to/repo-a \
  --source-dir /path/to/repo-b \
  --codex-dir /path/to/codex/sessions \
  --claude-dir /path/to/claude/projects \
  --agy-dir /path/to/antigravity \
  --peerswarm-db /path/to/peerswarm.db \
  --out-dir ./local_output
```

---

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--out-dir <DIR>` | `output` | Output directory for `code.jsonl` and `convo.jsonl` |
| `--code-tokens <N>` | `350000` | Nominal code token budget (`C`) |
| `--convo-tokens <N>` | `150000` | Nominal conversation/mail token budget (`P`) |
| `--max-chunk-tokens <N>` | `4096` | Max tokens per chunk (line-aligned) |
| `--min-chunk-tokens <N>` | `64` | Drop trivial chunks below this token count |
| `--max-line-len <N>` | `2000` | Skip code files with any line exceeding this char count |
| `--max-file-bytes <N>` | `2097152` | Skip code files larger than this size (2 MiB) |
| `--max-json-bytes <N>` | `16384` | Cap `.json`/`.jsonc` files (keeps configs, skips large fixture/benchmark dumps) |
| `--dedup-block-lines <N>` | `4` | Strip byte-exact repeated multi-line blocks (`>=160` non-WS bytes, e.g. pasted license headers; `0` disables) |
| `--min-novel-ratio <F>` | `0.12` | Minimum fast LZ77 novelty ratio (`0.0` disables; rejects hex/zero/table junk) |
| `--min-unique-line-ratio <F>` | `0.35` | Minimum unique non-empty line ratio for `>=12`-line chunks (`0.0` disables) |
| `--model <REPO_OR_DIR>` | `minishlab/potion-retrieval-32M` | Model2Vec HF repo ID or local directory |
| `--embed-max-length <N>` | `4096` | Max tokens embedded per chunk (`0` = unlimited) |
| `--tokenizer <SPEC>` | *(none: `chars/4`)* | Optional HF repo ID or local `tokenizer.json` path |
| `--codex-dir <PATH>` | *(auto)* | Extra/explicit Codex sessions root (repeatable) |
| `--claude-dir <PATH>` | *(auto)* | Extra/explicit Claude projects root (repeatable) |
| `--agy-dir <PATH>` | *(auto)* | Extra/explicit Antigravity root (repeatable) |
| `--peerswarm-db <PATH>` | *(auto)* | Extra/explicit PeerSwarm SQLite DB path (repeatable) |
| `--source-dir <PATH>` | *(auto)* | Extra/explicit code repository root (repeatable) |
| `--no-auto-discover` | `false` | Disable default home-directory discovery |
| `--threads <N>` | *(all CPUs)* | Override worker thread count |
| `--seed <U64>` | `5983657022473361665` | Deterministic seed for path-randomized streaming insertion order |

---

## Output JSONL Schema

Each line of `code.jsonl` and `convo.jsonl` is a self-contained JSON object with exact provenance:

```json
{
  "text": "pub fn dot_product(a: &[f32], b: &[f32]) -> f32 { ... }",
  "source_path": "/workspace/example-repo/src/math.rs",
  "start_line": 1,
  "end_line": 128,
  "tokens": 1842,
  "source_kind": "code"
}
```

- `source_kind`: `"code"`, `"codex"`, `"claude"`, `"agy"`, or `"peerswarm_mail"`.
- `start_line` / `end_line`: 1-based line range in source files or session JSONLs. For PeerSwarm SQLite databases, `source_path` is `<db_path>` (messages) or `<db_path>#operator_asks` (answered asks) and `start_line` / `end_line` store the 1-based SQLite row ID range.

---

## Measured Performance

Measured on a 64-core Linux workstation distilling a multi-repository engineering archive (**10 git repos / ~32K code files + ~6.3K agent session logs totaling 32+ GB of JSONL + a 586 MB SQLite mail DB**) down to a **500K-token** (`350K code + 150K convo`) calibration corpus:

| Mode | Wall Time | Code Scan + Embed + Pool | Convo/Mail (32+ GB) + Pool | Embed Throughput | Finalization + Write | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| **Default (`chars/4`)** | **~1.9 s** | **~0.7 s** (32K files, 53K chunks) | **~1.1 s** (6.3K logs, 26.7K turns) | **~470K–490K chunks/s** | **< 0.01 s** | **~785 MiB** |
| **Exact HF BPE (`--tokenizer`, 151K vocab)** | **~42 s** | **~16 s** (58K exact chunks) | **~26 s** (14.3K exact chunks) | **~210K–305K chunks/s** | **< 0.01 s** | **~3.8 GiB** |

### Why it's fast

1. **Single-pass SIMD byte prefiltering (`aho-corasick` Teddy)**: Skips ~95%+ of gigabyte-scale agent JSONL logs (tool outputs, API request blobs, thinking blocks) before UTF-8 validation or JSON deserialization.
2. **Parallel byte-range slicing + LPT scheduling**: Multi-hundred-MB and multi-GB JSONL transcripts (> 64 MiB) are sliced across parallel byte ranges and stitched via exact line-count prefix sums; session jobs are dispatched largest-first via lock-free atomic counters.
3. **Zero-clone per-worker `model2vec-rs` embedding + 64-shard pre-deduplication**: Exact duplicate chunks are suppressed before embedding; workers stream `(chunk, unit_vec)` directly through bounded channels with zero global thread-pool contention.
4. **Runtime AVX2+FMA dot products + L3-resident similarity cache**: Maintains an exact dense similarity matrix up to `N ≤ 4096` (falling back automatically to on-demand SIMD above that cap), eliminating ~75% of dot products during closest-pair eviction.

---

## Testing & Privacy

All unit and integration tests use tiny synthetic in-memory / `TempDir` fixtures and run **100% offline** (no network access, no real user logs):

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

- Includes a randomized differential test asserting exact equivalence between `DiversityPool` (both dense-matrix and fallback modes) and an O(N²) brute-force oracle at every insertion step.
- Includes differential parity tests for AVX2+FMA vs. portable dot products, parallel byte-slice JSONL line numbering, git worktree collapsing, ultra-long-line rejection, PeerSwarm SQLite extraction, HF tokenizer line splitting, and shared `C + P` shortfall redistribution.
- `.gitignore` excludes `local_output/`, `.local/`, `*.jsonl`, and `*.db` so personal calibration outputs stay strictly on your local machine.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
