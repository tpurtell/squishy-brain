use crate::chunker::chunk_code_text;
use crate::filter::{RepeatedBlockStripper, is_repetitive_junk};
use crate::tokenizer::TokenCounter;
use crate::types::{Chunk, CodeScanStats};
use ignore::{WalkBuilder, WalkState};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Directory names always skipped when walking repositories.
const SKIP_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    "vendor",
    "fixtures",
    "testdata",
    "snapshots",
    "__snapshots__",
    "peerswarm.state",
    ".next",
    ".nuxt",
    "coverage",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "local_output",
    ".local",
];

/// Exact filenames skipped (dependency lockfiles and generated manifests).
const SKIP_FILENAMES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Gemfile.lock",
    "composer.lock",
    "go.sum",
    "flake.lock",
    "Podfile.lock",
    "Pipfile.lock",
    "mix.lock",
    "pubspec.lock",
    "bun.lock",
    "bun.lockb",
];

/// Extensionless or exact filenames always accepted as code/build/config files.
const ACCEPTED_EXACT_NAMES: &[&str] = &[
    "Makefile",
    "GNUmakefile",
    "makefile",
    "Dockerfile",
    "Containerfile",
    "Justfile",
    "justfile",
    "Rakefile",
    "Gemfile",
    "Procfile",
    "Vagrantfile",
    "BUILD",
    "BUILD.bazel",
    "WORKSPACE",
    "CMakeLists.txt",
    "meson.build",
    "Kbuild",
    "Kconfig",
    "README",
    "CHANGELOG",
    "CONTRIBUTING",
    "NOTICE",
    "TODO",
];

/// Lowercased file extensions accepted by the natural code/script/build/config filter.
const ACCEPTED_EXTENSIONS: &[&str] = &[
    // Systems / GPU / Native
    "rs",
    "cu",
    "cuh",
    "c",
    "h",
    "cpp",
    "cxx",
    "cc",
    "hpp",
    "hxx",
    "hh",
    "m",
    "mm",
    "zig",
    "asm",
    "s",
    "ptx",
    "metal",
    "wgsl",
    "glsl",
    "hlsl",
    // Python / JVM / Scripting / Functional
    "py",
    "pyi",
    "go",
    "java",
    "kt",
    "kts",
    "swift",
    "scala",
    "rb",
    "pl",
    "pm",
    "lua",
    "r",
    "ex",
    "exs",
    "erl",
    "hs",
    "ml",
    "mli",
    "clj",
    "cljs",
    "el",
    "vim",
    "jl",
    // Web / TypeScript / JS
    "ts",
    "tsx",
    "js",
    "jsx",
    "mjs",
    "cjs",
    "css",
    "scss",
    "sass",
    "less",
    "html",
    "htm",
    "xml",
    "svelte",
    "vue",
    // Shell / Build / Config / Schema / Docs
    "sh",
    "bash",
    "zsh",
    "fish",
    "ps1",
    "bat",
    "cmd",
    "toml",
    "yaml",
    "yml",
    "json",
    "jsonc",
    "cmake",
    "mk",
    "make",
    "sql",
    "md",
    "mdx",
    "rst",
    "adoc",
    "asciidoc",
    "org",
    "txt",
    "tex",
    "typ",
    "nix",
    "proto",
    "graphql",
    "gql",
    "thrift",
    "capnp",
    "fbs",
    "cfg",
    "ini",
    "conf",
    "dockerfile",
    "tf",
    "hcl",
    "v",
    "sv",
];

/// Collect all candidate code file paths across `roots` in parallel, respecting
/// `.gitignore` and skipping build artifacts, vendor dirs, lockfiles, and non-code extensions.
pub fn collect_code_files(roots: &[PathBuf]) -> (Vec<PathBuf>, usize) {
    let valid_roots: Vec<&PathBuf> = roots.iter().filter(|r| r.is_dir()).collect();
    if valid_roots.is_empty() {
        return (Vec::new(), 0);
    }

    let mut builder = WalkBuilder::new(valid_roots[0]);
    for root in &valid_roots[1..] {
        builder.add(root);
    }
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .parents(true)
        .follow_links(false)
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir())
                && let Some(name) = entry.file_name().to_str()
            {
                return !SKIP_DIRS.contains(&name);
            }
            true
        });

    struct LocalFlush<'a> {
        paths: Vec<PathBuf>,
        skipped: usize,
        shared_paths: &'a Mutex<Vec<PathBuf>>,
        shared_skipped: &'a AtomicUsize,
    }

    impl Drop for LocalFlush<'_> {
        fn drop(&mut self) {
            if !self.paths.is_empty() {
                self.shared_paths.lock().unwrap().append(&mut self.paths);
            }
            if self.skipped > 0 {
                self.shared_skipped
                    .fetch_add(self.skipped, Ordering::Relaxed);
            }
        }
    }

    let accepted = Mutex::new(Vec::<PathBuf>::new());
    let skipped_ext = AtomicUsize::new(0);

    builder.build_parallel().run(|| {
        let mut local = LocalFlush {
            paths: Vec::with_capacity(256),
            skipped: 0,
            shared_paths: &accepted,
            shared_skipped: &skipped_ext,
        };

        Box::new(move |entry_res| {
            if let Ok(entry) = entry_res
                && entry.file_type().is_some_and(|ft| ft.is_file())
            {
                let path = entry.path();
                if is_accepted_code_filename(path) {
                    local.paths.push(path.to_path_buf());
                    if local.paths.len() >= 256 {
                        local.shared_paths.lock().unwrap().append(&mut local.paths);
                    }
                } else {
                    local.skipped += 1;
                    if local.skipped >= 256 {
                        local
                            .shared_skipped
                            .fetch_add(local.skipped, Ordering::Relaxed);
                        local.skipped = 0;
                    }
                }
            }
            WalkState::Continue
        })
    });

    let mut files = accepted.into_inner().unwrap();
    files.sort();
    files.dedup();
    (files, skipped_ext.load(Ordering::Relaxed))
}

/// Check whether a filename matches the natural code/script/build/config filter.
pub fn is_accepted_code_filename(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if SKIP_FILENAMES.contains(&file_name) {
        return false;
    }
    // Reject obvious minified / generated bundles.
    let lower_name = file_name.to_ascii_lowercase();
    if lower_name.ends_with(".min.js")
        || lower_name.ends_with(".min.css")
        || lower_name.ends_with(".bundle.js")
        || lower_name.ends_with(".pb.go")
        || lower_name.ends_with("_pb2.py")
    {
        return false;
    }

    if ACCEPTED_EXACT_NAMES.contains(&file_name) {
        return true;
    }

    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let ext_lower = ext.to_ascii_lowercase();
    ACCEPTED_EXTENSIONS.contains(&ext_lower.as_str())
}

/// Outcome of scanning and chunking one code file.
pub struct FileScanResult {
    pub chunks: Vec<Chunk>,
    pub stats: CodeScanStats,
}

/// Tunable filter limits for scanning and chunking code files.
#[derive(Debug, Clone, Copy)]
pub struct CodeScanOptions {
    pub max_file_bytes: u64,
    pub max_json_bytes: u64,
    pub max_line_len: usize,
    pub max_chunk_tokens: usize,
    pub min_chunk_tokens: usize,
    pub min_novel_ratio: f32,
    pub min_unique_line_ratio: f32,
}

/// Read, validate, long-line check, strip byte-exact repeated boilerplate blocks,
/// chunk, and filter repetitive junk from a single code file.
pub fn scan_single_code_file(
    path: &Path,
    counter: &dyn TokenCounter,
    opts: CodeScanOptions,
    block_stripper: Option<&RepeatedBlockStripper>,
) -> FileScanResult {
    let mut stats = CodeScanStats {
        files_walked: 1,
        ..Default::default()
    };

    let Ok(meta) = fs::metadata(path) else {
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    };
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json") || e.eq_ignore_ascii_case("jsonc"));
    let size_cap = if is_json && opts.max_json_bytes > 0 {
        opts.max_file_bytes.min(opts.max_json_bytes)
    } else {
        opts.max_file_bytes
    };
    if meta.len() == 0 || meta.len() > size_cap {
        stats.files_skipped_size = 1;
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    }

    let Ok(bytes) = fs::read(path) else {
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    };

    // Fast binary detection: reject files with NUL bytes in prefix or invalid UTF-8.
    let probe_len = bytes.len().min(8192);
    if memchr::memchr(0, &bytes[..probe_len]).is_some() {
        stats.files_skipped_binary = 1;
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        stats.files_skipped_binary = 1;
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    };

    // Ultra-long line cut: reject the entire file if ANY line exceeds `max_line_len` chars.
    if has_ultra_long_line(text, opts.max_line_len) {
        stats.files_cut_long_lines = 1;
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    }

    stats.files_accepted = 1;
    let source_path = path.to_string_lossy();

    let (cleaned_opt, orig_lines_opt) = match block_stripper.and_then(|s| s.strip_text(text)) {
        Some((cleaned, orig_lines, stripped)) => {
            stats.boilerplate_lines_stripped = stripped;
            (Some(cleaned), Some(orig_lines))
        }
        None => (None, None),
    };
    let effective_text: &str = cleaned_opt.as_deref().unwrap_or(text);

    let (raw_chunks, dropped_short) = chunk_code_text(
        effective_text,
        &source_path,
        counter,
        opts.max_chunk_tokens,
        opts.min_chunk_tokens,
    );

    let mut chunks = Vec::with_capacity(raw_chunks.len());
    let mut dropped_repetitive = 0usize;

    for mut ch in raw_chunks {
        if let Some(ref orig_lines) = orig_lines_opt
            && !orig_lines.is_empty()
        {
            let s_idx = ch.start_line.saturating_sub(1).min(orig_lines.len() - 1);
            let e_idx = ch.end_line.saturating_sub(1).min(orig_lines.len() - 1);
            ch.start_line = orig_lines[s_idx];
            ch.end_line = orig_lines[e_idx];
        }
        if is_repetitive_junk(&ch.text, opts.min_novel_ratio, opts.min_unique_line_ratio) {
            dropped_repetitive += 1;
        } else {
            chunks.push(ch);
        }
    }

    stats.chunks_emitted = chunks.len();
    stats.chunks_dropped_short = dropped_short;
    stats.chunks_dropped_repetitive = dropped_repetitive;

    FileScanResult { chunks, stats }
}

/// Returns `true` if any line in `text` exceeds `max_line_len` Unicode scalar values.
/// Uses O(1) byte-length fast path per line since `bytes >= chars`.
#[inline]
pub fn has_ultra_long_line(text: &str, max_line_len: usize) -> bool {
    if max_line_len == 0 {
        return false;
    }
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for pos in memchr::memchr_iter(b'\n', bytes) {
        let mut end = pos;
        if end > start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        if end - start > max_line_len && text[start..end].chars().count() > max_line_len {
            return true;
        }
        start = pos + 1;
    }
    if start < bytes.len() {
        let end = bytes.len();
        if end - start > max_line_len && text[start..end].chars().count() > max_line_len {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::FastCharsCounter;
    use tempfile::TempDir;

    #[test]
    fn rejects_ultra_long_line_files_and_accepts_clean_code() {
        let tmp = TempDir::new().unwrap();
        let good = tmp.path().join("kernel.rs");
        let doc_adoc = tmp.path().join("architecture.adoc");
        let doc_org = tmp.path().join("notes.org");
        let minified = tmp.path().join("bundle.js");
        let lockfile = tmp.path().join("Cargo.lock");

        let ops = [
            "normalize_vector",
            "quantize_block",
            "pack_trellis",
            "compute_scale",
            "reduce_warp_max",
            "dispatch_kernel",
            "verify_checksum",
            "merge_intervals",
            "estimate_budget",
            "prune_duplicate",
        ];
        let mut good_src = String::new();
        for i in 0..40 {
            let op = ops[i % ops.len()];
            good_src.push_str(&format!(
                "pub fn {op}_{i}(acc_{i}: f64, gain_{i}: f64) -> f64 {{ (acc_{i} * gain_{i}) + {}.25 }}\n",
                i * 7 + 3
            ));
        }
        fs::write(&good, &good_src).unwrap();
        fs::write(
            &doc_adoc,
            "= Architecture\n\nStreaming calibration notes.\n".repeat(12),
        )
        .unwrap();
        fs::write(
            &doc_org,
            "* Notes\n\nQuantization documentation sample.\n".repeat(12),
        )
        .unwrap();
        fs::write(&minified, "a".repeat(2500)).unwrap();
        fs::write(&lockfile, "version = 4\n").unwrap();

        let (files, skipped_ext) = collect_code_files(&[tmp.path().to_path_buf()]);
        assert_eq!(skipped_ext, 1); // Cargo.lock skipped
        assert_eq!(files.len(), 4); // kernel.rs, architecture.adoc, notes.org, bundle.js

        let counter = FastCharsCounter;
        let opts = CodeScanOptions {
            max_file_bytes: 1_000_000,
            max_json_bytes: 16 * 1024,
            max_line_len: 2000,
            max_chunk_tokens: 4096,
            min_chunk_tokens: 32,
            min_novel_ratio: 0.12,
            min_unique_line_ratio: 0.35,
        };
        let res_good = scan_single_code_file(&good, &counter, opts, None);
        assert_eq!(res_good.stats.files_accepted, 1);
        assert_eq!(res_good.chunks.len(), 1);
        assert_eq!(res_good.chunks[0].start_line, 1);
        assert_eq!(res_good.chunks[0].end_line, 40);

        let res_min = scan_single_code_file(&minified, &counter, opts, None);
        assert_eq!(res_min.stats.files_cut_long_lines, 1);
        assert!(res_min.chunks.is_empty());

        // Large JSON dump (> max_json_bytes) is skipped while small JSON config passes.
        let big_json = tmp.path().join("bench_dump.json");
        fs::write(
            &big_json,
            "{\n".to_string() + &"  \"k\": 1,\n".repeat(2000) + "}\n",
        )
        .unwrap();
        let res_big_json = scan_single_code_file(&big_json, &counter, opts, None);
        assert_eq!(res_big_json.stats.files_skipped_size, 1);
        assert!(res_big_json.chunks.is_empty());
    }
}
