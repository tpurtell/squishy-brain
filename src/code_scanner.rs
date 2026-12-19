use crate::chunker::chunk_code_text;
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

/// Read, validate, long-line check, and chunk a single code file.
pub fn scan_single_code_file(
    path: &Path,
    counter: &dyn TokenCounter,
    max_file_bytes: u64,
    max_line_len: usize,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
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
    if meta.len() == 0 || meta.len() > max_file_bytes {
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
    if has_ultra_long_line(text, max_line_len) {
        stats.files_cut_long_lines = 1;
        return FileScanResult {
            chunks: Vec::new(),
            stats,
        };
    }

    stats.files_accepted = 1;
    let source_path = path.to_string_lossy();
    let (chunks, dropped_short) = chunk_code_text(
        text,
        &source_path,
        counter,
        max_chunk_tokens,
        min_chunk_tokens,
    );
    stats.chunks_emitted = chunks.len();
    stats.chunks_dropped_short = dropped_short;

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

        let mut good_src = String::new();
        for i in 0..40 {
            good_src.push_str(&format!("pub fn helper_{i}(x: i32) -> i32 {{ x + {i} }}\n"));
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
        let res_good = scan_single_code_file(&good, &counter, 1_000_000, 2000, 4096, 32);
        assert_eq!(res_good.stats.files_accepted, 1);
        assert_eq!(res_good.chunks.len(), 1);
        assert_eq!(res_good.chunks[0].start_line, 1);
        assert_eq!(res_good.chunks[0].end_line, 40);

        let res_min = scan_single_code_file(&minified, &counter, 1_000_000, 2000, 4096, 32);
        assert_eq!(res_min.stats.files_cut_long_lines, 1);
        assert!(res_min.chunks.is_empty());
    }
}
