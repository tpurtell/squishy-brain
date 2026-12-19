use crate::cli::Cli;
use memchr::memmem;
use rayon::prelude::*;
use rusqlite::{Connection, OpenFlags};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use walkdir::WalkDir;

/// Discovered log files, canonical code roots, and PeerSwarm SQLite databases.
#[derive(Debug, Default, Clone)]
pub struct DiscoveredInputs {
    pub codex_files: Vec<PathBuf>,
    pub claude_files: Vec<PathBuf>,
    pub agy_files: Vec<PathBuf>,
    pub source_roots: Vec<PathBuf>,
    pub peerswarm_dbs: Vec<PathBuf>,
}

/// Discover all session logs, canonical repository roots (collapsing git worktrees
/// and nested subdirectories), and PeerSwarm SQLite databases.
pub fn discover_all(cli: &Cli) -> DiscoveredInputs {
    let home = dirs::home_dir();

    // 1. Collect session root directories (explicit CLI + auto-discovered defaults).
    let mut codex_roots = cli.codex_dir.clone();
    let mut claude_roots = cli.claude_dir.clone();
    let mut agy_roots = cli.agy_dir.clone();

    if !cli.no_auto_discover
        && let Some(ref h) = home
    {
        auto_discover_home_agent_dirs(h, &mut codex_roots, &mut claude_roots, &mut agy_roots);
    }

    codex_roots.sort();
    codex_roots.dedup();
    claude_roots.sort();
    claude_roots.dedup();
    agy_roots.sort();
    agy_roots.dedup();

    // 2. Enumerate concrete session log files.
    let codex_files = collect_jsonl_files(&codex_roots);
    let claude_files = collect_jsonl_files(&claude_roots);
    let agy_files = collect_agy_transcript_files(&agy_roots);

    // 3. Extract raw workspace / cwd paths referenced across all sessions (in parallel).
    let mut raw_paths: Vec<PathBuf> = Vec::new();
    if !cli.no_auto_discover
        || !cli.codex_dir.is_empty()
        || !cli.claude_dir.is_empty()
        || !cli.agy_dir.is_empty()
    {
        let codex_paths: Vec<PathBuf> = codex_files
            .par_iter()
            .flat_map_iter(|p| extract_codex_cwds(p))
            .collect();
        let claude_paths: Vec<PathBuf> = claude_files
            .par_iter()
            .filter_map(|p| extract_claude_cwd(p))
            .collect();
        let agy_paths: Vec<PathBuf> = agy_roots
            .par_iter()
            .flat_map_iter(|root| extract_agy_workspaces(root))
            .collect();

        raw_paths.extend(codex_paths);
        raw_paths.extend(claude_paths);
        raw_paths.extend(agy_paths);
    }

    // 4. Canonicalize, filter noise dirs, collapse git worktrees & nested directories.
    // When `--no-auto-discover` is set, session logs were supplied explicitly, so allow
    // repos under `/tmp` (e.g., ephemeral workspaces or isolated test harnesses).
    let allow_tmp = cli.no_auto_discover;
    let mut canonical_roots = collapse_source_roots(&raw_paths, home.as_deref(), false, allow_tmp);

    // Merge explicitly passed `--source-dir` paths (without noise-dir exclusion).
    if !cli.source_dir.is_empty() {
        let explicit = collapse_source_roots(&cli.source_dir, home.as_deref(), true, true);
        canonical_roots.extend(explicit);
        canonical_roots = deduplicate_and_collapse_nested(canonical_roots);
    }

    // 5. Auto-discover PeerSwarm SQLite databases under discovered roots + raw paths + explicit flags.
    let peerswarm_dbs = discover_peerswarm_dbs(&canonical_roots, &raw_paths, &cli.peerswarm_db);

    DiscoveredInputs {
        codex_files,
        claude_files,
        agy_files,
        source_roots: canonical_roots,
        peerswarm_dbs,
    }
}

/// Auto-discover `~/.codex*/sessions`, `~/.claude*/projects`, and `~/.gemini/antigravity*`.
fn auto_discover_home_agent_dirs(
    home: &Path,
    codex_roots: &mut Vec<PathBuf>,
    claude_roots: &mut Vec<PathBuf>,
    agy_roots: &mut Vec<PathBuf>,
) {
    if let Ok(entries) = fs::read_dir(home) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if name_str.starts_with(".codex") {
                let sessions = path.join("sessions");
                if sessions.is_dir() {
                    codex_roots.push(sessions);
                }
            } else if name_str.starts_with(".claude") {
                let projects = path.join("projects");
                if projects.is_dir() {
                    claude_roots.push(projects);
                }
            }
        }
    }

    let gemini_dir = home.join(".gemini");
    if let Ok(entries) = fs::read_dir(gemini_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let path = entry.path();
            if name_str.starts_with("antigravity") && path.is_dir() {
                agy_roots.push(path);
            }
        }
    }
}

fn collect_jsonl_files(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = BTreeSet::new();
    for root in roots {
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(root).follow_links(false).into_iter().flatten() {
            if entry.file_type().is_file() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                    files.insert(p.to_path_buf());
                }
            }
        }
    }
    files.into_iter().collect()
}

/// Collect Antigravity conversation transcripts from `<agy_root>/brain/<conv_id>/.system_generated/logs/`.
/// Prefers `transcript_full.jsonl` when present, falling back to `transcript.jsonl`.
fn collect_agy_transcript_files(agy_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = BTreeSet::new();
    for root in agy_roots {
        // Support passing either `~/.gemini/antigravity-cli` or `~/.gemini/antigravity-cli/brain`.
        let brain_dir = if root.join("brain").is_dir() {
            root.join("brain")
        } else {
            root.clone()
        };
        let Ok(entries) = fs::read_dir(&brain_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let conv_dir = entry.path();
            if !conv_dir.is_dir() {
                continue;
            }
            let logs_dir = conv_dir.join(".system_generated").join("logs");
            let full = logs_dir.join("transcript_full.jsonl");
            let compact = logs_dir.join("transcript.jsonl");
            if full.is_file() {
                files.insert(full);
            } else if compact.is_file() {
                files.insert(compact);
            }
        }
    }
    files.into_iter().collect()
}

/// Extract `cwd` and `runtime_workspace_roots` from the initial `session_meta` record of a Codex JSONL log.
fn extract_codex_cwds(path: &Path) -> Vec<PathBuf> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut reader = BufReader::with_capacity(16 * 1024, file);
    let mut line = String::new();
    let mut out = Vec::new();
    let finder = memmem::Finder::new(b"session_meta");

    for _ in 0..8 {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if finder.find(line.as_bytes()).is_none() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line)
            && val.get("type").and_then(|v| v.as_str()) == Some("session_meta")
        {
            if let Some(pl) = val.get("payload") {
                if let Some(cwd) = pl.get("cwd").and_then(|v| v.as_str()) {
                    out.push(PathBuf::from(cwd));
                }
                if let Some(roots) = pl.get("runtime_workspace_roots").and_then(|v| v.as_array()) {
                    for r in roots {
                        if let Some(s) = r.as_str() {
                            out.push(PathBuf::from(s));
                        }
                    }
                }
            }
            break;
        }
    }
    out
}

/// Extract the first `cwd` field from a Claude Code session JSONL file.
fn extract_claude_cwd(path: &Path) -> Option<PathBuf> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(16 * 1024, file);
    let mut line = String::new();
    let finder = memmem::Finder::new(b"\"cwd\"");

    for _ in 0..40 {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if finder.find(line.as_bytes()).is_none() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line)
            && let Some(cwd) = val.get("cwd").and_then(|v| v.as_str())
            && !cwd.is_empty()
        {
            return Some(PathBuf::from(cwd));
        }
    }
    None
}

/// Extract local workspace paths from Antigravity's `conversation_summaries.db`.
fn extract_agy_workspaces(agy_root: &Path) -> Vec<PathBuf> {
    let db_path = if agy_root.join("conversation_summaries.db").is_file() {
        agy_root.join("conversation_summaries.db")
    } else if let Some(parent) = agy_root.parent() {
        let p = parent.join("conversation_summaries.db");
        if p.is_file() { p } else { return Vec::new() }
    } else {
        return Vec::new();
    };

    let Ok(conn) = Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return Vec::new();
    };
    let _ = conn.busy_timeout(std::time::Duration::from_millis(500));

    let Ok(mut stmt) = conn.prepare(
        "SELECT DISTINCT workspace_uris FROM conversation_summaries WHERE workspace_uris IS NOT NULL AND workspace_uris != ''",
    ) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    if let Ok(rows) = stmt.query_map([], |row| row.get::<_, String>(0)) {
        for raw in rows.flatten() {
            if let Ok(uris) = serde_json::from_str::<Vec<String>>(&raw) {
                for uri in uris {
                    if let Some(path) = parse_file_uri(&uri) {
                        out.push(path);
                    }
                }
            }
        }
    }
    out
}

/// Convert a `file:///path/to/dir` URI into a local `PathBuf`, percent-decoding `%XX` sequences.
pub fn parse_file_uri(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    if rest.is_empty() {
        return None;
    }
    let decoded = percent_decode(rest);
    Some(PathBuf::from(decoded))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Canonicalize existing directories, reject non-code system/cache paths (unless `explicit`),
/// resolve git worktrees and subdirectories to their canonical repository root, and collapse
/// nested directories.
pub fn collapse_source_roots(
    raw_paths: &[PathBuf],
    home: Option<&Path>,
    explicit: bool,
    allow_tmp: bool,
) -> Vec<PathBuf> {
    let canonical_home = home.and_then(|h| fs::canonicalize(h).ok());
    let mut resolved = Vec::new();

    for raw in raw_paths {
        if !raw.is_dir() {
            continue;
        }
        let Ok(canon) = fs::canonicalize(raw) else {
            continue;
        };

        if !explicit && is_excluded_discovered_path(&canon, canonical_home.as_deref(), allow_tmp) {
            // Even if the path is inside e.g. `<repo>/peerswarm.state/peers/claude/main`,
            // check whether an ancestor outside `peerswarm.state` is a real git repo!
            if let Some(parent_repo) =
                recover_repo_above_peerswarm_state(&canon, canonical_home.as_deref(), allow_tmp)
            {
                resolved.push(parent_repo);
            }
            continue;
        }

        if let Some(git_root) = resolve_canonical_git_root(&canon, canonical_home.as_deref()) {
            if explicit
                || !is_excluded_discovered_path(&git_root, canonical_home.as_deref(), allow_tmp)
            {
                resolved.push(git_root);
            }
        } else if explicit || !looks_like_ephemeral_hash_dir(&canon) {
            resolved.push(canon);
        }
    }

    deduplicate_and_collapse_nested(resolved)
}

fn recover_repo_above_peerswarm_state(
    path: &Path,
    home: Option<&Path>,
    allow_tmp: bool,
) -> Option<PathBuf> {
    let mut cur = Some(path);
    while let Some(dir) = cur {
        if dir.file_name().and_then(|n| n.to_str()) == Some("peerswarm.state") {
            let parent = dir.parent()?;
            if !is_excluded_discovered_path(parent, home, allow_tmp) {
                return resolve_canonical_git_root(parent, home)
                    .or_else(|| Some(parent.to_path_buf()));
            }
            return None;
        }
        cur = dir.parent();
    }
    None
}

fn is_excluded_discovered_path(path: &Path, home: Option<&Path>, allow_tmp: bool) -> bool {
    if path == Path::new("/") {
        return true;
    }
    if let Some(h) = home
        && path == h
    {
        return true;
    }
    if !allow_tmp && path.starts_with("/tmp") {
        return true;
    }
    for prefix in ["/var", "/etc", "/usr", "/proc", "/sys", "/dev", "/run"] {
        if path.starts_with(prefix) {
            return true;
        }
    }
    for comp in path.components() {
        if let Component::Normal(os) = comp
            && let Some(s) = os.to_str()
            && matches!(
                s,
                ".cache"
                    | ".gemini"
                    | ".claude"
                    | ".codex"
                    | ".config"
                    | ".local"
                    | "peerswarm.state"
                    | "node_modules"
                    | "target"
                    | ".git"
                    | "__pycache__"
                    | ".venv"
            )
        {
            return true;
        }
    }
    false
}

/// Reject bare 40-char git SHA / UUID snapshot directories that aren't git repositories.
fn looks_like_ephemeral_hash_dir(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Walk upward from `start` (stopping before `home` and `/`) to find `.git`.
/// If `.git` is a worktree pointer file (`gitdir: .../.git/worktrees/<name>`),
/// collapse directly to the canonical main repository root!
pub fn resolve_canonical_git_root(start: &Path, home: Option<&Path>) -> Option<PathBuf> {
    let mut cur = start;
    loop {
        if cur == Path::new("/") {
            return None;
        }
        if let Some(h) = home
            && cur == h
        {
            return None;
        }

        let dot_git = cur.join(".git");
        if dot_git.is_dir() {
            return fs::canonicalize(cur).ok();
        }
        if dot_git.is_file() {
            if let Ok(content) = fs::read_to_string(&dot_git)
                && let Some(gitdir_raw) = content
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("gitdir:"))
                    .map(str::trim)
            {
                let gitdir_path = {
                    let p = PathBuf::from(gitdir_raw);
                    if p.is_absolute() { p } else { cur.join(p) }
                };
                if let Ok(canon_gd) = fs::canonicalize(&gitdir_path) {
                    // Look for `<main_repo>/.git/worktrees/<name>`
                    if let Some(main_root) = extract_worktree_main_root(&canon_gd)
                        && main_root.is_dir()
                    {
                        return Some(main_root);
                    }
                }
            }
            return fs::canonicalize(cur).ok();
        }

        cur = cur.parent()?;
    }
}

fn extract_worktree_main_root(gitdir: &Path) -> Option<PathBuf> {
    // Walk ancestors looking for `<main>/.git/worktrees`.
    let mut cur = Some(gitdir);
    while let Some(p) = cur {
        if p.file_name().and_then(|s| s.to_str()) == Some("worktrees") {
            let dot_git = p.parent()?;
            if dot_git.file_name().and_then(|s| s.to_str()) == Some(".git") {
                return dot_git.parent().map(Path::to_path_buf);
            }
        }
        cur = p.parent();
    }
    None
}

fn deduplicate_and_collapse_nested(mut roots: Vec<PathBuf>) -> Vec<PathBuf> {
    // Sort by component count ascending, then lexicographically, so parents always precede children.
    roots.sort_by(|a, b| {
        a.components()
            .count()
            .cmp(&b.components().count())
            .then_with(|| a.cmp(b))
    });
    roots.dedup();

    let mut kept: Vec<PathBuf> = Vec::new();
    for candidate in roots {
        if kept.iter().any(|existing| candidate.starts_with(existing)) {
            continue;
        }
        kept.push(candidate);
    }
    kept.sort();
    kept
}

/// Auto-discover PeerSwarm SQLite databases under canonical roots and raw paths,
/// merged with any explicitly passed `--peerswarm-db` flags.
fn discover_peerswarm_dbs(
    canonical_roots: &[PathBuf],
    raw_paths: &[PathBuf],
    explicit_dbs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();

    for p in explicit_dbs {
        if p.is_file()
            && let Ok(c) = fs::canonicalize(p)
        {
            found.insert(c);
        }
    }

    let check_root = |root: &Path, set: &mut BTreeSet<PathBuf>| {
        for rel in [
            "peerswarm.state/work/peerswarm.db",
            "peerswarm.state/peerswarm.db",
        ] {
            let cand = root.join(rel);
            if cand.is_file()
                && let Ok(c) = fs::canonicalize(&cand)
            {
                set.insert(c);
            }
        }
    };

    for root in canonical_roots {
        check_root(root, &mut found);
    }

    // Also inspect any raw path referencing `peerswarm.state`.
    for raw in raw_paths {
        let mut cur = Some(raw.as_path());
        while let Some(dir) = cur {
            if dir.file_name().and_then(|s| s.to_str()) == Some("peerswarm.state") {
                if let Some(parent) = dir.parent() {
                    check_root(parent, &mut found);
                }
                break;
            }
            cur = dir.parent();
        }
    }

    found.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn collapses_git_worktrees_and_nested_subdirs_to_canonical_root() {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path();

        // Create main repo with `.git/worktrees/feat-a`.
        let main_repo = base.join("alpha-repo");
        let wt_meta = main_repo.join(".git").join("worktrees").join("feat-a");
        let sub_dir = main_repo.join("crates").join("core");
        fs::create_dir_all(&wt_meta).unwrap();
        fs::create_dir_all(&sub_dir).unwrap();

        // Create linked worktree pointing back to main repo's `.git/worktrees/feat-a`.
        let worktree_dir = base.join("alpha-worktree");
        fs::create_dir_all(&worktree_dir).unwrap();
        fs::write(
            worktree_dir.join(".git"),
            format!("gitdir: {}\n", wt_meta.display()),
        )
        .unwrap();

        let collapsed = collapse_source_roots(&[sub_dir, worktree_dir], Some(base), true, true);
        assert_eq!(collapsed.len(), 1);
        assert_eq!(collapsed[0], fs::canonicalize(&main_repo).unwrap());
    }

    #[test]
    fn parses_file_uris_with_percent_encoding() {
        let p = parse_file_uri("file:///workspace/my%20project/repo").unwrap();
        assert_eq!(p, PathBuf::from("/workspace/my project/repo"));
        assert!(parse_file_uri("https://example.com/repo").is_none());
    }
}
