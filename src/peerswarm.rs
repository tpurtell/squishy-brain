use crate::chunker::{TurnPair, chunk_turn_pairs, sanitize_embedded_blobs};
use crate::sessions::SessionFileResult;
use crate::tokenizer::TokenCounter;
use crate::types::{Chunk, SourceKind};
use rusqlite::{Connection, OpenFlags};
use std::collections::BTreeMap;
use std::path::Path;

/// Extract operator mail threads (`messages`) and answered operator asks (`operator_asks`)
/// from a PeerSwarm SQLite database opened strictly read-only.
///
/// Provenance mapping:
/// - `messages` rows use `source_path = "<db_path>"`, with `start_line` / `end_line`
///   equal to the SQLite 1-based `messages.id` row range.
/// - `operator_asks` rows use `source_path = "<db_path>#operator_asks"`, with
///   `start_line` / `end_line` equal to the SQLite 1-based `operator_asks.id` row range.
pub fn extract_peerswarm_db(
    db_path: &Path,
    counter: &dyn TokenCounter,
    max_chunk_tokens: usize,
    min_chunk_tokens: usize,
) -> SessionFileResult {
    let Ok(conn) = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return SessionFileResult {
            chunks: Vec::new(),
            turns_extracted: 0,
            chunks_dropped_short: 0,
        };
    };
    let _ = conn.busy_timeout(std::time::Duration::from_millis(1000));

    let db_str = db_path.to_string_lossy();
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut total_turns = 0usize;
    let mut total_dropped = 0usize;

    // 1. Extract operator conversations from `messages` (excluding automated `alert` rows).
    if table_exists(&conn, "messages") {
        let threads = load_operator_message_threads(&conn);
        for (_thread_id, turns) in threads {
            total_turns += turns.len();
            let (chunks, dropped) = chunk_turn_pairs(
                &turns,
                &db_str,
                SourceKind::PeerswarmMail,
                counter,
                max_chunk_tokens,
                min_chunk_tokens,
            );
            all_chunks.extend(chunks);
            total_dropped += dropped;
        }
    }

    // 2. Extract answered questions from `operator_asks`.
    if table_exists(&conn, "operator_asks") {
        let ask_turns = load_operator_asks(&conn);
        total_turns += ask_turns.len();
        let asks_source = format!("{db_str}#operator_asks");
        let (chunks, dropped) = chunk_turn_pairs(
            &ask_turns,
            &asks_source,
            SourceKind::PeerswarmMail,
            counter,
            max_chunk_tokens,
            min_chunk_tokens,
        );
        all_chunks.extend(chunks);
        total_dropped += dropped;
    }

    SessionFileResult {
        chunks: all_chunks,
        turns_extracted: total_turns,
        chunks_dropped_short: total_dropped,
    }
}

fn table_exists(conn: &Connection, name: &str) -> bool {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
        [name],
        |_| Ok(()),
    )
    .is_ok()
}

struct MailRow {
    id: usize,
    thread_id: String,
    from_peer: String,
    kind: String,
    subject: String,
    body: String,
}

fn load_operator_message_threads(conn: &Connection) -> BTreeMap<String, Vec<TurnPair>> {
    // Select all messages in threads that have at least one non-alert message sent by `operator`.
    let sql = "
        SELECT m.id, m.thread_id, m.from_peer, m.kind, m.subject, m.body
        FROM messages m
        WHERE m.thread_id IN (
            SELECT DISTINCT thread_id
            FROM messages
            WHERE from_peer = 'operator' AND kind != 'alert'
        )
        AND m.from_peer NOT IN ('system', 'watchdog')
        AND NOT (m.from_peer = 'operator' AND m.kind = 'alert')
        ORDER BY m.thread_id ASC, m.id ASC
    ";

    let Ok(mut stmt) = conn.prepare(sql) else {
        return BTreeMap::new();
    };

    let mut by_thread: BTreeMap<String, Vec<MailRow>> = BTreeMap::new();
    let Ok(rows) = stmt.query_map([], |row| {
        Ok(MailRow {
            id: row.get::<_, i64>(0)?.max(1) as usize,
            thread_id: row.get::<_, String>(1)?,
            from_peer: row.get::<_, String>(2)?,
            kind: row.get::<_, String>(3)?,
            subject: row.get::<_, String>(4).unwrap_or_default(),
            body: row.get::<_, String>(5).unwrap_or_default(),
        })
    }) else {
        return BTreeMap::new();
    };

    for row in rows.flatten() {
        by_thread
            .entry(row.thread_id.clone())
            .or_default()
            .push(row);
    }

    let mut result: BTreeMap<String, Vec<TurnPair>> = BTreeMap::new();
    for (thread_id, msgs) in by_thread {
        let mut turns = Vec::new();
        let mut pending_op_start: Option<usize> = None;
        let mut pending_op_parts: Vec<String> = Vec::new();
        let mut pending_peer_parts: Vec<String> = Vec::new();
        let mut pending_end: usize = 0;

        let flush = |turns: &mut Vec<TurnPair>,
                     op_start: &mut Option<usize>,
                     op_parts: &mut Vec<String>,
                     peer_parts: &mut Vec<String>,
                     end: &mut usize| {
            if let Some(s) = op_start.take()
                && !op_parts.is_empty()
                && !peer_parts.is_empty()
            {
                turns.push(TurnPair {
                    start_line: s,
                    end_line: (*end).max(s),
                    user: op_parts.join("\n\n"),
                    assistant: peer_parts.join("\n\n"),
                });
            }
            op_parts.clear();
            peer_parts.clear();
            *end = 0;
        };

        for msg in msgs {
            let formatted = format_mail_body(&msg.kind, &msg.subject, &msg.body);
            if formatted.is_empty() {
                continue;
            }
            if msg.from_peer == "operator" {
                if !pending_peer_parts.is_empty() {
                    flush(
                        &mut turns,
                        &mut pending_op_start,
                        &mut pending_op_parts,
                        &mut pending_peer_parts,
                        &mut pending_end,
                    );
                }
                if pending_op_start.is_none() {
                    pending_op_start = Some(msg.id);
                }
                pending_op_parts.push(formatted);
                pending_end = msg.id;
            } else if pending_op_start.is_some() {
                pending_peer_parts.push(format!("[{}] {}", msg.from_peer, formatted));
                pending_end = msg.id;
            }
        }

        flush(
            &mut turns,
            &mut pending_op_start,
            &mut pending_op_parts,
            &mut pending_peer_parts,
            &mut pending_end,
        );

        if !turns.is_empty() {
            result.insert(thread_id, turns);
        }
    }

    result
}

fn load_operator_asks(conn: &Connection) -> Vec<TurnPair> {
    let sql = "
        SELECT id, from_peer, subject, body, recommendation, options_json, answer
        FROM operator_asks
        WHERE answer IS NOT NULL AND length(trim(answer)) > 0
        ORDER BY id ASC
    ";

    let Ok(mut stmt) = conn.prepare(sql) else {
        return Vec::new();
    };

    let Ok(rows) = stmt.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?.max(1) as usize,
            row.get::<_, String>(1).unwrap_or_default(),
            row.get::<_, String>(2).unwrap_or_default(),
            row.get::<_, String>(3).unwrap_or_default(),
            row.get::<_, Option<String>>(4).unwrap_or(None),
            row.get::<_, String>(5).unwrap_or_default(),
            row.get::<_, String>(6).unwrap_or_default(),
        ))
    }) else {
        return Vec::new();
    };

    let mut turns = Vec::new();
    for (id, from_peer, subject, body, rec, options_json, answer) in rows.flatten() {
        let mut ask_text = String::new();
        if !subject.trim().is_empty() {
            ask_text.push_str(&format!("[{from_peer} ask] {}\n", subject.trim()));
        }
        if !body.trim().is_empty() {
            ask_text.push_str(&sanitize_embedded_blobs(body.trim()));
            ask_text.push('\n');
        }
        if let Some(r) = rec
            && !r.trim().is_empty()
        {
            ask_text.push_str(&format!("Recommendation: {}\n", r.trim()));
        }
        if let Ok(opts) = serde_json::from_str::<Vec<String>>(&options_json)
            && !opts.is_empty()
        {
            ask_text.push_str(&format!("Options: {}\n", opts.join(" | ")));
        }

        let clean_answer = sanitize_embedded_blobs(answer.trim());
        if !ask_text.trim().is_empty() && !clean_answer.is_empty() {
            // Pair operator decision with the engineering question context.
            turns.push(TurnPair {
                start_line: id,
                end_line: id,
                user: format!("Operator decision: {clean_answer}"),
                assistant: ask_text.trim().to_string(),
            });
        }
    }
    turns
}

fn format_mail_body(kind: &str, subject: &str, body: &str) -> String {
    let subj = subject.trim();
    let body_clean = sanitize_embedded_blobs(body.trim());
    let body_trimmed = body_clean.trim();

    if subj.is_empty() && body_trimmed.is_empty() {
        return String::new();
    }
    // For chat threads, subject often duplicates the opening snippet of body; avoid echoing it twice.
    if kind == "chat" {
        if !body_trimmed.is_empty() {
            return body_trimmed.to_string();
        }
        return subj.to_string();
    }
    if subj.is_empty() {
        body_trimmed.to_string()
    } else if body_trimmed.is_empty() {
        subj.to_string()
    } else {
        format!("{subj}\n{body_trimmed}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::FastCharsCounter;
    use tempfile::TempDir;

    #[test]
    fn extracts_operator_messages_and_asks_while_skipping_alerts() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("peerswarm.db");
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
            CREATE TABLE operator_asks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                from_peer TEXT NOT NULL,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                recommendation TEXT,
                options_json TEXT NOT NULL,
                answer TEXT
            );
            INSERT INTO messages (thread_id, from_peer, to_peer, kind, subject, body) VALUES
                ('alert-1', 'operator', 'peer-a', 'alert', 'Scheduling poke', 'automated poke'),
                ('op-alpha', 'operator', 'peer-a', 'chat', 'Calibration split', 'Target 350k code tokens and 150k conversation tokens with shared overflow.'),
                ('op-alpha', 'peer-a', 'operator', 'chat', 'Re: Calibration split', 'Sounds great. Both streaming pools will cap at C+P and trim jointly at finalization.');
            INSERT INTO operator_asks (from_peer, subject, body, recommendation, options_json, answer) VALUES
                ('peer-a', 'Tokenizer default', 'Should default token counting use chars/4 or load a remote HF tokenizer?', 'Default to chars/4 with optional --tokenizer flag', '[\"chars/4 default\", \"HF default\"]', 'Use fast chars/4 by default and add an optional --tokenizer flag.');
            ",
        )
        .unwrap();
        drop(conn);

        let res = extract_peerswarm_db(&db_path, &FastCharsCounter, 4096, 16);
        assert_eq!(res.turns_extracted, 2);
        assert_eq!(res.chunks.len(), 2);
        assert!(
            res.chunks
                .iter()
                .all(|c| c.source_kind == SourceKind::PeerswarmMail)
        );
        assert!(
            res.chunks
                .iter()
                .all(|c| !c.text.contains("automated poke"))
        );
        assert!(
            res.chunks
                .iter()
                .any(|c| c.start_line == 2 && c.end_line == 3)
        );
        assert!(
            res.chunks
                .iter()
                .any(|c| c.source_path.ends_with("#operator_asks") && c.start_line == 1)
        );
    }
}
