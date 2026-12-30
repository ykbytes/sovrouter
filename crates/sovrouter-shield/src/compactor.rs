#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

const MAX_BUCKET_CLUSTERS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompactionStats {
    pub messages_compacted: usize,
    pub original_bytes: usize,
    pub compacted_bytes: usize,
    pub templates_folded: usize,
}

fn is_anomaly_line(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    low.contains("error")
        || low.contains("fatal")
        || low.contains("panic")
        || low.contains("exception")
        || low.contains("traceback")
        || low.contains("oomkilled")
        || low.contains("crashloop")
        || low.contains("sev-1")
        || low.contains("critical")
        || low.contains("denied")
        || low.contains("unauthorized")
}

fn mask_token(tok: &str) -> &str {
    let bytes = tok.as_bytes();
    if bytes.is_empty() {
        return tok;
    }
    let digits = bytes.iter().filter(|b| b.is_ascii_digit()).count();
    if digits > 0 && (digits * 2 >= bytes.len() || tok.contains(':') || tok.contains('.')) {
        return "<*>";
    }
    if bytes.len() >= 12 && bytes.iter().all(|b| b.is_ascii_hexdigit() || *b == b'-') {
        return "<*>";
    }
    tok
}

struct DrainCluster {
    template: Vec<String>,
    /// Keep all raw lines until cluster crosses the folding threshold (`>= 3`) so `count == 2`
    /// never silently deletes line 2!
    raw_lines: Vec<String>,
    count: usize,
}

/// Bounded-O(N) Drain3-style prefix-tree log compactor (`MAX_BUCKET_CLUSTERS = 32`, similarity >= 0.5)
/// that folds repetitive INFO/DEBUG templates (`count >= 3`) into `[xN] <template>` while preserving
/// every anomaly line and every non-folded line (`count < 3`) verbatim without data loss.
pub fn collapse_repetitive_logs(text: &str, min_bytes: usize, min_lines: usize) -> (String, usize) {
    if text.len() < min_bytes {
        return (text.to_string(), 0);
    }
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < min_lines {
        return (text.to_string(), 0);
    }

    let mut tree: HashMap<(usize, String, String), Vec<usize>> = HashMap::new();
    let mut clusters: Vec<DrainCluster> = Vec::new();
    let mut output_order: Vec<Result<String, usize>> = Vec::with_capacity(lines.len());

    for &line in &lines {
        if line.trim().is_empty() || is_anomaly_line(line) {
            output_order.push(Ok(line.to_string()));
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 3 {
            output_order.push(Ok(line.to_string()));
            continue;
        }
        let masked: Vec<&str> = toks.iter().map(|t| mask_token(t)).collect();
        let k0 = masked.first().copied().unwrap_or("<*>").to_string();
        let k1 = masked.get(1).copied().unwrap_or("<*>").to_string();
        let bucket = tree.entry((toks.len(), k0, k1)).or_default();

        let mut best_cid: Option<usize> = None;
        let mut best_sim = 0.0f32;
        for &cid in bucket.iter() {
            let tmpl = &clusters[cid].template;
            let matches = tmpl
                .iter()
                .zip(masked.iter())
                .filter(|(a, b)| a.as_str() == "<*>" || a.as_str() == **b)
                .count();
            let sim = matches as f32 / tmpl.len() as f32;
            if sim >= 0.5 && sim > best_sim {
                best_sim = sim;
                best_cid = Some(cid);
            }
        }

        if let Some(cid) = best_cid {
            let cl = &mut clusters[cid];
            cl.count += 1;
            if cl.count < 3 {
                cl.raw_lines.push(line.to_string());
            } else if !cl.raw_lines.is_empty() {
                cl.raw_lines.clear();
            }
            for (slot, &m) in cl.template.iter_mut().zip(masked.iter()) {
                if slot.as_str() != m {
                    *slot = "<*>".to_string();
                }
            }
        } else if bucket.len() < MAX_BUCKET_CLUSTERS {
            let cid = clusters.len();
            clusters.push(DrainCluster {
                template: masked.iter().map(|s| (*s).to_string()).collect(),
                raw_lines: vec![line.to_string()],
                count: 1,
            });
            bucket.push(cid);
            output_order.push(Err(cid));
        } else {
            // Bounded O(N) fallback when a single prefix bucket exceeds MAX_BUCKET_CLUSTERS.
            output_order.push(Ok(line.to_string()));
        }
    }

    let mut folded = 0usize;
    let mut out_lines = Vec::with_capacity(output_order.len());
    for item in output_order {
        match item {
            Ok(raw_line) => out_lines.push(raw_line),
            Err(cid) => {
                let cl = &clusters[cid];
                if cl.count >= 3 {
                    folded += cl.count - 1;
                    out_lines.push(format!("[x{}] {}", cl.count, cl.template.join(" ")));
                } else {
                    for rl in &cl.raw_lines {
                        out_lines.push(rl.clone());
                    }
                }
            }
        }
    }
    if folded == 0 {
        return (text.to_string(), 0);
    }
    (out_lines.join("\n"), folded)
}

/// Message-safe log compactor: inspects OpenAI `messages[]` in place, ONLY compacting large
/// repetitive `tool` outputs while strictly preserving `system`, `user`, `assistant`, `tool_calls`,
/// `tool_call_id`, and pasted code/CSV/YAML inside user prompts intact.
pub fn compact_chat_messages_safely(body: &mut Value, min_bytes: usize) -> CompactionStats {
    let mut stats = CompactionStats::default();
    let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return stats;
    };
    for msg in msgs.iter_mut() {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        // Only compact `tool` log outputs — never mutate system, user code/tables, assistant, or tool_calls!
        if role != "tool" {
            continue;
        }
        if msg.get("tool_calls").is_some() {
            continue;
        }
        if let Some(content) = msg.get("content").and_then(|c| c.as_str())
            && content.len() >= min_bytes
        {
            let orig = content.len();
            let (compacted, folded) = collapse_repetitive_logs(content, min_bytes, 30);
            if folded > 0 && compacted.len() < orig {
                stats.messages_compacted += 1;
                stats.original_bytes += orig;
                stats.compacted_bytes += compacted.len();
                stats.templates_folded += folded;
                msg["content"] = Value::String(compacted);
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn preserves_system_assistant_user_and_count2_lines_while_folding_tool_logs() {
        let mut log_dump = String::new();
        for i in 0..80 {
            log_dump.push_str(&format!(
                "2026-12-29T10:00:{:02}Z INFO kubelet synced pod worker-{i} status=Running\n",
                i % 60
            ));
        }
        // Two similar lines (count == 2) MUST BOTH survive verbatim!
        log_dump.push_str("2026-12-29T10:01:10Z WARN scheduler node-alpha pressure=disk\n");
        log_dump.push_str("2026-12-29T10:01:11Z WARN scheduler node-beta pressure=memory\n");
        log_dump.push_str("2026-12-29T10:01:20Z ERROR kubelet pod auth-api OOMKilled exit=137\n");

        let mut body = json!({
            "messages": [
                {"role": "system", "content": "You are an SRE assistant."},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "fetch_logs", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": log_dump},
                {"role": "user", "content": "What crashed?"}
            ]
        });

        let stats = compact_chat_messages_safely(&mut body, 512);
        assert_eq!(stats.messages_compacted, 1);
        assert!(stats.compacted_bytes < stats.original_bytes / 4);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4);
        let tool_txt = msgs[2]["content"].as_str().unwrap();
        assert!(tool_txt.contains("OOMKilled exit=137"));
        assert!(tool_txt.contains("node-alpha pressure=disk"));
        assert!(tool_txt.contains("node-beta pressure=memory"));
        assert!(tool_txt.contains("[x80]"));
        assert_eq!(msgs[3]["content"], "What crashed?");
    }
}
