import json

def est_tokens(messages) -> int:
    n = 0
    for m in messages:
        n += len(m.get("content") or "")
        n += len(json.dumps(m.get("tool_calls") or ""))
    return n // 3 + 4 * len(messages)        # rough: ~3 chars per token for code

def trim(messages, budget=5500, keep_last=6):
    if est_tokens(messages) <= budget:
        return messages
    out = [dict(m) for m in messages]
    cutoff = len(out) - keep_last
    for i in range(1, cutoff):               # never touch the system prompt (index 0)
        m = out[i]
        if m["role"] == "tool" and len(m["content"]) > 200:
            m["content"] = (f"[earlier {m.get('tool_name', 'tool')} result removed to save "
                            "space; call it again if you need it]")
            if est_tokens(out) <= budget:
                break
    return out