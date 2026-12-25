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
    for keep in (keep_last, 2):
        for i in range(1, max(1, len(out) - keep)):
            m = out[i]
            content = m.get("content") or ""
            if m.get("role") == "tool" and len(content) > 200:
                m["content"] = (f"[earlier {m.get('tool_name', 'tool')} output removed to save] "
                                "space; call it again if you need it]")

            elif (m.get("role") == "assistant" and not m.get("tool_calls")
                  and len(content) > 300 and not content.lstrip().startswith("{")):
                m["content"] = "[earlier reply removed to save space]"

            if est_tokens(out) <= budget:
                return out
    return out