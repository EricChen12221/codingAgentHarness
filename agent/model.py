"""Thin Ollama client. One job: send messages + tool schemas, return the reply."""
import json
import urllib.request
import urllib.error

OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_CTX = 8192
NUM_PREDICT = 1024
TEMPERATURE = 0.2
last_prompt_tokens = 0


class ModelError(RuntimeError):
    pass


def chat(model: str, messages: list[dict], tools: list[dict]) -> dict:
    global last_prompt_tokens
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    }
    if tools:                                   # some Ollama versions dislike "tools": []
        payload["tools"] = tools
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read())
        last_prompt_tokens = data.get("prompt_eval_count", 0)
        return data["message"]
    except (urllib.error.URLError, OSError) as e:
        raise ModelError(f"Model call failed ({type(e).__name__}): {e}")
    except (KeyError, json.JSONDecodeError) as e:
        raise ModelError(f"Unexpected response from Ollama: {e}")
