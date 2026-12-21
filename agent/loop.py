"""The agent loop: model -> tool calls -> results -> model, until it answers."""
import json
from pathlib import Path

from . import model
from .tools import SCHEMAS, Tools
from .safety import resolve_in_workspace
from .context import trim


SYSTEM_LONG = """You are a careful coding assistant working inside one project directory.
Rules:
- Test files are read-only. The tests define correct behavior; fix the source code to satisfy them.
- ALWAYS call read_file on a file immediately before editing it. Never edit from memory.
- In edit_file, copy ‘old’ exactly from read_file output, without the line-number prefix.
- When editing, ‘old’ and ‘new’ are whole lines with their leading indentation.
- Never conclude that a test is wrong. If a test calls a function in a way that fails, change the function (for example its default arguments or edge-case handling) so the call works.
- Always use the tool-calling mechanism. Never write tool calls as JSON in your message.
- Explore before editing: list_files, search_files, read_file.
- Make small, targeted edits with edit_file. Never guess file contents; read first.
- After changing code, run_tests if tests exist.
- If the user rejects an action, stop and ask what they want instead.
- A failing assertion does not name the source file. Use search_files for the function name (for example ‘def average’) or list_files to find it, then read_file it.
- When done, reply with a short summary and no tool call."""

SYSTEM_SHORT = """You are a coding assistant working inside one project directory.
- Test files are read-only. Fix the source code so the tests pass.
- Read a file before editing it.
- After editing, run the tests.
- When the tests pass, reply with a one-sentence summary and no tool call."""

SYSTEM = SYSTEM_SHORT

MAX_STEPS = 12
READ_ONLY = {"list_files", "read_file", "search_files"}

def extract_text_tool_call(content: str):
    """Fallback: find a {"name":..., "arguments":...} object anywhere in the text."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(content):
        if ch != "{":
            continue
        try:
            data, _ = decoder.raw_decode(content[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "name" in data and "arguments" in data:
            return [{"function": {"name": data["name"],
                                  "arguments": data["arguments"] or {}}}]
    return None

class Agent:
    def __init__(self, model_name, workspace, verbose=False,
                 system=SYSTEM, tool_names=None, max_steps=MAX_STEPS):
        self.model_name=model_name
        self.workspace = workspace
        self.tools = Tools(workspace)
        self.schemas = [s for s in SCHEMAS
                        if tool_names is None or s["function"]["name"] in tool_names]
        self.allowed = tool_names
        self.max_steps = max_steps
        self.messages = [{"role": "system", "content": system}]
        self.failed = {}
        self.repeats = {}

        self.max_prompt_tokens = 0

        self.msg_paths = {} 
        self.stale = set()

        self.verbose = verbose
        self.steps = 0
        self.tests_passing = None 
        self.nudges = 0
        self.text_calls = 0
        self.thoughts = 0

    def view(self):
        out = []
        for i, m in enumerate(self.messages):
            if i in self.stale:
                name = Path(self.msg_paths[i]).name
                m = {**m, "content": f"[older {m.get('tool_name')} output for {name} removed: "
                                    "the file has changed since. Call read_file if you need its current contents.]"}
            out.append(m)
        return out

    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        for _ in range(self.max_steps):
            reply = model.chat(self.model_name, self.view(), self.schemas)
            self.max_prompt_tokens = max(self.max_prompt_tokens, model.last_prompt_tokens)
            self.messages.append(reply)
            native = reply.get("tool_calls")
            calls = native or extract_text_tool_call(reply.get("content", "")) or []
            if calls and not native:
                self.text_calls += len(calls)

            if not calls:
                if self.tests_passing is False and self.nudges < 3:
                    self.nudges += 1
                    self.messages.append({"role": "user", "content":
                        "The tests are still failing, so you are not done. "
                        "Do not describe a plan. Call a tool now: use list_files "
                        "or search_files to find where the failing function is "
                        "defined, then read_file on it."})
                    continue
                return reply.get("content", "")

            test_failed = False
            for c in calls:
                name, args = c["function"]["name"], c["function"]["arguments"]
                print(f"  [tool] {name}({args})")
                self.steps += 1

                key = (name, json.dumps(args, sort_keys=True))
                self.repeats[key] = self.repeats.get(key, 0) + 1
                if self.allowed is not None and name not in self.allowed:
                    result = f"ERROR: tool '{name}' is not available to you."
                elif self.repeats[key] > 3 and name not in READ_ONLY and name != "run_tests":
                    result = "ERROR: you've made this exact call 3 times. Try a different approach."
                elif self.failed.get(key, 0) >= 2:
                    result = ("ERROR: this exact call has failed twice already. "
                              "Read the file again and change your approach.")
                else:
                    result = self.tools.call(name, args)

                    if name == "run_tests" and not result.startswith(("ERROR", "REJECTED")):
                        self.tests_passing = result.startswith("exit code 0")
                        if not self.tests_passing:
                            test_failed = True

                    if result.startswith(("ERROR", "REJECTED")):
                        self.failed[key] = self.failed.get(key, 0) + 1
                    else:
                        self.failed.pop(key, None)

                if self.verbose:
                    print(f"  [result] {result[:300]}")

                idx = len(self.messages)                      # index this tool message will get
                if name in ("read_file", "edit_file") and not result.startswith(("ERROR", "REJECTED")):
                    try:
                        rp = str(resolve_in_workspace(self.tools.root, args.get("path", "")))
                    except Exception:
                        rp = None
                    if rp:
                        self.msg_paths[idx] = rp
                        if name == "edit_file":               # file changed: earlier results are stale
                            for i, pth in self.msg_paths.items():
                                if pth == rp and i < idx:
                                    self.stale.add(i)

                self.messages.append({"role": "tool", "tool_name": name, "content": result})

            if test_failed:
                self.thoughts += 1
                self.messages.append({"role": "user", "content":
                    "The tests failed. Do not call a tool. In two sentences: "
                    "what value does the test expect, what does the code return for that input, "
                    "and what exact change to the source makes it return the expected value? "
                   "The test is correct and cannot be changed. Only the source code can change."})
                thought = model.chat(self.model_name, self.view(), [])
                self.max_prompt_tokens = max(self.max_prompt_tokens, model.last_prompt_tokens)
                self.messages.append(thought)
                self.messages.append({"role": "user", "content":
                    "Now read the file that defines the function, then make the change with edit_file."})

                
        return "Stopped: hit the step limit."