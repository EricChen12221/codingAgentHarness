"""The agent loop: model -> tool calls -> results -> model, until the tests pass or it answers."""
import json
from pathlib import Path

from . import model
from . import signature as sig 
from .context import trim
from .tools import BASE_TOOLS, ESCAPE_TOOLS, NAV_TOOLS, SCHEMAS, Tools
from .safety import resolve_in_workspace, truncate

SYSTEM = """You are a coding assistant working inside one project directory.
- Test files are read-only. Fix the source code so the tests pass.
- The bug may be in a helper or module that the failing function calls or imports, not only in the function the test names.
- To change existing code, use edit_file. To add missing code, use insert_lines.
- Read a file before editing it.
- After editing, run the tests.
- When the tests pass, reply with a one-sentence summary and no tool call."""

THINK_PROMPT = ("The tests failed. Do not call a tool. In two sentences: what value does the "
                "test expect, what does the code return for that input, and what exact change "
                "to the source makes it return the expected value? The test is correct and "
                "cannot be changed. Only the source code can change.")
ACT_PROMPT = "Now make that change with edit_file or insert_lines."
NUDGE_PROMPT = ("The tests are still failing, so you are not done. Do not describe a plan. "
                "Call a tool now: use list_files or search_files to find where the failing "
                "function is defined, then read_file on it.")

MAX_STEPS = 12
READ_ONLY = {"list_files", "read_file", "search_files"} | NAV_TOOLS
CTX_FRACTION = 0.62          # send at most this share of num_ctx; the rest is schemas + reply
VERIFY_CHARS = 2500          # cap on the test output appended to an edit result
IDLE_LIMIT = 3

FORMAT_ERROR = ("Your tool call was NOT run because it is not valid JSON. "
                "Send it again, using double quotes around every string "
                'and \\" for quotes inside a string.')

def extract_text_tool_call(content: str):
    """Return (calls, error). Both are None if the reply is just ordinary text."""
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
                                  "arguments": data["arguments"] or {}}}], None

    if '"name"' in content and '"arguments"' in content:
        return None, FORMAT_ERROR
    return None, None


class Agent:
    def __init__(self, model_name, workspace, verbose=False, system=SYSTEM,
                 tool_names=None, max_steps=MAX_STEPS, stop_on_pass=True, think_after=0, 
                 nav=False, hint=True, trace=False, escape=False, repo_map=False, drop=()):
        self._system = system
        self.model_name = model_name
        self.workspace = workspace
        self.tools = Tools(workspace, hint=hint, trace=trace)
        if tool_names is None:
            tool_names = (BASE_TOOLS | (NAV_TOOLS if nav else set())
                         | (ESCAPE_TOOLS if escape else set()))
        self.allowed = set(tool_names) - set(drop)
        self.schemas = [s for s in SCHEMAS if s["function"]["name"] in self.allowed]
        self.max_steps = max_steps

        #Helpers
        self.stop_on_pass = stop_on_pass      # end the run as soon as the tests go green
        self.think_after = think_after        # 0 = never; N = think after N failing runs in a row
        self.repo_map = repo_map
        self.verbose = verbose

        self.messages = [{"role": "system", "content": system}]

        self.failed = {}
        self.repeats = {}
        self.msg_paths = {}                   # message index -> resolved file path
        self.stale = set()                    # message indices whose content is out of date

        #Help with getting model out of cycles 
        self.tests_passing = None
        self.fail_streak = 0
        self.last_sig = None                  # signature of the most recent failing test run
        self.no_progress = 0                  # consecutive edits that left the failure unchanged
        self.edits_pending = False            # an edit happened since the last test run
        self.tests_fresh = False              # tests were run and no file has changed since
        self.blocked = None                   # reason, if the model called report_blocked
        self.idle_runs = 0                    # tests re-runs requested while nothing had changed
        
        self._mapped = False                  # one-time variable to add repo_map

        #Run metrics
        self.steps = 0
        self.model_calls = 0
        self.max_prompt_tokens = 0
        self.overflows = 0
        self.nudges = 0
        self.text_calls = 0
        self.thoughts = 0

    #helpers
    def view(self):
        """History as the model sees it: stale tool results replaced by a placeholder."""
        out = []
        for i, m in enumerate(self.messages):
            if i in self.stale:
                name = Path(self.msg_paths[i]).name
                m = {**m, "content": f"[older {m.get('tool_name')} output for {name} removed: "
                                     "the file has changed since. Call read_file if you need "
                                     "its current contents.]"}
            out.append(m)
        return out

    def rollback(self, n: int):
        """Drop everything added since history had 'n' messages (an interrupted run)."""
        del self.messages[n:]
        self.msg_paths = {i: p for i, p in self.msg_paths.items() if i < n}
        self.stale = {i for i in self.stale if i < n}

    def after_undo(self):
        """user undid model's edits"""
        self.stale.update(self.msg_paths)
        self.messages.append({"role": "user", "content":
            "[The user undid all of your file chages. The files are in their original state "
            "before this session. Read a file again before editing it.]"})

    def reset(self):
        """Start a fresh conversation; files and the undo history are untouched"""
        self.messages = [{"role": "system", "content": self._system}]
        for d in (self.failed, self.msg_paths, self.repeats):
            d.clear()
        self.stale.clear()
        self.tests_passing = None

    def _chat(self, tools):
        budget = int(model.NUM_CTX * CTX_FRACTION)
        reply = model.chat(self.model_name, trim(self.view(), budget), tools)
        self.model_calls += 1
        self.max_prompt_tokens = max(self.max_prompt_tokens, model.last_prompt_tokens)
        if model.last_prompt_tokens > 0.85 * model.NUM_CTX:
            self.overflows += 1
        return reply

    def _record_tests(self, result: str, edited: bool) -> bool:
        """Update test state from a run_tests result. Returns True if the tests failed."""
        if result.startswith(("ERROR", "REJECTED")):
            return False, ""
        self.tests_fresh = True
        self.tests_passing = result.startswith("exit code 0")
        if self.tests_passing:
            self.fail_streak = 0
            self.last_sig, self.no_progress = None, 0
            self.tools.reset_history()
            return False, ""
        self.fail_streak += 1
        cur = sig.parse(result, self.tools.is_project_file)
        note = ""
        if edited:
            note = sig.delta(self.last_sig, cur)
            self.no_progress = self.no_progress + 1 if note.startswith("The failure is unchanged") else 0
        self.last_sig = cur
        return True, note

    def _idle_message(self) -> str:
        """Refusal for a test re-run when no file changed."""
        last = next((m for m in reversed(self.messages) if m.get("role") == "assistant"), {})
        prose = (" Code you write in a message does not change any file."
                 if "```" in (last.get("content") or "") else "")
        return ("ERROR: no file changed since last test run. " + prose + "To change code, call edit_file with path, old, and new or insert_lines with path, line, and content")
    
    def _guidance(self, note: str, path) -> str:
        """Text appended to a failing test result: the edit's effect, an escalation if the last
        edits changed nothing, and a one-line memory of edits already tried on this file."""
        parts = [note] if note else []
        if self.no_progress >= 2:
            look = ("get_function / find_references / read_file" if self.allowed & NAV_TOOLS
                    else "search_files / read_file")
            s = (f"Your last {self.no_progress} edits did not change the failure. Stop editing the same "
                 "place: the cause is probably elsewhere. Look at the innermost frame of the "
                 f"traceback, or at the functions this code calls ({look}).")
            if "report_blocked" in self.allowed:
                s += " If you cannot find it, call report_blocked and say what you checked."
            parts.append(s)
        tried = self.tools.attempt_summary(path) if path else ""
        if tried:
            parts.append("Edits tried on this file so far (all failed):\n" + tried)
        return ("\n" + "\n".join(parts)) if parts else ""

    def run(self, user_input: str) -> str:
        self.tests_passing = None
        self.fail_streak = 0
        self.last_sig, self.no_progress, self.edits_pending = None, 0, False
        self.tests_fresh, self.idle_runs = False, 0
        if self.repo_map and not self._mapped:
            user_input += "\n\n" + self.tools.repo_map()
            self._mapped = True
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(self.max_steps):
            reply = self._chat(self.schemas)
            self.messages.append(reply)
            native = reply.get("tool_calls")
            if native:
                calls = native
            else:
                text_calls, text_err = extract_text_tool_call(reply.get("content", ""))
                if text_err:
                    self.messages.append({"role": "user", "content": text_err})
                    continue
                calls = text_calls or []
            if calls and not native:
                self.text_calls += len(calls)

            if not calls:
                if self.tests_passing is False and self.nudges < 3:
                    self.nudges += 1
                    self.messages.append({"role": "user", "content": NUDGE_PROMPT})
                    continue
                return reply.get("content", "")

            test_failed = False
            for c in calls:
                name, args = c["function"]["name"], c["function"]["arguments"]
                print(f"  [tool] {name}({args})")
                self.steps += 1

                key = (name, json.dumps(args, sort_keys=True))
                self.repeats[key] = self.repeats.get(key, 0) + 1

                if name not in self.allowed:
                    result = f"ERROR: tool '{name}' is not available to you."
                elif name == "run_tests" and self.tests_fresh:
                    self.idle_runs += 1
                    result = self._idle_message()
                elif self.repeats[key] > 3 and name not in READ_ONLY and name != "run_tests":
                    result = "ERROR: you've made this exact call 3 times. Try a different approach."
                elif self.failed.get(key, 0) >= 2:
                    result = ("ERROR: this exact call has failed twice. Do not send it again. Check that "
                            "'old' is really in that file; the bug may be in a function it calls.")
                else:
                    result = self.tools.call(name, args)

                    if name == "report_blocked":
                        self.blocked = str(args.get("reason", "")) or "no reason given"
                    elif name == "create_file" and result.startswith("Created"):
                        self.edits_pending = True
                    elif name in ("edit_file", "insert_lines") and result.startswith("Edited"):
                        self.edits_pending = True
                        self.tests_fresh = False
                        # auto-verify: run the tests right after a successful edit
                        if "run_tests" in self.allowed:
                            verify = truncate(self.tools.call("run_tests", {}), VERIFY_CHARS)
                            failed, note = self._record_tests(verify, edited=True)
                            if failed and note.startswith("The failure changed") and "-> AssertionError" in note:
                                note += (f" Your edit to {args.get('path')} stopped the crash, but the value is still "
                                        "wrong. Recheck the line you just changed before editing another file.")
                            self.edits_pending = False
                            test_failed = test_failed or failed
                            result = (result.replace("Now call run_tests.", "").rstrip()
                                      + "\n\nTests after your edit:\n" + verify
                                      + (self._guidance(note, args.get("path")) if failed else ""))
                    elif name == "create_file" and result.startswith("Created"):
                        self.edits_pending = True
                        self.tests_fresh = False
                        self.failed.pop(("run_tests", "{}"), None)
                    elif name == "run_tests":
                        failed, note = self._record_tests(result, edited=self.edits_pending)
                        self.edits_pending = False
                        test_failed = test_failed or failed
                        if failed:
                            result += self._guidance(note, None)

                    # (your existing failed/pop bookkeeping stays right here, unchanged)
                    if result.startswith(("ERROR", "REJECTED")):
                        self.failed[key] = self.failed.get(key, 0) + 1
                    else:
                        self.failed.pop(key, None)

                if self.verbose:
                    print(f"  [result] {result[:300]}")

                #Remember which file each read/edit result describes
                idx = len(self.messages)
                if name in ("read_file", "edit_file", "insert_lines") and not result.startswith(("ERROR", "REJECTED")):
                    try:
                        rp = str(resolve_in_workspace(self.tools.root, args.get("path", "")))
                    except Exception:
                        rp = None
                    if rp:
                        self.msg_paths[idx] = rp
                        if name in ("edit_file", "insert_lines"):
                            for i, pth in self.msg_paths.items():
                                if pth == rp and i < idx:
                                    self.stale.add(i)

                self.messages.append({"role": "tool", "tool_name": name, "content": result})

            if self.blocked is not None:
                return f"BLOCKED: {self.blocked}"

            if self.idle_runs >= IDLE_LIMIT:
                return ("Stopped: the model kept re-running the tests without changing any file"
                        f"({self.idle_runs} times).")
            
            # the harness knows the tests are green, so the run is over
            if self.stop_on_pass and self.tests_passing:
                return f"Tests pass after {self.steps} tool calls."

            # optional thinking turn, no tools offered
            if self.think_after and test_failed and self.fail_streak >= self.think_after:
                self.thoughts += 1
                self.messages.append({"role": "user", "content": THINK_PROMPT})
                self.messages.append(self._chat([]))
                self.messages.append({"role": "user", "content": ACT_PROMPT})

        return "Stopped: hit the step limit."