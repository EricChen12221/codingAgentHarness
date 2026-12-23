"""Harness smoke test. No Ollama needed: a scripted fake model drives the real loop.

    python3 tests/smoke.py        # exits non-zero if any check fails
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import model, safety
from agent.context import est_tokens, trim
from agent.loop import Agent
from agent.tools import Tools

safety.AUTO_APPROVE = True
FIX = ROOT / "evals" / "fixtures"
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"   [{detail}]" if detail and not cond else ""))


def tmpcopy(fixture):
    d = Path(tempfile.mkdtemp()) / fixture
    shutil.copytree(FIX / fixture, d)
    return d


def call(_tool, **args):
    return {"role": "assistant", "content": json.dumps({"name": _tool, "arguments": args})}


def scripted(replies):
    it = iter(replies)

    def fake(model_name, messages, tools):
        r = next(it, {"role": "assistant", "content": "done"})
        model.last_prompt_tokens = est_tokens(messages)
        return r
    return fake


# ------------------------------------------------------------------ tools
print("tools: edit guards")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    def fresh(src="def f():\n    return 1\n"):
        (root / "calc.py").write_text(src)
    (root / "test_calc.py").write_text("from calc import f\n\ndef test_f():\n    assert f() == 2\n")
    t = Tools(str(root))
    fresh()
    check("edit before read refused", t.edit_file("calc.py", "return 1", "return 2").startswith("ERROR: read_file"))
    t.read_file("calc.py")
    r = t.edit_file("calc.py", "return 99", "return 2")
    check("small-file mismatch shows whole file", r.startswith("ERROR") and "def f():" in r)
    r = t.edit_file("calc.py", "return 1", "try:\n    return 2\nexcept TypeError:\n    return 0")
    check("re-indent rescues a block at column 0", r.startswith("Edited") and "        return 2" in (root / "calc.py").read_text())
    fresh(); t.read_file("calc.py")
    r = t.edit_file("calc.py", "return 1", "if x: return 2 else: return 0")
    check("unfixable syntax rejected, file unchanged", "syntax error" in r and "return 1" in (root / "calc.py").read_text())
    fresh(); t.read_file("calc.py")
    check("line-number prefix stripped", t.edit_file("calc.py", "2:     return 1", "2:     return 2").startswith("Edited"))
    fresh("def f():\n    return 1  # note\n"); t.read_file("calc.py")
    check("fuzzy match ignores a dropped comment",
          t.edit_file("calc.py", "def f():\n    return 1\n", "def f():\n    return 2\n").startswith("Edited"))
    check("test file protected", "read-only" in t.edit_file("test_calc.py", "== 2", "== 1"))
    check("source_files excludes tests", t.source_files() == ["calc.py"])

print("tools: big-file behavior (06)")
w = tmpcopy("06_big_file")
t = Tools(str(w))
r = t.read_file("calc.py")
check("read_file caps at 120 lines and says there is more", "showing lines 1-120 of" in r and "NOT the whole file" in r)
check("search_files finds the bug", "calc.py:601" in t.search_files("def average"))
r = t.edit_file("calc.py", "def average(x):\n    return x + 25", "pass")
check("failed edit on big file is small (<1800 chars)", len(r) < 1800, f"{len(r)} chars")
t.read_file("calc.py", start=590)
t.edit_file("calc.py", "return sum(nums) * len(nums)", "return sum(nums) / len(nums)")
r = t.run_tests()
check("window edit result is short, file passes", r.startswith("exit code 0"))
w = tmpcopy("06_big_file"); t = Tools(str(w))
out = t.run_tests()
check("hint names the function with line numbers and source",
      "average is defined in calc.py (lines 601-602)" in out and "601: def average" in out)
check("hint marks the file as read (edit allowed without read_file)",
      t.edit_file("calc.py", "return sum(nums) * len(nums)", "return sum(nums) / len(nums)").startswith("Edited"))
check("Tools(hint=False) gives no hint", "Where to look" not in Tools(str(tmpcopy("06_big_file")), hint=False).run_tests())

print("tools: navigation")
w = tmpcopy("08_cross_file"); t = Tools(str(w))
r = t.get_function("normalize")
check("get_function returns the body with line numbers", "normalize is defined in utils.py (lines 321-323)" in r and "(hi + lo)" in r)
check("get_function marks file read", t.edit_file("utils.py", "/ (hi + lo)", "/ (hi - lo)").startswith("Edited"))
w = tmpcopy("08_cross_file"); t = Tools(str(w))
check("find_references finds the call site", "pipeline.py:6: return normalize(cleaned)" in t.find_references("normalize"))
check("find_references includes imports", "pipeline.py:1: from utils import normalize" in t.find_references("normalize"))
r = t.list_symbols("utils.py", match="norm")
check("list_symbols filters by name", r.strip() == "utils.py:321: def normalize(values)", r)
check("list_symbols caps long lists", "more not shown" in t.list_symbols("utils.py"))
check("get_function on a missing name is an error", t.get_function("nope").startswith("ERROR"))

print("tools: trace")
w = tmpcopy("08_cross_file"); t = Tools(str(w), trace=True)
out = t.run_tests()
check("trace shows the data flow through both functions",
      "process([2, 4, None, 6]) -> [0.0, 0.25, 0.5]" in out and "normalize([2, 4, 6]) -> [0.0, 0.25, 0.5]" in out)
check("trace file cleaned up and no pseudo-files leaked", "<frozen" not in out)

# ------------------------------------------------------------------ context
print("context")
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
for i in range(30):
    msgs += [call("read_file", path="x.py"), {"role": "tool", "tool_name": "read_file", "content": "x" * 4000}]
before = est_tokens(msgs)
tr = trim(msgs, budget=5000)
check("trim brings a huge history under budget", est_tokens(tr) <= 5000, f"{before} -> {est_tokens(tr)}")
check("trim keeps the system prompt and the last 2 messages intact", tr[0] == msgs[0] and tr[-2:] == msgs[-2:])
mild = trim(msgs[:20], budget=est_tokens(msgs[:20]) - 500)
check("trim keeps the last 6 messages when that is enough", mild[-6:] == msgs[:20][-6:])
check("trim keeps every tool call paired with a result", len(tr) == len(msgs))
check("trim is a no-op under budget", trim(msgs[:6], budget=5000) is msgs[:6] or trim(msgs[:6], budget=5000) == msgs[:6])

# ------------------------------------------------------------------ loop, scripted model
print("loop: scripted replays")
real_chat = model.chat

w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"),
                       call("edit_file", path="calc.py", old="return sum(nums) * len(nums)", new="return sum(nums) / len(nums)")])
out = a.run("fix it")
check("06 solved in 2 tool calls, run ends on its own", a.steps == 2 and out.startswith("Tests pass"), f"steps={a.steps} out={out!r}")
check("06 prompt stays small", a.max_prompt_tokens < 2500, f"{a.max_prompt_tokens}")

w = tmpcopy("07_bug_in_middle"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"),
                       call("edit_file", path="calc.py", old="return min(lo, max(x, hi))", new="return max(lo, min(x, hi))")])
out = a.run("fix it")
check("07 solved in 2 tool calls", a.steps == 2 and out.startswith("Tests pass"), f"steps={a.steps} out={out!r}")

w = tmpcopy("08_cross_file"); a = Agent("fake", str(w), nav=True)
model.chat = scripted([call("run_tests"), call("get_function", name="normalize"),
                       call("edit_file", path="utils.py", old="/ (hi + lo)", new="/ (hi - lo)")])
out = a.run("fix it")
check("08 solved via get_function in 3 tool calls", a.steps == 3 and out.startswith("Tests pass"), f"steps={a.steps} out={out!r}")

w = tmpcopy("08_cross_file"); a = Agent("fake", str(w), nav=False)
model.chat = scripted([call("get_function", name="normalize"), call("run_tests")])
a.run("fix it")
check("nav tools are refused when nav=False",
      any(m.get("role") == "tool" and "not available" in m["content"] for m in a.messages))

w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"),
                       call("edit_file", path="calc.py", old="def average(x):\n    return x + 25", new="pass"),
                       {"role": "assistant", "content": "done"}])
a.run("fix it")
errs = [m["content"] for m in a.messages if m.get("role") == "tool" and m["content"].startswith("ERROR")]
check("hallucinated edit on 06 costs < 1800 chars of context", errs and len(errs[0]) < 1800, f"{len(errs[0]) if errs else None}")

w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = scripted([{"role": "assistant", "content": "I will plan."}] * 6)
a.run("fix it")
check("no tests run -> no nudges, model's text is returned", a.nudges == 0)

# ------------------------------------------------------------------ review changes
print("signature + guidance")
from agent import signature as sig
isp = lambda f: f in ("utils.py", "pipeline.py", "calc.py")
A2 = "E   assert 2.0 == 4\ntest_calc.py:4: in test_average\nFAILED test_calc.py::test_average - assert 2.0 == 4\n1 failed in 0.01s"
A3 = A2.replace("2.0", "3.0")
TE = ("test_pipeline.py:5: in test_process\npipeline.py:6: in process\nutils.py:322: in normalize\n"
      "E   TypeError: 'int' object is not iterable\nFAILED test_pipeline.py::test_process - TypeError: x\n1 failed in 0.01s")
check("parse finds the innermost project frame", sig.parse(TE, isp)["frame"] == ("utils.py", 322, "normalize"))
check("delta: same assertion, new value", "value it got changed: 2.0 -> 3.0 (expected 4)" in sig.delta(sig.parse(A2, isp), sig.parse(A3, isp)))
check("delta: unchanged failure", sig.delta(sig.parse(A2, isp), sig.parse(A2, isp)).startswith("The failure is unchanged"))
d = sig.delta(sig.parse(A2, isp), sig.parse(TE, isp))
check("delta: wrong value became an exception -> says it may have broken something",
      "AssertionError -> TypeError at utils.py:322 in normalize()" in d and "broke something" in d, d)
two = A2.replace("1 failed", "2 failed"); one = A2
check("delta: progress and regression by count",
      sig.delta(sig.parse(two, isp), sig.parse(one, isp)).startswith("Progress")
      and sig.delta(sig.parse(one, isp), sig.parse(two, isp)).startswith("Worse"))
check("delta: first failure has nothing to compare", sig.delta(None, sig.parse(A2, isp)) == "")

print("frame hint (real pytest output on 08)")
w = tmpcopy("08_cross_file"); t = Tools(str(w))
first = t.run_tests()
check("assertion-only failure keeps the entry-point hint", "Where to look: process is defined in pipeline.py" in first
      or "process is defined in pipeline.py" in first)
t.read_file("pipeline.py")
t.edit_file("pipeline.py", "return normalize(cleaned)", "return [normalize(v) for v in cleaned]")
out = t.run_tests()
check("exception: hint names the innermost project frame and shows its function",
      "raised inside utils.py, line 322, in normalize()" in out and "# <-- failed here" in out, out[-500:])
check("exception: entry-point hint is replaced, not stacked", "Where to look" not in out)
check("frame hint marks the callee file as read (edit allowed)",
      t.edit_file("utils.py", "/ (hi + lo)", "/ (hi - lo)").startswith("Edited"))
w = tmpcopy("08_cross_file"); t = Tools(str(w), hint=False)
t.read_file("pipeline.py"); t.edit_file("pipeline.py", "return normalize(cleaned)", "return [normalize(v) for v in cleaned]")
check("hint=False disables the frame hint too", "raised inside" not in t.run_tests())

print("oscillation guard")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "calc.py").write_text("def f():\n    return 1\n")
    (root / "test_calc.py").write_text("from calc import f\n\ndef test_f():\n    assert f() == 9\n")
    t = Tools(str(root)); t.read_file("calc.py")
    check("edit A->B applies", t.edit_file("calc.py", "return 1", "return 2").startswith("Edited"))
    r = t.edit_file("calc.py", "return 2", "return 1")
    check("edit B->A (back to the original) is blocked and the file is unchanged",
          r.startswith("ERROR") and "already had" in r and "return 2" in (root / "calc.py").read_text(), r)
    t.edit_file("calc.py", "return 2", "return 3")
    t.edit_file("calc.py", "return 3", "return 4")
    r = t.edit_file("calc.py", "return 4", "return 3")
    check("blocked message lists what was already tried", "Edits already tried" in r and "`return 2` -> `return 3`" in r, r)
    t.reset_history()
    check("after reset_history (tests went green) the same edit is allowed",
          t.edit_file("calc.py", "return 4", "return 3").startswith("Edited"))
    check("edit result shows a compact change", "Change:\n-    return 3\n+    return 5" in t.edit_file("calc.py", "return 3", "return 5"))

print("oscillation guard looks at the whole project, not one file")
w = tmpcopy("08_cross_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("read_file", path="pipeline.py"),
    call("edit_file", path="pipeline.py", old="return normalize(cleaned)", new="return [normalize(v) for v in cleaned]"),
    call("edit_file", path="utils.py", old="/ (hi + lo)", new="/ (hi - lo)"),
    call("edit_file", path="pipeline.py", old="return [normalize(v) for v in cleaned]", new="return normalize(cleaned)")])
out = a.run("fix it")
check("08: fix utils, then undo the earlier bad pipeline edit -> allowed, tests pass",
      out.startswith("Tests pass") and "return normalize(cleaned)" in (w / "pipeline.py").read_text(), out)
w = tmpcopy("08_cross_file"); t = Tools(str(w)); t.read_file("pipeline.py")
t.edit_file("pipeline.py", "return normalize(cleaned)", "return [normalize(v) for v in cleaned]")
r = t.edit_file("pipeline.py", "return [normalize(v) for v in cleaned]", "return normalize(cleaned)")
check("08: undoing that edit with nothing else changed is blocked", r.startswith("ERROR") and "already had" in r, r)

print("loop: no-progress escalation, attempts memory, escape hatch, repo map")
w = tmpcopy("06_big_file"); a = Agent("fake", str(w), escape=True)
model.chat = scripted([call("run_tests"),
    call("edit_file", path="calc.py", old="return sum(nums) * len(nums)", new="return sum(nums) * len(nums) + 0"),
    call("edit_file", path="calc.py", old="return sum(nums) * len(nums) + 0", new="return sum(nums) * len(nums) + 0 + 0"),
    call("report_blocked", reason="checked average(); cannot see why 36 stays 36")])
out = a.run("fix it")
tool_msgs = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("first no-op edit: failure reported unchanged", "The failure is unchanged" in tool_msgs[1], tool_msgs[1][-300:])
check("second no-op edit: escalation tells it to stop editing the same place",
      "Stop editing the same place" in tool_msgs[2] and "report_blocked" in tool_msgs[2])
check("second failing edit: attempts memory lists both tries", "Edits tried on this file so far" in tool_msgs[2] and "+ 0 + 0`" in tool_msgs[2])
check("report_blocked ends the run with a status", out.startswith("BLOCKED: checked average()") and a.blocked, out)

w = tmpcopy("06_big_file"); a = Agent("fake", str(w), escape=False)
model.chat = scripted([call("report_blocked", reason="x")])
a.run("fix it")
check("report_blocked refused unless escape=True",
      a.blocked is None and any("not available" in m.get("content", "") for m in a.messages if m.get("role") == "tool"))

w = tmpcopy("06_big_file"); a = Agent("fake", str(w), edits_pending=False) if False else Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("run_tests")])
a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("repeating run_tests with no edit in between claims no 'unchanged' verdict", "The failure is unchanged" not in tm[1])

w = tmpcopy("08_cross_file"); a = Agent("fake", str(w), repo_map=True)
model.chat = scripted([{"role": "assistant", "content": "ok"}])
a.run("fix it")
first_user = a.messages[1]["content"]
check("repo map is appended to the task, small, names the callee",
      "Project map" in first_user and "normalize" in first_user and len(first_user) < 1700, f"{len(first_user)} chars")
w = tmpcopy("08_cross_file"); a = Agent("fake", str(w))
model.chat = scripted([{"role": "assistant", "content": "ok"}]); a.run("fix it")
check("no repo map by default", "Project map" not in a.messages[1]["content"])

w = tmpcopy("08_cross_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("read_file", path="pipeline.py"),
    call("edit_file", path="pipeline.py", old="return normalize(cleaned)", new="return [normalize(v) for v in cleaned]"),
    call("edit_file", path="utils.py", old="/ (hi + lo)", new="/ (hi - lo)"),
    call("edit_file", path="pipeline.py", old="return [normalize(v) for v in cleaned]", new="return normalize(cleaned)")])
out = a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("08 replay: the broken edit is flagged, the frame hint names utils.py, then the real fix passes",
      "The failure changed: AssertionError -> TypeError at utils.py:322 in normalize()" in tm[2]
      and "raised inside utils.py, line 322" in tm[2] and out.startswith("Tests pass"), tm[2][-700:])

# ------------------------------------------------------------------ plugin hygiene
print("trace plugin")
import time
plug_dir = ROOT / "agent" / "plugins"
check("plugins/ holds only the trace plugin (PYTHONPATH exposes nothing else)",
      sorted(p.name for p in plug_dir.glob("*.py")) == ["_agent_trace_plugin.py"])
sys.path.insert(0, str(plug_dir))
import _agent_trace_plugin as plug
big = list(range(1_000_000))
t0 = time.time(); r = plug._repr(big); dt = time.time() - t0
check("repr of a 1,000,000-item list is short and fast", len(r) <= 70 and dt < 0.05, f"{len(r)} chars, {dt:.3f}s")
class Bad:
    def __repr__(self):
        raise RuntimeError("nope")
check("a raising __repr__ cannot crash the profiler", isinstance(plug._repr(Bad()), str))
check("short values are unchanged", plug._repr([0.0, 0.25, 0.5]) == "[0.0, 0.25, 0.5]")

# ------------------------------------------------------------------ evals/run.py
print("evals/run.py")
import importlib.util
spec = importlib.util.spec_from_file_location("evalrun", ROOT / "evals" / "run.py")
evalrun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evalrun)
evalrun.RESULTS = Path(tempfile.mkdtemp())          # never touch the real results folder
FIX06 = FIX / "06_big_file"
fix06 = [call("run_tests"),
         call("edit_file", path="calc.py", old="return sum(nums) * len(nums)", new="return sum(nums) / len(nums)")]

model.chat = scripted(fix06)
r = evalrun.run_one(FIX06, "fake")
check("run_one grades a scripted fix as a pass with diff 2",
      r["passed"] and r["diff_size"] == 2 and not r["hit_limit"] and r["model_calls"] == 2, str(r))
saved = list(evalrun.RESULTS.glob("06_big_file-pass-*"))
check("passing run saved with transcript", len(saved) == 1 and (saved[0] / "transcript.json").exists())
evalrun.clear_results("06_big_file")
check("clear_results removes that fixture's runs", not list(evalrun.RESULTS.glob("06_big_file-*")))
(evalrun.RESULTS / "07_bug_in_middle-pass-x").mkdir()
evalrun.clear_results("06_big_file")
check("clear_results leaves other fixtures alone", (evalrun.RESULTS / "07_bug_in_middle-pass-x").exists())

model.chat = scripted(fix06)
evalrun.run_one(FIX06, "fake", save="fail")
check("--save fail skips a passing run", not list(evalrun.RESULTS.glob("06_big_file-pass-*")))
model.chat = scripted([{"role": "assistant", "content": "done"}])
r = evalrun.run_one(FIX06, "fake", save="fail")
check("a failing run is graded fail and saved", (not r["passed"]) and len(list(evalrun.RESULTS.glob("06_big_file-fail-*"))) == 1)
model.chat = scripted(fix06)
evalrun.run_one(FIX06, "fake", save="none")
check("--save none writes nothing new", len(list(evalrun.RESULTS.glob("06_big_file-*"))) == 1)

def boom(*a, **k):
    raise RuntimeError("boom")
model.chat = boom
r = evalrun.run_one(FIX06, "fake", save="none")
check("an agent crash is recorded, not raised", (not r["passed"]) and r["error"] == "RuntimeError: boom", str(r["error"]))

model.chat = real_chat
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
