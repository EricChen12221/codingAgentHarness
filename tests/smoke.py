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

print("ambiguous edits (fixture 10)")
OLD10, NEW10 = "return part / whole * 10", "return part / whole * 100"
w = tmpcopy("10_repeated_bug"); t = Tools(str(w))
out = t.run_tests()
check("10: the hint shows all three failing functions", all(f"pct_{x} is defined in rates.py" in out for x in "abc"))
r = t.edit_file("rates.py", OLD10, NEW10)
check("10: ambiguous edit lists every match with its function and changes nothing",
      r.startswith("ERROR") and "matches 3 places" in r and all(f"in pct_{x}()" in r for x in "abc")
      and "occurrence=N" in r and "replace_all=true" in r and OLD10 in (w / "rates.py").read_text(), r)
check("10: the error is short (no file dump)", len(r) < 700, f"{len(r)} chars")
check("10: occurrence out of range is explained", "between 1 and 3" in t.edit_file("rates.py", OLD10, NEW10, occurrence=9))
r = t.edit_file("rates.py", OLD10, NEW10, occurrence=2)
txt = (w / "rates.py").read_text()
check("10: occurrence=2 changes only pct_b", r.startswith("Edited") and txt.count(NEW10) == 1
      and "def pct_b(part, whole):\n    return part / whole * 100" in txt, r[:120])
r = t.edit_file("rates.py", OLD10, NEW10)
check("10: the fixed line is no longer a match (word boundary), so only 2 places are offered",
      "matches 2 places" in r and "pct_b" not in r and "pct_a" in r and "pct_c" in r, r)
t.edit_file("rates.py", OLD10, NEW10, occurrence="2")            # a string, as a model may send it
r = t.edit_file("rates.py", OLD10, NEW10)                        # one left: no extra argument needed
txt = (w / "rates.py").read_text()
check("10: the last remaining match needs no extra argument; no line became * 1000",
      r.startswith("Edited") and txt.count(NEW10) == 3 and "* 1000" not in txt, r[:120])
check("10: tests pass after three single edits", t.run_tests().startswith("exit code 0"))

w = tmpcopy("10_repeated_bug"); t = Tools(str(w)); t.run_tests()
t.edit_file("rates.py", OLD10, NEW10, occurrence=1)
r = t.edit_file("rates.py", OLD10, NEW10, replace_all="true")
txt = (w / "rates.py").read_text()
check("10: replace_all after a partial fix changes only the 2 remaining lines (never * 1000)",
      r.startswith("Edited rates.py (2 places)") and txt.count(NEW10) == 3 and "* 1000" not in txt, r[:100])
w = tmpcopy("10_repeated_bug"); t = Tools(str(w)); t.run_tests()
r = t.edit_file("rates.py", OLD10, NEW10, replace_all=True)
check("10: replace_all fixes all three in one call and the tests pass",
      r.startswith("Edited rates.py (3 places)") and t.run_tests().startswith("exit code 0"), r[:100])

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "m.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 1\n")
    t = Tools(str(root)); t.read_file("m.py")
    r = t.edit_file("m.py", "return 1", "try:\n    return 2\nexcept TypeError:\n    return 0", replace_all=True)
    txt = (root / "m.py").read_text()
    check("replace_all re-indents a multi-line replacement at every place",
          r.startswith("Edited") and txt.count("    try:\n        return 2\n    except TypeError:\n        return 0") == 2, r[:150])
    (root / "m.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 1\n")
    t = Tools(str(root)); t.read_file("m.py")
    check("a unique match ignores occurrence / replace_all",
          t.edit_file("m.py", "def a():\n    return 1", "def a():\n    return 5", occurrence=3).startswith("Edited"))

print("loop replays on fixture 10")
EDIT = dict(path="rates.py", old=OLD10, new=NEW10)
w = tmpcopy("10_repeated_bug"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("edit_file", **EDIT), call("edit_file", **EDIT, replace_all=True)])
out = a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("10 replay A: ambiguous error, then replace_all -> tests pass in 3 tool calls",
      "matches 3 places" in tm[1] and out.startswith("Tests pass after 3") , f"{out!r} {tm[1][:80]}")

w = tmpcopy("10_repeated_bug"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("edit_file", **EDIT, occurrence=1),
                       call("edit_file", **EDIT, occurrence=1), call("edit_file", **EDIT)])
out = a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("10 replay B: three single edits; progress reported (3 -> 2 failing); tests pass in 4 calls",
      "Progress: 3 failing tests before your edit, 2 now." in tm[1] and out.startswith("Tests pass after 4"),
      f"{out!r} | {tm[1][-200:]}")
check("10 replay B: the prompt stays small throughout", a.max_prompt_tokens < 3000, f"{a.max_prompt_tokens}")

print("idle test runs and code written in messages (the fixture 10 transcript)")
FENCE = "```"
prose_fix = {"role": "assistant", "content":
    "Here is the updated code:\n\n" + FENCE + "python\ndef pct_a(part, whole):\n    return part / float(whole) * 10\n"
    + FENCE + '\n\n{"name": "run_tests", "arguments": {}}'}
w = tmpcopy("10_repeated_bug"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), prose_fix])
a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("a test re-run with no file change is refused, not executed",
      tm[1].startswith("ERROR: no file has changed") and "exit code" not in tm[1], tm[1][:120])
check("when the model wrote a code block, the refusal says messages do not change files",
      "Code you write in a message does not change any file." in tm[1] and "call edit_file" in tm[1])
w = tmpcopy("10_repeated_bug"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("run_tests")])
a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("without a code block the refusal does not mention one", "does not change any file" not in tm[1])

w = tmpcopy("10_repeated_bug"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests")] * 8)
out = a.run("fix it")
check("three refused re-runs end the run with a clear status",
      out.startswith("Stopped: the model kept re-running the tests") and a.steps == 4 and a.idle_runs == 3, f"{out!r} steps={a.steps}")

w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"),
    call("edit_file", path="calc.py", old="return sum(nums) * len(nums)", new="return sum(nums) * len(nums) + 0"),
    call("run_tests")])
a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("after an edit its verification counts as a run, so an immediate re-run is refused",
      tm[2].startswith("ERROR: no file has changed"))
w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("edit_file", path="calc.py", old="nope", new="x"), call("run_tests")])
a.run("fix it")
tm = [m["content"] for m in a.messages if m.get("role") == "tool"]
check("a FAILED edit changes nothing, so a re-run is still refused", tm[2].startswith("ERROR: no file has changed"))

print("numeric relation")
check("2.5 vs 25 -> exactly 10 times", "exactly 10 times" in sig.relation("2.5", "25"))
check("25 vs 2.5 -> exactly 1/10", "exactly 1/10" in sig.relation("25", "2.5"))
check("sign flip", "sign flipped" in sig.relation("4", "-4"))
check("no clean relation, zero, or non-numbers -> nothing",
      sig.relation("3.0", "4") == "" and sig.relation("0", "5") == "" and sig.relation("[1]", "[2]") == "")
w = tmpcopy("10_repeated_bug")
a = Agent("fake", str(w), numeric_hint=True); model.chat = scripted([call("run_tests")]); a.run("fix it")
first = [m["content"] for m in a.messages if m.get("role") == "tool"][0]
check("numeric_hint=True: the first failing run states the relation",
      "the code returned 2.5 but the test expects 25; the expected value is exactly 10 times" in first, first[-300:])
a = Agent("fake", str(tmpcopy("10_repeated_bug"))); model.chat = scripted([call("run_tests")]); a.run("fix it")
check("off by default", "exactly" not in [m["content"] for m in a.messages if m.get("role") == "tool"][0])

print("dropping tools")
w = tmpcopy("06_big_file"); a = Agent("fake", str(w), drop={"create_file", "list_files"})
names = {x["function"]["name"] for x in a.schemas}
check("drop removes tools from the schemas the model sees", "create_file" not in names and "list_files" not in names and "edit_file" in names)
model.chat = scripted([call("create_file", path="x.py", content="pass"), {"role": "assistant", "content": "done"}])
a.run("fix it")
check("a dropped tool is refused if the model calls it anyway",
      any("not available" in m.get("content", "") for m in a.messages if m.get("role") == "tool") and not (w / "x.py").exists())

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

import importlib.util
print("held-out set")
import builtins, contextlib, io
spec = importlib.util.spec_from_file_location("mh", ROOT / "evals" / "make_heldout.py")
mh = importlib.util.module_from_spec(spec); spec.loader.exec_module(mh)
HELD = Path(tempfile.mkdtemp()); HFX = mh.build(); mh.write(HFX, HELD)
check("10 held-out fixtures: each fails as shipped and passes with its known fix", len(HFX) == 10 and mh.verify(HFX, HELD, quiet=True))
def heldcopy(name):
    d = Path(tempfile.mkdtemp()) / name
    shutil.copytree(HELD / name, d)
    return d
evalrun.SETS["heldout"] = HELD
model.chat = scripted([call("run_tests"), call("read_file", path="rules.py"),
                       call("edit_file", path="rules.py", old="age > 18", new="age >= 18")])
r = evalrun.run_one(HELD / "h03_boundary", "fake", save="none")
check("run_one works on a held-out fixture", r["passed"] and r["diff_size"] == 2, str(r))
def hpolicy(model_name, messages, tools):
    n = sum(1 for m in messages if m["role"] == "tool")
    model.last_prompt_tokens = 500
    c = [call("run_tests"), call("read_file", path="rules.py"),
         call("edit_file", path="rules.py", old="age > 18", new="age >= 18")][min(n, 2)]
    return c
model.chat = hpolicy
buf = io.StringIO()
old_argv = sys.argv
sys.argv = ["run.py", "--set", "heldout", "--only", "h03_boundary", "--runs", "2", "--save", "none"]
with contextlib.redirect_stdout(buf):
    evalrun.main()
sys.argv = old_argv
out = buf.getvalue()
check("run.py --set heldout runs that set and prints the reminder",
      "set=heldout" in out and "do not tune the harness" in out and "2/2" in out, out)

print("adding code with edit_file(old='')")
SLUG = 'import re\n\n\ndef slugify(s):\n    s = re.sub(r"[^a-z0-9]+", "-", s.lower())\n    return s.strip("-")\n'
w = heldcopy("h09_missing_function"); t = Tools(str(w))
out = t.run_tests()
check("h09 as shipped: the failure names the missing function", out.startswith("exit code 2") and "slugify" in out, out[:200])
check("append needs the file to have been read first", t.edit_file("text.py", "", SLUG).startswith("ERROR: read_file"))
t.read_file("text.py")
check("append refuses an empty addition", t.edit_file("text.py", "", "  \n").startswith("ERROR: 'new' is empty"))
r = t.edit_file("text.py", "", "def broken(:\n    pass\n")
check("append rejects code that does not compile and leaves the file alone",
      "syntax error" in r and "slugify" not in (w / "text.py").read_text() and "broken" not in (w / "text.py").read_text(), r)
r = t.edit_file("text.py", "", SLUG)
txt = (w / "text.py").read_text()
check("append adds the code after two blank lines", r.startswith("Edited text.py") and txt.endswith('return s.strip("-")\n')
      and 'return s.upper() + "!"\n\n\nimport re' in txt, r[:100])
check("h09 passes once slugify is appended", t.run_tests().startswith("exit code 0"))
check("append to a test file is refused", "read-only" in Tools(str(w)).edit_file("test_text.py", "", "x = 1\n"))
w = heldcopy("h09_missing_function"); a = Agent("fake", str(w))
model.chat = scripted([call("run_tests"), call("read_file", path="text.py"), call("edit_file", path="text.py", old="", new=SLUG)])
out = a.run("fix it")
check("h09 replay through the loop: three tool calls, tests pass", out.startswith("Tests pass after 3"), out)

print("interactive: trusted test runs, session changes, undo")
w = tmpcopy("06_big_file")
safety.AUTO_APPROVE = False
real_input = builtins.input
def no_input(*a, **k):
    raise AssertionError("asked for approval")
try:
    builtins.input = no_input
    r = Tools(str(w), trust_tests=True).run_tests()
    check("trust_tests=True runs the tests without asking", r.startswith("exit code 1"), r[:60])
    builtins.input = lambda *a, **k: "n"
    check("trust_tests=False still asks (and 'n' refuses)", Tools(str(w)).run_tests().startswith("REJECTED"))
finally:
    builtins.input = real_input
    safety.AUTO_APPROVE = True

w = tmpcopy("06_big_file"); t = Tools(str(w))
t.run_tests()
t.edit_file("calc.py", "return sum(nums) * len(nums)", "return sum(nums) / len(nums)")
t.create_file("notes.py", "x = 1\n")
check("session_changes lists modified and created files", t.session_changes() == [("calc.py", "modified"), ("notes.py", "created")], str(t.session_changes()))
d = t.session_diff()
check("session_diff shows both", "+    return sum(nums) / len(nums)" in d and "+x = 1" in d)
undone = t.undo_session()
check("undo restores the file and removes the created one",
      (w / "calc.py").read_text() == (FIX / "06_big_file" / "calc.py").read_text() and not (w / "notes.py").exists()
      and sorted(undone) == ["removed notes.py", "restored calc.py"], str(undone))
check("after undo there is nothing to undo and edits need a fresh read",
      t.session_changes() == [] and t.undo_session() == []
      and t.edit_file("calc.py", "return sum(nums) * len(nums)", "x").startswith("ERROR: read_file"))

print("interactive: the REPL (scripted model, injected input)")
spec = importlib.util.spec_from_file_location("maincli", ROOT / "main.py")
maincli = importlib.util.module_from_spec(spec); spec.loader.exec_module(maincli)
def run_repl(agent, lines):
    it, out = iter(lines), []
    maincli.repl(agent, read=lambda prompt: next(it), write=out.append)
    return "\n".join(out)

w = tmpcopy("06_big_file"); a = Agent("fake", str(w), trust_tests=True)
model.chat = scripted(fix06)
out = run_repl(a, ["fix it", "/diff", "/undo", "/diff", "/quit"])
check("REPL: a fix request reports the result and what changed", "Tests pass after 2" in out and "calc.py (modified)" in out, out[:200])
check("REPL: /diff shows the change", "+    return sum(nums) / len(nums)" in out)
check("REPL: /undo restores the file and tells the agent",
      (w / "calc.py").read_text() == (FIX / "06_big_file" / "calc.py").read_text()
      and a.messages[-1]["content"].startswith("[The user undid") and "restored calc.py" in out)
check("REPL: /diff after undo reports no changes", out.rstrip().endswith("(no changes this session)"), out[-80:])

def interrupt(*a, **k):
    raise KeyboardInterrupt
w = tmpcopy("06_big_file"); a = Agent("fake", str(w))
model.chat = interrupt
out = run_repl(a, ["do something", "/quit"])
check("REPL: Ctrl-C mid-request drops it from the history and keeps going", "interrupted" in out and len(a.messages) == 1)
from agent.model import ModelError
def model_down(*a, **k):
    raise ModelError("Model call failed (URLError): connection refused")
a = Agent("fake", str(w)); model.chat = model_down
out = run_repl(a, ["do something", "/quit"])
check("REPL: a model error is shown and the history is cleaned up", "connection refused" in out and len(a.messages) == 1)
a = Agent("fake", str(w)); a.messages.append({"role": "user", "content": "old"})
out = run_repl(a, ["", "/help", "/new", "/quit"])
check("REPL: blank lines ignored, /help lists commands, /new starts over",
      "/undo" in out and "(new conversation)" in out and len(a.messages) == 1)

model.chat = real_chat
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)