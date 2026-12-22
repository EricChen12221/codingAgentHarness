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

model.chat = real_chat
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
