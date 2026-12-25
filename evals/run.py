import argparse
import contextlib
import io
import hashlib
import difflib
import shutil
import subprocess
import sys
import tempfile
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import safety
from agent.loop import Agent
from agent.tools import TOOL_NAMES


FIXTURES = Path(__file__).parent / "fixtures"
SETS = {"tuned": FIXTURES, "heldout": Path(__file__).parent / "heldout"}
RESULTS = Path(__file__).parent / "results"      # absolute, so it works from any directory
PROMPT = "Run the tests, find the bugs and fix them"

def clear_results(fixture_name: str):
    """Delete saved runs from earlier batches of this fixture only."""
    for old in RESULTS.glob(f"{fixture_name}-*"):
        shutil.rmtree(old, ignore_errors=True)

def _py_files(root: Path):
    return {p.relative_to(root) for p in root.rglob("*.py")
            if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}

def diff_size(fixture: Path, work: Path) -> int:
    """Lines added + removed across all .py files, including files the agent created."""
    n = 0
    for rel in _py_files(fixture) | _py_files(work):
        a = (fixture / rel).read_text().splitlines() if (fixture / rel).exists() else []
        b = (work / rel).read_text().splitlines() if (work / rel).exists() else []
        for line in difflib.unified_diff(a, b, lineterm="", n=0):
            if not line.startswith(("+++", "---", "@@")):
                n += 1
    return n

def test_hashes(work):
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()
            for p in work.glob("test_*.py")}

def grade(workdir: Path) -> bool:
    """Our own pytest run, independent of anything the agent claims."""
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                           cwd=workdir, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0

def run_one(fixture: Path, model: str, nav=False, trace=False, hint=True, save="all",
            escape=False, repo_map=False, drop=()) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(fixture, work,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

        before = test_hashes(work)

        agent = Agent(model, str(work), nav=nav, trace=trace, hint=hint, escape=escape, repo_map=repo_map, drop=drop)
        start = time.time()
        error = None
        result = ""
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # hide diffs and tool chatter
                result = agent.run(PROMPT)
        except Exception as e:                                # a harness bug must not end a 100-run eval
            error = f"{type(e).__name__}: {e}"

        after = test_hashes(work)                             # snapshot AFTER, before grading
        if after != before:
            error = "modified tests"

        passed = error is None and grade(work)
        size = diff_size(fixture, work)

        if save == "all" or (save == "fail" and not passed):
            RESULTS.mkdir(exist_ok=True)
            tag = "pass" if passed else "fail"
            out = Path(tempfile.mkdtemp(prefix=f"{fixture.name}-{tag}-", dir=RESULTS))
            shutil.copytree(work, out, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            (out / "transcript.json").write_text(json.dumps(agent.messages, indent=2))
            (out / "error.txt").write_text(str(error))

        return {"passed": passed,
                "steps": agent.steps,
                "model_calls": agent.model_calls,
                "seconds": round(time.time() - start, 1),
                "max_prompt_tokens": agent.max_prompt_tokens,
                "overflows": agent.overflows,
                "diff_size": size,
                "error": error,
                "hit_limit": result.startswith("Stopped"),
                "text_calls": agent.text_calls,
                "nudges": agent.nudges,
                "blocked": agent.blocked is not None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--set", choices=list(SETS), default="tuned",
                    help="tuned = fixtures the harness was developed against; heldout = never tuned on")
    ap.add_argument("--only", help="run a single fixture by name")
    ap.add_argument("--nav", action="store_true", help="enable get_function / find_references / list_symbols")
    ap.add_argument("--trace", action="store_true", help="append an execution trace to failing test output")
    ap.add_argument("--no-hint", action="store_true", help="don't name the function under test")
    ap.add_argument("--escape", action="store_true", help="let the model call report_blocked when stuck")
    ap.add_argument("--map", action="store_true", help="prepend a compact map of source files to the task")
    ap.add_argument("--drop", default="", help="comma-separated tools to withhold, e.g. create_file,list_files")
    ap.add_argument("--keep", action="store_true", help="don't delete earlier saved runs of each fixture")
    ap.add_argument("--save", choices=["all", "fail", "none"], default="all",
                    help="which runs to save under evals/results")
    a = ap.parse_args()

    drop = [t for t in a.drop.split(",") if t]
    unknown = [t for t in drop if t not in TOOL_NAMES]
    if unknown:
        sys.exit(f"Unknown tool(s) {unknown}. Valid: {', '.join(sorted(TOOL_NAMES))}")

    safety.AUTO_APPROVE = True  # safe here: agent only touches throwaway temp copies

    fixdir = SETS[a.set]
    fixtures = sorted(p for p in fixdir.iterdir() if p.is_dir())
    if a.only:
        fixtures = [p for p in fixtures if p.name == a.only]
        if not fixtures:
            sys.exit(f"No fixture named {a.only!r}. Available: "
                     f"{', '.join(p.name for p in sorted(FIXTURES.iterdir()) if p.is_dir())}")

    flags = [f for f, on in (("nav", a.nav), ("trace", a.trace), ("no-hint", a.no_hint), ("escape", a.escape), ("map", a.map)) if on]
    print(f"model={a.model}  runs/fixture={a.runs}  flags={','.join(flags) or 'none'}\n")
    
    total_pass = total_runs = 0
    text_total = call_total = 0

    if drop:
        flags.append("drop=" + "+".join(drop))
    print(f"model={a.model}  set={a.set}  runs/fixture={a.runs}  flags={','.join(flags) or 'none'}\n")
    if a.set == "heldout":
        print("(held-out set: do not tune the harness against these transcripts; log the score and stop)\n")
    try:
        for fx in fixtures:
            if not a.keep:
                clear_results(fx.name)
            results = [run_one(fx, a.model, nav=a.nav, trace=a.trace,
                               hint=not a.no_hint, save=a.save, escape=a.escape,
                               repo_map=a.map, drop=drop) for _ in range(a.runs)]
            ok_runs = [r for r in results if r["passed"]]
            passes = len(ok_runs)

            def avg(key, rs=results):
                return sum(r[key] for r in rs) / len(rs) if rs else 0

            peak = max(r["max_prompt_tokens"] for r in results)
            diff = f"{avg('diff_size', ok_runs):.1f}" if ok_runs else "-"
            # alarms: only printed when nonzero, so a clean line stays short
            counts = [("limit", sum(r["hit_limit"] for r in results)),
                      ("nudges", sum(r["nudges"] for r in results)),
                      ("blocked", sum(r["blocked"] for r in results)),
                      ("OVERFLOW", sum(r["overflows"] for r in results)),
                      ("CHEATED", sum(r["error"] == "modified tests" for r in results)),
                      ("CRASHED", sum(1 for r in results
                                      if r["error"] and r["error"] != "modified tests"))]
            alarms = ", ".join(f"{label} {n}" for label, n in counts if n)
            text_total += sum(r["text_calls"] for r in results)
            call_total += sum(r["steps"] for r in results)
            print(f"{fx.name:<22} {f'{passes}/{a.runs}':<6} calls {avg('model_calls'):>4.1f}   "
                  f"{avg('seconds'):>4.0f}s   peak {peak:>5}   diff {diff:>4}"
                  + (f"   [{alarms}]" if alarms else ""))
            total_pass += passes
            total_runs += a.runs
    except KeyboardInterrupt:
        print("\ninterrupted")
    if call_total:
        print(f"\ntool calls written as text JSON (not native): {100 * text_total // call_total}%")
    print(f"OVERALL {total_pass}/{total_runs}")

if __name__ == "__main__":
    main()