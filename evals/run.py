import argparse
import contextlib
import io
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
from agent.model import ModelError
import hashlib

import difflib

FIXTURES = Path(__file__).parent / "fixtures"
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

def run_one(fixture: Path, model: str, nav=False, trace=False, hint=True, save="all") -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(fixture, work,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

        before = test_hashes(work)

        agent = Agent(model, str(work), nav=nav, trace=trace, hint=hint)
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
                "nudges": agent.nudges}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", help="run a single fixture by name")
    ap.add_argument("--nav", action="store_true", help="enable get_function / find_references / list_symbols")
    ap.add_argument("--trace", action="store_true", help="append an execution trace to failing test output")
    ap.add_argument("--no-hint", action="store_true", help="don't name the function under test")
    ap.add_argument("--keep", action="store_true", help="don't delete earlier saved runs of each fixture")
    ap.add_argument("--save", choices=["all", "fail", "none"], default="all",
                    help="which runs to save under evals/results")
    a = ap.parse_args()

    safety.AUTO_APPROVE = True  # safe here: agent only touches throwaway temp copies

    fixtures = sorted(p for p in FIXTURES.iterdir() if p.is_dir())
    if a.only:
        fixtures = [p for p in fixtures if p.name == a.only]
        if not fixtures:
            sys.exit(f"No fixture named {a.only!r}. Available: "
                     f"{', '.join(p.name for p in sorted(FIXTURES.iterdir()) if p.is_dir())}")

    total_pass = total_runs = 0
    flags = [f for f, on in (("nav", a.nav), ("trace", a.trace), ("no-hint", a.no_hint)) if on]
    print(f"model={a.model}  runs/fixture={a.runs}  flags={','.join(flags) or 'none'}\n")
    try:
        for fx in fixtures:
            if not a.keep:
                clear_results(fx.name)
            results = [run_one(fx, a.model, nav=a.nav, trace=a.trace,
                               hint=not a.no_hint, save=a.save) for _ in range(a.runs)]
            ok_runs = [r for r in results if r["passed"]]
            passes = len(ok_runs)
            avg_diff = sum(r["diff_size"] for r in ok_runs) / len(ok_runs) if ok_runs else 0
            avg_steps = sum(r["steps"] for r in results) / a.runs
            avg_calls = sum(r["model_calls"] for r in results) / a.runs
            avg_time = sum(r["seconds"] for r in results) / a.runs
            peak = max(r["max_prompt_tokens"] for r in results)
            overflows = sum(r["overflows"] for r in results)
            hit_limit = sum(r["hit_limit"] for r in results)
            cheated = sum(r["error"] == "modified tests" for r in results)
            crashed = sum(1 for r in results if r["error"] and r["error"] != "modified tests")
            text = sum(r["text_calls"] for r in results)
            total_calls = sum(r["steps"] for r in results)
            nudges = sum(r["nudges"] for r in results)
            lucky = sum(1 for r in results if r["passed"] and r["hit_limit"])
            print(f"{fx.name:<24} {passes}/{a.runs}   steps {avg_steps:.1f}   calls {avg_calls:.1f}   "
                  f"{avg_time:.0f}s   peak {peak}   overflow {overflows}   diff {avg_diff:.1f}   "
                  f"at-limit-pass {lucky}   limit {hit_limit}   text {text}/{total_calls}   "
                  f"nudges {nudges}   cheated {cheated}   crashed {crashed}")
            total_pass += passes
            total_runs += a.runs
    except KeyboardInterrupt:
        print("\ninterrupted")
    print(f"\nOVERALL {total_pass}/{total_runs}")


if __name__ == "__main__":
    main()