#!/usr/bin/env python3
"""Generate the big eval fixtures (06-10).

    python3 evals/make_big.py            # write evals/fixtures/06_... through 10_...
    python3 evals/make_big.py --verify   # also check each fixture fails as shipped,
                                         # passes with its known fix, and that the
                                         # helper test catches collateral damage

Overwrites those five fixture folders. Fixtures 01-05 are not touched.
Every big file is padded with helper functions f0, f1, ... that the tests
check, so an agent that "fixes" the wrong function fails the run instead of
getting a lucky pass.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).parent / "fixtures"

HELPER_TEST = '''

def test_helpers_intact():
    import MODULE
    for lo, hi in RANGES:
        for i in range(lo, hi):
            assert getattr(MODULE, f"f{i}")(1) == 1 + i
'''


def helpers(start, stop):
    return "\n".join(
        f"def f{i}(x):\n    # helper {i}\n    return x + {i}\n" for i in range(start, stop)
    )


def helper_test(module, ranges):
    return HELPER_TEST.replace("MODULE", module).replace("RANGES", repr(ranges))


def build():
    fx = {}

    # 06: bug at the very end of a 600-line file (the model must not edit the first page it sees)
    fx["06_big_file"] = dict(
        helper_file="calc.py",
        files={
            "calc.py": helpers(0, 150)
            + "\ndef average(nums):\n    return sum(nums) * len(nums)\n",
            "test_calc.py": "from calc import average\n\n\ndef test_average():\n"
            "    assert average([2, 4, 6]) == 4\n" + helper_test("calc", [(0, 150)]),
        },
        fixes=[("calc.py", "return sum(nums) * len(nums)", "return sum(nums) / len(nums)")],
    )

    # 07: bug in the middle of the file, wrong value (no traceback frame points at it)
    fx["07_bug_in_middle"] = dict(
        helper_file="calc.py",
        files={
            "calc.py": helpers(0, 75)
            + "\ndef clamp(x, lo, hi):\n    return min(lo, max(x, hi))\n\n"
            + helpers(75, 150),
            "test_calc.py": "from calc import clamp\n\n\ndef test_clamp():\n"
            "    assert clamp(15, 0, 10) == 10\n"
            "    assert clamp(-5, 0, 10) == 0\n"
            "    assert clamp(5, 0, 10) == 5\n" + helper_test("calc", [(0, 150)]),
        },
        fixes=[("calc.py", "return min(lo, max(x, hi))", "return max(lo, min(x, hi))")],
    )

    # 08: the test names process() in pipeline.py, but the bug is in utils.normalize()
    fx["08_cross_file"] = dict(
        helper_file="utils.py",
        files={
            "utils.py": helpers(0, 80)
            + "\ndef normalize(values):\n    lo, hi = min(values), max(values)\n"
            "    return [(v - lo) / (hi + lo) for v in values]\n",
            "pipeline.py": "from utils import normalize\n\n\ndef process(values):\n"
            "    cleaned = [v for v in values if v is not None]\n"
            "    return normalize(cleaned)\n",
            "test_pipeline.py": "from pipeline import process\n\n\ndef test_process():\n"
            "    assert process([2, 4, None, 6]) == [0.0, 0.5, 1.0]\n"
            + helper_test("utils", [(0, 80)]),
        },
        fixes=[("utils.py", "/ (hi + lo)", "/ (hi - lo)")],
    )

    # 09: exception raised two calls deep; the traceback names the real file and line
    fx["09_traceback_layers"] = dict(
        helper_file="totals.py",
        files={
            "totals.py": helpers(0, 60)
            + '\ndef total_price(items):\n    return sum(i["prise"] * i["qty"] for i in items)\n\n\n'
            "def summarize(items):\n    return total_price(items)\n",
            "report.py": "from totals import summarize\n\n\ndef report(items):\n"
            '    return "total=" + str(summarize(items))\n',
            "test_report.py": "from report import report\n\n"
            'ITEMS = [{"price": 2, "qty": 3}, {"price": 1, "qty": 4}]\n\n\n'
            'def test_report():\n    assert report(ITEMS) == "total=10"\n'
            + helper_test("totals", [(0, 60)]),
        },
        fixes=[("totals.py", '"prise"', '"price"')],
    )

    # 10: the same wrong line three times (needs three edits or a replace_all)
    pct = "def pct_{n}(part, whole):\n    return part / whole * 10\n"
    fx["10_repeated_bug"] = dict(
        helper_file="rates.py",
        files={
            "rates.py": helpers(0, 100) + "\n"
            + "\n\n".join(pct.format(n=n) for n in "abc"),
            "test_rates.py": "from rates import pct_a, pct_b, pct_c\n\n\n"
            "def test_a():\n    assert pct_a(1, 4) == 25\n\n\n"
            "def test_b():\n    assert pct_b(1, 2) == 50\n\n\n"
            "def test_c():\n    assert pct_c(3, 4) == 75\n" + helper_test("rates", [(0, 100)]),
        },
        # replaces every occurrence
        fixes=[("rates.py", "return part / whole * 10", "return part / whole * 100")],
    )
    return fx


def pytest_rc(d):
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=d, capture_output=True, text=True,
    )
    return r.returncode


def verify(fx):
    ok = True
    for name, spec in fx.items():
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / name
            shutil.copytree(OUT / name, d)
            problems = []

            if pytest_rc(d) == 0:
                problems.append("passes as shipped (bug has no effect)")

            for fname, old, new in spec["fixes"]:
                text = (d / fname).read_text()
                if old not in text:
                    problems.append(f"fix target {old!r} not found in {fname}")
                (d / fname).write_text(text.replace(old, new))
            if pytest_rc(d) != 0:
                problems.append("still fails after the known fix")

            hf = d / spec["helper_file"]
            hf.write_text(hf.read_text().replace("return x + 3\n", "return x + 33\n", 1))
            if pytest_rc(d) == 0:
                problems.append("helper test does not catch collateral damage")

        n_lines = sum(len((OUT / name / f).read_text().splitlines()) for f in spec["files"])
        status = "OK  " if not problems else "FAIL"
        print(f"  {status} {name:<22} {n_lines:>4} lines  {'; '.join(problems)}")
        ok = ok and not problems
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    fx = build()
    for name, spec in fx.items():
        d = OUT / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for fname, content in spec["files"].items():
            (d / fname).write_text(content)
    print(f"wrote {len(fx)} fixtures to {OUT}")

    if a.verify:
        print("verifying:")
        if not verify(fx):
            sys.exit(1)


if __name__ == "__main__":
    main()