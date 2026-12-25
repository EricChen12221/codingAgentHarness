#!/usr/bin/env python3
"""Generate the HELD-OUT eval set: small tasks of kinds the harness was NOT tuned against.

    python3 evals/make_heldout.py            # write evals/heldout/h01_... through h10_...
    python3 evals/make_heldout.py --verify   # also check each fails as shipped and passes with its fix

Rules for using it, or the number stops meaning anything:
  * Do not read agent transcripts from this set and then change the harness to fix them.
  * Run it once after a round of changes (python3 evals/run.py --set heldout --runs 5) and log the score.
  * If a failure here shows a real gap, write a NEW fixture of that kind for the tuned set,
    fix it there, and keep this one untouched.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_OUT = Path(__file__).parent / "heldout"


def build():
    fx = {}

    fx["h01_range_start"] = dict(
        files={
            "series.py": 'def squares_upto(n):\n    """Return [1, 4, 9, ...] for the integers 1..n."""\n'
                         '    return [i * i for i in range(n)]\n',
            "test_series.py": "from series import squares_upto\n\n\ndef test_squares():\n"
                              "    assert squares_upto(3) == [1, 4, 9]\n    assert squares_upto(1) == [1]\n",
        },
        fixes=[("series.py", "range(n)", "range(1, n + 1)")])

    fx["h02_title_case"] = dict(
        files={
            "textutil.py": 'def title_case(s):\n    """Capitalize the first letter of every word."""\n    return s.capitalize()\n',
            "test_textutil.py": "from textutil import title_case\n\n\ndef test_title_case():\n"
                                '    assert title_case("hello big world") == "Hello Big World"\n',
        },
        fixes=[("textutil.py", "s.capitalize()", "s.title()")])

    fx["h03_boundary"] = dict(
        files={
            "rules.py": 'def is_adult(age):\n    """18 and over counts as an adult."""\n    return age > 18\n',
            "test_rules.py": "from rules import is_adult\n\n\ndef test_is_adult():\n"
                             "    assert is_adult(18) is True\n    assert is_adult(17) is False\n"
                             "    assert is_adult(30) is True\n",
        },
        fixes=[("rules.py", "age > 18", "age >= 18")])

    fx["h04_word_count"] = dict(
        files={
            "counting.py": "def word_count(text):\n    counts = {}\n    for word in text.split():\n"
                           "        counts[word] = 1\n    return counts\n",
            "test_counting.py": "from counting import word_count\n\n\ndef test_word_count():\n"
                                '    assert word_count("a b a") == {"a": 2, "b": 1}\n',
        },
        fixes=[("counting.py", "counts[word] = 1", "counts[word] = counts.get(word, 0) + 1")])

    fx["h05_self_attribute"] = dict(
        files={
            "counter.py": "class Counter:\n    def __init__(self):\n        self.n = 0\n\n"
                          "    def inc(self):\n        n += 1\n        return self.n\n",
            "test_counter.py": "from counter import Counter\n\n\ndef test_counter():\n    c = Counter()\n"
                               "    c.inc()\n    assert c.inc() == 2\n",
        },
        fixes=[("counter.py", "        n += 1", "        self.n += 1")])

    fx["h06_sort_direction"] = dict(
        files={
            "ranking.py": 'def top_scores(scores, k):\n    """The k highest scores, best first."""\n'
                          "    return sorted(scores)[:k]\n",
            "test_ranking.py": "from ranking import top_scores\n\n\ndef test_top_scores():\n"
                               "    assert top_scores([3, 9, 1, 7], 2) == [9, 7]\n",
        },
        fixes=[("ranking.py", "sorted(scores)[:k]", "sorted(scores, reverse=True)[:k]")])

    fx["h07_missing_import"] = dict(
        files={
            "geometry.py": "def hypotenuse(a, b):\n    return sqrt(a * a + b * b)\n",
            "test_geometry.py": "from geometry import hypotenuse\n\n\ndef test_hypotenuse():\n"
                                "    assert hypotenuse(3, 4) == 5.0\n",
        },
        fixes=[("geometry.py", "def hypotenuse(a, b):", "from math import sqrt\n\n\ndef hypotenuse(a, b):")])

    fx["h08_double_count"] = dict(
        files={
            "catalog.py": 'def line_total(item):\n    """Price of one order line: unit price times quantity."""\n'
                          '    return item["price"] * item["qty"]\n',
            "billing.py": "from catalog import line_total\n\n\ndef order_total(items):\n"
                          '    return sum(line_total(i) * i["qty"] for i in items)\n',
            "test_billing.py": "from billing import order_total\n\n\ndef test_order_total():\n"
                               '    items = [{"price": 2, "qty": 3}, {"price": 5, "qty": 1}]\n'
                               "    assert order_total(items) == 11\n",
        },
        fixes=[("billing.py", 'line_total(i) * i["qty"]', "line_total(i)")])

    # a feature task: the test imports a function that does not exist yet (needs the append capability)
    fx["h09_missing_function"] = dict(
        files={
            "text.py": 'def shout(s):\n    return s.upper() + "!"\n',
            "test_text.py": "from text import shout, slugify\n\n\ndef test_shout():\n"
                            '    assert shout("hi") == "HI!"\n\n\ndef test_slugify():\n'
                            '    assert slugify("Hello, World!") == "hello-world"\n'
                            '    assert slugify("  Many   spaces ") == "many-spaces"\n',
        },
        fixes=[("text.py", None, 'import re\n\n\ndef slugify(s):\n    s = re.sub(r"[^a-z0-9]+", "-", s.lower())\n'
                                 '    return s.strip("-")\n')])

    # a stub to implement
    fx["h10_implement_stub"] = dict(
        files={
            "stats.py": "def mean(nums):\n    return sum(nums) / len(nums)\n\n\n"
                        "def median(nums):\n    raise NotImplementedError\n",
            "test_stats.py": "from stats import mean, median\n\n\ndef test_mean():\n    assert mean([2, 4, 6]) == 4\n\n\n"
                             "def test_median():\n    assert median([3, 1, 2]) == 2\n"
                             "    assert median([4, 1, 3, 2]) == 2.5\n",
        },
        fixes=[("stats.py", "raise NotImplementedError",
                "s = sorted(nums)\n    mid = len(s) // 2\n    if len(s) % 2:\n        return s[mid]\n"
                "    return (s[mid - 1] + s[mid]) / 2")])
    return fx


def write(fx, out: Path):
    for name, spec in fx.items():
        d = out / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for fname, content in spec["files"].items():
            (d / fname).write_text(content)


def _pytest_rc(d):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                          cwd=d, capture_output=True, text=True).returncode


def verify(fx, out: Path, quiet=False) -> bool:
    ok = True
    for name, spec in fx.items():
        problems = []
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / name
            shutil.copytree(out / name, d)
            if _pytest_rc(d) == 0:
                problems.append("passes as shipped")
            for fname, old, new in spec["fixes"]:
                text = (d / fname).read_text()
                if old is None:                                  # add code at the end of the file
                    (d / fname).write_text(text.rstrip("\n") + "\n\n\n" + new)
                elif old not in text:
                    problems.append(f"fix target {old!r} not found in {fname}")
                else:
                    (d / fname).write_text(text.replace(old, new))
            if _pytest_rc(d) != 0:
                problems.append("still fails after the known fix")
        if not quiet:
            print(f"  {'OK  ' if not problems else 'FAIL'} {name:<24} {'; '.join(problems)}")
        ok = ok and not problems
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    fx = build()
    write(fx, DEFAULT_OUT)
    print(f"wrote {len(fx)} held-out fixtures to {DEFAULT_OUT}")
    if a.verify:
        print("verifying:")
        if not verify(fx, DEFAULT_OUT):
            sys.exit(1)


if __name__ == "__main__":
    main()