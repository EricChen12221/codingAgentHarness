"""Failure signatures: a compact description of HOW the tests are failing, so the harness can
tell the model whether its last edit changed anything. Pure functions over pytest's text."""
import re

_FRAME = re.compile(r"^(\S+\.py):(\d+): in (\S+)", re.M)            # --tb=short frame lines
_EXC = re.compile(r"^E\s+([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)):", re.M)
_ASSERT_LINE = re.compile(r"^E\s+assert ", re.M)
_ASSERT_EQ = re.compile(r"^E\s+assert (.+?) == (.+)$", re.M)
_FAILED = re.compile(r"^FAILED (\S+)", re.M)
_COUNT = re.compile(r"(\d+) failed")


def parse(output: str, is_project) -> dict:
    """is_project(relpath) -> True for source files the model may edit (not tests, not libraries)."""
    frames = [(f, int(n), fn) for f, n, fn in _FRAME.findall(output) if is_project(f)]
    kinds = set(_EXC.findall(output))
    if _ASSERT_LINE.search(output):
        kinds.add("AssertionError")
    eq = _ASSERT_EQ.search(output)
    count = _COUNT.search(output)
    return {
        "tests": frozenset(_FAILED.findall(output)),
        "kinds": frozenset(kinds),
        "frame": frames[-1] if frames else None,          # innermost project frame
        "got": eq.group(1) if eq else None,
        "want": eq.group(2) if eq else None,
        "count": int(count.group(1)) if count else 0,
    }


def describe(s: dict) -> str:
    kinds = ", ".join(sorted(s["kinds"])) or "a failure"
    if s["frame"]:
        f, n, fn = s["frame"]
        return f"{kinds} at {f}:{n} in {fn}()"
    return kinds


def delta(prev, cur) -> str:
    """Tell the model what its last edit did to the failure. '' when there is nothing to compare."""
    if not prev or not cur:
        return ""
    if prev["count"] and cur["count"] < prev["count"]:
        return f"Progress: {prev['count']} failing tests before your edit, {cur['count']} now."
    if prev["count"] and cur["count"] > prev["count"]:
        return f"Worse: {prev['count']} failing tests before your edit, {cur['count']} now."
    same_place = (cur["kinds"] == prev["kinds"] and cur["frame"] == prev["frame"]
                  and cur["tests"] == prev["tests"])
    if not same_place:
        msg = f"The failure changed: {describe(prev)} -> {describe(cur)}."
        if prev["kinds"] == {"AssertionError"} and (cur["kinds"] - {"AssertionError"}):
            msg += (" A new exception where there was only a wrong value usually means your last "
                    "edit broke something; consider whether it should be undone.")
        return msg
    if cur["got"] is not None and prev["got"] is not None and cur["got"] != prev["got"]:
        return (f"Same failing assertion, but the value it got changed: {prev['got']} -> "
                f"{cur['got']} (expected {cur['want']}).")
    return f"The failure is unchanged ({describe(cur)}). Your last edit did not change how the tests fail."
