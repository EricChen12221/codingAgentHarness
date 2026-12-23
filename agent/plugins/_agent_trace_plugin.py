"""pytest plugin: for tests that fail with a bare AssertionError, record which project
functions ran, with their arguments and return values, and append the trace to a file.

Loaded by the harness with:  python -m pytest -p _agent_trace_plugin
Env vars:  AGENT_TRACE_ROOT (workspace dir), AGENT_TRACE_OUT (file to append JSON lines to)

Why only AssertionError: when a test fails with an exception, pytest's traceback already
names the files and lines. A wrong-value assertion has no such trail, so this supplies one.
"""
import json
import os
import sys
import reprlib
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("AGENT_TRACE_ROOT", ".")).resolve()
OUT = os.environ.get("AGENT_TRACE_OUT")
MAX_EVENTS = 150
MAX_REPR = 70
SKIP_PARTS = {".venv", "venv", "site-packages", "__pycache__", ".git"}

_R = reprlib.Repr()
_R.maxlevel = 3
_R.maxlist = _R.maxtuple = _R.maxset = _R.maxdeque = _R.maxarray = 8
_R.maxdict = 5
_R.maxstring = 40
_R.maxother = 40
_R.maxlong = 20

def _repr(v):
    try:
        s = _R.repr(v)
    except Exception:
        s = "<unrepresentable>"
    return s if len(s) <= MAX_REPR else s[: MAX_REPR - 3] + "..."


class Recorder:
    def __init__(self):
        self.events = []
        self.stack = []          # (frame, event) for project frames currently running
        self.full = False
        self._is_project = {}

    def project(self, filename):
        hit = self._is_project.get(filename)
        if hit is None:
            hit = False
            try:
                if filename.startswith("<") or not os.path.isabs(filename):
                    raise ValueError("not a real file")        # <frozen os>, <string>, ...
                p = Path(filename).resolve()
                if ROOT in p.parents and not (set(p.relative_to(ROOT).parts) & SKIP_PARTS):
                    n = p.name
                    hit = not (n.startswith("test_") or n.endswith("_test.py") or n == "conftest.py")
            except Exception:
                pass
            self._is_project[filename] = hit
        return hit

    def __call__(self, frame, event, arg):
        if event == "call":
            code = frame.f_code
            if not self.project(code.co_filename):
                return
            if len(self.events) >= MAX_EVENTS:
                self.full = True
                return
            names = code.co_varnames[: code.co_argcount]
            ev = {
                "name": code.co_name,
                "file": str(Path(code.co_filename).resolve().relative_to(ROOT)),
                "line": code.co_firstlineno,
                "args": ", ".join(_repr(frame.f_locals.get(n)) for n in names),
                "depth": len(self.stack),
                "ret": None,
            }
            self.events.append(ev)
            self.stack.append((frame, ev))
        elif event == "return":
            if self.stack and self.stack[-1][0] is frame:
                _, ev = self.stack.pop()
                ev["ret"] = _repr(arg)


_recorders = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    rec = Recorder()
    sys.setprofile(rec)
    try:
        yield
    finally:
        sys.setprofile(None)
    _recorders[item.nodeid] = rec


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (OUT and rep.when == "call" and rep.failed and call.excinfo is not None
            and isinstance(call.excinfo.value, AssertionError)):
        rec = _recorders.get(item.nodeid)
        if rec and rec.events:
            with open(OUT, "a") as f:
                f.write(json.dumps({"test": item.name, "events": rec.events,
                                    "truncated": rec.full}) + "\n")