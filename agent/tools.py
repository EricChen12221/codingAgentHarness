"""Tool implementations + JSON schemas the model sees."""
import re
import os
import ast
import sys
import json
import shlex
import hashlib
import difflib
import textwrap
import tempfile
import subprocess

from pathlib import Path

from . import signature as sig
from .safety import (SKIP_DIRS, ask_approval, command_allowed,
                     resolve_in_workspace, is_protected, truncate)



PLUGIN_DIR = str(Path(__file__).resolve().parent / "plugins")
INLINE_MIN_LINES = 40      # files larger than this get the function's source in the test hint
SMALL_FILE_LINES = 40      # edit errors dump the whole file only up to this size
MAX_DEF_LINES = 40         # longest function body shown at once
MAX_READ_LINES = 120

_LINENO = re.compile(r"^\d+: ")
_ASSERT_TEXT = re.compile(r"^\s*(?:E\s+)?assert\s+(.+)$", re.M)
_STR_OR_COMMENT = re.compile(r"""("(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*') | \#.*$""", re.VERBOSE)
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

def _digest(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _snip(text: str, n: int = 70) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 3] + "..."


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _as_int(v):
    try:
        return None if v in (None, "") else int(v)
    except (TypeError, ValueError):
        return None


def _wordy(c: str) -> bool:
    return c.isalnum() or c == "_"

def _strip_line_numbers(s: str) -> str:
    """Undo the 'N: ' prefixes that read_file adds, if every non-empty line has one."""
    lines = s.split("\n")
    nonempty = [l for l in lines if l.strip()]
    if nonempty and all(_LINENO.match(l) for l in nonempty):
        return "\n".join(_LINENO.sub("", l, count=1) for l in lines)
    return s

def _asserted_call_names(output: str) -> list[str]:
    names = []
    for expr_src in _ASSERT_TEXT.findall(output):
        # Strip pytest's trailing "where ..." annotation if present
        expr_src = expr_src.split("\n", 1)[0].strip()
        try:
            tree = ast.parse(expr_src, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    names.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    names.append(node.func.attr)
    return list(dict.fromkeys(names))

class Tools:
    def __init__(self, root: str, hint: bool = True, trace: bool = False, trust_tests: bool = False):
        self.root = Path(root).resolve()
        self.hint = hint
        self.trace = trace
        self.trust_tests = trust_tests

        self.backups = {} 
        self.created = set()
        self.read_since_edit = set()

        # Oscillation guard. A "state" is the set of files whose content differs from how it was
        # when first touched, so undoing an edit in ONE file is only blocked when nothing else
        # changed in the meantime (undoing a bad edit after fixing the real bug elsewhere is fine).
        self.orig = {}        # path -> digest when first touched
        self.cur = {}         # path -> digest now
        self.states = [()]    # workspace states seen since the tests last passed
        self.attempts = {}    # path -> [(old, new)] edits applied since the tests last passed


    # file walking
    def _walk(self, base=None):
        """Yield (path, relative_path) for every file, pruning SKIP_DIRS."""
        base = base or self.root
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for f in sorted(filenames):
                p = Path(dirpath) / f
                yield p, p.relative_to(self.root)

    def source_files(self) -> list[str]:
            return [str(rel) for p, rel in self._walk()
                    if p.suffix == ".py" and not is_protected(self.root, p)]

    def _parse(self, p: Path):
        try:
            src = p.read_text()
            return src, ast.parse(src)
        except (SyntaxError, UnicodeDecodeError, OSError):
            return None, None

    #read-only tools
    def list_files(self, path: str = ".") -> str:
        base = resolve_in_workspace(self.root, path)
        out = []
        for _, rel in self._walk(base):
            out.append(str(rel))
            if len(out) >= 200:
                out.append("...[more files not shown]")
                break
        return "\n".join(out) or "(empty)"
    
    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        p = resolve_in_workspace(self.root, path)
        lines = p.read_text(errors="replace").splitlines()
        self.read_since_edit.add(str(p))
        total = len(lines)
        start = max(1, int(start))
        end = min(total, int(end) if end else total, start + MAX_READ_LINES - 1)
        out = "\n".join(f"{i}: {l}" for i, l in enumerate(lines[start - 1:end], start))
        if end < total:
            out += (f"\n[showing lines {start}-{end} of {total}. This is NOT the whole file. "
                f"To find a function use search_files with 'def name'. To continue: start={end + 1}.]")
        return truncate(out) or "(empty file)"

    def _grep(self, base, rx):
        hits = []
        for p, rel in self._walk(base):
            try:
                for n, line in enumerate(p.read_text().splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{rel}:{n}: {line.strip()}")
            except (UnicodeDecodeError, OSError):
                continue
            if len(hits) >= 50:
                break
        return hits

    def search_files(self, pattern: str, path: str = ".") -> str:
            base = resolve_in_workspace(self.root, path)
            try:
                hits = self._grep(base, re.compile(pattern))
            except re.error:
                hits = []
            if not hits:  # model probably meant a literal string
                hits = self._grep(base, re.compile(re.escape(pattern)))
            return truncate("\n".join(hits)) or f"no matches for {pattern!r} (tried regex and literal)"
    

    #navigation
    def _find_defs(self, name, paths=None):
        hits = []
        for p in (paths or [self.root / f for f in self.source_files()]):
            if p.suffix != ".py" or not p.is_file():
                continue
            src, tree = self._parse(p)
            if tree is None:
                continue
            lines = src.splitlines()
            for node in ast.walk(tree):
                if isinstance(node, _DEFS) and node.name == name:
                    hits.append((p, node, lines))
        return hits

    def _format_def(self, p, node, lines) -> str:
        rel = p.relative_to(self.root)
        hi = min(node.end_lineno, node.lineno + MAX_DEF_LINES - 1)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(node.lineno, hi + 1))
        self.read_since_edit.add(str(p.resolve()))        # the model has now seen this code
        note = ""
        if hi < node.end_lineno:
            note = f"\n[showing {MAX_DEF_LINES} of {node.end_lineno - node.lineno + 1} lines; read_file start={hi + 1} for the rest]"
        return f"{node.name} is defined in {rel} (lines {node.lineno}-{node.end_lineno}):\n{body}{note}"

    def get_function(self, name: str, path: str = "") -> str:
        paths = [resolve_in_workspace(self.root, path)] if path else None
        hits = self._find_defs(name, paths)
        if not hits:
            return f"ERROR: no function or class named {name!r} found. Try search_files or list_symbols."
        out = [self._format_def(p, node, lines) for p, node, lines in hits[:3]]
        if len(hits) > 3:
            out.append(f"[{len(hits) - 3} more matches not shown; pass path to pick a file]")
        return "\n\n".join(out)

    def list_symbols(self, path: str = "", match: str = "") -> str:
        if path:
            p = resolve_in_workspace(self.root, path)
            files = [q for q, _ in self._walk(p)] if p.is_dir() else [p]
        else:
            files = [self.root / f for f in self.source_files()]
        rows = []
        for p in files:
            if p.suffix != ".py" or not p.is_file():
                continue
            src, tree = self._parse(p)
            if tree is None:
                continue
            rel = str(p.relative_to(self.root))
            for node in ast.walk(tree):
                if not isinstance(node, _DEFS):
                    continue
                if match and match.lower() not in node.name.lower():
                    continue
                if isinstance(node, ast.ClassDef):
                    label = f"class {node.name}"
                else:
                    label = f"def {node.name}({', '.join(a.arg for a in node.args.args)})"
                rows.append((rel, node.lineno, label))
        rows.sort()
        cap = 60
        out = [f"{f}:{n}: {label}" for f, n, label in rows[:cap]]
        if len(rows) > cap:
            out.append(f"[{len(rows) - cap} more not shown; pass match='text' to filter by name]")
        return "\n".join(out) or "(no definitions found)"

    def find_references(self, name: str) -> str:
        hits = []
        for p, rel in self._walk():
            if p.suffix != ".py":
                continue
            src, tree = self._parse(p)
            if tree is None:
                continue
            lines = src.splitlines()
            seen = set()
            for node in ast.walk(tree):
                ln = None
                if isinstance(node, ast.Name) and node.id == name:
                    ln = node.lineno
                elif isinstance(node, ast.Attribute) and node.attr == name:
                    ln = node.lineno
                elif isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                        a.name == name or a.asname == name for a in node.names):
                    ln = node.lineno
                if ln and ln not in seen:
                    seen.add(ln)
                    hits.append((str(rel), ln, lines[ln - 1].strip()))
        hits.sort()
        out = [f"{f}:{n}: {t}" for f, n, t in hits[:30]]
        if len(hits) > 30:
            out.append(f"[{len(hits) - 30} more not shown]")
        return "\n".join(out) or f"no references to {name!r} found"

    #Test-output helpers 
    def _locate_hint(self, output: str) -> str:
        short, long_ = [], []
        for name in _asserted_call_names(output):
            for p, node, lines in self._find_defs(name):
                if len(lines) <= INLINE_MIN_LINES:
                    short.append(f"{name} is defined in {p.relative_to(self.root)}")
                else:
                    long_.append(self._format_def(p, node, lines))
        out = ""
        if short:
            out += "\nWhere to look: " + "; ".join(short) + "."
        if long_:
            out += "\nWhere to look:\n" + "\n".join(long_)
        return out

    def _read_trace(self, path) -> str:
        try:
            lines = Path(path).read_text().splitlines()
        except OSError:
            return ""
        out = []
        for line in lines[:2]:                       # at most two failing tests
            d = json.loads(line)
            out.append(f"Execution trace of failing test {d['test']} (project functions that ran, with real values):")
            for e in d["events"][:30]:
                out.append(f"{'  ' * e['depth']}{e['name']}({e['args']}) -> {e['ret']}   [{e['file']}:{e['line']}]")

            out.append("Find the first wrong value in this trace. A caller can be wrong "
                "even when the functions it calls return correct values.")
            if d["truncated"] or len(d["events"]) > 30:
                out.append("  ...[trace truncated]")
        return ("\n" + "\n".join(out)) if out else ""

    def is_project_file(self, rel: str) -> bool:
        """True for a source file inside the workspace that the model may edit."""
        try:
            p = resolve_in_workspace(self.root, rel)
        except Exception:
            return False
        return p.is_file() and p.suffix == ".py" and not is_protected(self.root, p)

    def reset_history(self):
        """Called when the tests go green: earlier attempts no longer matter."""
        self.orig.clear()
        self.cur.clear()
        self.states = [()]
        self.attempts.clear()

    def attempt_summary(self, path: str) -> str:
        """One line per edit already tried on this file (only once there are two or more)."""
        try:
            key = str(resolve_in_workspace(self.root, path))
        except Exception:
            return ""
        tries = self.attempts.get(key, [])
        if len(tries) < 2:
            return ""
        shown = tries[-3:]
        first = len(tries) - len(shown) + 1
        return "\n".join(f"{i}. `{o}` -> `{n}`" for i, (o, n) in enumerate(shown, first))

    def repo_map(self, max_chars: int = 1500) -> str:
        """Source files with their top-level definitions, most-used names first (a helper that
        other files import matters more than the 80th unused one)."""
        refs = {}
        for p, _rel in self._walk():
            if p.suffix != ".py":
                continue
            _src, tree = self._parse(p)
            if tree is None:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    refs[node.id] = refs.get(node.id, 0) + 1
                elif isinstance(node, ast.Attribute):
                    refs[node.attr] = refs.get(node.attr, 0) + 1
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for a in node.names:
                        refs[a.asname or a.name] = refs.get(a.asname or a.name, 0) + 1
        rows = []
        for f in self.source_files():
            src, tree = self._parse(self.root / f)
            if tree is None:
                continue
            names = [n.name for n in tree.body if isinstance(n, _DEFS)]
            ranked = sorted(range(len(names)), key=lambda i: (-refs.get(names[i], 0), i))
            shown = [names[i] for i in ranked[:12]]
            extra = f", +{len(names) - 12} more (list_symbols shows all)" if len(names) > 12 else ""
            rows.append(f"{f} ({len(src.splitlines())} lines): {', '.join(shown)}{extra}")
        text = ("Project map (source files and their top-level definitions, most-used first):\n"
                + "\n".join(rows))
        return text if len(text) <= max_chars else text[:max_chars] + "\n...[map truncated]"

    def report_blocked(self, reason: str = "") -> str:
        return "Recorded."

    def _frame_hint(self, output: str) -> str:
        """Point at the innermost project frame of the traceback, with the code around it."""
        frame = sig.parse(output, self.is_project_file)["frame"]
        if not frame:
            return ""
        f, n, fn = frame
        p = resolve_in_workspace(self.root, f)
        src, tree = self._parse(p)
        if tree is None:
            return ""
        lines = src.splitlines()
        if len(lines) <= INLINE_MIN_LINES:
            return ""                                  # small file: the traceback already shows it
        best = None
        for node in ast.walk(tree):
            if isinstance(node, _DEFS) and node.lineno <= n <= node.end_lineno:
                if best is None or node.end_lineno - node.lineno < best.end_lineno - best.lineno:
                    best = node
        if best:
            lo, hi = best.lineno, min(best.end_lineno, best.lineno + MAX_DEF_LINES - 1)
        else:
            lo, hi = max(1, n - 5), min(len(lines), n + 5)
        body = "\n".join(f"{i}: {lines[i - 1]}" + ("  # <-- failed here" if i == n else "")
                         for i in range(lo, hi + 1))
        self.read_since_edit.add(str(p.resolve()))     # the model has now seen this code
        return (f"\nThe failure was raised inside {f}, line {n}, in {fn}(). The bug is either here "
                f"or in whatever feeds values into this code:\n{body}")

    def _change_summary(self, before: str, after: str, max_lines: int = 8) -> str:
        d = [l for l in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
             if not l.startswith(("+++", "---", "@@"))]
        return "\n".join(l[:100] for l in d[:max_lines])

    @staticmethod
    def _wdigest(orig: dict, cur: dict) -> tuple:
        return tuple(sorted((k, h) for k, h in cur.items() if h != orig[k]))

    def _revert_error(self, path: str) -> str:
        tried = self.attempt_summary(path)
        return (f"ERROR: this edit would put the project back into a state it already had in this "
                "run, and the tests did not pass there. Switching back and forth does not help."
                + (f"\nEdits already tried:\n{tried}" if tried else "")
                + "\nLook somewhere else: the innermost frame of the traceback, the functions "
                  "this code calls, or the inputs the test uses.")

    #session changes
    def session_changes(self) -> list:
        """[(relative path, 'created' | 'modified')] for files this session changed."""
        out = []
        for key in sorted(self.created):
            if Path(key).exists():
                out.append((str(Path(key).relative_to(self.root)), "created"))
        for key, before in sorted(self.backups.items()):
            if key not in self.created and Path(key).exists() and Path(key).read_text() != before:
                out.append((str(Path(key).relative_to(self.root)), "modified"))
        return sorted(out)

    def session_diff(self) -> str:
        parts = []
        for rel, status in self.session_changes():
            p = self.root / rel
            before = [] if status == "created" else self.backups[str(p)].splitlines(True)
            parts.append("".join(difflib.unified_diff(
                before, p.read_text().splitlines(True),
                "/dev/null" if status == "created" else f"a/{rel}", f"b/{rel}")))
        return "\n".join(parts)

    def undo_session(self) -> list:
        """Restore every file this session modified and remove every file it created."""
        done = []
        for key in sorted(self.created):
            if Path(key).exists():
                Path(key).unlink()
                done.append(f"removed {Path(key).relative_to(self.root)}")
        for key, before in sorted(self.backups.items()):
            p = Path(key)
            if key not in self.created and p.exists() and p.read_text() != before:
                p.write_text(before)
                done.append(f"restored {p.relative_to(self.root)}")
        self.backups.clear()
        self.created.clear()
        self.read_since_edit.clear()
        self.reset_history()
        return done

    #edit helpers
    def _fuzzy_old(self, text: str, old: str) -> str | None:
        """Find the unique span of whole lines in `text` whose code (ignoring trailing
        comments/whitespace) equals the lines in `old`. Returns the exact original span."""
        def norm(line: str) -> str:
            return _STR_OR_COMMENT.sub(lambda m: m.group(1) or "", line).strip().replace("'", '"')
        want = [norm(l) for l in old.strip("\n").split("\n")]
        want = [w for w in want if w]
        if not want:
            return None
        lines = text.split("\n")
        hits = []
        for i in range(len(lines)):
            got, j = [], i
            while j < len(lines) and len(got) < len(want):
                n = norm(lines[j])
                if n:
                    got.append(n)
                j += 1
            if got == want and norm(lines[i]):
                hits.append("\n".join(lines[i:j]))
        return hits[0] if len(hits) == 1 else None

    def _protected_error(self) -> str:
        return ("ERROR: test files are read-only. The tests define the correct behavior, so do "
                "not change the test or how it calls the function. Fix the code under test. "
                f"Source files you can edit: {', '.join(self.source_files())}. "
                "read_file one of them, then edit it.")

    def _resolve_old(self, text, old, new):
        """Cheap fixes, in order, until 'old' matches exactly once."""
        if text.count(old) != 1:
            s_old = _strip_line_numbers(old)
            if s_old != old and text.count(s_old) == 1:
                old, new = s_old, _strip_line_numbers(new)
        if text.count(old) != 1:
            fixed = self._fuzzy_old(text, old)
            if fixed:
                first = next(l for l in fixed.split("\n") if l.strip())
                indent = first[:len(first) - len(first.lstrip())]
                new = textwrap.indent(textwrap.dedent(new), indent)
                old = fixed
        if text.count(old) == 0 and "\n" in old and "\n" in new:
            for m in re.finditer(r'^[ \t]*("""|\'\'\')[\s\S]*?\1[ \t]*\n', text, re.M):
                doc = m.group(0)
                bare = text[:m.start()] + text[m.end():]   # file without this docstring
                i = bare.find(old)
                # match only if the docstring sits right after old's first line
                if bare.count(old) == 1 and m.start() == i + old.find("\n") + 1:
                    head, rest = new.split("\n", 1)
                    return text[i:i + len(old) + len(doc)], head + "\n" + doc + rest
        if text.count(old) == 0:
            o, n = old.split("\n"), new.split("\n")
            while len(o) > 1 and len(n) > 1 and o[0] == n[0]:
                o.pop(0)
                n.pop(0)
            while len(o) > 1 and len(n) > 1 and o[-1] == n[-1]:
                o.pop()
                n.pop()
            short = "\n".join(o)
            if short.strip() and text.count(short) == 1:
                return short, "\n".join(n)
        return old, new

    @staticmethod
    def _positions(text: str, old: str) -> list:
        """Start index of every place `old` occurs. When it occurs more than once, matches that
        are really part of a longer token are ignored, so `* 10` does not match inside `* 100`
        (which would otherwise turn an already-fixed line into `* 1000`)."""
        if not old:
            return []
        raw, i = [], text.find(old)
        while i != -1:
            raw.append(i)
            i = text.find(old, i + len(old))
        if len(raw) < 2:
            return raw
        keep = []
        for i in raw:
            before = text[i - 1] if i else ""
            after = text[i + len(old)] if i + len(old) < len(text) else ""
            if _wordy(old[0]) and _wordy(before):
                continue
            if _wordy(old[-1]) and _wordy(after):
                continue
            keep.append(i)
        return keep or raw

    def _splice(self, p, text, old, new, positions=None):
        """Replace `old` at each of `positions` (default: its only match).
        Return (updated_text, None) or (None, error_message)."""
        positions = sorted(positions or [text.index(old)])

        def build(reindent: bool) -> str:
            out, last = [], 0
            for idx in positions:
                prefix = text[text.rfind("\n", 0, idx) + 1: idx]
                rep = new
                if reindent and prefix and not prefix.strip() and "\n" in new \
                        and not new.startswith((" ", "\t")):
                    first, *rest = new.split("\n")
                    rep = "\n".join([first] + [prefix + l if l.strip() else l for l in rest])
                
                out += [text[last:idx], rep]
                last = idx + len(old)
            out.append(text[last:])
            return "".join(out)

        literal, reindented = build(False), build(True)
        candidates = ([reindented] if reindented != literal else []) + [literal]
        err = None
        for attempt in candidates:
            if p.suffix != ".py":
                return attempt, None
            try:
                compile(attempt, str(p), "exec")
                return attempt, None
            except SyntaxError as e:
                err = (e, attempt)
        e, attempt = err
        lines = attempt.splitlines()
        bad = lines[e.lineno - 1].strip() if e.lineno and e.lineno <= len(lines) else ""
        return None, (f"ERROR: this edit would create a syntax error ({e.msg}) at:\n    {bad}\n"
                      "The file was NOT changed. Write 'new' as several lines, one statement per "
                      "line, each with its own indentation. For example:\n"
                      "    if cond:\n        return a\n    else:\n        return b")

    def _append(self, p, text, new):
        """Add `new` at the end of the file (edit_file with an empty 'old')."""
        if not new.strip():
            return None, "ERROR: 'new' is empty; there is nothing to add."
        body = text.rstrip("\n")
        updated = (body + "\n\n\n" if body else "") + new.strip("\n") + "\n"
        if p.suffix == ".py":
            try:
                compile(updated, str(p), "exec")
            except SyntaxError as e:
                return None, (f"ERROR: this addition would create a syntax error ({e.msg}, line "
                              f"{e.lineno}), so the file was NOT changed. Write complete, correctly "
                              "indented code.")
        return updated, None

    def _ambiguous_error(self, path, p, text, old, positions, limit: int = 8) -> str:
        """'old' matches several places: list them (line, enclosing function, the line itself) and
        say how to choose, instead of asking the model to rebuild a longer unique snippet."""
        lines = text.split("\n")
        tree = None
        if p.suffix == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError:
                pass
        rows = []
        for k, i in enumerate(positions[:limit], 1):
            ln = text.count("\n", 0, i) + 1
            fn = None
            if tree is not None:
                best = None
                for node in ast.walk(tree):
                    if isinstance(node, _DEFS) and node.lineno <= ln <= node.end_lineno:
                        if best is None or node.end_lineno - node.lineno < best.end_lineno - best.lineno:
                            best = node
                fn = best.name if best else None
            where = f"line {ln}" + (f", in {fn}()" if fn else "")
            rows.append(f"  {k}. {where}:  {lines[ln - 1].strip()[:90]}")
        more = f"\n  ...and {len(positions) - limit} more" if len(positions) > limit else ""
        return (f"ERROR: 'old' matches {len(positions)} places in {path}, so nothing was changed:\n"
                + "\n".join(rows) + more + "\nCall edit_file again with the same path, old and new, "
                f"plus occurrence=N to change only that one, or replace_all=true to change all "
                f"{len(positions)}.")

    def _mismatch_error(self, path, text, old, count) -> str:
        """Small files: show the whole file. Big files: show only the neighborhood of the
        closest match, so one failed edit cannot burn thousands of tokens of context."""
        lines = text.splitlines()
        if len(lines) <= SMALL_FILE_LINES:
            return (f"ERROR: 'old' matched {count} times; it must match exactly once. "
                    "'old' and 'new' should be whole lines including leading indentation.\n"
                    f"Current content of {path}. Copy 'old' exactly from here:\n{truncate(text)}")
        first = next((l.strip() for l in old.splitlines() if l.strip()), "")
        stripped = [l.strip() for l in lines]
        if count > 1:
            where = [i + 1 for i, l in enumerate(stripped) if first and first in l][:6]
            return (f"ERROR: 'old' matched {count} times in {path} (near lines {where}); it must "
                    "match exactly once. Include neighboring lines so the match is unique.")
        close = difflib.get_close_matches(first, stripped, n=1, cutoff=0.6) if first else []
        if close:
            i = stripped.index(close[0])
            lo, hi = max(0, i - 3), min(len(lines), i + 4 + old.count("\n"))
            return (f"ERROR: 'old' matched 0 times in {path}. The closest code is at lines "
                    f"{lo + 1}-{hi}; copy 'old' exactly from here:\n" + "\n".join(lines[lo:hi]))
        return (f"ERROR: 'old' matched 0 times in {path}, and nothing similar was found. Do not "
                "guess: use search_files (for example 'def name') and read_file with start/end "
                "to see the real code first.")
    
    def _changed_region(self, before: str, after: str, context: int = 3):
        a, b = before.splitlines(), after.splitlines()
        start = 0
        while start < min(len(a), len(b)) and a[start] == b[start]:
            start += 1
        end_a, end_b = len(a), len(b)
        while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
            end_a -= 1
            end_b -= 1
        lo, hi = max(0, start - context), min(len(b), end_b + context)
        body = "\n".join(f"{i}: {l}" for i, l in enumerate(b[lo:hi], lo + 1))
        return lo + 1, hi, body

    def _apply(self, p, path, text, updated, old, new, count=1):        
        key = str(p)
        self.orig.setdefault(key, _digest(text))
        self.cur.setdefault(key, self.orig[key])
        candidate = {**self.cur, key: _digest(updated)}
        wd = self._wdigest(self.orig, candidate)
        if wd in self.states:
            return self._revert_error(path)

        diff = "".join(difflib.unified_diff(text.splitlines(True), updated.splitlines(True),
                                            f"a/{path}", f"b/{path}"))
        print("\n" + diff)
        if not ask_approval(f"Apply this edit to {path}?"):
            return "REJECTED by user. Do not retry the same edit; ask what they want."
        self.backups.setdefault(key, text)
        p.write_text(updated)
        self.cur = candidate
        self.states.append(wd)
        self.attempts.setdefault(key, []).append((_snip(old), _snip(new)))
        change = self._change_summary(text, updated, max_lines=8 if count == 1 else 14)
        places = f" ({count} places)" if count > 1 else ""
        if len(updated.splitlines()) <= SMALL_FILE_LINES:
            numbered = "\n".join(f"{i}: {l}" for i, l in enumerate(updated.splitlines(), 1))
            return (f"Edited {path}{places}. Change:\n{change}\nFile contents now (no need to re-read "
                    "this file; if the failure now points at a different file, read that one):\n"
                    f"{truncate(numbered)}\nNow call run_tests.")
        lo, hi, body = self._changed_region(text, updated)
        if hi - lo > 60:                                   # many edits far apart: the change list is enough
            body = "(changed lines are listed above)"
        return (f"Edited {path}{places}. Change:\n{change}\nLines {lo}-{hi} now read:\n{body}\n"
                "The rest of the file is unchanged. Now call run_tests.")


    # mutating tools (gated by the human)
    def edit_file(self, path, old, new, occurrence=None, replace_all=False):
        p = resolve_in_workspace(self.root, path)
        if is_protected(self.root, p):
            return self._protected_error()
        if str(p) not in self.read_since_edit:
            return "ERROR: read_file this file first, then retry the edit."

        text = p.read_text()
        if old == "":
            positions = chosen = [len(text)]
            updated, err = self._append(p, text, new)
        else:
            positions = self._positions(text, old)
            if not positions:                                  # no exact match: strip prefixes / fuzzy
                old, new = self._resolve_old(text, old, new)
                positions = self._positions(text, old)
            if old == new:
                if old.strip() and old not in text:
                    msg = (f"ERROR: this code is NOT in {path} yet, so edit_file cannot add it. "
                        "Use insert_lines instead.")
                    if old.lstrip().startswith(("import ", "from ")):
                        call = {"name": "insert_lines",
                                "arguments": {"path": path, "line": 1, "content": new}}
                        msg += " Send exactly this:\n" + json.dumps(call)
                    return msg
                return ("ERROR: 'new' is the same as the current code. 'new' must be the CORRECTED "
                        "line. Work out what the line should return for the failing test's inputs.")
            if not positions:
                return (self._mismatch_error(path, text, old, 0)
                        + "\nIf you meant to ADD code that is not in the file, do not use edit_file. "
                        "Call insert_lines with path, line and content.")

            if len(positions) > 1:
                occ = _as_int(occurrence)
                if _truthy(replace_all):
                    chosen = positions
                elif occ is not None:
                    if not 1 <= occ <= len(positions):
                        return (f"ERROR: occurrence must be between 1 and {len(positions)}; "
                                "'old' matches that many places.")
                    chosen = [positions[occ - 1]]
                else:
                    return self._ambiguous_error(path, p, text, old, positions)
            else:
                chosen = positions

            updated, err = self._splice(p, text, old, new, chosen)
        if err:
            return err

        return self._apply(p, path, text, updated, old, new, len(chosen))

    def insert_lines(self, path: str, line: int, content: str) -> str:
        p = resolve_in_workspace(self.root, path)
        if is_protected(self.root, p):
            return self._protected_error()
        if str(p) not in self.read_since_edit:
            return "ERROR: read_file this file first, then retry."
        text = p.read_text()
        lines = text.splitlines(True)
        line = int(line)
        if not 1 <= line <= len(lines) + 1:
            return f"ERROR: 'line' must be between 1 and {len(lines) + 1}."
        before = "".join(lines[:line - 1])
        if before and not before.endswith("\n"):
            before += "\n"
        updated = before + content.rstrip("\n") + "\n" + "".join(lines[line - 1:])
        if p.suffix == ".py":
            try:
                compile(updated, str(p), "exec")
            except SyntaxError as e:
                return f"ERROR: this would create a syntax error ({e.msg}). File NOT changed."
        return self._apply(p, path, text, updated, "", content)
        

    def create_file(self, path: str, content: str) -> str:
        p = resolve_in_workspace(self.root, path)
        if is_protected(self.root, p):
                    return self._protected_error()
        if p.exists():
            return "ERROR: file exists. Use edit_file instead."
        print(f"\n--- new file {path} ---\n{content}")
        if not ask_approval(f"Create {path}?"):
            return "REJECTED by user."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self.created.add(str(p))
        return f"Created {path}."

    def run_tests(self, command: str = "python -m pytest -q") -> str:
        argv = shlex.split(command)
        if not command_allowed(argv):
            return "ERROR: command not on the allowlist."
        if "pytest" in argv and not any(a.startswith("--tb") for a in argv):
            argv.append("--tb=short")
        if argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        if  not self.trust_tests and not ask_approval(f"Run: {command}?"):
            return "REJECTED by user."

        env, trace_file = None, None
        if self.trace and "pytest" in argv:
            fd, trace_file = tempfile.mkstemp(suffix=".jsonl")
            os.close(fd)
            env = {**os.environ,
                   "PYTHONPATH": PLUGIN_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   "AGENT_TRACE_ROOT": str(self.root), "AGENT_TRACE_OUT": trace_file}
            argv += ["-p", "_agent_trace_plugin"]
        
        try:
            r = subprocess.run(argv, cwd=self.root, env=env, capture_output=True,
                               text=True, timeout=120)
        except subprocess.TimeoutExpired:
            if trace_file:
                Path(trace_file).unlink(missing_ok=True)
            return "ERROR: timed out after 120s."
        
        out = truncate(f"exit code {r.returncode}\n{r.stdout}\n{r.stderr}")
        if r.returncode != 0:
            if self.hint:
                out += self._frame_hint(r.stdout) or self._locate_hint(r.stdout)
            if trace_file:
                out += self._read_trace(trace_file)
        if trace_file:
            Path(trace_file).unlink(missing_ok=True)
        return out

    # dispatch 
    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            return f"ERROR: unknown tool '{name}'."
        try:
            return str(fn(**args))
        except TypeError as e:
            return f"ERROR: bad arguments: {e}"
        except Exception as e:  # tool errors go back to the model, not crash the loop
            return f"ERROR: {type(e).__name__}: {e}"


def _tool(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": list(required)}}}

S = {"type": "string"}
SCHEMAS = [
    _tool("list_files", "List files in the project.", {"path": S}),
    _tool("read_file", "Read a file with line numbers (max 120 lines per call; use start/end for more).",
          {"path": S, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["path"]),
    _tool("search_files", "Regex search across project files.",
          {"pattern": S, "path": S}, ["pattern"]),
    _tool("edit_file", "CHANGE code that is already in a file. 'old' must be copied from the "
          "file. To add new code, use insert_lines instead. If 'old' appears in several "
          "places, pass occurrence=N or replace_all=true. User approves.",
          {"path": S, "old": S, "new": S, "occurrence": {"type": "integer"},
           "replace_all": {"type": "boolean"}}, ["path", "old", "new"]),
    _tool("insert_lines", "ADD code that is not in the file yet (an import, function or "
          "statement) before the given line number. Replaces nothing. 'content' must include "
          "its own indentation. User approves.",
          {"path": S, "line": {"type": "integer"}, "content": S}, 
          ["path", "line", "content"]),
    _tool("create_file", "Create a new file. User approves.",
          {"path": S, "content": S}, ["path", "content"]),
    _tool("run_tests", "Run the test suite (pytest/unittest/npm test only). User approves.",
          {"command": S}),
    _tool("list_symbols", "List function and class definitions (name and line number) in a file or "
          "the whole project. Use match to filter by name.", {"path": S, "match": S}),
    _tool("get_function", "Show the source of one function or class by name, with line numbers.",
          {"name": S, "path": S}, ["name"]),
    _tool("find_references", "Find every place a function, class or variable name is used.",
          {"name": S}, ["name"]),
    _tool("report_blocked", "Give up and report that you are stuck. Use it only after two different "
          "hypotheses failed. Say what you checked and what you would need.", {"reason": S}, ["reason"]),
]

TOOL_NAMES = {s["function"]["name"] for s in SCHEMAS}
NAV_TOOLS = {"list_symbols", "get_function", "find_references"}
ESCAPE_TOOLS = {"report_blocked"}
BASE_TOOLS = TOOL_NAMES - NAV_TOOLS - ESCAPE_TOOLS