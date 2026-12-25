"""Interactive coding agent.

    python3 main.py --workspace path/to/project

Ask for a bug fix in plain words. Every edit is shown as a diff and needs your y/N.
Commands: /diff  /undo  /new  /help  /quit
"""
import argparse
import sys
from pathlib import Path

from agent.loop import Agent
from agent.model import ModelError

HELP = """/diff   show everything changed this session
/undo   restore the files this session changed and remove the files it created
/new    start a fresh conversation (your files are left as they are)
/help   this text
/quit   exit (Ctrl-D works too)"""


def repl(agent, read=input, write=print):
    """The read-eval loop, with input and output injected so it can be tested."""
    while True:
        try:
            line = read("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return
        if line == "/help":
            write(HELP)
        elif line == "/diff":
            write(agent.tools.session_diff() or "(no changes this session)")
        elif line == "/undo":
            undone = agent.tools.undo_session()
            if undone:
                agent.after_undo()
                write("\n".join(undone))
            else:
                write("(nothing to undo)")
        elif line == "/new":
            agent.reset()
            write("(new conversation)")
        else:
            n = len(agent.messages)
            try:
                answer = agent.run(line)
            except KeyboardInterrupt:
                agent.rollback(n)             # drop the half-finished request from the history
                write("\n(interrupted; that request was dropped)")
                continue
            except ModelError as e:
                agent.rollback(n)
                write(str(e))
                continue
            write("\n" + answer)
            changes = agent.tools.session_changes()
            if changes:
                write("changed this session: " + ", ".join(f"{p} ({s})" for p, s in changes)
                      + "   (/diff to see, /undo to revert)")


def main():
    ap = argparse.ArgumentParser(description="Local coding agent")
    ap.add_argument("--workspace", default="sandbox", help="the project directory the agent may touch")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--nav", action="store_true", help="enable get_function / find_references / list_symbols")
    ap.add_argument("--map", action="store_true", help="give the agent a map of the project's files")
    ap.add_argument("--trace", action="store_true", help="show the agent which functions ran in a failing test")
    ap.add_argument("--escape", action="store_true", help="let the agent say it is stuck")
    ap.add_argument("--confirm-tests", action="store_true", help="ask before every test run")
    ap.add_argument("--no-stop", action="store_true", help="don't end a request when the tests first pass")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    if not Path(a.workspace).is_dir():
        sys.exit(f"Workspace {a.workspace!r} is not a directory.")
    agent = Agent(a.model, a.workspace, verbose=a.verbose, nav=a.nav, repo_map=a.map, trace=a.trace,
                  escape=a.escape, trust_tests=not a.confirm_tests, stop_on_pass=not a.no_stop)
    print(f"mini-agent | model={a.model} | workspace={agent.tools.root}")
    print("Describe what to fix. /help for commands.")
    repl(agent)


if __name__ == "__main__":
    main()