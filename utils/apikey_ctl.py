#!/usr/bin/env python3
"""Stop / resume work on one API key from <repo>/api_keys.json (names: kilian, manuel, peer, ...).

  python3 utils/apikey_ctl.py status          # which keys are paused, which processes use which key
  python3 utils/apikey_ctl.py stop manuel     # pause the key and stop everything running on it now
  python3 utils/apikey_ctl.py resume manuel   # allow queues to use the key again

stop = writes the pause flag <repo>/.key_pause/<name> (queues check it before each run and
never start new work on a paused key) and terminates every process that runs with that key in its
environment (SWISSAI_RESEARCH_API_KEY), together with the bash subshells of the queue lane that
started them, so the lane does not continue with its next run. The queue's top-level process is
left alone: it keeps the other keys' lanes running. Interrupted runs are redone (or handed to
another key) the next time a queue is started. Keys are compared in memory, never printed.

With the job queue (utils/jobq.py): the killed worker is restarted by systemd, sees the pause flag
and waits without API calls; its interrupted jobs go back to pending and the other keys' workers
pick them up. `resume` lets the worker continue on its own.
"""
import json
import os
import signal
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
KEYS_FILE = f"{ROOT}/api_keys.json"
PAUSE_DIR = f"{ROOT}/.key_pause"
VAR = b"SWISSAI_RESEARCH_API_KEY="


def keys():
    return json.load(open(KEYS_FILE))


def paused(name):
    return os.path.exists(f"{PAUSE_DIR}/{name}")


def proc_key(pid):
    try:
        env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
    except OSError:
        return None
    for item in env:
        if item.startswith(VAR):
            return item[len(VAR):].decode(errors="replace").strip().strip('"')
    return None


def ppid(pid):
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return 0


def comm(pid):
    try:
        return open(f"/proc/{pid}/comm").read().strip()
    except OSError:
        return ""


def cmdline(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:120]
    except OSError:
        return ""


def pids_by_key():
    by = {}
    names = {v: k for k, v in keys().items()}
    me = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        k = proc_key(int(d))
        if k in names:
            by.setdefault(names[k], []).append(int(d))
    return by


def lane_shells(pid):
    """bash ancestors of pid below the queue's top-level process (whose parent is not bash)."""
    out, p = [], ppid(pid)
    while p > 1 and comm(p) == "bash" and comm(ppid(p)) == "bash":
        out.append(p)
        p = ppid(p)
    return out


def status():
    by = pids_by_key()
    for name in keys():
        procs = [p for p in by.get(name, []) if comm(p) != "bash" and comm(ppid(p)) not in ("python", "python3")]
        print(f"{name:10s} {'PAUSED' if paused(name) else 'active':7s} {len(procs)} process(es)")
        for p in procs:
            print(f"           {p}: {cmdline(p)}")


def stop(name):
    if name not in keys():
        sys.exit(f"unknown key name {name!r}; known: {', '.join(keys())}")
    os.makedirs(PAUSE_DIR, exist_ok=True)
    open(f"{PAUSE_DIR}/{name}", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    targets = set()
    for p in pids_by_key().get(name, []):
        targets.add(p)
        targets.update(lane_shells(p))
    # shells first, so they cannot start the next run when their child dies
    order = sorted(targets, key=lambda p: comm(p) != "bash")
    for p in order:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(10)
    for p in order:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    print(f"{name}: paused, {len(targets)} process(es) stopped")


def resume(name):
    try:
        os.remove(f"{PAUSE_DIR}/{name}")
    except FileNotFoundError:
        pass
    print(f"{name}: active again (jobq workers continue on their own; lane queues use it from their next start)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        status()
    elif cmd in ("stop", "resume") and len(sys.argv) == 3:
        (stop if cmd == "stop" else resume)(sys.argv[2])
    else:
        sys.exit(__doc__)
