"""Record one accepted episode of every task and keep its videos together for viewing.

    python scripts/showcase.py                       # every runnable simulated task
    python scripts/showcase.py --tasks H-15 M-14     # some tasks
    python scripts/showcase.py --redo H-01           # record again even if a video exists

Runs through the dev runner (scripts/dev_job.py, so a GUI runner shows it live), drawing tuning seeds from
--seed0 until one attempt is accepted (success predicate, safety rules, quality filter). The accepted episode stays
in raw/; its camera videos are copied to $SCRUBBENCH_DATA/videos/<id>_<name>_<camera>.mp4 and listed in
videos/index.md. Progress: build/showcase.log.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = str(REPO / ".pixi/envs/default/bin/python")

from scrubbench import paths  # noqa: E402
from scrubbench.core import registry  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def attempt(tid, seed, timeout, queue, debug):
    cmd = [PY, "scripts/dev_job.py", tid, "--seeds", str(seed), "--timeout", str(timeout), "--retries", "1"]
    cmd += ["--queue", queue] if queue else []
    cmd += ["--debug-frames", str(debug)] if debug else []
    try:
        out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout + 300).stdout
    except subprocess.TimeoutExpired:
        return False, None, "timeout"
    line = next((x for x in out.splitlines() if f"seed {seed}:" in x), out.strip().splitlines()[-1] if out.strip() else "")
    ok = "✓" in line
    ep = None
    for tok in line.split():
        if "/raw/" in tok:
            ep = tok
    return ok, ep, line[:240]


def index(vdir):
    rows = ["# One accepted episode per task", "", "| task | name | episode | videos |", "|---|---|---|---|"]
    book = json.loads((vdir / "showcase.json").read_text())
    for tid in sorted(book, key=lambda x: (x[0], x)):
        r = book[tid]
        if r.get("episode"):
            rows.append(f"| {tid} | {r['name']} | `{r['episode']}` | " + ", ".join(f"[{Path(v).stem.split('_')[-1]}]({Path(v).name})"
                                                                         for v in r["videos"]) + " |")
    (vdir / "index.md").write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-seeds", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--queue", default="")
    ap.add_argument("--debug-frames", type=int, default=0)
    a = ap.parse_args()
    vdir = paths.data_root() / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    bookf = vdir / "showcase.json"
    def read():
        return json.loads(bookf.read_text()) if bookf.exists() else {}

    def save(tid, rec):
        # read-modify-write per task: several showcase processes (one per runner queue) share the file
        b = read()
        b[tid] = rec
        tmp = bookf.with_suffix(".tmp")
        tmp.write_text(json.dumps(b, indent=1))
        tmp.replace(bookf)

    tasks = [registry.get(t) for t in a.tasks] if a.tasks else [t for t in registry.runnable() if not t.i4h]
    for t in tasks:
        book = read()
        if book.get(t.id, {}).get("episode") and t.id not in a.redo:
            continue
        if t.id in a.redo:
            book.pop(t.id, None)
        rec = book.setdefault(t.id, {"name": t.name, "tried": []})
        for k in range(a.max_seeds):
            seed = a.seed0 + k
            if any(s == seed for s, *_ in rec["tried"]) and t.id not in a.redo:
                continue
            ok, ep, line = attempt(t.id, seed, a.timeout, a.queue, a.debug_frames)
            rec["tried"].append([seed, ok, line])
            log(t.id, f"seed {seed}", "✓" if ok else "✗", line)
            if ok and ep and Path(ep).exists():
                rec["episode"], rec["videos"] = ep, []
                for mp4 in sorted(Path(ep).glob("*.mp4")):
                    dst = vdir / f"{t.id}_{t.name}_{mp4.stem}.mp4"
                    shutil.copyfile(mp4, dst)
                    rec["videos"].append(str(dst))
                break
            save(t.id, rec)
        save(t.id, rec)
        index(vdir)
        log(t.id, "video" if rec.get("episode") else "NO accepted episode", rec.get("episode", ""))
    log("done", {k: bool(v.get("episode")) for k, v in read().items()})


if __name__ == "__main__":
    main()
