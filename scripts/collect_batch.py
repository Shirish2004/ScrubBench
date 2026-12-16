"""Collect N successful episodes of every ready task and export them as LeRobot datasets (one per task).

Simulated tasks run through the GUI dev runner (scripts/dev_job.py); i4h tasks through scripts/i4h_episode.py.
Only the episodes recorded by this batch are exported; the output folder holds LeRobot data only.

    python scripts/collect_batch.py --out /path/lerobot_v1 --n 10 [--tasks H-01 T-02 ...] [--export-only]
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = str(REPO / ".pixi/envs/default/bin/python")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_sim(tid, seed, rebuild, timeout):
    cmd = [PY, "scripts/dev_job.py", tid, "--seeds", str(seed), "--timeout", str(timeout)] + (["--rebuild"] if rebuild else [])
    try:
        out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout + 120).stdout
    except subprocess.TimeoutExpired:
        return False, None
    line = next((l for l in out.splitlines() if f"seed {seed}:" in l), "")
    m = re.search(r"(/\S+/ep\d+\S*)", line)
    return "✓" in line, (m.group(1).rstrip("/") if m else None)


def run_i4h(slug, tid, seed, timeout):
    root = None
    try:
        subprocess.run([PY, "scripts/i4h_episode.py", tid, "--seed", str(seed), "--episodes", "1", "--timeout", str(timeout)],
                       cwd=REPO, capture_output=True, text=True, timeout=timeout + 300)
    except subprocess.TimeoutExpired:
        return False, None
    from scrubbench.paths import data_root
    root = Path(data_root()) / "raw" / slug / "i4h"
    eps = sorted(root.glob("ep*"), key=lambda p: p.stat().st_mtime) if root.exists() else []
    if not eps or eps[-1].stat().st_mtime < time.time() - timeout - 400:
        return False, None
    meta = json.loads((eps[-1] / "meta.json").read_text())
    ok = meta.get("success") is True or (meta.get("success") is None and meta.get("num_frames", 0) > 0)
    return ok, str(eps[-1])


def export_task(slug, eps, out, scored):
    from scrubbench.data.lerobot_export import export

    stage = out / ".stage" / slug
    for e in eps:
        e = Path(e)
        link = stage / slug / e.parent.name / e.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(e)
    modes = tuple(sorted({Path(e).parent.name for e in eps}))
    export(stage, out / slug, f"scrubbench/{slug}", modes=modes, only_success=scored, overwrite=True)


def main():
    from scrubbench.core import registry

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-attempts", type=int, default=30)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    book = out / ".stage" / "collected.json"
    book.parent.mkdir(parents=True, exist_ok=True)
    got = json.loads(book.read_text()) if book.exists() else {}
    tasks = [t for t in registry.runnable() if not a.tasks or t.id in a.tasks]
    rebuild = True
    for t in tasks:
        rec = got.setdefault(t.id, {"slug": t.slug, "ok": [], "tried": []})
        i4h = t.id.startswith("I-")
        seed = a.seed0 + len(rec["tried"])
        while not a.export_only and len(rec["ok"]) < a.n and len(rec["tried"]) < a.max_attempts:
            ok, ep = run_i4h(t.slug, t.id, seed, a.timeout) if i4h else run_sim(t.id, seed, rebuild, a.timeout)
            rebuild = False
            rec["tried"].append([seed, ok, ep])
            if ok and ep:
                rec["ok"].append(ep)
            log(t.id, f"seed {seed}", "✓" if ok else "✗", f"{len(rec['ok'])}/{a.n}", ep or "")
            book.write_text(json.dumps(got, indent=1))
            seed += 1
        if rec["ok"]:
            scored = not any(json.loads((Path(e) / "meta.json").read_text()).get("success") is None for e in rec["ok"])
            try:
                export_task(t.slug, rec["ok"][: a.n], out, scored)
                log(t.id, "exported", len(rec["ok"][: a.n]), "episodes →", out / t.slug)
            except BaseException as ex:          # noqa: BLE001 - keep the batch going
                log(t.id, "export failed:", repr(ex)[:300])
        else:
            log(t.id, "no successful episode")
    log("done", {k: f"{len(v['ok'])}/{len(v['tried'])}" for k, v in got.items()})


if __name__ == "__main__":
    main()
