"""Yield audit: run the scripted oracle of each task on fresh seeds through the dev runner and summarise why attempts fail.

    python scripts/yield_audit.py --tasks ready --episodes 50 --seeds-start 5000      # all ready tasks
    python scripts/yield_audit.py --tasks H-05 H-14 --episodes 20 --seeds-start 0     # tuning seeds
    python scripts/yield_audit.py --summary-only                                      # rewrite the summary

Needs a running dev runner (bash scripts/isaac.sh scripts/dev_runner.py --gui). Attempts are not recorded (no media):
the audit measures the oracle and the success predicates; the quality filter applies during real collection.
Per-attempt results go to $SCRUBBENCH_DATA/yield/<task>.json and rejects.jsonl; the summary to
analysis/yield/<date>/summary.md.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = str(REPO / ".pixi/envs/default/bin/python")

from scrubbench import paths  # noqa: E402
from scrubbench.core import registry  # noqa: E402
from scrubbench.yield_stats import seed_split  # noqa: E402

# fix list ordering: rough ease of fixing each cause (higher = easier)
EASE = {"RECEIVER_TIMING": 3, "SSM_DEADLOCK": 3, "TIMEOUT": 2, "PREDICATE_FAIL": 2, "GRASP_MISS": 2, "GRASP_SLIP": 1,
        "DROP": 1, "PLAN_FAIL": 2, "PREMATURE_RELEASE": 2, "WRONG_INSTRUMENT": 3, "STERILE_BREACH": 2,
        "PERSON_CONTACT": 1, "SIM_UNSTABLE": 1, "OTHER": 1}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_task(tid, seeds, difficulty, per_seed_timeout):
    cmd = [PY, "scripts/dev_job.py", tid, "--no-record", "--difficulty", difficulty, "--seeds", *map(str, seeds),
           "--timeout", str(per_seed_timeout * len(seeds))]
    t0 = time.time()
    try:
        out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=per_seed_timeout * len(seeds) + 120)
        txt = out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        txt = "timed out"
    log(tid, f"{len(seeds)} seeds in {time.time() - t0:.0f} s:", txt.strip().splitlines()[-1] if txt.strip() else "")
    return txt


def summary(tasks, out_dir, split):
    root = paths.data_root()
    rows, fixes = [], []
    for t in tasks:
        f = root / "yield" / f"{t.id}.json"
        if not f.exists():
            continue
        sp = json.loads(f.read_text())["splits"].get(split)
        if not sp or not sp["attempts"]:
            continue
        causes = Counter(sp["causes"])
        lost = sp["attempts"] - sp["accepted"]
        tgt = t.target_yield or 0
        rows.append((t, sp, causes, tgt))
        for c, n in causes.items():
            fixes.append((n * EASE.get(c.split(":")[0], 1), t.id, c, n))
    rows.sort(key=lambda r: (r[1]["sim_yield"] or 0) - r[3])
    md = [f"# Yield audit, {time.strftime('%Y-%m-%d')} ({split} seeds)", "",
          "Yield = accepted / simulated attempts of the scripted oracle on fresh seeds, without recording (so the "
          "quality filter is not applied here). Targets are goals, not results.", "",
          "| task | level | status | attempts | accepted | yield | target | meets | attempts/accepted | wall s/attempt | top causes |",
          "|---|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for t, sp, causes, tgt in rows:
        y = sp["sim_yield"] or 0
        md.append(f"| {t.id} | {t.level} | {t.status} | {sp['attempts']} | {sp['accepted']} | {y:.0%} | {tgt:.0%} | "
                  f"{'yes' if y >= tgt else 'no'} | {sp['attempts_per_accepted'] or '-'} | "
                  f"{sp['wall_s'] / sp['attempts']:.0f} | "
                  + ", ".join(f"{c} {n}" for c, n in causes.most_common(5)) + " |")
    md += ["", "## Ranked fix list (episodes lost x ease of fix)", "", "| rank | task | cause | lost | score |",
           "|---:|---|---|---:|---:|"]
    for k, (score, tid, c, n) in enumerate(sorted(fixes, reverse=True)[:25]):
        md.append(f"| {k + 1} | {tid} | {c} | {n} | {score} |")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    log("wrote", out_dir / "summary.md")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["ready"], help="task ids, or 'ready' / 'runnable'")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seeds-start", type=int, default=5000)
    ap.add_argument("--chunk", type=int, default=10, help="seeds per dev-runner job")
    ap.add_argument("--difficulty", default="standard")
    ap.add_argument("--per-seed-timeout", type=int, default=600)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip seeds already in data/yield for this split")
    a = ap.parse_args()
    if a.tasks in (["ready"], ["runnable"]):
        tasks = [t for t in (registry.ready() if a.tasks == ["ready"] else registry.runnable()) if not t.i4h]
    else:
        tasks = [registry.get(x) for x in a.tasks]
    split = seed_split(a.seeds_start)
    out_dir = REPO / "analysis" / "yield" / time.strftime("%Y-%m-%d")
    if not a.summary_only:
        for t in tasks:
            seeds = list(range(a.seeds_start, a.seeds_start + a.episodes))
            if a.resume:
                f = paths.data_root() / "yield" / f"{t.id}.json"
                done = {s for s, *_ in json.loads(f.read_text())["splits"].get(split, {}).get("seeds", [])} if f.exists() else set()
                seeds = [s for s in seeds if s not in done]
            for k in range(0, len(seeds), a.chunk):
                run_task(t.id, seeds[k:k + a.chunk], a.difficulty, a.per_seed_timeout)
            summary(tasks, out_dir, split)
    print(summary(tasks, out_dir, split))


if __name__ == "__main__":
    main()
