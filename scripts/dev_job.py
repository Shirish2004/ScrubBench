import argparse
import json
import time
import uuid

from scrubbench import paths

p = argparse.ArgumentParser(description="Submit an episode job to a running dev runner and wait for the result")
p.add_argument("task")
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--no-record", action="store_true")
p.add_argument("--rebuild", action="store_true")
p.add_argument("--realtime", action="store_true")
p.add_argument("--timeout", type=float, default=1800)
p.add_argument("--annotators", default="", help="depth,instance,bbox2d,skeleton or 'all'")
p.add_argument("--cameras", default="", help="cameras to record, e.g. scene,wrist,overview,ceiling (default: the runner's)")
p.add_argument("--dr", action="store_true", help="domain randomisation: lights, fixed-camera jitter, material tints")
p.add_argument("--dr-strength", type=float, default=1.0)
p.add_argument("--difficulty", default="standard", choices=["easy", "standard", "hard"])
p.add_argument("--retries", type=int, default=0, help="re-run a rejected seed up to N times (slower moves)")
p.add_argument("--keep-failures", action="store_true", help="save rejected attempts to failures/ (never raw/)")
p.add_argument("--no-yield-stats", action="store_true", help="do not count these attempts in data/yield")
p.add_argument("--queue", default="", help="queue of the runner to use (dev_runner.py --queue)")
p.add_argument("--cprofile", action="store_true", help="profile the job (build/dev/profile.txt)")
p.add_argument("--debug-frames", type=int, default=0, metavar="N",
               help="save a camera frame every N steps (and a contact sheet) to build/debug/<date>/")
a = p.parse_args()
name = f"{time.strftime('%H%M%S')}_{a.task}_{uuid.uuid4().hex[:6]}.json"
jobs = paths.build_dir() / "dev" / ("jobs" if not a.queue else f"jobs_{a.queue}")
jobs.mkdir(parents=True, exist_ok=True)
(jobs / name).write_text(json.dumps({"task": a.task, "seeds": a.seeds, "record": not a.no_record,
                                     "rebuild": a.rebuild, "realtime": a.realtime,
                                     "annotators": [x for x in a.annotators.split(",") if x],
                                     "dr": {"strength": a.dr_strength} if a.dr else None,
                                     "cameras": [c for c in a.cameras.split(",") if c],
                                     "difficulty": a.difficulty, "retries": a.retries, "keep_failures": a.keep_failures,
                                     "yield_stats": not a.no_yield_stats, "debug_every": a.debug_frames,
                                     "cprofile": a.cprofile}))
res = paths.build_dir() / "dev" / "results" / name
t0 = time.time()
while not res.exists():
    if time.time() - t0 > a.timeout:
        raise SystemExit("timed out waiting for the dev runner")
    time.sleep(1.0)
r = json.loads(res.read_text())
if "exception" in r:
    print(r["traceback"])
    raise SystemExit(1)
for e in r["episodes"]:
    print(f"{a.task} seed {e['seed']}: {'✓' if e['ok'] else '✗'} {e.get('cause') or ''} {e['checks']} {e['error'] or ''} "
          f"{e['steps']} steps {e.get('wall_s', '')} s  {e['path']}")
print(f"{sum(e['ok'] for e in r['episodes'])}/{len(r['episodes'])} in {r['seconds']} s")
