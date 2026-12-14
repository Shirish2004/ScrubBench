import argparse
import json
import os
import subprocess
import sys
from collections import Counter

from scrubbench import __version__, paths


def cmd_tasks(a):
    from scrubbench.core import registry

    tasks = registry.ready() if a.ready else registry.all_tasks()
    for t in tasks:
        if a.track and t.track != a.track:
            continue
        mark = "●" if t.status == "ready" else "○"
        print(f"{mark} {t.id:5s} {t.level:3s} {t.name:38s} {t.oracle or '-':20s} {t.summary}")
    print(f"\n{sum(t.status == 'ready' for t in tasks)} ready / {len(tasks)} listed")


def cmd_datasets(a):
    from scrubbench.data.lerobot_export import find_episodes

    raw = paths.data_root() / "raw"
    if not raw.exists():
        print(f"no episodes yet under {raw}")
        return
    eps = find_episodes(raw, only_success=False)
    by = Counter((m["task_id"], m["mode"], m["success"]) for _, m in eps)
    frames = Counter()
    for _, m in eps:
        frames[(m["task_id"], m["mode"])] += m["num_frames"]
    print(f"{'task':6s} {'mode':9s} {'success':>8s} {'failure':>8s} {'frames':>8s}")
    for tid, mode in sorted({(t, md) for t, md, _ in by}):
        print(f"{tid:6s} {mode:9s} {by[(tid, mode, True)]:8d} {by[(tid, mode, False)]:8d} {frames[(tid, mode)]:8d}")
    print(f"\n{len(eps)} episodes under {raw}")


def cmd_export(a):
    from scrubbench.data.lerobot_export import export

    out = a.out or str(paths.data_root() / "lerobot" / a.repo_id.replace("/", "__"))
    export(paths.data_root() / "raw", out, a.repo_id, tasks=a.task or None, modes=tuple(a.mode),
           cameras=a.camera or None, privileged=a.privileged, only_success=not a.include_failures,
           overwrite=a.overwrite)


def cmd_build_stage(a):
    from scrubbench.scenes.stage_builder import build

    out = paths.build_dir() / "stages" / f"{a.layout}__{a.station}{'' if not a.bare else '_bare'}.usda"
    print(build(a.layout, out, with_room=not a.bare, station=a.station))


def _isaac(script, rest):
    launcher = paths.ROOT / "scripts" / "isaac.sh"
    return subprocess.call(["bash", str(launcher), str(paths.ROOT / "scripts" / script), *rest])


def cmd_collect(a, rest):
    sys.exit(_isaac("collect.py", rest))


def cmd_replay(a):
    from scrubbench.data.video import read_frames

    import cv2

    ep = a.episode
    meta = json.loads(open(os.path.join(ep, "meta.json")).read())
    cams = [c for c in meta["video_frames"]]
    streams = [read_frames(os.path.join(ep, f"{c}.mp4")) for c in cams]
    print(f"{meta['task_id']} \"{meta['instruction']}\" success={meta['success']} frames={meta['num_frames']}")
    for frames in zip(*streams):
        tile = cv2.hconcat([cv2.resize(f, (480, 270)) for f in frames])
        cv2.imshow("scrubbench replay", cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(int(1000 / meta["fps"])) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(prog="scrubbench", description="ScrubBench: scrub-nurse robot benchmark on Isaac Sim")
    p.add_argument("--version", action="version", version=f"scrubbench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("tasks", help="list tasks")
    s.add_argument("--ready", action="store_true")
    s.add_argument("--track")
    s = sub.add_parser("datasets", help="count recorded episodes")
    s = sub.add_parser("export", help="export raw episodes to a LeRobot v3.0 dataset")
    s.add_argument("--repo-id", default="scrubbench/scrubbench_v0")
    s.add_argument("--out")
    s.add_argument("--task", action="append")
    s.add_argument("--mode", action="append", default=None)
    s.add_argument("--camera", action="append")
    s.add_argument("--privileged", action="store_true", help="include simulator ground truth (evaluation only)")
    s.add_argument("--include-failures", action="store_true")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("build-stage", help="write the USD stage for a layout and station")
    s.add_argument("--layout", default="theatre_piper")
    s.add_argument("--station", default="mayo_tray")
    s.add_argument("--bare", action="store_true")
    sub.add_parser("collect", help="run scripts/collect.py inside Isaac Sim (all flags pass through)", add_help=False)
    s = sub.add_parser("replay", help="play back a recorded episode")
    s.add_argument("episode")
    a, rest = p.parse_known_args(argv)
    if a.cmd == "collect":
        return cmd_collect(a, rest)
    if rest:
        p.error(f"unrecognised arguments: {' '.join(rest)}")
    if a.cmd == "export" and a.mode is None:
        a.mode = ["scripted", "teleop"]
    {"tasks": cmd_tasks, "datasets": cmd_datasets, "export": cmd_export, "build-stage": cmd_build_stage,
     "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
