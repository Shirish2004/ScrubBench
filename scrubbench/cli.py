import argparse
import json
import os
import subprocess
import sys
from collections import Counter

from scrubbench import __version__, paths


def cmd_tasks(a):
    from scrubbench.core import registry

    if a.detail:
        return print(task_detail(registry.get(a.detail)))
    tasks = registry.ready() if a.ready else registry.all_tasks()
    if a.robot:
        tasks = [t for t in tasks if t.robot_status(a.robot)[0] != "unsupported"]
    for t in tasks:
        if a.track and t.track != a.track:
            continue
        from scrubbench.catalogue import MARK

        print(f"{MARK[t.status]} {t.id:5s} {t.level:3s} {t.name:38s} {t.oracle or '-':20s} {t.summary}")
    print(f"\n{sum(t.status == 'ready' for t in tasks)} ready / {len(tasks)} listed")


def task_detail(t):
    from scrubbench.catalogue import task_detail as detail

    return detail(t)


def cmd_new(a):
    import re

    from scrubbench import paths as P

    tpl = (P.ROOT / "templates" / f"{a.kind}.yaml").read_text()
    if a.kind == "robot":
        out = P.PACKAGE / "embodiments" / "configs" / f"{a.name}.yaml"
        text = tpl.replace("__NAME__", a.name)
    elif a.kind == "scene":
        out = P.PACKAGE / "scenes" / "layouts" / f"{a.name}.yaml"
        text = tpl.replace("__NAME__", a.name).replace("embodiment: piper", f"embodiment: {a.robot}")
    else:
        from scrubbench.core.schema import TRACKS

        tid = a.name.upper()
        name = a.task_name or tid.replace("-", "").lower()
        entry = tpl.split("tasks:\n", 1)[1].replace("__ID__", tid).replace("__NAME__", name)
        entry = re.sub(r"track: A ", f"track: {a.track} ", entry)
        out = next(iter(sorted(P.SPECS.glob(f"track_{a.track.lower()}_*.yaml"))), P.SPECS / f"track_{a.track.lower()}_{TRACKS[a.track]}.yaml")
        if out.exists() and re.search(rf"- id: {re.escape(tid)}\b", out.read_text()):
            raise SystemExit(f"{tid} already exists in {out.name}")
        text = (out.read_text().rstrip() + "\n\n" if out.exists() else "tasks:\n") + entry
        out.write_text(text)
        print(f"added {tid} to {out}\nnext: edit it, then `scrubbench check task {tid}`")
        return
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (use --force)")
    out.write_text(text)
    print(f"wrote {out}\nnext: edit it, then `scrubbench check {a.kind} {a.name}`")


def cmd_check(a):
    from scrubbench.core import checks

    fn = {"robot": checks.check_robot, "scene": checks.check_scene, "task": checks.check_task}[a.kind]
    errors, todo = fn(a.name)
    for e in errors:
        print(f"  error  {e}")
    for t in todo:
        print(f"  todo   {t}")
    print(f"{a.kind} {a.name}: {len(errors)} errors, {len(todo)} things still to do" if errors or todo else f"{a.kind} {a.name}: ok")
    sys.exit(1 if errors else 0)


def cmd_docs(a):
    from scrubbench import catalogue

    print(f"wrote {catalogue.write()}")


def cmd_convert_urdf(a, rest):
    sys.exit(_isaac("convert_urdf.py", rest))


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
    s.add_argument("--robot", help="only tasks this robot can attempt")
    s.add_argument("--detail", metavar="ID", help="full description, sub-tasks and per-robot status of one task")
    s = sub.add_parser("new", help="start a robot, scene or task from templates/")
    s.add_argument("kind", choices=["robot", "scene", "task"])
    s.add_argument("name", help="robot or scene name, or a task id such as H-11")
    s.add_argument("--robot", default="piper", help="scene: embodiment to use")
    s.add_argument("--track", default="A", help="task: track letter")
    s.add_argument("--task-name", help="task: snake_case name")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("check", help="validate a robot, scene or task and list what it still needs")
    s.add_argument("kind", choices=["robot", "scene", "task"])
    s.add_argument("name")
    sub.add_parser("docs", help="write docs/tasks.md from the task specs")
    sub.add_parser("convert-urdf", help="URDF -> USD with the Isaac Sim importer (flags pass through)", add_help=False)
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
    if a.cmd == "convert-urdf":
        return cmd_convert_urdf(a, rest)
    if rest:
        p.error(f"unrecognised arguments: {' '.join(rest)}")
    if a.cmd == "export" and a.mode is None:
        a.mode = ["scripted", "teleop"]
    {"tasks": cmd_tasks, "datasets": cmd_datasets, "export": cmd_export, "build-stage": cmd_build_stage,
     "replay": cmd_replay, "new": cmd_new, "check": cmd_check, "docs": cmd_docs}[a.cmd](a)


if __name__ == "__main__":
    main()
