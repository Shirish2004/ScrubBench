from functools import lru_cache

import yaml

from scrubbench import paths
from scrubbench.core.schema import TaskSpec


@lru_cache(maxsize=1)
def _load():
    specs = {}
    for f in sorted(paths.SPECS.glob("*.yaml")):
        for raw in yaml.safe_load(f.read_text())["tasks"]:
            s = TaskSpec(**raw)
            if s.id in specs:
                raise ValueError(f"duplicate task id {s.id} in {f.name}")
            specs[s.id] = s
    return specs


def all_tasks():
    return list(_load().values())


def get(task_id):
    t = _load()
    key = task_id.upper()
    if key in t:
        return t[key]
    for s in t.values():
        if task_id.lower() in (s.slug, s.name):
            return s
    raise KeyError(f"unknown task {task_id}; known: {', '.join(t)}")


def ready():
    return [s for s in all_tasks() if s.status == "ready"]
