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
            for key in [s.id, *s.aliases]:
                if key in specs or key in _aliases(specs):
                    raise ValueError(f"duplicate task id {key} in {f.name}")
            specs[s.id] = s
    return specs


def _aliases(specs):
    return {a: s for s in specs.values() for a in s.aliases}


def all_tasks():
    return list(_load().values())


def get(task_id):
    t = _load()
    key = task_id.upper()
    if key in t:
        return t[key]
    if key in _aliases(t):
        return _aliases(t)[key]
    for s in t.values():
        if task_id.lower() in (s.slug, s.name):
            return s
    raise KeyError(f"unknown task {task_id}; known: {', '.join(t)}")


def ready():
    """Benchmark tasks: the oracle meets its yield target."""
    return [s for s in all_tasks() if s.status == "ready"]


def runnable():
    """Tasks the collector can run: ready and ready-low-yield."""
    return [s for s in all_tasks() if s.runnable]
