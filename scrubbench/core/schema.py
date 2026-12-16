from dataclasses import asdict, dataclass, field

LEVELS = ("L1", "L2", "L3")
TRACKS = {"A": "instrument_handover", "B": "or_mobile_manipulation", "C": "benchtop_assistance",
          "D": "humanoid_whole_body", "E": "extra", "F": "sensing_and_imaging",
          "I": "i4h_workflows"}
# ready: the scripted oracle meets yield_target on 100 audit seeds (or, until the yield audit has run, it did
# before suite v2); ready-low-yield: runs, but below target, not advertised as a benchmark task; build: being
# implemented; planned: specified only. legacy (robots only): kept with its episodes, not extended.
ROBOT_STATUSES = ("ready", "ready-low-yield", "build", "planned", "legacy", "unsupported")
STATUSES = ("ready", "ready-low-yield", "build", "planned")
RUNNABLE = ("ready", "ready-low-yield")
DIFFICULTIES = ("easy", "standard", "hard")
# fixed-arm defaults (tracks A and C); mobile and humanoid tasks set yield_target explicitly
DEFAULT_YIELD = {"L1": 0.95, "L2": 0.90, "L3": 0.80}


@dataclass
class Limits:
    max_steps: int = 900
    control_hz: int = 20


@dataclass
class TaskSpec:
    id: str
    name: str
    track: str
    level: str
    scene: str
    summary: str
    embodiments: list
    instruction_templates: list
    status: str = "planned"
    oracle: str = ""
    dynamic: bool = False
    instruments: list = field(default_factory=list)
    randomisation: dict = field(default_factory=dict)
    success: dict = field(default_factory=dict)
    safety: dict = field(default_factory=dict)
    limits: Limits = field(default_factory=Limits)
    source: str = ""
    needs: list = field(default_factory=list)
    description: str = ""
    receiver: str = "surgeon"
    layout: str = ""
    subtasks: list = field(default_factory=list)
    robots: dict = field(default_factory=dict)
    route: dict = field(default_factory=dict)     # humanoid carry tasks: {pick, via, drop | handover_to}
    i4h: dict = field(default_factory=dict)       # track I: {workflow, mode, specialty} run through i4h-workflows
    people_moving: list = field(default_factory=list)   # roles that walk their layout route during the episode
    yield_target: float = None    # accepted / simulated attempts the oracle must reach; default by level (A, C)
    difficulty: dict = field(default_factory=dict)      # {easy|standard|hard: {success or randomisation overrides}}
    excluded_pool: list = field(default_factory=list)   # [{instrument, reason, since}] left out on `standard`
    aliases: list = field(default_factory=list)         # other ids that resolve to this task (M-05 -> T-12)
    skills: list = field(default_factory=list)          # mobile / humanoid oracle skills the task chains

    def __post_init__(self):
        if isinstance(self.limits, dict):
            self.limits = Limits(**self.limits)
        errors = self.validate()
        if errors:
            raise ValueError(f"{self.id}: " + "; ".join(errors))

    def validate(self):
        e = []
        if self.level not in LEVELS:
            e.append(f"level {self.level} not in {LEVELS}")
        if self.track not in TRACKS:
            e.append(f"track {self.track} not in {sorted(TRACKS)}")
        if self.status not in STATUSES:
            e.append(f"status {self.status} not in {STATUSES}")
        if not self.instruction_templates:
            e.append("no instruction_templates")
        if self.i4h and not self.i4h.get("workflow"):
            e.append("i4h needs a workflow name")
        if self.status in RUNNABLE and not self.oracle:
            e.append(f"{self.status} task needs an oracle")
        if self.status in RUNNABLE and not self.success:
            e.append(f"{self.status} task needs success predicates")
        if self.yield_target is not None and not 0 < self.yield_target <= 1:
            e.append(f"yield_target {self.yield_target} not in (0, 1]")
        for d in self.difficulty or {}:
            if d not in DIFFICULTIES:
                e.append(f"difficulty profile {d!r} not in {DIFFICULTIES}")
        for x in self.excluded_pool or []:
            if not isinstance(x, dict) or not x.get("instrument") or not x.get("reason"):
                e.append("excluded_pool entries need an instrument and a reason")
        for r, info in (self.robots or {}).items():
            st = (info or {}).get("status", "planned")
            if st not in ROBOT_STATUSES:
                e.append(f"robots.{r}.status {st} not in {ROBOT_STATUSES}")
        return e

    @property
    def runnable(self):
        return self.status in RUNNABLE

    @property
    def target_yield(self):
        """yield_target, else the fixed-arm default for the level (tracks A and C), else None."""
        if self.yield_target is not None:
            return self.yield_target
        return DEFAULT_YIELD.get(self.level) if self.track in "AC" else None

    def success_for(self, difficulty="standard"):
        """Success thresholds under a named profile: the base `success` block with the profile's success keys."""
        prof = (self.difficulty or {}).get(difficulty, {})
        return {**self.success, **{k: v for k, v in prof.items() if k in self.success}}

    def pool(self, difficulty="standard"):
        """Instruments to sample: on `standard` the excluded_pool is left out, `easy` and `hard` use them all."""
        out = {x["instrument"] for x in self.excluded_pool or []} if difficulty == "standard" else set()
        return [i for i in self.instruments if i not in out]

    @property
    def slug(self):
        return f"{self.id.replace('-', '').lower()}_{self.name}"

    @property
    def phases(self):
        """Ordered sub-tasks: the spec's own list, else the oracle's default plan."""
        from scrubbench.tasks import subtasks as st

        if self.subtasks:
            return [st.SUBTASKS[i] if isinstance(i, int) else st.Subtask(-1, i.get("name", ""), i.get("instruction", ""),
                                                                           i.get("done_when", ""))
                    for i in self.subtasks]
        return st.plan(self.oracle)

    def robot_status(self, embodiment):
        """Status of this task on one robot: the robots table first, then embodiments + task status."""
        info = (self.robots or {}).get(embodiment)
        if info:
            return info.get("status", "planned"), info.get("needs", []), info.get("notes", "")
        if embodiment in self.embodiments:
            return (self.status, self.needs, "") if embodiment == (self.embodiments or [""])[0] else ("planned", self.needs, "")
        return "unsupported", [], ""

    def to_dict(self):
        return asdict(self)
