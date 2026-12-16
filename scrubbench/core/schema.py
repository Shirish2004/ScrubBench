from dataclasses import asdict, dataclass, field

LEVELS = ("L1", "L2", "L3")
TRACKS = {"A": "instrument_handover", "B": "or_mobile_manipulation", "C": "benchtop_assistance",
          "D": "humanoid_whole_body", "E": "extra", "F": "sensing_and_imaging",
          "I": "i4h_workflows"}
ROBOT_STATUSES = ("ready", "planned", "unsupported")
STATUSES = ("ready", "planned")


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
        if self.status == "ready" and not self.oracle:
            e.append("ready task needs an oracle")
        if self.status == "ready" and not self.success:
            e.append("ready task needs success predicates")
        for r, info in (self.robots or {}).items():
            st = (info or {}).get("status", "planned")
            if st not in ROBOT_STATUSES:
                e.append(f"robots.{r}.status {st} not in {ROBOT_STATUSES}")
        return e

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
