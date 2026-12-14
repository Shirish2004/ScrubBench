from dataclasses import asdict, dataclass, field

LEVELS = ("L1", "L2", "L3")
TRACKS = {"A": "instrument_handover", "B": "or_mobile_manipulation", "C": "benchtop_assistance",
          "D": "humanoid_whole_body", "E": "extra"}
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
        if self.status == "ready" and not self.oracle:
            e.append("ready task needs an oracle")
        if self.status == "ready" and not self.success:
            e.append("ready task needs success predicates")
        return e

    @property
    def slug(self):
        return f"{self.id.replace('-', '').lower()}_{self.name}"

    def to_dict(self):
        return asdict(self)
