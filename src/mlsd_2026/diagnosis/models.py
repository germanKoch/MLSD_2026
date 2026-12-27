from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, computed_field

Method = Literal["B1", "B2", "agent"]
Fault = Literal["cpu", "mem", "disk", "delay", "loss", "socket"]
IncidentId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]


def with_id(record: dict) -> dict:
    if not isinstance(record.get("id"), str) or not record["id"].strip():
        raise ValueError("Missing observation ID")
    return record


Observation = Annotated[dict, AfterValidator(with_id)]


class DiagnosisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    incident_id: IncidentId
    method: Method


class Incident(BaseModel):
    id: IncidentId
    window: dict
    ranking: list[str] = Field(min_length=1)
    metrics: list[Observation]


class BaselineIncident(Incident):
    b1_fault: Fault | None


class ModelIncident(Incident):
    services: list[str] = Field(min_length=1)
    logs: list[Observation]
    traces: list[Observation]
    graph: list[Observation]


class PreparedIncident(ModelIncident, BaselineIncident):
    """A window usable by all three diagnosis methods."""


class Diagnosis(BaseModel):
    service: str | None
    fault: Fault | None
    alternatives: list[str] = Field(max_length=2)
    evidence: list[str]
    explanation: str
    checks: list[str] = Field(max_length=3)


class Prediction(Diagnosis):
    status: Literal["ok", "partial", "abstain", "error", "over_limit"]
    explanation: str = ""
    checks: list[str] = Field(default_factory=list, max_length=3)
    invalid_evidence: list[str] = Field(default_factory=list)
    tool_calls: int = 0
    model_calls: int = 0
    error: str | None = None


class Report(BaseModel):
    id: str
    run: str
    method: Method
    model: str | None
    input_sha256: str
    window: dict
    prediction: Prediction
    observations: dict[str, dict]
    elapsed_s: float
    cost_usd: float
    unconfirmed_usd: float
    tokens_in: int
    tokens_out: int

    @computed_field
    @property
    def markdown(self) -> str:
        p = self.prediction
        title = f"### {self.id} · {self.method} · {p.status}"
        if p.status != "ok":
            return title
        lines = [title, f"**{p.service}** / {p.fault}"]
        if p.explanation:
            lines.append(p.explanation)
        if p.alternatives:
            lines.append("Другие кандидаты — " + ", ".join(p.alternatives))
        if self.observations:
            lines.append("Наблюдения — " + ", ".join(self.observations))
        lines.extend(f"- {check}" for check in p.checks)
        return "\n\n".join(lines)


class DiagnosisResponse(BaseModel):
    request_id: UUID | None
    status: Literal["completed", "failed"]
    result: Report | None = None
    error: str | None = None

    def payload(self) -> str:
        return self.model_dump_json(exclude_unset=True)
