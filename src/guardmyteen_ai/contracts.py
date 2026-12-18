from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Channel = Literal["private", "group", "newsletter"]
Category = Literal[
    "suspicious_contact", "harassment_and_violence", "social_exclusion",
    "exploitation_and_coercion", "privacy_exposure", "emotional_distress",
    "harmful_content",
]
CHANNEL_CATEGORIES = {
    "private": ("suspicious_contact", "harassment_and_violence",
                "exploitation_and_coercion", "privacy_exposure", "emotional_distress",
                "harmful_content"),
    "group": ("suspicious_contact", "harassment_and_violence", "social_exclusion",
              "exploitation_and_coercion", "privacy_exposure", "emotional_distress",
              "harmful_content"),
    "newsletter": ("harmful_content",),
}
CONTEXT_LIMITS = {"private": 5, "group": 10, "newsletter": 0}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Message(Contract):
    id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    sender: str = Field(pattern=r"^(monitored_child|P[1-9][0-9]{0,3})$")
    text: str = Field(max_length=20000)


class AnalysisRequest(Contract):
    request_id: str = Field(min_length=1, max_length=128)
    channel: Channel
    monitored_child_name: str = Field(min_length=1, max_length=128)
    context: list[Message] = Field(default_factory=list, max_length=10)
    latest: list[Message] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_window(self):
        if len(self.context) > CONTEXT_LIMITS[self.channel]:
            raise ValueError("Context exceeds channel limit")
        ids = [m.id for m in self.context + self.latest]
        if len(ids) != len(set(ids)):
            raise ValueError("Message IDs must be unique")
        if not self.monitored_child_name.strip():
            raise ValueError("Monitored child name cannot be blank")
        return self


class Decision(Contract):
    parent_should_know: bool
    category: Category | None
    reason: str
    evidence_message_ids: list[str]


class DecisionWithoutCategory(Contract):
    """Experimental decision-only output; no category is sent or inferred."""
    parent_should_know: bool
    reason: str
    evidence_message_ids: list[str]


def decision_schema(channel: Channel) -> dict:
    """Use the same decision contract, with only the selected channel's categories."""
    schema = Decision.model_json_schema()
    schema["properties"]["category"]["anyOf"] = [
        {"type": "string", "enum": list(CHANNEL_CATEGORIES[channel])},
        {"type": "null"},
    ]
    return schema


class AnalysisResponse(Contract):
    request_id: str
    channel: Channel
    analyzer_version: str
    model: str
    decision: Decision
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
