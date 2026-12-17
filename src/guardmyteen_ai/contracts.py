from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Channel = Literal["private", "group", "newsletter"]
CONTEXT_LIMITS = {"private": 5, "group": 10, "newsletter": 0}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Message(Contract):
    id: str = Field(min_length=1, max_length=128)
    sender: str = Field(min_length=1, max_length=128)
    monitored_child: bool
    text: str = Field(max_length=20000)


class AnalysisRequest(Contract):
    request_id: str = Field(min_length=1, max_length=128)
    channel: Channel
    context: list[Message] = Field(default_factory=list, max_length=10)
    latest: list[Message] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_window(self):
        if len(self.context) > CONTEXT_LIMITS[self.channel]:
            raise ValueError("Context exceeds channel limit")
        ids = [m.id for m in self.context + self.latest]
        if len(ids) != len(set(ids)):
            raise ValueError("Message IDs must be unique")
        return self


class Decision(Contract):
    parent_should_know: bool
    reason: str
    evidence_message_ids: list[str]


class AnalysisResponse(Contract):
    request_id: str
    channel: Channel
    analyzer_version: str
    model: str
    decision: Decision
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
