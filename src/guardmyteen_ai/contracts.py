from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Channel = Literal["private", "group", "newsletter"]
Category = Literal[
    "suspicious_contact", "harassment", "exploitation", "extortion",
    "privacy_exposure", "emotional_distress", "social_exclusion", "humiliation",
    "sexual_content", "violence", "gambling", "drugs", "harmful_content",
]
CHANNEL_CATEGORIES = {
    "private": ("suspicious_contact", "harassment", "exploitation", "extortion",
                "privacy_exposure", "emotional_distress"),
    "group": ("social_exclusion", "humiliation", "extortion", "exploitation",
              "privacy_exposure", "emotional_distress"),
    "newsletter": ("sexual_content", "violence", "gambling", "drugs", "harmful_content"),
}
CONTEXT_LIMITS = {"private": 5, "group": 10, "newsletter": 0}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Message(Contract):
    id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    sender: str = Field(pattern=r"^P[1-9][0-9]{0,3}$")
    monitored_child: bool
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
        senders = {}
        for message in self.context + self.latest:
            if message.sender in senders and senders[message.sender] != message.monitored_child:
                raise ValueError("Sender identity must be consistent")
            senders[message.sender] = message.monitored_child
        if sum(senders.values()) > 1:
            raise ValueError("Only one monitored child sender is allowed")
        return self


class Decision(Contract):
    parent_should_know: bool
    category: Category | None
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
