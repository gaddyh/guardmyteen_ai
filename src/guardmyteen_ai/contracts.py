from typing import ClassVar, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Channel = Literal["private", "group", "newsletter"]
CONTEXT_LIMITS = {"private": 5, "group": 10, "newsletter": 0}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ChatContext(Contract):
    chat_type: Channel
    chat_name: str | None = None
    is_saved_contact: bool | None = None
    monitored_child_name: str = Field(min_length=1, max_length=128)
    local_datetime: str = Field(min_length=1)


class Message(Contract):
    id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^\d{2}:\d{2}(:\d{2})?$")
    sender: str = Field(pattern=r"^(monitored_child|P[1-9][0-9]{0,3})$")
    text: str = Field(max_length=20000)


class AnalysisRequest(Contract):
    context_limits: ClassVar[dict[str, int]] = CONTEXT_LIMITS
    request_id: str = Field(min_length=1, max_length=128)
    context: ChatContext
    previous_messages: list[Message] = Field(default_factory=list, max_length=10)
    latest_messages: list[Message] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_window(self):
        ctx = self.context
        if len(self.previous_messages) > self.context_limits[ctx.chat_type]:
            raise ValueError("Context exceeds channel limit")
        if not ctx.monitored_child_name.strip():
            raise ValueError("Monitored child name cannot be blank")
        if ctx.chat_type != "private" and ctx.is_saved_contact is not None:
            raise ValueError("Contact status is private-only")
        if ctx.chat_type == "private" and ctx.is_saved_contact is True and not (ctx.chat_name or "").strip():
            raise ValueError("Saved contact requires a chat name")
        ids = [m.id for m in self.previous_messages + self.latest_messages]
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
