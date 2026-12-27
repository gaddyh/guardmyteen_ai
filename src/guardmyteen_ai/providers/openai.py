from dataclasses import dataclass
import re
from typing import Generic, Protocol, TypeVar
import httpx
from pydantic import BaseModel, ValidationError
from guardmyteen_ai.contracts import Decision


class ProviderError(Exception):
    """Upstream failure; never interpreted as a negative decision."""


def _error_label(value: object) -> str:
    # Do not surface arbitrary response bodies, messages, or request data.
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\[\]-]{1,100}", value):
        return value
    return "unknown"


def _http_error(exc: httpx.HTTPStatusError) -> str:
    status = exc.response.status_code
    try:
        body = exc.response.json()
        error = body.get("error", {})
        if isinstance(error, dict):
            return (
                f"OpenAI HTTP {status}: "
                f"type={_error_label(error.get('type'))} "
                f"code={_error_label(error.get('code'))} "
                f"param={_error_label(error.get('param'))}"
            )
    except (ValueError, AttributeError):
        pass
    return f"OpenAI HTTP {status}"


DecisionT = TypeVar("DecisionT", bound=BaseModel)


def _strict_schema(schema: object) -> object:
    """Normalize a pydantic JSON schema for strict structured outputs.

    The Responses endpoint's ``strict`` mode rejects schemas that carry
    a ``default`` keyword or that leave any property out of
    ``required``. Pydantic emits both whenever a model field has a
    Python default (e.g. ``alternatives: list[str] | None = None``),
    which made otherwise-valid models uncallable after such a field
    was introduced. The normalizer is a no-op for schemas that already
    conform (all fields required, no defaults — every historical
    decision contract): it only strips ``default`` keys and completes
    ``required`` so the emitted contract accepts exactly the same
    values the pydantic model itself accepts.
    """
    if isinstance(schema, list):
        return [_strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    normalized = {key: _strict_schema(value) for key, value in schema.items()}
    normalized.pop("default", None)
    properties = normalized.get("properties")
    if normalized.get("type") == "object" and isinstance(properties, dict):
        for prop in properties.values():
            if isinstance(prop, dict):
                prop.pop("default", None)
        normalized["required"] = list(properties)
    return normalized


@dataclass(frozen=True)
class Completion(Generic[DecisionT]):
    decision: DecisionT
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None


def _cache_count(details: object, name: str) -> int | None:
    if not isinstance(details, dict):
        return None
    value = details.get(name)
    return value if type(value) is int and value >= 0 else None


class Provider(Protocol):
    async def complete(self, *, prompt: str, data: str) -> Completion[Decision]: ...


class OpenAIProvider:
    def __init__(self, client: httpx.AsyncClient, *, api_key: str, model: str,
                 prompt_caching: bool = False,
                 disable_automatic_cache: bool = False):
        self.client = client
        self.api_key = api_key
        self.model = model
        self.prompt_caching = prompt_caching
        self.disable_automatic_cache = disable_automatic_cache

    async def complete(self, *, prompt: str, data: str) -> Completion[Decision]:
        return await self.complete_structured(prompt=prompt, data=data,
                                              decision_type=Decision, schema_name="analysis_decision")

    async def complete_structured(self, *, prompt: str, data: str,
                                  decision_type: type[DecisionT],
                                  schema_name: str) -> Completion[DecisionT]:
        """Shared Responses transport; experiments may select a separate output contract."""
        try:
            payload = {
                "model": self.model,
                "store": False,
                "instructions": prompt,
                "input": data,
                "text": {"format": {
                    "type": "json_schema", "name": schema_name,
                    "strict": True, "schema": _strict_schema(decision_type.model_json_schema()),
                }},
            }
            if self.prompt_caching:
                # Only the static developer instructions are eligible for an
                # explicit cache write. User messages, names and roster are
                # always sent unmodified after the breakpoint, never cached
                # by an implicit write. No response reuse.
                payload.pop("instructions")
                payload["prompt_cache_options"] = {"mode": "explicit"}
                payload["input"] = [
                    {"role": "developer", "content": [
                        {"type": "input_text", "text": prompt,
                         "prompt_cache_breakpoint": {"mode": "explicit"}},
                    ]},
                    {"role": "user", "content": [{"type": "input_text", "text": data}]},
                ]
            elif self.disable_automatic_cache:
                # Explicit-only mode without breakpoints suppresses automatic
                # cache writes, without changing instructions, input or schema.
                # An explicitly enabled static-prefix policy above takes priority.
                payload["prompt_cache_options"] = {"mode": "explicit"}
            response = await self.client.post(
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
            if result.get("status") != "completed":
                raise ProviderError(f"Upstream response not completed: status={_error_label(result.get('status'))}")
            parts = [
                part for item in result["output"] if item.get("type") == "message"
                for part in item["content"]
            ]
            if any(part.get("type") == "refusal" for part in parts):
                raise ProviderError("Upstream refusal")
            output = [part["text"] for part in parts if part.get("type") == "output_text"]
            if len(output) != 1:
                raise ProviderError("Expected one structured output")
            usage = result.get("usage") or {}
            details = usage.get("input_tokens_details")
            return Completion(
                decision_type.model_validate_json(output[0]),
                result["model"], usage.get("input_tokens"), usage.get("output_tokens"),
                cached_input_tokens=_cache_count(details, "cached_tokens"),
                cache_write_tokens=_cache_count(details, "cache_write_tokens"),
            )
        except httpx.HTTPStatusError as exc:
            raise ProviderError(_http_error(exc)) from None
        except httpx.RequestError as exc:
            raise ProviderError(f"OpenAI transport error: {type(exc).__name__}") from None
        except ValidationError as exc:
            raise ProviderError(f"OpenAI structured output failed validation ({exc.error_count()} errors)") from None
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError(f"Invalid upstream response: {type(exc).__name__}") from None

