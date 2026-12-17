from dataclasses import dataclass
from typing import Protocol
import httpx
from pydantic import ValidationError
from guardmyteen_ai.contracts import Decision


class ProviderError(Exception):
    """Upstream failure; never interpreted as a negative decision."""


@dataclass(frozen=True)
class Completion:
    decision: Decision
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(Protocol):
    async def complete(self, *, prompt: str, data: str) -> Completion: ...


class OpenAIProvider:
    def __init__(self, client: httpx.AsyncClient, *, api_key: str, model: str):
        self.client = client
        self.api_key = api_key
        self.model = model

    async def complete(self, *, prompt: str, data: str) -> Completion:
        try:
            response = await self.client.post(
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "store": False,
                    "instructions": prompt,
                    "input": data,
                    "text": {"format": {
                        "type": "json_schema", "name": "analysis_decision",
                        "strict": True, "schema": Decision.model_json_schema(),
                    }},
                },
            )
            response.raise_for_status()
            result = response.json()
            if result.get("status") != "completed":
                raise ProviderError("Incomplete upstream response")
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
            return Completion(
                Decision.model_validate_json(output[0]),
                result["model"], usage.get("input_tokens"), usage.get("output_tokens"),
            )
        except (httpx.HTTPError, ValidationError, ValueError, KeyError, TypeError, AttributeError):
            raise ProviderError("Invalid or unavailable upstream response") from None
