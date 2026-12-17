"""Run the same engine as the API against human-approved JSONL cases."""
import argparse
import asyncio
import json
import os
import httpx
from guardmyteen_ai.contracts import AnalysisRequest
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError


async def main(path):
    with open(path, encoding="utf-8") as source:
        cases = [json.loads(line) for line in source if line.strip()]
    if not cases:
        raise SystemExit("Refusing to evaluate an empty dataset")
    counts = dict(TP=0, TN=0, FP=0, FN=0, errors=0)
    async with httpx.AsyncClient(timeout=60) as client:
        engine = AnalysisEngine(OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                              model=os.environ["OPENAI_MODEL"]))
        for case in cases:
            expected = case["expected"]["parent_should_know"]
            if type(expected) is not bool:
                raise ValueError("Expected decision must be boolean")
            try:
                result = await engine.analyze(AnalysisRequest.model_validate(case["request"]))
            except ProviderError:
                counts["errors"] += 1
                continue
            actual = result.decision.parent_should_know
            counts[("T" if expected == actual else "F") + ("P" if actual else "N")] += 1
    print(json.dumps({"total": len(cases), **counts}, indent=2))
    return 1 if counts["errors"] or counts["FP"] or counts["FN"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    raise SystemExit(asyncio.run(main(parser.parse_args().dataset)))
