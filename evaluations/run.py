"""Run the same engine as the API against human-approved JSONL cases."""
import argparse
import asyncio
import json
import os
import httpx
from guardmyteen_ai.contracts import AnalysisRequest, CHANNEL_CATEGORIES
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError


async def main(path):
    with open(path, encoding="utf-8") as source:
        cases = [json.loads(line) for line in source if line.strip()]
    if not cases:
        raise SystemExit("Refusing to evaluate an empty dataset")
    counts = dict(TP=0, TN=0, FP=0, FN=0, errors=0, category_mismatches=0)
    async with httpx.AsyncClient(timeout=60) as client:
        engine = AnalysisEngine(OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                              model=os.environ["OPENAI_MODEL"]))
        for case in cases:
            expected = case["expected"]["parent_should_know"]
            if type(expected) is not bool:
                raise ValueError("Expected decision must be boolean")
            request = AnalysisRequest.model_validate(case["request"])
            expected_category = case["expected"]["category"]
            if (expected and expected_category not in CHANNEL_CATEGORIES[request.channel]
                    or not expected and expected_category is not None):
                raise ValueError("Expected category violates channel decision contract")
            try:
                result = await engine.analyze(request)
            except ProviderError:
                counts["errors"] += 1
                continue
            actual = result.decision.parent_should_know
            if result.decision.category != expected_category:
                counts["category_mismatches"] += 1
            counts[("T" if expected == actual else "F") + ("P" if actual else "N")] += 1
    print(json.dumps({"total": len(cases), **counts}, indent=2))
    return 1 if counts["errors"] or counts["FP"] or counts["FN"] or counts["category_mismatches"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    raise SystemExit(asyncio.run(main(parser.parse_args().dataset)))
