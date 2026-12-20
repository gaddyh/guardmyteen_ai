"""Offline U2 vs U2-teen replay; no production changes or notifications."""
import re

from experiments import replay_group_identity as runner
from experiments.replay_parent_message import PROMPTS, decision_schema

BASE = "intent-general-he-u2"
CANDIDATE = "intent-general-he-u2-teen"

def teen_wording(text):
    return re.sub(r"\bchild\b", "teen", text)

BaseDecision = decision_schema(BASE)

class TeenDecision(BaseDecision):
    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = BaseDecision.model_json_schema(*args, **kwargs)
        def rewrite(value):
            if isinstance(value, str):
                return teen_wording(value)
            if isinstance(value, dict):
                return {k: rewrite(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rewrite(v) for v in value]
            return value
        return rewrite(schema)

def main():
    # Reuse the exact paired replay harness with only two arms.
    runner.ARMS = (BASE, CANDIDATE)
    runner.PROMPTS = {BASE: PROMPTS[BASE], CANDIDATE: teen_wording(PROMPTS[BASE])}
    runner.decision_schema = lambda arm: TeenDecision if arm == CANDIDATE else BaseDecision
    return runner.main()

if __name__ == "__main__":
    raise SystemExit(main())
