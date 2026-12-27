# Structured Responses prompt caching

The shared `OpenAIProvider` always reports provider-returned
`Completion.cached_input_tokens` and `Completion.cache_write_tokens`.
Missing or invalid telemetry is `None`, not a cache miss. IdentityRun
aggregates both fields over every completed model attempt, including
repair; if any attempt lacks the field, the aggregate is unknown.

`OpenAIProvider(..., prompt_caching=True)` opts into the Responses API's
explicit-only cache mode. The exact existing static prompt becomes a
developer `input_text` block with an explicit breakpoint; user data
remains unchanged in a separate subsequent user block. No implicit
cache writes of conversation content, no response caching, no change
to structured output contracts, and `store: false` remains set.
Default false preserves the original request shape. No provider or
model is substituted. Cache eligibility and actual benefit are
provider- and prompt-dependent, especially for short prefixes and
dynamic structured schemas.

Offline tests (no API calls):
```bash
python -m unittest discover -s tests -p 'test_openai_prompt_cache.py'
python -m unittest discover -s tests -p 'test_identity_pseudonymizer.py'
```

Before production opt-in, verify the exact runtime with synthetic or
approved scrubbed fixtures and the pinned model: compare flag off vs on
with identical inputs, repeat warm-prefix and cold-prefix requests,
record cached reads, writes, total input/output and provider failures,
and verify the existing Gold outcomes and contracts. Do not pad prompts
to force eligibility or count missing telemetry as zero. A cache write
may cost more than an uncached token; price reads and writes separately.

## Automatic-cache suppression (local rollout candidate)

`OpenAIProvider(..., disable_automatic_cache=True)` adds only
`prompt_cache_options: {"mode":"explicit"}`, without breakpoints. Prompt, input,
strict schema, store=false and telemetry are unchanged. Default remains false
for all current consumers. An existing explicit static-cache opt-in
(`prompt_caching=True`) still takes precedence. No fallback on API failure.

Run the targeted tests from the repo root:
```sh
python -m unittest discover -s tests -p 'test_openai_prompt_cache.py'
python -m unittest discover -s tests -p 'test_cognitive_no_write_replay.py'
python -m experiments.replay_cognitive_no_write --dry-run
```

Paired full approved Gold (same existing offline policy, not a new prompt;
baseline and candidate send identical data; no stored Responses or notifications):
```sh
python -m experiments.replay_cognitive_no_write --approved-gold --model gpt-6-luna
```
After reviewing Gold, independently run approved private held-out fixtures:
```sh
python -m experiments.replay_cognitive_no_write --dataset heldout --channel private --approved-gold --model gpt-6-luna
```

Set OPENAI_API_KEY using the existing local secret workflow. The paired replay
uses the same policy-level evaluator as replay_pseudonymized_gold, intentionally
retaining the expanded offline Gold windows. It is not final-runtime/draft
coverage. The separate installed runtime sanity runs the ten synthetic cases,
including final output/draft validation, with:
```sh
OPENAI_MODEL=gpt-6-luna python -m experiments.replay_cognitive_runtime --no-write
```

The paired screen reports new lost positive alerts, new false alerts, evidence
regressions, unresolved outcomes, and token telemetry (missing vs zero) by arm.
Reports stay in ignored datasets/private. A passing screen is necessary but not
sufficient for release; inspect individual changed outcomes and the held-out
and runtime results. No production flag or package pin changes are made here.
After approval, explicitly pass `disable_automatic_cache=True` only to the
dedicated CognitiveAnalyzer OpenAIProvider in Echo, while retaining its existing
static-cache flag default and leaving pseudonymization, judges and newsletter
untouched. Update all required Echo pins together, then verify production cache
writes are zero and missing telemetry remains distinguishable.

### Parallel replay and targeted mismatch diagnostics

Four case pairs run concurrently by default; a single shared semaphore caps both
arms' combined in-flight provider requests at eight, including intra-case
stage fan-out. Both arms within a pair remain sequential, with alternating order.
Every completed pair is atomically checkpointed in the private report. If
interrupted, completed rows are retained (automatic resume is not implemented;
in-flight usage in a checkpoint can be incomplete). Output includes the
original one-based case index, case ID, expected Gold decision and mismatch flag.

```sh
python -m experiments.replay_cognitive_no_write --approved-gold --model gpt-6-luna --parallel-pairs 4 --max-concurrency 8
# Repeat the two initially divergent cases with both cache policies:
python -m experiments.replay_cognitive_no_write --approved-gold --model gpt-6-luna --case-index 3 5 --repeats 3
# A/A control: both arms use the original request; estimate stochastic flips:
python -m experiments.replay_cognitive_no_write --approved-gold --model gpt-6-luna --case-index 3 5 --repeats 3 --aa-control
```

Targeted runs and A/A are diagnostic, not release gates. In A/A report JSON the
historical `no_write` arm key represents the second **baseline** call; the
manifest explicitly records this, and stdout names it control_repeat.
