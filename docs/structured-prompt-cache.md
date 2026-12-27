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
