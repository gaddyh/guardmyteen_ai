# Cognitive shared-input cache experiment (local, synthetic only)

This is an opt-in transport probe against the pinned cognitive implementation, not
a new production runtime. It uses invented English school conversations at 2, 12
and 32 messages. No DB, WAHA, real messages or credentials from production are
read. Do not adapt the explicit breakpoint to real child messages.

The understanding bundle uses the actual identity/reality/mode prompt and
dynamic strict schemas, with byte-identical data. The risk bundle uses actual
severity/likelihood prompts and schemas with byte-identical data and fixed
synthetic upstream findings. Each arm sees the same fixture.

| Arm | Request format |
|---|---|
| baseline | Current Responses request; default cache behavior |
| no_write | Same request, explicit cache mode without breakpoints |
| shared_parallel | Shared data first, explicit breakpoint, stage-specific configuration and instruction after it; concurrent |
| shared_warm | Same format; await first stage, then run the remaining stages concurrently |

Candidate requests use a unique cache key per run, fixture, bundle and arm,
30-minute TTL, store=false, no prior response chaining. A provider may reject
the explicit or configuration_update feature on the configured model; that is
a result, not a reason to silently fall back. Cost estimates depend on both
read and write telemetry being present, and exclude unknown calls. Missing is
distinct from zero. Baseline is left exactly as in production (no artificial
cache key); default automatic caching may be warm from earlier traffic.

## Run locally from repository root

Use the existing project environment, or install the project with
`python -m pip install -e .`. Set OPENAI_API_KEY locally using your normal
secret handling; never paste it into reports. The default model is
GUARD_LLM_MODEL_NAME, falling back to gpt-6-luna; override with --model if needed.

Offline verification (does not call OpenAI):
```sh
python -m unittest discover -s tests -p test_cognitive_shared_cache_probe.py
python -m experiments.probe_cognitive_shared_cache
```

Live smoke test: 40 calls, entirely synthetic:
```sh
python -m experiments.probe_cognitive_shared_cache --live --sizes short long --repetitions 1 --output /tmp/cognitive-cache-smoke.json
```

Full experiment: 180 calls (three repetitions), if smoke is supported:
```sh
python -m experiments.probe_cognitive_shared_cache --live --repetitions 3 --output /tmp/cognitive-cache-full.json
```

The smoke/full JSON is saved even if model calls return API errors (exit code 1).
It includes stage-level tokens, timing, cost, sanitized errors and labels, but
no message body, instructions, raw output or credentials. Inspect per-size
summaries for threshold effects. Compare estimated cost only if all calls are
priced and valid; adjust the indicative USD per million token rates with
`--rates INPUT READ WRITE OUTPUT` for your actual model pricing.
Compare label agreement against the baseline and errors against the actual
runtime validators. Label agreement on these synthetic fixtures is not a
Gold/held-out quality gate. No production changes or savings claims are
authorized by this probe; any future real-data cache design needs separate
privacy and quality approval.
