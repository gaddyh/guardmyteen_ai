# Experimental message-name pseudonymization (v2)

Echo's current Universal/Cognitive input already uses request-local P1/P2
sender identifiers. This experiment changes **only message.text** in previous
and latest messages, preserving senders, message IDs, dates, ordering, context,
monitored child's name and its sender marker. It does not change chat_name;
that field and other possible identifiers remain a separate privacy gap.

## Two-stage component

1. One structured detector call per conversation returns exact substrings,
   occurrence numbers, roles, and local entity IDs for other people. Roles:
   monitored_child, other_person, ambiguous. The detector never writes a
   replacement sentence or decides a safety label. In particular, contextual
   aliases such as מיקוש / מיקמק can be preserved as references to מיקה.
2. The pure Python function independently validates message membership,
   exact occurrence, Unicode word boundaries (allowing Hebrew attached
   prepositions), overlap and protected child-name spans. Occurrence numbers
   count only boundary-valid matches, so דנה inside סדנה is excluded.
   Ordinary whole-word homonyms still count in the index; the model decides
   which ones actually refer to people. This is a v2 locator change; regenerate
   previously prepared v1 artifacts. It allocates a
   unique HMAC-ranked name from a fixed Hebrew/English pool per entity and
   replaces spans right-to-left. Ambiguous mentions remain intact and counted.
   Invalid plans fail instead of emitting an apparently clean block.

The replacement is reproducible for the same original block, scope, key, plan
and version. The live detector is not guaranteed deterministic, so its plan
is frozen in the experimental Gold artifact. The mapping is **block-local**;
day-level stability would require a durable identity/mapping policy, and is
not claimed here. Script is chosen per entity by majority of detected
mentions; names lean gender-neutral, but the substitution may alter inferred
gender/language cues. The experiment tests decision impact, not a privacy
guarantee. A detector can miss names or misclassify nicknames; an accepted plan
does not prove all names were found. Ambiguous mentions remain potentially
identifying. In particular chat_name, locations, phone numbers, addresses,
links, content and media-derived information are out of scope.

## Run offline checks

From repository root (with the package installed):

```bash
python -m unittest discover -s tests -v
python -m experiments.evaluate_name_detection --dry-run
```

The seven fictional mention challenges assess name detection, child nicknames,
ordinary words, same name, aliases, uncertainty and missed/wrong substitutions.
They are not labeled cognitive Gold and do not change approved scenarios.
For actual detection accuracy, choose a small structured-output model:

```bash
export PSEUDONYMIZATION_MODEL=<your-small-model>
# Set OPENAI_API_KEY in your usual local environment.
python -m experiments.evaluate_name_detection
```

An external detector necessarily sees the original input. Only use fictional
or appropriately de-identified provider-approved Gold. Do not use this
experiment on children's private production conversations or assume that
store:false means zero retention. A future production detector must operate
inside the approved privacy boundary (e.g. locally).

## Generate and freeze pseudonymized Gold

Uses the existing expanded private/group Gold loader, preserving all existing
variant IDs, expected decisions, and evidence labels. Newsletter is excluded
because Cognitive V1 supports private/group only. No original Gold writes.
Artifacts are ignored and restricted to datasets/private (mode 0600).

```bash
python -m experiments.replay_pseudonymized_gold prepare \
  --prepared datasets/private/pseudo_gold_v1.json --dry-run

python -m experiments.replay_pseudonymized_gold prepare \
  --prepared datasets/private/pseudo_gold_v1.json --approved-gold
```

This makes one initial detector call per expanded variant. If its plan fails deterministic location or other known local validation, up to two additional repair calls are allowed by default (configurable with --repair-attempts 0–3). The repair sees the same conversation, rejected plan and precise validation feedback, and must regenerate the complete plan. All repairs are revalidated; failures never silently discard a name. The result includes the
frozen plan, anonymization counts, pseudonymized conversation, unchanged
expected labels, detector model and token usage. Errors remain visible and
prevent a comparison. The file also contains original name substrings inside
the detection plans, so it must remain private; it is not an exportable
anonymous dataset. Re-run with a new path to evaluate a new detector. The
regression key is deliberately public and must never be used in production.

## Paired Cognitive policy regression

```bash
export OPENAI_MODEL=<same-cognitive-model-as-production>

python -m experiments.replay_pseudonymized_gold compare \
  --prepared datasets/private/pseudo_gold_v1.json \
  --report datasets/private/pseudo_comparison_v1.json \
  --repeats 3 --max-calls 20000 --dry-run

python -m experiments.replay_pseudonymized_gold compare \
  --prepared datasets/private/pseudo_gold_v1.json \
  --report datasets/private/pseudo_comparison_v1.json \
  --repeats 3 --max-calls 20000 --approved-gold
```

Choose the total call budget consciously. Cognitive may use many calls per
block; three repeats mean six cognitive runs per case. Both arms use the same
installed frozen policy stages, model, and prompt hashes, with alternating arm
order by repeat and a global provider-call budget. This is policy-only
(regression of the final alert/no_alert/review decision), not parent-draft
quality. Like the existing offline Gold replay, the experiment preserves
expanded historical context sweeps instead of imposing a production window
limit. No real alerts are sent.

Report includes TP/TN/FP/FN, reviews, operational unresolved, missed positive
alerts, required evidence coverage, repeat and channel breakdowns, new FNs
and paired decision changes. Each partial run checkpoints; incomplete runs
are not passing results. There is no automatic rollout; the code does not
wire into the API, Echo, or production. Accuracy of the transform and the
analyzer are separate measurements. No held-out tuning or new Gold labels.

### Resume interrupted or failed preparation

Stop at the first failure after bounded repair attempts to inspect its safe validation error, including message ID and mention index when available. A checkpoint
contains the exact detector plan if available. Resume the same artifact with
the same source and model; successful validated rows are reused and only
failed/missing rows call the detector again.

```bash
python -m experiments.replay_pseudonymized_gold prepare \
  --prepared datasets/private/pseudo_gold_v2.json \
  --approved-gold --resume --stop-on-error
```

Do not share raw checkpoint plans for private conversations; they contain
original name substrings. A different detector prompt/version or model
requires a new artifact.
