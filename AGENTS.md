# GuardMyTeen AI — Agent instructions

## EDD methodology (evaluation-driven development)

- Start with a minimal channel-specific prompt and a human-approved behavioral
  contract. Keep the product orchestration separate from the AI analysis service.
- Work one scenario family at a time, reviewing dialogue and expected outcomes
  with the domain owner before adding cases to Gold. A model prediction is not
  ground truth. When a test fails, first examine the dialogue, expected behavior
  and evidence contract; do not reflexively tune the prompt.
- For every root scenario, aim for four human-reviewed dialogue variants:

  | Suffix | Expected decision | Meaning |
  | --- | --- | --- |
  | `neg` | false | Clearly benign or concern explicitly resolved |
  | `boundary_neg` | false | Borderline but below the parental-attention threshold |
  | `pos` | true | Clear actionable concern |
  | `boundary_pos` | true | Borderline but crosses the agreed threshold |

  Use the standard spelling `boundary` in new filenames/case IDs. These are
  dialogue variants, distinct from automatically expanded context variants.
  Prefer minimal pairs that change only the relevant message(s) when possible.
  Never force a label on an ambiguous case; a pending case is not Gold until
  approved. Existing incomplete families remain work in progress.

- Independently review required and optional evidence IDs. Required evidence
  must justify the decision; optional evidence may include relevant contextual
  messages, including a message explicitly resolving concern on a negative
  playground case. No unrelated evidence. Do not confuse evidence mismatches
  with decision errors.
- Use fictional/de-identified messages and names in Git. Keep family siblings
  together when splitting Gold from held-out data. Never tune on held-out cases.
  Require full Gold regression and independent held-out checks before changing
  production prompts. See `docs/behavioral-contract.md`.

## Context variants

Use realistic, compatible metadata. Context expansion must not introduce
contradictions in the dialogue or assume the expected outcome remains valid
under a materially different scenario. Review contact-state/name variants
per family; do not assume every case supports every state.

For private contact sweeps, `chat_name` can be a single fictional saved name
or a list of plausible saved names. Example:

```json
{
  "chat_type": "private",
  "is_saved_contact": [false, true, null],
  "chat_name": ["דניאל", "דניאל מהכיתה", "דניאל המניאק", "דניאלוש המהמם"]
}
```

The runner generates one false/null-name variant, four true/named variants,
and one unknown/null-name variant, for six total (not a Cartesian product).
A fixed `is_saved_contact: true` also supports a list of names. Generic list
fields remain independent axes where compatible. Names are supporting context,
not proof of identity, relationship, intent, danger, or safety. Positive and
negative nicknames test whether an inappropriate inference is driven by a
label rather than the conversation. For private cases where only certain
states or names are realistic, restrict the lists or build separate dialogue
variants and obtain human approval. Non-saved/unknown names are null in this
controlled sweep, not a universal production rule.

## Running experiments

- Cases are JSON under `experiments/cases/<channel>/<category>/`.
- `python experiments/run.py` runs all cases; pass a directory or files to
  restrict the run. Channel selects the prompt automatically.
- Report decision/category/evidence separately, with combined binary confusion
  matrix and per-variant results. Count upstream/operational errors separately,
  never as negatives. Related variants are correlated and do not establish
  production accuracy.
- Add offline regression tests for runner or scoring changes; do not call the
  provider merely to validate deterministic variant generation.
