# Independent private held-out cases

Five distinct de-identified production replay windows, with human-approved
binary decisions (four negative, one positive). HO09 is a previously
human-confirmed analyzer/judge disagreement. Evidence ID expectations remain
proposed and are diagnostic, not independently human-verified.

The original review artifact remains private. Published fixtures use fictional
names, simplified monitored-child nicknames, shifted dates, and removed
direct identifiers/links and source linkage metadata. No synthetic dialogue
variants were added. De-identification is not a guarantee of anonymity.

These fixtures are not Gold and must never be used for prompt tuning, GEPA,
training or validation. Do not add siblings derived from these conversations
to Gold. The group review cases have not been approved and are not included.

```bash
python -m experiments.optimization.run_heldout --dry-run
python -m experiments.optimization.run_heldout --repeats 3
```

Compare the frozen A and C prompts only. This small deliberately selected sample
is not representative of production. Evidence results are informational;
inspect them with the binary decisions before any release decision.
