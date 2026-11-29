# Type recovery when QuAC abstains

Can an inference method recover a developer's full parameter annotation when QuAC supplies no candidate? Can calls elsewhere in the project distinguish plausible types well enough to help the model decide when to answer?

## Matched comparison

1. **Static caller consensus** emits a class if all arguments observed at resolved in-project calls have known and identical classes. A sensitivity analysis ignores calls whose argument class is unknown.
2. **Local model** reads the target function, with annotations and docstrings removed, and emits one Python type or abstains.
3. **Local model with caller evidence** additionally sees observed classes and counts from the same caller analysis as the static rule.

All three conditions use every measured parameter with an empty native prediction. The reference is the developer's full normalized annotation, including generic arguments and union members. Wrong answers, deliberate abstentions and invalid responses are counted separately. We report both agreement among answers and the fraction of all empty slots recovered. Predictions at previously answered positions are preserved. A mismatch can still be a type that works on observed calls.

The original ten packages contain 6,037 such positions and informed the design. For an independent check we selected packaging 23.2 and pluggy 1.3.0 before obtaining their baseline or model outcomes. Both have typed Python implementations and exercise different tasks. We ran the pinned upstream QuAC on both. Results for their 126 empty positions are reported separately. Selection and upstream releases are recorded in [selection.json](heldout/selection.json).

The [frozen protocol](protocol.json) uses the same model, prompt, function view, batch peers and parameter order for both model conditions. Batches contain at most 12 items from one project and one caller-evidence stratum. Only the caller field changes. This field is empty whenever no concrete argument class was recovered, including resolved call sites whose arguments all have unknown classes. Identical requests share one response, so predictions at these positions are byte-for-byte identical in both arms. Changing the caller context for a batch estimates the effect of supplying it to the group. Individual answers can also be influenced by other items within a batch.

The model runner accepts only the target's four-part identity, masked code, caller facts and batch index for transmission. It never reads scoring files. The static answers are local fields excluded from the request. A syntax check accepts a returned type string without executing it. A bare Any, object or None is invalid in the model conditions. The scorer also reports the static rules' precision after dropping bare None. Invalid responses leave slots empty, while a transport failure stops the run. Raw successful responses are indexed by the SHA-256 of the exact request body.

## Replay

Run from the repository root. Replay uses the recorded responses and makes no model requests. The scoring command uses the hash-verified wheels for the ten archived projects, their pinned scoring dependencies, and the two new releases.

```sh
python3 -B abstention_study/run.py --cohort development
python3 -B abstention_study/run.py --cohort heldout
python3 -B abstention_study/score.py --wheels-dir "$DEV_WHEELS" --heldout-wheels-dir "$HELDOUT_WHEELS"
```

The [input manifests](manifests) record the release inventory, exact input bytes, slot order and evidence counts. Rebuild the public inputs with `prepare_inputs.py --cohort all --wheels-dir "$DEV_WHEELS" --heldout-wheels-dir "$HELDOUT_WHEELS"`. The [inference runner](run.py) supports `--plan` to count requests and `--live` to fill missing responses using the original SoCLaaS configuration. [Scored results](results.json) include project counts, paired changes, examples, cohort totals and precision/coverage trade-offs. The resource summaries are [generation_development.json](generation_development.json) and [generation_heldout.json](generation_heldout.json).
