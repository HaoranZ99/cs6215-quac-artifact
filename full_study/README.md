# Caller evidence and candidate generation for QuAC

This study evaluates both changes to type inference on all 12,379 previously scored function parameters from ten pinned Python projects. Each arm predicts a full type for the same parameter. Developer annotations are read locally during scoring. The two pilot cases and the original frozen rankings remain available for comparison.

## Methods

| Condition | Caller information | Candidate list |
| --- | --- | --- |
| Paired reranking control (R) | Original | Original |
| Caller retrieval (C) | Additional observed argument types | Original |
| Candidate generation (G) | Original | Adds union types constructed from source evidence |
| Combined (CG) | Additional observed argument types | Adds the same generated types |

The caller pass resolves direct calls, binds arguments to parameters, and records their observed types, including unknown and conflicting observations. It scans even parameters with no baseline prediction. The caller-only arm supplies additional evidence wherever the original model router can use it. A concrete type observed at a caller may be more specific than the interface declared by the developer.

The candidate builder also scans parameters with no prediction. A deterministic rule examines type-dispatch branches and admission checks. A second method shows the LLM masked source and identifiable facts such as an `isinstance` or `callable` check. It asks which facts describe accepted inputs. A program validates the IDs and combines two or more accepted types into a union. The original QuAC candidates and reference annotations are absent from the extraction prompt. The ranker receives the distinct proposed options alongside the old admissible types. A previously unrouted slot can be reopened by a new candidate. A sole admissible candidate is selected directly. Abstention during reranking retains the static fallback.

The ranking comparison groups affected parameters by project, original router eligibility, available interventions and active arms. Groups of up to four have the same peers across comparable conditions. Identical requests across arms share one response. Previously routed slots in these groups receive contemporaneous controls. Untouched parameters keep their frozen decisions in all arms. This permits a separate comparison between the new paired control and the original archived reranker. Both new stages require the original returned model version, `deepseek-v4.1-flash-1017`.

## Results

| Condition | Exact matches out of 12,379 | Repairs vs. paired control | Regressions vs. paired control |
| --- | ---: | ---: | ---: |
| Paired reranking control | 2,457 | — | — |
| Caller retrieval | 2,457 | 1 | 1 |
| Candidate generation | 2,464 | 8 | 1 |
| Both | 2,464 | 9 | 2 |

The caller facts repaired a Sphinx stream type and narrowed another correct Sphinx interface to the concrete class seen at a caller. New candidates made eight previously unavailable reference types reachable. Seven of those came exclusively from model-selected facts. One was also found by the static union rule. All conditions produced predictions for 6,342 parameters, including zero of the 6,037 the original analyzer left unpredicted. Across 278 affected slots, 33 fact-extraction requests and 164 reranking requests consumed 325,543 tokens.

## Design diagnostic on parameters with no candidates

After scoring the four conditions, we tested whether the existing caller analysis could supply a first prediction when QuAC had no candidates. Both fallback policies only act on the same 6,037 empty positions. The strict policy predicts when every resolved call supplied the same known class. It added 152 predictions, of which 117 matched the complete annotation and 35 missed. A second policy tolerates unknown arguments at some resolved calls if all classified arguments agree. It added 305 predictions, with 198 matches and 107 misses. These are alternative policies on the same baseline. Agreement at observed calls cannot establish what types an API accepts from external callers. [Results and matched decisions](caller_fallback_results.json)

The diagnostic motivates comparing a caller-only fallback, a model with masked local code, and a model with both caller evidence and local code. The comparison should use identical target parameters, retain abstentions, and report both the number of new predictions and the number of new errors. Data used for designing these policies serves as development evidence.

## Reproduce

Run from the repository root. Python 3.12 or later is recommended. The original release wheels are treated as data; the scripts parse the benchmark source without importing the applications. Preparing the wheel directory is the only source-download step. It includes the fixed dependency releases used to resolve Flask re-exports.

```sh
python3 -B full_study/sources.py prepare --wheels-dir /tmp/quac-main-wheels
python3 -B full_study/sources.py verify --wheels-dir /tmp/quac-main-wheels
python3 -B full_study/caller_study.py --wheel-dir /tmp/quac-main-wheels
python3 -B full_study/candidate_study.py --wheels-dir /tmp/quac-main-wheels
python3 -B full_study/neural_unions.py
python3 -B full_study/method_comparison.py
python3 -B full_study/score_comparison.py --wheels-dir /tmp/quac-main-wheels
python3 -B full_study/caller_fallback.py --wheels-dir /tmp/quac-main-wheels
```

The two model commands default to replay and verify each archived response against the reconstructed request digest. Their `--plan` option reports the number of affected parameters and batches. Fresh inference requires `--live`, the configured SoCLaaS endpoint, and its credentials. Identical archived requests are reused. Actual API responses are saved in [responses](responses).

[Paired scores and project-level comparisons](comparison_results.json) · [Decisions for the affected parameters](arm_predictions.json) · [Caller evidence with source locations](caller_provenance.json) · [Candidate-generation inputs](candidate_sites.json) · [Neural proposals](neural_proposals.json) · [Pinned sources](wheels.json)
