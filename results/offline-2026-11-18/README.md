# Offline comparison on Click, Flask and urllib3

The November 18, 2026 comparison used Python 3.13.5, the project versions from the QuAC paper, and QuAC at commit `148886944fb193ed0d061a58b2db8c812479319a`. It made no model requests. Two independent runs agreed on the first exact-match rank, repairs and remaining opportunities at every scored parameter.

| Project | Scorable parameters | At least two candidates | Top-1 → Top-5 with multiple candidates | Static repairs / regressions | Remaining Top-5 opportunities |
|---|---:|---:|---:|---:|---:|
| Click 8.1.6 | 709 | 161 | 30 → 43 | 1 / 0 | 12 |
| Flask 2.3.2 | 337 | 58 | 14 → 22 | 0 / 0 | 8 |
| urllib3 2.0.4 | 534 | 140 | 42 → 46 | 0 / 0 | 4 |
| **Total** | **1,580** | **359** | **86 → 111** | **1 / 0** | **24** |

The earlier 90% score-ratio threshold would have routed 233 positions, including eight of the 25 available exact-match opportunities. Admitting positions with at least two candidates adds 126 positions and the remaining 17 opportunities before applying the static rules.

Native QuAC matched 363 annotations across all 1,580 parameters. Static checks increased that to 364. The remaining 358 positions eligible for reranking contained 24 matching alternatives. A ranker that recovered all 24 and kept every correct static choice would reach 388/1,580, an increase of 1.52 percentage points over the static result.

## Static rules

- Trace constructor types at resolved direct calls. A candidate gets priority when the recognized caller evidence agrees, the target function does not escape as a value, the constructor type is in the candidate list, and there is no definite compatibility conflict.
- Use QuAC's bundled stubs to check supported direct method calls and known literal arguments for selected standard-library candidates. Replace the first choice only when it definitely conflicts and another candidate passes. Otherwise, keep the original order.
- Both rules use masked source and frozen candidates. The scorer reads the original annotations. The results also record checks that could not make a definite decision.

The only repair was Click's `_posixify(name)`, which calls `name.split()` without arguments. A bound `re.Pattern.split` requires a `string` argument, while `str.split()` accepts the call. The signature check promoted `str` from second place. The constructor rule found another piece of evidence in Click without changing the prediction. This run made definite method-signature judgments at one scored position in Click and one in urllib3. It made none among Flask's positions with multiple candidates. [Click parameter-level results](click/scored-parameters.json)

## Distribution of reranking opportunities

Flask had the highest concentration of opportunities, with eight across 58 positions with multiple candidates. Three session methods placed `itsdangerous.serializer.Serializer` above `flask.app.Flask` for `app`, illustrating a repeated pattern. After the static checks, Click and urllib3 had 12 opportunities across 160 positions and four across 140, respectively. This inspection used the three projects' results during development.

## Scoring and reproduction

The static runs enumerated 1,208, 840 and 969 typing positions. Scoring used only function parameters that could be uniquely aligned to a nontrivial explicit annotation. Overloads and property accessors remain in the source, while ambiguous positions are excluded from scoring. Platform-specific files and files that start a command-line interface were omitted from the temporary copy. The urllib3 PyOpenSSL and PySocks modules were not analyzed because their optional dependencies were unavailable. The 41 uniquely alignable parameter annotations in those modules are excluded. Flask scoring resolved re-exports from pinned dependencies, such as `jinja2.Template`.

Native QuAC can order tied candidates differently across processes. One uninstrumented Click baseline matched one additional annotation for that reason. Each comparison uses the candidates and native first choices from the same frozen run. The two instrumented runs agreed on exact-match judgments and static repairs at every position. [Overview](overview.json)

The following command reproduces the Flask collection in an environment with the benchmark and QuAC's dependencies installed.

```sh
python run_offline_suite.py --project flask \
  --quac-checkout /path/to/quac \
  --work-dir /tmp/quac-flask-work --output-dir /tmp/quac-flask-results
```

- [Click summary](click/summary.json) · [Flask summary](flask/summary.json) · [urllib3 summary](urllib3/summary.json)
- Each project's `static-decisions.json` records the static evidence. `scored-parameters.json` contains the original annotations and parameter-level scores.
