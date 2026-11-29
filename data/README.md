# Original benchmark data

`wheels/` contains the unmodified PyPI wheel files for all ten development packages, both held-out packages, and the four additional releases used to resolve imported names during scoring. The [development and scoring manifest](../full_study/wheels.json) and [held-out manifest](../abstention_study/heldout/selection.json) record exact version, original download URL, and SHA-256 for each wheel. The scoring scripts read those files directly as ZIP archives, including the historical macOS arm64 MarkupSafe wheel.

## Upstream licenses

The wheels retain their original copyright statements, licenses, and notices. The same upstream terms apply to benchmark excerpts preserved in the derived data. Consult the license files inside each archive for details and for bundled third-party components.

| Package releases | Upstream license |
| --- | --- |
| Click 8.1.6, Flask 2.3.2, IPython 8.14.0, itsdangerous 2.2.0, Jinja2 3.1.2 and 3.1.6, MarkupSafe 3.0.4, Werkzeug 2.3.6 | BSD 3-Clause |
| Blinker 1.9.0, Flake8 4.0.1, pluggy 1.3.0, pre-commit 3.3.3, urllib3 2.0.4 | MIT |
| Sphinx 7.1.0 | BSD 2-Clause |
| packaging 23.2 | BSD 2-Clause or Apache License 2.0 |
| Pylint 2.17.4 | GPL 2.0 or later |

The Pylint [corresponding source distribution](upstream-source/pylint-2.17.4.tar.gz) and its [download URL and SHA-256](upstream-source/pylint-source.json) are included alongside the wheel. All Python files in the wheel's Pylint package match their counterparts in the source distribution byte for byte. [Upstream PyPI release](https://pypi.org/project/pylint/2.17.4/)
