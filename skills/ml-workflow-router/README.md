# ml-workflow-router

A reusable ML workflow for a coding agent: a router, a common core (C1 to C11) and modules for tabular, time series, clustering, text, image and audio data.

- `SKILL.md`: the skill text (single file).
- `scripts/`: helper scripts (`compare_programs.py`, `compare_metric.py`, `check_assumptions.py`, `ts_backtest.py`, `cluster_check.py`), tested on synthetic data only.
- `tests/`: the synthetic simulations used to test them.
- `docs/ml-workflow-artifact.html`: the full Malayalam reference page with 74 sources (open in a browser).

Text, image, audio and reinforcement learning are guidance only; no scripts exist for them. `eval_test.py` and `make_report.py` are written by the agent per project.
