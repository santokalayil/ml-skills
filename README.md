# ml-skills

Skills for data science, machine learning and related engineering work with a coding agent.

The "ml" in the name is a loose label, not a limit: this repository holds skills for machine learning and also for nearby work such as performance optimization of the code and services around models.

| Skill | What it does |
|---|---|
| [ml-workflow-router](skills/ml-workflow-router) | Router, common safeguards (C1 to C11) and modules for tabular, time series, clustering, text, image and audio. |
| [optimize-performance](skills/optimize-performance) | Measured speed-up of slow code or services: profile, algorithms, I/O and caching, concurrency, constant factor, optional Rust port; includes AI-agent pitfalls, LLM/RAG latency and production-readiness checks. Not machine-learning specific. |

Each skill lives in `skills/<name>/` with its own `SKILL.md`, scripts and tests. The LLM prompt-tuning workflow is a separate repository: `prompt-tuning-workflow`.
