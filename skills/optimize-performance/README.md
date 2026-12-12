# optimize-performance

A skill for a coding agent that makes slow code or services faster in a measured, ordered way: profile first, fix algorithmic complexity, then I/O, caching and concurrency, then constant-factor gains (vectorize, JIT, native port with fast-anything), and prove behaviour is unchanged.

- `SKILL.md`: the skill text (single file). Works as an Agent Skill in Claude Code and GitHub Copilot (`.claude/skills/`, `.github/skills/` or `.agents/skills/`).

It also covers pitfalls when an AI agent does the optimizing, a measurement protocol, LLM/RAG/agent latency and cost, and production-readiness checks (container limits, cache stampede, cold start, rollout and rollback). The sources are listed at the end of `SKILL.md`.

Not tested by scripts or simulations. Benchmark figures quoted in the skill come from the cited papers and vendor documentation and may change as models and tools change.
