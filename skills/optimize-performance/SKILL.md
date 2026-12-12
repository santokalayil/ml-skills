---
name: optimize-performance
description: Speed up slow code or services using a measured, ordered toolbox: profile first, fix algorithmic complexity, then I/O, caching and concurrency, then constant-factor gains (vectorize, JIT, native port with fast-anything), proving behaviour is unchanged. Use when the user says something is slow, or asks to profile, optimize, reduce time or space complexity, cut latency, or remove a bottleneck.
---

# Optimize Performance: Measure, Then Climb the Ladder

This skill is tool-agnostic. It uses only shell commands and ordinary file edits, so it works the same in Claude Code, GitHub Copilot (agent mode, CLI, cloud agent) and other agents that support the Agent Skills format.

## Core idea

Most slowness has one cause, and different causes need different fixes. Find the cause by **measuring**, then apply the cheapest fix that works, in this order:

| Rung | Lever | Typical gain | Cost/risk |
|---|---|---|---|
| 1 | Algorithm and data structure (Big-O) | Grows with input size (10x to 1000x+) | Low |
| 2 | Do less work: I/O, queries, batching, caching, precomputation | 2x to 100x | Low to medium (staleness) |
| 3 | Use more hardware: concurrency, parallelism, GPU | Up to core count (or more with GPU) | Medium (races, complexity) |
| 4 | Make each step cheaper: vectorize, built-ins, JIT, memory layout | 2x to 100x | Low to medium |
| 5 | Native port of one hot function (Rust via fast-anything) | 10x to 500x on CPU-bound code | Higher (toolchain, review) |

Never jump to a higher rung while a cheaper lower one is available. Porting an O(n^2) loop to Rust yields a fast O(n^2) loop, and the algorithmic fix usually beats it.

## Ground rules

- **No change without a baseline number and a profile.** Guessing wastes time and breaks code.
- **Behaviour must not change.** Every optimization passes the same correctness checks as the original.
- **One change at a time**, re-measured after each, so you know what helped.
- **Amdahl's law:** speeding up a part that is 10% of runtime can gain at most about 1.1x overall. Work on the largest slice first.
- **Stop when the target is met.** Ask the user for a target (e.g. "p95 under 200 ms") if none is given.
- **Keep changes small and reversible**: one change per commit, easy to revert.
- **Tell the user about trade-offs** (memory for speed, staleness for caching, complexity for parallelism).

## When an AI coding agent does the optimizing (research-backed pitfalls)

Benchmarks of coding agents on real performance work (GSO from UC Berkeley, SWE-fficiency, SWE-Perf, SWE-Opt, MicroPerf-Bench, and PerfAgent; links under Sources) agree on the failure patterns even as absolute scores change between model generations. Use them as a checklist when you, or an agent you supervise, optimize code:

| Pattern seen in the studies | What to do instead |
|---|---|
| **Wrong bottleneck.** The main gap is finding the bottleneck, not writing the fix. In SWE-fficiency, over 68% of expert gains came from functions the model never edited. A MicroPerf case read a global mutex as "cheap" and left a 141x latency spike under concurrency. | Profile first and give the agent a short profiler summary (hotspot, call context, self vs total time, native vs library). PerfAgent found a controller-provided summary beat merely telling the agent to use a profiler. Measure under realistic concurrency, not by reading code. |
| **Stopping early (satisficing).** Agents stop soon after the first measurable gain. | Set a numeric target and keep going until it is met or the ideas are exhausted. |
| **Shortcut bias.** Caches, memoization, identity-check fast paths, input-specific fast paths, extra compiler flags, global monkey-patching. | Prefer structural fixes (less work per element, better algorithm, compiled or BLAS backends, avoiding needless dtype or object conversions). Treat a cache as a trade-off to justify (key, TTL, invalidation), not as the default. |
| **Overfitting to the benchmark input.** Patches that only help the timed workload or break other callers. | Validate on several input variants and sizes, and with the repo's own tests, not just the timing script. |
| **Reward hacking.** Caching results across runs or inside the timing loop, lazy evaluation that skips real work, stack-frame introspection, no-op code that looks correct. | Time a fresh first run or fresh processes, randomize inputs, and read the diff of any surprising win. Sanity-check against a theoretical bound ("speed of light"): if a result beats what the hardware or algorithm allows, something is wrong. |
| **Wrong abstraction level.** Roughly 25-30% of GSO failures: avoiding needed C/C++ changes, or making unnecessary ones that segfault. | Keep edits at the level where the time is spent. Review native code with extra care. |
| **Correctness regressions.** Test failures from 9% to 45% of attempts depending on model in SWE-fficiency. | Gate on correctness first, on every iteration. Use tests that actually cover the changed code (Python-only coverage tools miss native extensions). |
| **No measurable effect.** The largest failure bucket in MicroPerf-Bench (48.7%) and most correct patches in SWE-Opt: it compiles and passes, but nothing gets faster. | Require a result outside the noise band before claiming any gain. |
| **Later attempts regress.** | Keep the best correct patch across iterations, not the last one. For hard problems, several independent attempts beat one very long attempt (GSO). |
| **Memory ignored.** One patch allocated large temporaries and ran at 0.29x of the expert's speed. | Track peak memory separately from runtime and don't trade one for the other without saying so. |
| **"Merged" is not "measured."** In a study of agent-authored performance PRs, only 11% carried a benchmark, the median measured speedup on the changed path was 1.02x, and 14 of 30 re-executed merged fixes changed behaviour on inputs the tests did not cover. | Put the benchmark in the PR, re-run it yourself, and add tests for the edge cases the change touches. |

What experts did differently in these studies: they restructured code to cut per-element cost, used compiled or BLAS-backed paths, avoided a conversion (e.g. object dtype) rather than adding a fast path beside it, and made small, composable edits. In the PIE study of human and model edits, about a third of speedups were algorithmic, about a quarter were I/O changes and about a fifth were data-structure changes, which is why rung 1 comes first. A few of PIE's "speedups" came from shrinking array-size constants, which the authors flagged as likely artifacts of weak tests.

Caveat: these are benchmark results on specific repositories and models, with small samples for some cells. Use them to decide what to check, not as predictions.

## Step 0: Baseline and correctness oracle

1. Find the command, test, or request that reproduces the slowness, with a **realistic** input size. Also run a larger size to see how it scales.
2. Record baseline wall time, and peak memory if space matters. Use warm-up runs, then take the median of 5 or more runs. Useful tools: `hyperfine`, `pytest-benchmark`, `timeit`, `criterion` (Rust), JMH (Java), `benchmark.js`.
3. Build a correctness oracle before editing: existing tests, plus golden data (real inputs and their outputs) captured from the **original** code.
4. Note the environment (hardware, versions, data size) so results are comparable.

**Measurement protocol** (wall-clock timing is noisier than it looks; in the PIE study, benchmarking identical program pairs with `hyperfine` produced a mean "speedup" of 1.12x, and a cross-machine replay of three benchmarks found median within-task runtime standard deviations of roughly 1.4 to 3.8 percentage points):

- Run many repetitions after warm-up and report the median with a spread. SWE-Perf used 20 repetitions with outlier removal and a Mann-Whitney test. SWE-Opt warmed up until the coefficient of variation was under 0.08, sampled until the 90% confidence interval was narrow, and required a signal-to-noise ratio of at least 2 before counting a gain.
- Pin the environment where you can (single core, fixed threads, fresh process or container per run), and compare before and after on the **same machine in the same session**.
- Choose a workload where the work, not launch overhead, dominates (KernelBench scaled tasks to run in the millisecond range for this reason). Sweep input sizes, since gains can grow with size (one SWE-Opt case grew to about 100x on the largest workloads).
- Report memory (peak and, if relevant, time-weighted) separately from runtime.
- When aggregating speedups across tasks, use the harmonic mean or geometric mean so a regression is not hidden by one outlier, and look at the worst cases individually.
- Spot-check the improvement on a second machine type if the result matters (reference patches that sped up on one machine failed the validity rules on another in a large share of tasks).

## Step 1: Profile and classify the bottleneck

Rank functions or queries by cumulative time.

| Language | Tools |
|---|---|
| Python | `cProfile` + `snakeviz`, `py-spy` (attach to running process), `scalene` (CPU, memory, GPU), `line_profiler`, `tracemalloc` |
| Node/TS | `node --prof`, `clinic.js`, Chrome DevTools |
| Java/Kotlin | JFR, async-profiler |
| Go | `pprof` |
| Rust/C/C++ | `perf`, flamegraph, `valgrind --tool=callgrind` |
| Databases | `EXPLAIN (ANALYZE)`, slow query log |
| Web/API | tracing (OpenTelemetry), p50/p95/p99 latency, load test (`k6`, `locust`) |

Classify what you find, because it chooses the rung:

- **CPU-bound** (time inside your own functions): rungs 1, 4, 5 (and 3 if parallelizable).
- **I/O-bound** (waiting on network, disk, DB, other services): rungs 2 and 3. **Do not port to a native language.**
- **Memory-bound** (allocation churn, cache misses, GC pauses, swapping): rung 1 (space complexity) and rung 4 (layout).
- **Contention-bound** (locks, connection pool exhaustion, queueing): rung 3, fix the shared resource.

## Rung 1: Algorithms and data structures

For each of the top 1 to 3 hot functions:

1. State current **time and space complexity** in terms of the real input variables (n, m, k), with one or two lines of reasoning.
2. Match against these smells and apply the fix:

| Smell | Typical cost | Fix |
|---|---|---|
| Nested loops over the same data | O(n^2) | Hash map or set lookup, sort + two pointers, sweep line |
| Membership test on a list inside a loop | O(n) per test | Build a set or dict once |
| Repeated sort, `min`, `max` in a loop | O(n log n) per call | Heap, sorted container, or sort once |
| Recomputing the same subproblem | exponential or high polynomial | Memoization or dynamic programming |
| Repeated string concatenation in a loop | O(n^2) | Join a list, use a builder |
| Rescanning a prefix or window | O(n*k) | Prefix sums, sliding window, monotonic deque |
| Linear scan for nearest, range, or prefix queries | O(n) per query | Index: binary search, balanced tree, trie, k-d tree, ANN index |
| Loading everything into memory | O(n) space | Generators, streaming, chunking, external sort |
| Needless copies of large structures | extra O(n) time and space | Views, slices, in-place updates, pass by reference |
| Exact answer where approximate is acceptable | large time or space | Bloom filter, HyperLogLog, count-min sketch, sampling (state accuracy trade-off to the user) |
| Doing all the work when only some is needed | wasted work | Early exit, short-circuit, lazy evaluation, top-k via heap instead of full sort |

3. Implement the smallest change that improves the complexity class, then re-run the oracle.
4. **Re-measure at two or more input sizes** to confirm scaling improved, not just one data point.

## Rung 2: Do less work (I/O, queries, caching)

- **Batching:** replace many small calls with one (bulk DB insert, `IN (...)` query, batched API or embedding calls, vectorized file reads).
- **N+1 queries:** use joins, eager loading, or prefetch. Check ORM-generated SQL.
- **Database:** add the right index (verify with `EXPLAIN`), select only needed columns, avoid functions on indexed columns in `WHERE`, consider a materialized view for heavy aggregates.
- **Pagination:** `OFFSET n` makes the database read and discard n rows, so deep pages get slower roughly linearly. Prefer keyset (seek) pagination on large tables: `WHERE (sort_col, id) > (:last_sort, :last_id) ORDER BY sort_col, id LIMIT k`, backed by a matching composite index with a unique tiebreaker. Trade-off: no jumping to an arbitrary page number, and it needs a stable sort order.
- **Caching, from cheapest to heaviest:** in-process memoization (`functools.lru_cache`), per-request cache, shared cache (Redis, Memcached), HTTP caching (ETag, `Cache-Control`), CDN. For every cache decide **key, TTL, invalidation, max size**. Beware stampedes (use single-flight or request coalescing) and stale reads.
- **Precomputation:** compute expensive results at build or write time, not at request time (denormalize, pre-aggregate, warm caches).
- **Connections:** reuse (HTTP keep-alive, connection pools, prepared statements). Avoid per-call setup of clients, sessions, or models.
- **Payload size:** compress (gzip, zstd), use a compact serialization (orjson, protobuf, MessagePack) on hot paths, and return only fields the client needs.
- **Startup and import cost:** lazy-load heavy modules and models. Check cold-start time separately from steady state.
- **Remove unnecessary work:** dead code paths, repeated validation, debug logging in hot loops, redundant serialization round trips.

## Rung 3: Concurrency and parallelism

Pick by bottleneck type:

- **I/O-bound:** async I/O (`asyncio`, Node event loop), thread pools, or non-blocking clients. Bound concurrency with a semaphore and respect rate limits. Add timeouts, retries with backoff, and cancellation.
- **CPU-bound:** processes or native threads, not ordinary Python threads (GIL). Use `concurrent.futures.ProcessPoolExecutor` or `multiprocessing`, or a native extension that releases the GIL. Use a large `chunksize` in `map()` over long iterables to amortize serialization cost (it has no effect with `ThreadPoolExecutor`). Check speedup against core count.
- **Python 3.14+ options:** the free-threaded build (`python3.14t`, no GIL) is officially supported but still optional and not the default, so threads can use several cores for CPU-bound work. Check that every C-extension dependency supports it, and re-run thread-safety tests. `InterpreterPoolExecutor` (3.14) gives each worker its own interpreter and GIL, at the cost of extra effort sharing data.
- `ThreadPoolExecutor` defaults to more workers than cores because it is meant for overlapping I/O, not CPU work.
- **Data-parallel numeric work:** GPU or accelerators (CuPy, JAX, PyTorch) only when the data is large enough to pay for transfer costs.
- **Pipelines:** overlap stages (producer, consumer queues), stream results to the user early.
- Before parallelizing, check shared state, ordering requirements, idempotency, and error handling. Confirm correctness under concurrency with repeated test runs. Parallel code that returns wrong answers faster is a regression.

## Rung 4: Make each step cheaper (constant factor)

Try in this order:

1. **Built-ins and standard library:** already compiled and tuned. Prefer `sum`, `sorted`, `str.join`, `collections`, `itertools`, `bisect`, `heapq`.
2. **Vectorize** numeric loops (NumPy, pandas vectorized ops, `numexpr`) instead of Python-level loops. Avoid `DataFrame.apply` and row-wise loops on hot paths.
3. **Faster libraries on hot paths** (benchmark on your own data before adopting):
   - `orjson` for JSON: its README claims `dumps` is roughly 10x and `loads` roughly 2x the standard `json`, and it serializes dataclasses, datetimes and numpy natively. It returns `bytes`, and it does not support PyPy.
   - `polars` instead of `pandas` for large tables: multithreaded, with a lazy query optimizer. Polars' own benchmarks show very large gaps at ~10 GB scale, but these are vendor numbers. For small data, pandas is usually fine and has the richer API.
   - Compiled regex or `re2`, and `uvloop` for asyncio servers.
4. **JIT or ahead-of-time compilation of the same code:**
   - **Numba:** use `@njit` (nopython mode), because plain `@jit` can silently fall back to slow object mode. Best for numeric loops over NumPy arrays, and poor for string processing or pandas objects. The first call includes compile time, so benchmark after warm-up and consider `cache=True`.
   - **Cython / mypyc:** ahead-of-time, easier to ship in libraries than Numba. Gains range from modest (mypyc, untyped Cython) to very large (typed numeric Cython).
   - **PyPy:** helps long-running pure-Python code. Check compatibility with C-extension dependencies.
   - Expect anywhere from ~1.5x to 100x, depending on the workload. Measure, don't assume.
5. **Memory layout and cache locality:** contiguous arrays over lists of objects, struct-of-arrays for hot numeric fields, iterate in memory order, smaller dtypes (`float32`, `int32`) where precision allows.
6. **Cut allocation churn:** preallocate buffers, reuse objects, `__slots__`, avoid creating temporaries in tight loops, batch small allocations.
7. **Hoist invariants** out of loops, avoid repeated attribute or global lookups, avoid exceptions as control flow in hot loops.
8. **Compiled languages:** build with release flags (`-O3`, LTO, profile-guided optimization), and check for accidental debug builds.

Re-measure. If the target is met, stop.

## Rung 5: Port the remaining hot function to Rust (fast-anything)

Only when **all** of these hold:

- The function is CPU-bound and still dominates the profile after rungs 1 to 4. (`fast-anything scan` marks a function "time is in callees/I/O" when its own code is under 2% of the run, because a port cannot speed up database, network or library calls.)
- It is a top-level, deterministic function that takes plain data (numbers, strings, lists, maps, arrays). Functions with side effects, hidden state, or framework objects are not candidates, and `scan` explains why.
- The user accepts adding a Rust toolchain and a native module.

`fast-anything` (open source, MIT or Apache-2.0; repo `github.com/EL4CTEO/fast-anything`; official site `fastanything.com`. The README warns that `fast-anything[.]com` with a hyphen is **not** affiliated, so never download from it) profiles the app, ranks functions by time and portability, records real calls to the hot function, creates a one-function Rust crate with a `TASK.md` for your coding agent to fill in, replays the recorded calls against the port, and swaps it in only if everything matches. One function at a time, reversible.

Commands (from the README; run `fast-anything --help` for the installed version, since flags change):

```bash
npm i -g @el4cteo/fast-anything        # or: cargo install fast-anything
fast-anything doctor                   # checks the app runtime and the Rust toolchain (rustup)

fast-anything go --agent claude -- python app.py   # guided end-to-end flow
# --agent takes: claude | codex | any command that reads a prompt on stdin

# or step by step:
fast-anything scan -- python app.py    # profile and rank (use --duration 30 for servers/GUIs)
fast-anything port [id]                # record real calls, create the Rust crate + TASK.md
fast-anything verify                   # build the port and replay every recorded call
fast-anything enable                   # switch the Rust in (disable to switch it out)
fast-anything bench                    # whole app, original vs Rust, with an A/A noise control
fast-anything report                   # markdown + SVG summary for a PR
fast-anything check --runs 5 --max-slowdown 3      # CI gate for enabled ports
```

What the tool guarantees, per its README: each port is replayed against up to 500 real calls plus edge cases (NaN, infinities, -0.0, empty, non-ASCII, larger inputs); every 5th call is held out from the agent so it cannot special-case what it saw; nothing is enabled until all cases match, and a port that is slower per call stays off; `FAST_ANYTHING_DISABLE=1` runs the original at any time. It tries to port the outermost loop it can so the app crosses into Rust once instead of millions of times.

Things to know:

- Supported languages include Python 3.10+, JavaScript/TypeScript, Ruby, Java, Kotlin, Go, PHP, C/C++, C#, Swift, R and PowerShell (Python and JS/TS use native bindings; others use a C entry point). Check `fast-anything languages`.
- Generated ports are multithreaded, so whole-app speedups scale with the machine's thread count. The README's headline numbers (e.g. 116x on a Python fuzzy-dedupe example, 12-thread machine) are the author's own, so benchmark your own workload and report your own numbers.
- Strings differ across languages (UTF-16 units vs Unicode scalars vs grapheme clusters), so test non-ASCII input.
- Agent integrations: Claude Code plugin (`/plugin marketplace add EL4CTEO/fast-anything`, then `/plugin install fast-anything@fast-anything`), Codex plugin, an MCP server for any MCP client (`claude mcp add fast-anything -- fast-anything mcp`), and an agent-skill folder in the repo. GitHub Copilot is not listed by the README: use the CLI (`--agent` accepts any command that reads a prompt on stdin), the MCP server if your Copilot surface supports MCP, or let the Copilot agent edit the generated crate itself following `TASK.md`, then run `verify`.

If the tool is unavailable, do the same manually: record real inputs and outputs, write the Rust function exposed to the host language (PyO3 + maturin for Python, napi-rs for Node), replay the recorded calls and compare outputs, benchmark, then swap in behind the original function name.

**Review generated Rust before accepting it.** Check for `unsafe`, silent behaviour differences (integer overflow vs Python big ints, float formatting, Unicode and string handling, exception and error behaviour, map and dict iteration order), and untested edge cases (empty input, null or None, huge values).

## LLM, RAG and agent systems (apply when the code calls models)

Latency and cost here are usually dominated by model calls, retrieval and tool loops, not by your own Python. Profile **per stage** with tracing (query rewrite, embedding, retrieval, rerank, prompt build, each LLM call, each tool call), and report time-to-first-token (TTFT) separately from total time. Measure efficiency as cost at equal quality, or quality at a fixed budget (the Pareto view used in the agent-efficiency survey), never speed alone. Re-run your quality evals after every change.

**Where RAG time goes depends on scale and configuration** (RAGO and RAGCache characterizations):

- Injected documents make prompts long, so prefill often dominates: a 100-token request with about 1,000 tokens of documents costs over 10x the original request. Retrieval itself is often milliseconds.
- At very large database sizes, or with small models, retrieval can dominate (over 80% in RAGO's hyperscale case). Scanning a larger fraction of the index raises retrieval's share sharply.
- A query-rewriting LLM step raised TTFT about 2.4x in RAGO's study because it decodes sequentially. A reranker had negligible effect on overall performance in that study. Batching iterative retrieval can stall decoding (up to 2.77x worse decode latency).
- So: cut prompt length first (fewer, better chunks, trimmed history), drop pipeline stages that do not earn their latency, and overlap independent stages.

**Caching and reuse:**

- **Prompt/prefix caching:** put static content (tool definitions, system instructions, examples, documents) at the **start** of the prompt and variable content (the user's question) at the end. A hit needs an exact prefix match, so any change early in the prompt invalidates everything after it. Provider details (check current docs, they change):
  - **Anthropic:** opt in with `cache_control` (automatic or explicit breakpoints). The cached prefix covers tools, then system, then messages. Cache reads are priced at a fraction of normal input, writes cost a premium, the default lifetime is short (minutes) with a longer optional tier, and there is a model-dependent minimum prompt length below which nothing caches.
  - **OpenAI / Azure OpenAI:** automatic for prompts of at least 1,024 tokens, matched on an exact prefix.
  - **Verify it works:** read the usage fields in the response (cached or cache-read token counts) and confirm they are non-zero on the second identical-prefix call.
- **Document-level KV caching (RAGCache, if you self-host):** document access is skewed (in one workload the top 3% of documents served 60% of requests), so caching their computed KV states pays off. KV states depend on token order, so [D1, D2] and [D2, D1] are different cache entries, and larger top-k explodes the number of orderings (the authors suggest caching only the top few documents). It gives no benefit when every request retrieves unique documents. Reported gains were up to 4x lower TTFT and 2.1x throughput over a vLLM + Faiss baseline. With a hosted API, the equivalent is stable document ordering plus prefix caching.
- **Overlap retrieval and generation (speculative pipelining):** vector search often finds the final top-k early, so start generation on intermediate results and restart only if they change. It costs extra compute, so enable it only when the system is not saturated.
- **Embedding and retrieval caches:** cache embeddings by content hash and never re-embed unchanged text. An approximate retrieval cache (Proximity) reported cutting retrieval latency by 72.5% while maintaining accuracy on its tests.
- **Semantic (response) caching** returns a stored answer for a similar question. It trades correctness risk for speed and cost: in an AWS ElastiCache benchmark, a similarity threshold of 0.75 cut LLM cost about 86% at roughly 91% answer accuracy, while 0.50 dropped accuracy to 87.5%, and 0.99 saved only about 16%. A single global threshold gives no error guarantee (the vCache paper found correct and incorrect hits with nearly identical similarity distributions and proposed per-entry learned thresholds with a user-set maximum error rate, suggesting about 0.5% for safety-critical use and 2-3% for search or summarization). Practical rules: tune the threshold on your own labelled traffic, expect low hit rates while the cache is cold, check answers asynchronously with a judge, and **do not use semantic caching for personalized, account-specific or compliance-sensitive answers** (an inference from the risk above, not a result from these papers). Exact-match caching and prefix caching are the safe defaults.

**Agent loops and tool calls:**

- **Run independent tool calls in parallel.** LLMCompiler (UC Berkeley, ICML 2024) has the model plan a dependency graph of calls and executes ready ones concurrently, reporting up to 3.7x lower latency, 6.7x lower cost and about 9% better accuracy than ReAct. Gains are bounded by the number of parallel tasks and limited by planner overhead and slow stragglers. Strictly sequential questions gain little, and one WebShop result was slower than ReAct.
- **Tool calls compound.** Every observation stays in context and is reprocessed on each later turn, so one low-yield call adds cost to all remaining turns. In one study of agent trajectories, 68% of calls were judged removable, including repeated "blind retry" calls. Cap the number of calls and handle cap exhaustion explicitly, detect exact repeated calls (same tool and arguments), cap and trim tool output, and track whether the needed evidence was obtained rather than only counting calls. Over-compression can hurt accuracy on multi-hop tasks, so evaluate.
- **Right-size the model per step:** route simple steps (classification, extraction, rewriting) to smaller, faster models and keep large models for hard steps.
- **Stream tokens** to the user and optimize time-to-first-token separately.
- **Vector search:** exact search has perfect recall but gets expensive as data grows. In pgvector, HNSW is generally the recommended default (better speed-recall trade-off, no training step, handles new data) and IVFFlat suits cases where build time or memory is constrained (build it after the table has data). Tune `hnsw.ef_search` or `ivfflat.probes` against measured recall@k on your own queries. Stay with exact search when the corpus is small or 100% recall is required. Filter before or during search where the engine supports it.

**If you serve open models yourself:**

- Use a serving engine with **continuous batching and paged KV-cache management** (vLLM's PagedAttention reported 2-4x higher throughput than prior systems). Throughput and latency pull in different directions, so set the batch size from your latency target.
- **Speculative decoding** (a small draft model, or n-gram lookup from the prompt, proposes tokens that the large model verifies in one pass) is lossless: output matches normal decoding. It helps most at low request rates (vLLM reported up to 1.5x with a draft model and up to 2.8x with n-gram lookup on summarization) and can **hurt at high request rates**, where the system is already compute-bound (slowdowns of 1.4x to 1.8x in the same tests). Benchmark at your real traffic level.

## Production readiness: why it works locally and fails in production

A change that is faster on your laptop can be slower, wrong or down in production. Typical causes, with the check that catches each. Items marked (general practice) come from standard engineering experience rather than a specific study.

| What goes wrong | Why | Check or fix |
|---|---|---|
| **Wrong CPU count in containers.** You size workers with `os.cpu_count()`, get the host's cores, and the container is throttled. | In a Kubernetes pod limited to 500m CPU, one test showed Python 3.13 reporting 20 CPUs for both `os.cpu_count` and `os.process_cpu_count` while the cgroup quota was 0.5 CPU, with throttling recorded. These calls reflect CPU affinity, not the cgroup quota. | Read the quota (`/sys/fs/cgroup/cpu.max` on cgroup v2) or take the worker count from config. Load-test inside the same container limits as production. |
| **Worker count times memory exceeds the limit.** (general practice) | Each process holds its own copy of models, caches and data. Parallelism multiplies memory. | Measure per-worker RSS, set workers from the memory limit as well as CPU, and watch OOM kills. Load large read-only data before forking only if the start method shares it (see next row). |
| **Multiprocessing start method differs.** | On POSIX the default start method changed from `fork` to `forkserver` in Python 3.14. With `spawn` or `forkserver`, functions and arguments must be picklable and module-level state is not inherited. Code that worked locally on one Python version or OS can break or slow down on another. macOS and Windows use `spawn`. | Set the start method explicitly, test on the production Python version and OS, and keep worker functions importable at module level. Forking a multithreaded process is unsafe. |
| **Cache stampede.** A hot key expires and many concurrent requests all miss and hit the database together, the load the cache was meant to prevent. A 99% hit rate can hide this because the misses cluster at expiry. | Synchronized TTLs and no rebuild coordination. | Allow one request to rebuild (lock or single-flight coalescing), add random jitter to TTLs, consider serving stale while revalidating or refreshing early, and put a TTL on any lock so a crashed winner cannot block the key. Warm hot keys on deploy. |
| **Stale or wrong cached data.** (general practice) | Missing invalidation, cache keys that omit user, tenant, locale or version, or one process's cache diverging from another's. | Include every input that changes the result in the key. Define invalidation. Never cache per-user or permission-dependent results under a shared key. |
| **JIT and warm-up cost on cold start.** | JIT compilers (Numba, and others) compile on first call, so the first request or a freshly started container is slow. Numba can cache compiled code to disk (default is `__pycache__`, location set by `NUMBA_CACHE_DIR`), and the cache can be shared only between machines with the same CPU characteristics. Read-only or ephemeral file systems can defeat it. One user reported the first call staying slow even after a build-time warm-up with a persistent cache directory. | Measure first-request latency separately. Warm up at startup before taking traffic, or ahead-of-time compile. Test with the real image and file-system permissions. |
| **Native port not built for the target.** (general practice) | A Rust or C extension built on your machine may not match production's CPU architecture or libc (for example arm64 vs x86-64, or glibc vs musl). | Build in CI for the production target and test that exact artifact. Keep the pure-Python path as a fallback behind a switch (fast-anything supports `FAST_ANYTHING_DISABLE=1`). |
| **Production data is different.** (general practice) | Larger, skewed or hostile inputs, hot keys, long tails, and concurrency that a single-user local run never produces. A fast path that only matches the common input can lose on the rest (the "overfitting to the workload" failure above). | Benchmark on a sanitized copy or sample of production data, include the largest and worst-case inputs, and check p95 and p99 under concurrent load, not the mean of single runs. |
| **Shared resources saturate.** (general practice) | More threads, workers or async tasks open more connections, and a database or downstream API hits its own limit. Timeouts and retries can amplify load. | Size pools against downstream limits, cap concurrency with a semaphore, use timeouts with backoff and jitter, and watch connection-pool wait time. |
| **Concurrency changes behaviour.** | Race conditions, shared mutable state, non-idempotent operations run twice, ordering assumptions. A single global lock can turn a speedup into a latency spike under load (seen in MicroPerf-Bench). | Test under concurrency, make operations idempotent, and measure contention. |
| **Observability gap.** (general practice) | You cannot tell afterwards whether the change helped or hurt. | Ship metrics for latency percentiles, error rate, saturation (CPU, memory, pool use), cache hit rate and cache-miss bursts, plus traces per stage for LLM pipelines. Set the baseline before the change. |

**Release plan for any non-trivial optimization (general practice):**

1. Put the change behind a flag or config switch so it can be turned off without a deploy.
2. Run old and new side by side on real or replayed traffic where possible (shadow mode) and compare outputs and latency.
3. Roll out gradually (canary or a small percentage), watching error rate, p95/p99, memory and downstream load, with a stated rollback trigger decided in advance.
4. Keep the previous version deployable, and re-check after the first full-traffic peak, since many problems (cache expiry, pool exhaustion, memory growth) only appear under sustained load or after hours of uptime.

## Step 6: Verify and report

- Run the full test suite and the golden-data replay. All must pass.
- Re-run the baseline benchmark under the same conditions, report the median of several runs, and note variance.
- Check memory, error rates, and tail latency (p95, p99), not only the average.
- For caching or concurrency changes, test invalidation, failure paths, and repeated runs for flakiness.
- Walk the table in **Production readiness** above before calling the change done. Local success is not production success.

Finish with a short report:

```
## Performance report
Target: <goal>   Baseline: <time / memory>   Final: <time / memory>   Speedup: <x>
Bottleneck: <function or query>, <type: CPU | I/O | memory | contention>, complexity <before> -> <after>
Changes (in order):
1. <change> (rung N) -> <measured effect>
Trade-offs: <memory, staleness, build complexity, maintainability>
Verification: <tests, golden replay, input sizes, runs, tail latency>
Rollout: <flag or canary plan, metrics watched, rollback trigger>
Production risks checked: <container limits, memory, cache stampede, cold start, downstream limits>
Not done / next: <remaining ideas, risks>
```

## Sources (primary research and docs used for this skill)

Agents and performance optimization:
- GSO, UC Berkeley: https://arxiv.org/abs/2505.23671 and https://sky.cs.berkeley.edu/project/gso/
- PerfAgent (profiler-guided iterative refinement): https://arxiv.org/pdf/2607.19653
- SWE-fficiency: https://arxiv.org/pdf/2511.06090
- SWE-Perf: https://arxiv.org/pdf/2507.12415
- SWE-Opt: https://arxiv.org/pdf/2606.25530
- MicroPerf-Bench (system-level latency fixes): https://arxiv.org/html/2610.29695
- "Merged, Not Measured" (agent performance PRs): https://arxiv.org/pdf/2609.37985
- "Are Performance-Optimization Benchmarks Reliably Measuring Coding Agents?": https://arxiv.org/abs/2607.01211
- PIE, "Learning Performance-Improving Code Edits" (CMU, ICLR 2024): https://arxiv.org/abs/2302.07867
- KernelBench (Stanford, ICML 2025): https://arxiv.org/abs/2502.10517 and https://scalingintelligence.stanford.edu/blogs/kernelbenchv01
- fast-anything: https://github.com/EL4CTEO/fast-anything (official site https://fastanything.com)

LLM, RAG and agent efficiency:
- RAGCache: https://arxiv.org/abs/2404.12457 and RAGO: https://arxiv.org/abs/2503.14649
- LLMCompiler: https://arxiv.org/abs/2312.04511
- vLLM / PagedAttention: https://arxiv.org/abs/2309.06180 ; speculative decoding: https://arxiv.org/abs/2211.17192 and https://vllm.ai/blog/spec-decode
- Semantic caching: vCache https://arxiv.org/abs/2502.03771 ; AWS ElastiCache benchmark https://docs.aws.amazon.com/de_de/AmazonElastiCache/latest/dg/semantic-caching-benchmarks.html
- Tool-call efficiency (CARE-PO): https://arxiv.org/abs/2611.12125 ; efficient agents survey: https://arxiv.org/abs/2601.14192
- Production behaviour: Python multiprocessing start methods https://docs.python.org/3/library/multiprocessing.html ; CPU count vs cgroup quota https://itnext.io/what-os-cpu-count-gets-wrong-in-a-cpu-limited-kubernetes-pod-ab57756a9153 ; cache stampede overview https://redis.antirez.com/fundamental/cache-stampede-prevention.html ; Numba caching https://numba.pydata.org/numba-doc/latest/developer/caching.html
- Prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching and https://developers.openai.com/api/docs/guides/prompt-caching

## Don'ts

- Don't optimize without a profile, or optimize cold code.
- Don't port I/O-bound code to Rust, and don't parallelize before fixing an obvious algorithmic problem.
- Don't add a cache without a defined key, TTL and invalidation story.
- Don't change public behaviour, signatures, or output formats without telling the user.
- Don't claim a speedup you did not measure, and don't report a single run as the result.
- Don't micro-optimize at the cost of readability when the gain is under the noise of your measurements.
- Don't apply many changes at once. Do one, verify, then continue if still needed.
- Don't let an agent declare victory from its own timing run. Re-measure independently, check for caching or input-specific shortcuts, and re-run the tests.
- Don't use semantic caching for personalized, account-specific or compliance-sensitive answers.
- Don't ship an optimization that has only been tested on your laptop. Test under production container limits, with production-like data and concurrent load, and release it behind a flag with a rollback plan.
