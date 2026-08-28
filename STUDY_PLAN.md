# Study Plan — Learning About LLMs

A self-directed curriculum I put together to understand language models from the ground up.
Worked in focused ~1-hour sessions, one at a time, in order. I check off each item as I
finish it and don't move on until the current session is fully done.

The point isn't to finish fast. It's that at the end I should be able to draw any of these
components on a whiteboard and explain why it's shaped the way it is.

**Hardware note:** running CPU-only (RDNA1 AMD card, so no ROCm or CUDA path available).
Everything here is deliberately toy-scale, so this is a non-issue except for longer
training runs.

---

## Module 01 — Transformer Anatomy, Activations & Attention

Building a decoder-only transformer from nothing. No `nn.MultiheadAttention`, no
`nn.LayerNorm` — if it's a core idea, I implement it.

### Session 1 · Attention math on paper + repo setup
- [x] Set up Python env, create nanoGPT-style repo skeleton
- [ ] Hand-derive scaled dot-product attention: `QK^T / sqrt(d_k)`, softmax, weighted `V`
- [ ] Sketch causal masking on paper for a 4-token toy sequence
- [ ] Write token embedding lookup layer, print output shape
- [ ] Hand-derive RoPE: how rotating Q/K by a position-dependent angle encodes relative position

### Session 2 · Single attention head
- [ ] Implement Q, K, V linear projections for one head
- [ ] Implement scaled dot-product attention forward pass
- [ ] Add causal mask and verify with a small hand-checked example
- [ ] Print and sanity-check every intermediate tensor shape

### Session 3 · Multi-head attention + RoPE
- [ ] Extend single head to multi-head (split/concat logic)
- [ ] Implement RoPE rotation and apply it to Q/K before the dot product
- [ ] Verify shapes across batch, heads, sequence, head_dim
- [ ] Compare output (RoPE disabled) against `torch.nn.MultiheadAttention` on a toy input

### Session 4 · Feedforward block + norm + residuals
- [ ] Implement RMSNorm from scratch (no `nn.LayerNorm`)
- [ ] Implement SwiGLU feedforward block
- [ ] Wire attention + FFN + residual connections into one transformer block

### Session 5 · Stack blocks into a full model
- [ ] Stack N transformer blocks into a decoder
- [ ] Add final norm + output projection to vocab logits
- [ ] Run a forward pass on random tokens, confirm output shape = `[batch, seq, vocab]`

### Session 6 · Train + verify end to end
- [ ] Train on a small text file (tinyshakespeare) for a few hundred steps
- [ ] Confirm loss decreases; sample text from the trained model
- [ ] Write a 5-line summary: what each layer does to the residual stream

### Session 7 · Micro-autograd engine *(optional)*
- [ ] Implement a scalar `Value` class with add, multiply, tanh, and `backward()`
- [ ] Verify gradients match PyTorch autograd on a small expression

### Session 8 · Manual GQA *(optional)*
- [ ] Implement grouped-query attention (shared KV heads across a query group)
- [ ] Compare parameter count and memory footprint against the MHA implementation

---

## Module 02 — Tokenization, Sampling Physics & Prompt Sensitivity

> Note: Claude's API doesn't expose token-level logprobs the way OpenAI's does, so this
> module uses a small local model via HuggingFace `transformers` — free, offline, and full
> control over the logits.

### Session 1 · Logprob evaluator: setup
- [ ] Load a small open model locally (GPT-2 small or Pythia-160m) for MMLU/ARC-style questions
- [ ] Write code to extract logits for the answer tokens A/B/C/D
- [ ] Convert logits to log-probabilities and pick the argmax choice

### Session 2 · Logprob evaluator: scoring loop
- [ ] Run the scorer over 20-50 sample MMLU questions
- [ ] Compute accuracy and log per-question logprob margins
- [ ] Identify 2-3 questions where the model was confidently wrong — note why

### Session 3 · Logprob evaluator: robustness
- [ ] Test answer-order shuffling (A/B/C/D reshuffled) — does the score change?
- [ ] Test with/without few-shot examples in the prompt
- [ ] Write up findings: what breaks the evaluator's assumptions

### Session 4 · Wrap-up + writeup
- [ ] Clean up the evaluator into a reusable function/module
- [ ] Write a short README: inputs, outputs, known limitations

### Session 5 · BPE tokenizer from scratch *(optional)*
- [ ] Implement `train()` using pair-frequency merges on a small corpus
- [ ] Implement `encode()` and `decode()`, round-trip test on a paragraph

### Session 6 · Prompt sensitivity lab *(optional)*
- [ ] Build a matrix of 10 prompt perturbations x 3 temperatures
- [ ] Run and plot output variance across the matrix

---

## Module 03 — GPU Memory Physics, KV Caching & Inference

### Session 1 · KV cache: theory + design
- [ ] Hand-calculate KV cache memory size for the Module 1 model at `seq_len` 1024
- [ ] Sketch the data structure to hold per-layer K/V cache tensors

### Session 2 · KV cache: implementation
- [ ] Add cache storage to the transformer's attention layer
- [ ] Modify forward pass to append new K/V and reuse cached ones

### Session 3 · KV cache: correctness + benchmark
- [ ] Confirm cached generation produces *identical* output tokens to non-cached generation
      for the same prompt — a fast-but-wrong cache is an easy bug to miss
- [ ] Benchmark generation latency with cache on vs. off
- [ ] Plot latency vs. sequence length for both modes

### Session 4 · Wrap-up + writeup
- [ ] Write a short explanation of why decode is memory-bandwidth bound, not compute bound
- [ ] Note the measured speedup ratio and why it plateaus/grows

### Session 5 · Memory & latency profiler *(optional)*
- [ ] Write a script sweeping batch size and context length, logging peak memory

### Session 6 · Continuous batching scheduler *(optional)*
- [ ] Build a micro-scheduler that admits async requests with dynamic padding

---

## Module 04 — Concurrency & Eval Harness Architecture

Reading a real, well-designed evaluation framework (Inspect AI) and then building my own,
to understand the architecture choices rather than just consume them.

### Session 1 · Read Inspect AI source: Task/Solver
- [ ] Clone the Inspect AI repo
- [ ] Read the `Task` and `Solver` abstractions in the source (not just the docs)
- [ ] Write 5 bullet notes on how Task to Solver is wired together

### Session 2 · Read Inspect AI source: Scorer/Metric
- [ ] Read the `Scorer` and `Metric` implementations
- [ ] Trace one built-in eval end-to-end through the codebase
- [ ] Note 3 design decisions worth copying

### Session 3 · Eval engine: skeleton
- [ ] Define my own Task/Solver/Scorer classes, inspired by what I read
- [ ] Wire up a trivial eval (exact-match QA) end to end

### Session 4 · Eval engine: concurrency
- [ ] Add asyncio-based concurrent request handling
- [ ] Add a bounded semaphore to cap in-flight requests

### Session 5 · Eval engine: retries + scale test
- [ ] Add retry logic with exponential backoff for failed requests
- [ ] Run against 10,000 synthetic requests — randomized async delay + injected failure
      rate, not real paid API calls — confirm it completes

### Session 6 · Wrap-up + writeup
- [ ] Log throughput (requests/sec) and failure rate
- [ ] Write a short README comparing my design choices to Inspect AI's

### Session 7 · Thread-safe concurrency pipeline *(optional)*
- [ ] Build a producer-consumer pipeline with bounded queues and backpressure

### Session 8 · Fault-injection suite *(optional)*
- [ ] Kill worker processes mid-run and confirm zero data loss on resume

---

## Module 05 — Measurement Science, Psychometrics & Regression Triage

How to tell whether a number actually means anything.

### Session 1 · pass@k: derivation + naive version
- [ ] Read the unbiased pass@k derivation from the HumanEval paper
- [ ] Implement a naive (biased) pass@k by brute-force sampling

### Session 2 · pass@k: unbiased estimator
- [ ] Implement the exact unbiased pass@k combinatorial formula
- [ ] Verify it matches simulated draws within tolerance

### Session 3 · Bootstrap confidence intervals
- [ ] Implement bootstrap resampling over eval results
- [ ] Compute 95% CIs for a small synthetic result set

### Session 4 · Wrap-up + writeup
- [ ] Write a short explanation of when a benchmark score difference is/isn't significant
- [ ] Package pass@k + bootstrap CI into one reusable function

### Session 5 · IRT difficulty curves *(optional)*
- [ ] Fit a simple 2-parameter IRT model to synthetic item-response data
- [ ] Plot difficulty/discrimination curves

### Session 6 · Checkpoint regression triage script *(optional)*
- [ ] Write a tool that diffs eval logs between two checkpoints and flags regressions

---

## Module 06 — Agentic Sandboxed Execution & Safety Evals

### Session 1 · Synthetic repo + tool-call scaffold
- [ ] Create a tiny synthetic code repo with a known bug
- [ ] Define tool functions: `grep`, `edit_file`, `run_tests`

### Session 2 · Agent loop
- [ ] Wire a real capable model via API into a basic tool-call loop (read, act, observe)
      — the Module 1 toy model won't have the reasoning capability for this
- [ ] Run the agent against the synthetic repo and log its trajectory

### Session 3 · Outcome grading
- [ ] Write a grader that checks if the bug is actually fixed (tests pass)
- [ ] Run 5-10 trials and record outcome pass rate

### Session 4 · Trajectory grading
- [ ] Score trajectories on tool-call efficiency (redundant/wasted calls)
- [ ] Score on error recovery (did it retry sensibly after a failed tool call)

### Session 5 · Sandbox hardening
- [ ] Add a timeout and resource bound around test execution
- [ ] Confirm a runaway/infinite-loop submission gets killed cleanly

### Session 6 · Wrap-up + writeup
- [ ] Write a short README: harness design, grading rubric, known gaps

### Session 7 · Dockerized sandbox *(optional)*
- [ ] Move test execution into an isolated Docker container with cgroup limits

### Session 8 · Sycophancy + sandbagging probes *(optional)*
- [ ] Build an eval testing if the model flips a correct answer under user disagreement
- [ ] Build a lightweight sandbagging probe: same question framed as routine vs. framed as a
      dangerous-capability eval — compare accuracy
- [ ] Compute inter-rater agreement (Cohen's Kappa) if using an LLM judge

---

## Module 07 — Capstone: Continuous Checkpoint Watchdog Platform

Everything above, wired into one system.

### Session 1 · Architecture plan
- [ ] Sketch the full pipeline: watchdog, dispatcher, sandbox, triage, report
- [ ] List which pieces from Modules 1-6 get reused directly

### Session 2 · Directory watchdog
- [ ] Write a daemon that detects new checkpoint files in a directory
- [ ] Trigger a stub eval run automatically on detection

### Session 3 · Async dispatcher
- [ ] Wire in the Module 4 eval engine as the dispatcher
- [ ] Add SQLite-based state checkpointing for in-flight jobs

### Session 4 · Sandboxed agent evaluation
- [ ] Wrap the Module 6 agent harness as a callable task the dispatcher can invoke
- [ ] Run end-to-end and confirm the pass/fail signal flows into the report

### Session 5 · Statistical reporting
- [ ] Wire in the Module 5 pass@k + bootstrap CI code to auto-generate a report
- [ ] Add a console/webhook alert when a regression is statistically significant

### Session 6 · End-to-end test + polish
- [ ] Drop in a fake checkpoint and confirm the full pipeline runs in under 3 minutes
- [ ] Write the README using a Problem, Architecture, Bottleneck, Failure modes,
      Redesign structure
