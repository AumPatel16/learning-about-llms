# Learning About LLMs

I'm teaching myself how large language models actually work — from first principles, by
building the pieces myself rather than calling libraries that hide them.

The rule I set for myself: **derive it on paper first, then implement it, then verify the
implementation against something I trust.** No copy-paste from a reference implementation
until my own version runs and I understand why.

Everything here is written from scratch unless a file says otherwise.

## What's in here

| Directory | Topic |
|---|---|
| `transformer/` | Attention, RoPE, RMSNorm, SwiGLU, a full decoder-only model |
| `tokenization/` | BPE, logprob scoring, sampling behaviour, prompt sensitivity |
| `inference/` | KV caching, memory physics, generation latency |
| `evals/` | A concurrent evaluation harness built on asyncio |
| `stats/` | pass@k, bootstrap confidence intervals, significance testing |
| `agents/` | Tool-calling loops and sandboxed execution |
| `capstone/` | Everything above, wired into one pipeline |
| `notes/` | The written derivations — the actual learning, in prose and math |

`notes/` is the part I care most about. Code that runs but that I can't explain isn't
learning, so each topic gets a written explanation before it gets an implementation.

See [STUDY_PLAN.md](STUDY_PLAN.md) for the full sequence and my progress through it.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Progress

Worked in focused ~1-hour sessions. The commit history is the real log — each session is a
commit, dated when I actually did it.
