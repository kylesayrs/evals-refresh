# RedHatAI/GLM-5.3-NVFP4 — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances of princeton-nlp/SWE-bench_Verified at the pinned revision) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — Docker sandbox per sample, no internet, ReAct agent with python/bash_session/text_editor |
| vLLM recipe | model card's serving command (no recipes.vllm.ai entry): https://huggingface.co/RedHatAI/GLM-5.3-NVFP4 |

Protocol note: this is the unpenalized baseline of the reasoning-penalty study; the lam=0.5 arm lives in
`reasoning_penalty_GLM-5.3-NVFP4-lam0.5/` with an identical protocol. The RedHatAI card reports 76.2%
SWE-bench Verified for this checkpoint — this run reproduces that number exactly (0.762), though through a
different harness (Inspect), so the agreement is coincidental precision, not strict comparability.

## Files
- `serve.sh` — vLLM server for the checkpoint (served from the HF-cache snapshot); card flags + `--max-model-len 262144`, `reasoning_effort max`, glm45 parsers, MTP.
- `run_eval.sh` — Inspect eval against the running server (1 epoch, temp 1.0, top_p 0.95, per-turn max_tokens 65536, message limit 200, time limit 14400 s, 16 concurrent — sized to the TP=4 KV pool of 826,432 tokens).
- `local_orchestrator.sh` — the only file you should modify: GPUs 1,3,6,7 (the lam0.5 arm holds 0,2,4,5), venvs, start server, eval, teardown.
- `server_requirements.txt` / `client_requirements.txt` — pip freezes of the venvs that produced the results.
- `logs/` — final `.eval`, `serve.log`, `full.log`.

## Run
### Setup
```bash
python -m venv <vllm-venv> && <vllm-venv>/bin/pip install -r server_requirements.txt
# plus a vLLM build with GlmMoeDsaForCausalLM + glm45 parsers + MTP (see header of server_requirements.txt)
python -m venv <inspect-venv> && <inspect-venv>/bin/pip install -r client_requirements.txt
# checkpoint: RedHatAI/GLM-5.3-NVFP4 (HF id; snapshot 9b1a6f77 in the local HF cache)
# Docker: the 500 official swebench/sweb.eval.* images (Docker Hub); ~330 GB, pulled once
```
### Run the eval
```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2     # smoke test; inspect the samples first
./local_orchestrator.sh                        # full run (EPOCHS defaults to 1)
inspect view --log-dir ./logs                  # browse samples
```

## Results
With model generation config:
`max_tokens=65536, top_p=0.95, temperature=1.0, reasoning_effort='max'` (+ `--message-limit 200`, `--time-limit 14400`, 16 concurrent, `-M client_timeout=7200`, `--fail-on-error 0.1`)
the following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved (pass@1) | **0.762** (381 of 500; stderr 0.019) |
| sample errors | 0 |
| message-limit hits | 180 of 500 |
| time-limit hits | 0 |

| tokens / sample | input (summed over turns) | output (summed over turns) | reasoning |
|---|---|---|---|
| mean | 4,395,387 | 61,022 | 51,670 |
| median | 4,029,629 | 54,618 | — |
| max | 13,398,632 | 192,619 | — |

Agentic token counts are cumulative over a sample's model calls: input tokens re-count the growing
history each turn (the prefix cache absorbs most of the re-prefill), output tokens are the sum of
everything the model generated. Output tokens are 85% reasoning; the p99 output length is 160,263.
Leak audit on all 500 samples: 1,181 net-pattern tool calls — every external attempt failed on name
resolution (the official offline images held); the only "200 OK" strings in results come from the agents'
own local WSGI test servers; zero canary GUID hits; no leaks.

## Patches for upstream
None.
