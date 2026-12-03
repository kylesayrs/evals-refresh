# RedHatAI/GLM-5.3-NVFP4 — AIME 2025

| | |
|---|---|
| Task | `inspect_evals/aime2025` (30 problems, math-ai/aime25 test split at the pinned revision) |
| Category | knowledge-and-reasoning (subclass: math-reasoning) |
| Exec tier | `none` — no sandbox or tools |
| vLLM recipe | model card's serving command (no recipes.vllm.ai entry): https://huggingface.co/RedHatAI/GLM-5.3-NVFP4 |

Protocol note: this is the unpenalized baseline of the reasoning-penalty study; the lam=0.5 arm lives in
`reasoning_penalty_GLM-5.3-NVFP4-lam0.5/` with an identical protocol. The RedHatAI card reports 89.58% on
AIME 2025 for this checkpoint via lighteval with eight seeds; this run uses a different harness (Inspect),
so the card's number is indicative only. Eight epochs match the card's seed count and the repo's aime-2026
convention (only 30 problems).

## Files
- `serve.sh` — vLLM server for the checkpoint (served from the HF-cache snapshot); card flags + `--max-model-len 262144`, `reasoning_effort max`, glm45 parsers, MTP.
- `run_eval.sh` — Inspect eval against the running server (8 epochs, temp 1.0, top_p 0.95, max_tokens 131072).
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
```
### Run the eval
```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5     # smoke test; inspect the samples first
./local_orchestrator.sh                        # full run (EPOCHS defaults to 8, matching the card's seeds)
inspect view --log-dir ./logs                  # browse samples
```

## Results
With model generation config:
`max_tokens=131072, top_p=0.95, temperature=1.0, reasoning_effort='max'` (+ `--epochs 8 --epochs-reducer mean`, 128 concurrent, `-M client_timeout=7200`)
the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@8) | **0.925** (222 of 240; stderr 0.035) |
| per-epoch accuracy | 0.933 / 0.900 / 0.933 / 0.933 / 0.900 / 0.933 / 0.967 / 0.900 |
| sample errors | 0 |
| truncated at 131,072 | 18 of 240 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 276 | 40,369 | 39,635 |
| median | 212 | 26,542 | 25,224 |
| max | 905 | 131,072 | 131,072 |

Output tokens are 98.2% reasoning — the longest traces of the study's knowledge tasks. The p99 output
length is 131,072 (the cap itself — censored from above; 18 samples truncated there), so the true tail is
at least this long. The 18 truncations are auto-wrong and account for most of the 18 wrong answers.

## Patches for upstream
None.
