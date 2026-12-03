# RedHatAI/GLM-5.3-NVFP4 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, Diamond subset) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no sandbox or tools |
| vLLM recipe | model card's serving command (no recipes.vllm.ai entry): https://huggingface.co/RedHatAI/GLM-5.3-NVFP4 |

Protocol note: this is the unpenalized baseline of the reasoning-penalty study; the lam=0.5 arm lives in
`reasoning_penalty_GLM-5.3-NVFP4-lam0.5/` with an identical protocol. The RedHatAI card reports 90.40% on
GPQA Diamond for this checkpoint via lighteval with three seeds; this run uses a different harness
(Inspect), so the card's number is indicative only.

## Files
- `serve.sh` — vLLM server for the checkpoint (served from the HF-cache snapshot); card flags + `--max-model-len 262144`, `reasoning_effort max`, glm45 parsers, MTP.
- `run_eval.sh` — Inspect eval against the running server (3 epochs, temp 1.0, top_p 0.95, max_tokens 65536).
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
./local_orchestrator.sh                        # full run (EPOCHS defaults to 3, matching the card's seeds)
inspect view --log-dir ./logs                  # browse samples
```

## Results
With model generation config:
`max_tokens=65536, top_p=0.95, temperature=1.0, reasoning_effort='max'` (+ `--epochs 3 --epochs-reducer mean`, 128 concurrent, `-M client_timeout=7200`)
the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@3) | **0.886** (526 of 594; stderr 0.020) |
| per-epoch accuracy | 0.889 / 0.894 / 0.874 |
| sample errors | 0 |
| truncated at 65,536 | 41 of 594 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 269 | 18,909 | 18,691 |
| median | 234 | 12,465 | 12,190 |
| max | 2,824 | 65,536 | 65,536 |

Output tokens are 98.3% reasoning. The mean is inflated by the 41 truncated samples pinned at the
65,536-token cap; the p99 output length is 65,536 (the cap itself — censored from above), so the true
tail is at least this long.

## Patches for upstream
None.
