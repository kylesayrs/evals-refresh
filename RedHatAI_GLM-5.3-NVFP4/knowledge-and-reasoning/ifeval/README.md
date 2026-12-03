# RedHatAI/GLM-5.3-NVFP4 — IFEval

| | |
|---|---|
| Task | `inspect_evals/ifeval` (541 prompts, train split of google/IFEval at the pinned revision) |
| Category | knowledge-and-reasoning (subclass: instruction-following) |
| Exec tier | `none` — no sandbox; deterministic instruction checker (no judge model) |
| vLLM recipe | model card's serving command (no recipes.vllm.ai entry): https://huggingface.co/RedHatAI/GLM-5.3-NVFP4 |

Protocol note: this is the unpenalized baseline of the reasoning-penalty study; the lam=0.5 arm lives in
`reasoning_penalty_GLM-5.3-NVFP4-lam0.5/` with an identical protocol. The RedHatAI card reports 85.70%
IFEval prompt-level strict for this checkpoint via lighteval with three seeds; this run uses a different
harness (Inspect), so the card's number is indicative only.

## Files
- `serve.sh` — vLLM server for the checkpoint (served from the HF-cache snapshot); card flags + `--max-model-len 262144`, `reasoning_effort max`, glm45 parsers, MTP.
- `run_eval.sh` — Inspect eval against the running server (3 epochs, temp 1.0, top_p 0.95, max_tokens 65536).
- `local_orchestrator.sh` — the only file you should modify: GPUs 1,3,6,7 (the lam0.5 arm holds 0,2,4,5), venvs, start server, eval, teardown.
- `server_requirements.txt` / `client_requirements.txt` — pip freezes of the venvs that produced the results
  (the client env additionally installs `instruction_following_eval` from its git source — see its header).
- `logs/` — final `.eval`, `serve.log`, `full.log`.

## Run
### Setup
```bash
python -m venv <vllm-venv> && <vllm-venv>/bin/pip install -r server_requirements.txt
# plus a vLLM build with GlmMoeDsaForCausalLM + glm45 parsers + MTP (see header of server_requirements.txt)
python -m venv <inspect-venv> && <inspect-venv>/bin/pip install -r client_requirements.txt
<inspect-venv>/bin/pip install "instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval"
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
| prompt-level strict (avg@3) | **0.916** (1,487 of 1,623; stderr 0.011) |
| prompt-level loose (avg@3) | 0.945 |
| per-epoch strict | 0.915 / 0.930 / 0.904 |
| sample errors | 0 |
| truncated at 65,536 | 7 of 1,623 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 58 | 6,849 | 6,280 |
| median | 53 | 2,931 | 2,453 |
| max | 372 | 65,536 | 65,536 |

Output tokens are 91.7% reasoning on average. The p99 output length is 57,780; the 7 truncated samples
sit at the 65,536 cap.

## Patches for upstream
None.
