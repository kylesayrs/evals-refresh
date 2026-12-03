# RedHatAI/phi-2-super-marlin — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, MC) |
| Category | knowledge-and-reasoning (subclass: reasoning) |
| Exec tier | none |
| vLLM recipe | none (minimal serving set; see serve.sh header) |

quantized copy of abacaj/phi-2-super (SFT + cDPO finetune of microsoft/phi-2; GPTQ int4 g128 Marlin repack). Native context 2048 tokens: the agentic benchmarks (SWE-bench Verified, Terminal-Bench 2.1) need prompts longer than that on their first turn, so they are not completable for this model. No unquantized baseline was run.
## Files

- `serve.sh` — vLLM server for RedHatAI/phi-2-super-marlin (TP=1, context 2048).
- `run_eval.sh` — the eval against a running server (PORT).
- `local_orchestrator.sh` — the only file you should modify (venvs, GPUs).
- `{client,server}_requirements.txt` — pip freezes of the envs that produced the results.
- `logs/` — final `.eval`, `serve.log`, `full.log` (gitignored).

## Run

### Setup

```bash
python -m venv <dir> && <dir>/bin/pip install -r client_requirements.txt
python -m venv <dir2> && uv pip install --python <dir2>/bin/python -r server_requirements.txt
```

### Run the eval
```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5   # smoke; read the samples first
./local_orchestrator.sh                       # full run
inspect view --log-dir ./logs
```

## Results

With model generation config `temperature=1.0, top_p=1.0, max_tokens=768` and 1 epoch (pass@1):

| metric | value |
|---|---|
| accuracy (pass@1, all 198 samples) | 0.146 (29 of 198) |
| stderr | 0.025 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 6 |
| tokens / sample: input | mean 264 / median 237 / max 992 |
| tokens / sample: output | mean 165 / median 71 / max 768 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 191, "max_tokens": 6, "model_length": 1}.


## Patches for upstream

None.
