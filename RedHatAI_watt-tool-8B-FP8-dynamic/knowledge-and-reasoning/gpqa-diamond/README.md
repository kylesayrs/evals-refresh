# RedHatAI/watt-tool-8B-FP8-dynamic — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, MC) |
| Category | knowledge-and-reasoning (subclass: reasoning) |
| Exec tier | none |
| vLLM recipe | https://recipes.vllm.ai/meta-llama/Llama-3.1-8B-Instruct |

compressed-tensors FP8-dynamic (W8A8, per-token activations) quantization of watt-ai/watt-tool-8B, a meta-llama/Llama-3.1-8B-Instruct function-calling finetune. No unquantized baseline was run.
## Files

- `serve.sh` — vLLM server for RedHatAI/watt-tool-8B-FP8-dynamic (TP=1, context 131072).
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

With model generation config `temperature=0.6, top_p=0.9, max_tokens=8192` and 1 epoch (pass@1):

| metric | value |
|---|---|
| accuracy (pass@1, all 198 samples) | 0.192 (38 of 198) |
| stderr | 0.028 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 3 |
| tokens / sample: input | mean 268 / median 232 / max 2821 |
| tokens / sample: output | mean 511 / median 347 / max 8192 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 195, "max_tokens": 3}.


## Patches for upstream

None.
