# watt-ai/watt-tool-8B — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, MC) |
| Category | knowledge-and-reasoning (subclass: reasoning) |
| Exec tier | none |
| vLLM recipe | https://recipes.vllm.ai/meta-llama/Llama-3.1-8B-Instruct |

the unquantized BF16 base of RedHatAI/watt-tool-8B-FP8-dynamic
## Files

- `serve.sh` — vLLM server for watt-ai/watt-tool-8B (TP=1, context 131072).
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
| accuracy (pass@1, all 198 samples) | 0.182 (36 of 198) |
| stderr | 0.027 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 1 |
| tokens / sample: input | mean 268 / median 232 / max 2821 |
| tokens / sample: output | mean 464 / median 377 / max 8192 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 197, "max_tokens": 1}.


## Patches for upstream

None.
