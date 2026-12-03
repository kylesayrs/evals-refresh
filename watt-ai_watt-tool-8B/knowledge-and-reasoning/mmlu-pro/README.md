# watt-ai/watt-tool-8B — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 10-way MC) |
| Category | knowledge-and-reasoning (subclass: knowledge) |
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
| accuracy (pass@1, all 12032 samples) | 0.254 (3062 of 12032) |
| stderr | 0.004 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 137 |
| tokens / sample: input | mean 249 / median 216 / max 1288 |
| tokens / sample: output | mean 343 / median 155 / max 8192 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 11895, "max_tokens": 137}.


## Patches for upstream

None.
