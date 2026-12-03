# RedHatAI/gemma-3-1b-it-FP8-dynamic — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 10-way MC) |
| Category | knowledge-and-reasoning (subclass: knowledge) |
| Exec tier | none |
| vLLM recipe | none (minimal serving set; see serve.sh header) |

the FP8-dynamic quantization of google/gemma-3-1b-it
## Files

- `serve.sh` — vLLM server for RedHatAI/gemma-3-1b-it-FP8-dynamic (TP=1, context 32768).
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

With model generation config `temperature=1.0, top_p=0.95, max_tokens=8192` and 1 epoch (pass@1):

| metric | value |
|---|---|
| accuracy (pass@1, all 12032 samples) | 0.137 (1650 of 12032) |
| stderr | 0.003 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 38 |
| tokens / sample: input | mean 269 / median 237 / max 1731 |
| tokens / sample: output | mean 608 / median 440 / max 8192 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 11994, "max_tokens": 38}.


## Patches for upstream

None.
