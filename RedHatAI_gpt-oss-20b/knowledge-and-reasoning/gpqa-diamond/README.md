# RedHatAI/gpt-oss-20b — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, MC) |
| Category | knowledge-and-reasoning (subclass: reasoning) |
| Exec tier | none |
| vLLM recipe | https://recipes.vllm.ai/openai/gpt-oss-20b |

copy of openai/gpt-oss-20b (native MXFP4 MoE checkpoint; metal/ and original/ directories not needed for serving and not downloaded). No unquantized baseline was run.
## Files

- `serve.sh` — vLLM server for RedHatAI/gpt-oss-20b (TP=1, context 131072).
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

With model generation config `temperature=1.0, top_p=1.0, max_tokens=65536` and 1 epoch (pass@1):

| metric | value |
|---|---|
| accuracy (pass@1, all 198 samples) | 0.646 (128 of 198) |
| stderr | 0.034 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 19 |
| tokens / sample: input | mean 321 / median 286 / max 2896 |
| tokens / sample: output | mean 22916 / median 11196 / max 65536 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 179, "max_tokens": 19}.


## Patches for upstream

None.
