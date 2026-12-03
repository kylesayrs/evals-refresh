# RedHatAI/gpt-oss-120b — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances) |
| Category | agentic-and-coding (subclass: swe-bench) |
| Exec tier | agent — Docker sandboxes per sample |
| vLLM recipe | https://recipes.vllm.ai/openai/gpt-oss-120b |

byte-identical repackaging of openai/gpt-oss-120b (git blobId comparison: 36/37 shared files identical, only README.md differs), so no separate base run — the weights are the same MXFP4-native checkpoint; this run is an independent measurement of them, comparable to the gpt-oss-120b-essential run
## Files

- `serve.sh` — vLLM server for RedHatAI/gpt-oss-120b (TP=1, context 131072).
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

With model generation config `temperature=1.0, top_p=1.0, max_tokens=32768` and 1 epoch (pass@1):

| metric | value |
|---|---|
| resolved rate (pass@1, all 500 samples) | 0.580 (290 of 500) |
| stderr | 0.022 |
| sample errors (counted as failures) | 3 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 0 |
| message-limit hits | 266 |
| time-limit hits | 0 |
| tokens / sample: input | mean 61495 / median 59505 / max 127003 |
| tokens / sample: output | mean 191 / median 135 / max 1725 |
| tokens / sample: reasoning | — |

Stop reasons: {"tool_calls": 481, "stop": 16, "model_length": 3}.


## Patches for upstream

None.
