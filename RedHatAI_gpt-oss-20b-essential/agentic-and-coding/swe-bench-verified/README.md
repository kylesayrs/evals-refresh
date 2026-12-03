# RedHatAI/gpt-oss-20b-essential — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances) |
| Category | agentic-and-coding (subclass: swe-bench) |
| Exec tier | agent — Docker sandboxes per sample |
| vLLM recipe | https://recipes.vllm.ai/openai/gpt-oss-20b |

the 'essential' variant of openai/gpt-oss-20b (native MXFP4 MoE checkpoint without the metal/ and original/ directories). No unquantized baseline was run (the base is already MXFP4-native; a BF16 original exists but was not evaluated).
## Files

- `serve.sh` — vLLM server for RedHatAI/gpt-oss-20b-essential (TP=1, context 131072).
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
| resolved rate (pass@1, all 500 samples) | 0.420 (210 of 500) |
| stderr | 0.022 |
| sample errors (counted as failures) | 2 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 0 |
| message-limit hits | 235 |
| time-limit hits | 0 |
| tokens / sample: input | mean 51213 / median 49577 / max 116704 |
| tokens / sample: output | mean 316 / median 142 / max 3207 |
| tokens / sample: reasoning | — |

Stop reasons: {"tool_calls": 496, "stop": 3, "model_length": 1}.


## Patches for upstream

None.
