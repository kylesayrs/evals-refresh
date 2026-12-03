# RedHatAI/yi-34b-chat-marlin — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 10-way MC) |
| Category | knowledge-and-reasoning (subclass: knowledge) |
| Exec tier | none |
| vLLM recipe | none (minimal serving set; see serve.sh header) |

quantized copy of 01-ai/Yi-34B-Chat (GPTQ int4, group_size -1, Marlin repack); LlamaForCausalLM 34B with a native 4096-token context. No unquantized baseline was run.
## Files

- `serve.sh` — vLLM server for RedHatAI/yi-34b-chat-marlin (TP=1, context 4096).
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

With model generation config `temperature=0.6, top_p=0.8, max_tokens=1536` and 1 epoch (pass@1):

| metric | value |
|---|---|
| accuracy (pass@1, all 12032 samples) | 0.284 (3413 of 12032) |
| stderr | 0.004 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 11986 |
| tokens / sample: input | mean 284 / median 249 / max 1748 |
| tokens / sample: output | mean 1530 / median 1536 / max 1536 |
| tokens / sample: reasoning | — |

Stop reasons: {"max_tokens": 11986, "stop": 46}.


## Patches for upstream

None.
