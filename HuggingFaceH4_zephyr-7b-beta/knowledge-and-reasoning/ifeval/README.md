# HuggingFaceH4/zephyr-7b-beta — IFEval

| | |
|---|---|
| Task | `inspect_evals/ifeval` (541 prompts) |
| Category | knowledge-and-reasoning (subclass: instruction-following) |
| Exec tier | none |
| vLLM recipe | none (minimal serving set; see serve.sh header) |

the unquantized BF16 base of both RedHatAI/zephyr-7b-beta-marlin and RedHatAI/zephyr-beta-7b-marlin (the latter declares no base, but its tokenizer and chat template are byte-identical to the former's, whose declared base is this model); this one run is the baseline column of both cards
## Files

- `serve.sh` — vLLM server for HuggingFaceH4/zephyr-7b-beta (TP=1, context 32768).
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

With model generation config `temperature=1.0, top_p=1.0, max_tokens=4096` and 1 epoch (pass@1):

| metric | value |
|---|---|
| prompt-level strict accuracy (all 541 samples) | 0.375 (203 of 541) |
| stderr | 0.021 |
| sample errors (counted as failures) | 0 |
| unparsed / no answer | 0 |
| truncated (max_tokens) | 8 |
| tokens / sample: input | mean 66 / median 61 / max 407 |
| tokens / sample: output | mean 536 / median 359 / max 4096 |
| tokens / sample: reasoning | — |

Stop reasons: {"stop": 533, "max_tokens": 8}.


## Patches for upstream

None.
