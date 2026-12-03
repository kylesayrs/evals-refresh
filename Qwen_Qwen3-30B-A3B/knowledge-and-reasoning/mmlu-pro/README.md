# Qwen/Qwen3-30B-A3B — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3-30B-A3B |

0-shot (the package default), thinking on, `choice()` scorer with `ANSWER: <letter>` parsing. This is
the unpruned reference for the
[inference-optimization/Qwen3-30B-A3B-RAZOR20](../../inference-optimization_Qwen3-30B-A3B-RAZOR20/knowledge-and-reasoning/mmlu-pro)
comparison: harness, sampling, limits and concurrency are identical to that model's dir, so the two
scores are directly comparable. Qwen publishes no MMLU-Pro figure for Qwen3-30B-A3B (its blog reports
MMLU and MMLU-Redux), so this score has no published counterpart.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning/tool parsers, thinking on by default), taken from the official recipe; the recipe's
  default configuration targets 4x Intel Arc Pro B70 (32 GB cards), so its small-card flags
  (`--enforce-eager`, `--no-enable-prefix-caching`, `--block-size 64`, `--max-model-len 9472`) are
  dropped and TP is set for the host's GPUs (see the comment there).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, max tokens, concurrency, thinking on per request).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — turns thinking on per request (`extra_body.chat_template_kwargs`,
  the Qwen3 switch; Qwen3 has no reasoning-effort levels).

## Run

### Setup (once per host)

```bash
# server: vLLM nightly (see server_requirements.txt's header for the exact tree that
# produced the results)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# client: Inspect
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai
```

The checkpoint resolves from the HF cache (nothing gated). The dataset is fetched from the Hub on
first use (nothing gated; anonymous downloads are rate-limited, so pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768, max_connections=128, client_timeout=7200, epochs=1,
extra_body={'chat_template_kwargs': {'enable_thinking': True}}`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.781 (9,394 of 12,032) |
| stderr | 0.004 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 3 |
| unparsed answers | 3 |
| sample errors | 0 |

The 3 unparsed answers are the 3 truncated samples (thinking ran to the 32,768-token cap without
emitting an answer); they count as failures above. RAZOR20-pruned sibling (same protocol): 0.719 —
recovery 92.1%.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 257 | 2,796 | 2,431 |
| median | 225 | 1,640 | 1,322 |
| max | 1,720 | 32,768 | 32,767 |

Reasoning dominates the output (87%). Total run time about 56 min on 2x B200
(128 concurrent samples), plus ~2-4 min server start.

## Patches for upstream

None.
