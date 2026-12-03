# Qwen/Qwen3-30B-A3B — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, 0-shot, `Idavidrein/gpqa` diamond) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3-30B-A3B |

0-shot, thinking on, `choice()` scorer with `ANSWER: <letter>` parsing (answer choices shuffled with
the package's fixed seed). This is the unpruned reference for the
[inference-optimization/Qwen3-30B-A3B-RAZOR20](../../inference-optimization_Qwen3-30B-A3B-RAZOR20/knowledge-and-reasoning/gpqa-diamond)
comparison: harness, sampling, limits and concurrency are identical to that model's dir, so the two
scores are directly comparable. Qwen's blog reports 65.0 on GPQA for Qwen3-30B-A3B in thinking mode
(its own protocol); this run's 0.586 under the inspect_evals protocol is not directly comparable to it.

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

The checkpoint resolves from the HF cache (nothing gated). The dataset resolved from the local HF
cache on this host; `Idavidrein/gpqa` is gated on the Hub (accept its terms and set `HF_TOKEN` for a
fresh fetch).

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
| accuracy | 0.586 (116 of 198) |
| stderr | 0.035 |
| samples | 198 (1 epoch) |
| truncated (stop_reason=max_tokens) | 1 |
| unparsed answers | 1 |
| sample errors | 0 |

The 1 truncated sample's thinking ran to the 32,768-token cap without emitting an answer; it counts
as a failure above. RAZOR20-pruned sibling (same protocol): 0.490 — recovery 83.6%. Card (Qwen's
protocol): 65.0.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 270 | 5,899 | 5,312 |
| median | 235 | 5,332 | 4,778 |
| max | 2,822 | 32,768 | 32,767 |

Reasoning dominates the output (90%). Total run time about 4 min on 2x B200
(128 concurrent samples), plus ~2-4 min server start.

## Patches for upstream

None.
