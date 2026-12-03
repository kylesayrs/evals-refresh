# RedHatAI/GLM-5.3-Flash-NVFP4 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash |

0-shot (the package default), thinking on (effort `max`), `choice()` scorer with `ANSWER: <letter>`
parsing. Neither the RedHatAI NVFP4 card nor the base model's card publishes an MMLU-Pro number
(the base card's benchmark chart is image-only), so there is no card figure to compare against.

Sampling: temperature 1.0, top_p 0.95 from the base model's (`zai-org/GLM-5.3-Flash`)
`generation_config.json`; the RedHatAI NVFP4 checkpoint's own `generation_config.json` keeps only
temperature 1.0, so top_p 0.95 is sent per request. Neither config sets top_k, min_p,
presence_penalty or repetition_penalty, so vLLM's defaults apply. Thinking is always on for
GLM-5.3-Flash; the effort level is `max` (the highest of low/high/max, and the card's default for
benchmark reproduction), set server-side via `--default-chat-template-kwargs` and per request via
`--reasoning-effort max`. The recipe's default frontend is Rust; the python frontend is used
instead, as in this model's agentic dirs: it returns reasoning in `reasoning_content`, which the
client's inspect-ai (0.3.263) parses, while the rust frontend's `reasoning` field needs
inspect-ai >= 0.3.273. max_tokens 32768 follows the repo's mmlu-pro convention; the served window
is capped at 262144 (the checkpoint's native 1M window would OOM the sparse-indexer JIT warm-up).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  context-length cap, KV-cache dtype, MTP speculative decoding, reasoning parser, thinking effort
  default, text-only mode), taken from the official recipe.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, reasoning effort, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `uv pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs (3,7, port 8000), one TP=2 replica, the local checkpoint path, starts `serve.sh` in
  the background, runs `run_eval.sh`, tears down. **This is the only file you should modify** to
  match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: a vLLM build that carries the glm5_next integration (see server_requirements.txt's
# header for the exact tree that produced the results)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# client: Inspect
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai
```

The checkpoint resolves from the HF cache (nothing gated). The dataset is fetched on first use
(nothing gated; anonymous downloads are rate-limited, so pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, max_tokens=32768, max_connections=128, client_timeout=7200, epochs=1, reasoning_effort='max'`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.869 (10,454 of 12,032) |
| stderr | 0.003 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 184 |
| unparsed answers | 185 (the truncated samples; counted as failures above) |
| sample errors | 0 |

No card figure to compare against (see the protocol note above).

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 252 | 3,238 | 3,126 |
| median | 219 | 614 | 492 |
| max | 1,407 | 32,768 | 32,768 |

Reasoning dominates the output (97%); the distribution is heavy-tailed (median 614 vs mean 3,238
output tokens). Total run time about 2 h 31 min on 2x B200 (128 concurrent samples), after a
server start that was itself slowed by /data read contention from parallel sessions (see
server_requirements.txt's header for the serving tree).

## Patches for upstream

None.
