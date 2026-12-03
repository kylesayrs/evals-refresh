# RedHatAI/GLM-5.3-Flash-NVFP4 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, 0-shot, `Idavidrein/gpqa` diamond) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/zai-org/GLM-5.3-Flash |

0-shot, thinking on (effort `max`), `choice()` scorer with `ANSWER: <letter>` parsing. The
RedHatAI NVFP4 card reports GPQA Diamond 90.57 (lm-evaluation-harness/lighteval, 3 seeds
averaged, vLLM-served) — a different harness and protocol from this run, so the numbers are not
directly comparable.

Sampling: temperature 1.0, top_p 0.95 from the base model's (`zai-org/GLM-5.3-Flash`)
`generation_config.json`; the RedHatAI NVFP4 checkpoint's own `generation_config.json` keeps only
temperature 1.0, so top_p 0.95 is sent per request. Neither config sets top_k, min_p,
presence_penalty or repetition_penalty, so vLLM's defaults apply. Thinking is always on for
GLM-5.3-Flash; the effort level is `max` (the highest of low/high/max, and the card's default for
benchmark reproduction), set server-side via `--default-chat-template-kwargs` and per request via
`--reasoning-effort max`. The recipe's default frontend is Rust; the python frontend is used
instead, as in this model's agentic dirs: it returns reasoning in `reasoning_content`, which the
client's inspect-ai (0.3.263) parses, while the rust frontend's `reasoning` field needs
inspect-ai >= 0.3.273. max_tokens 65536 matches this model's agentic dirs' per-turn budget
(single-turn here); the served window is capped at 262144 (the checkpoint's native 1M window would
OOM the sparse-indexer JIT warm-up).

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
(`Idavidrein/gpqa` diamond is gated on accepting its terms; the run used the host's cached copy
and `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, max_tokens=65536, max_connections=128, client_timeout=7200, epochs=1, reasoning_effort='max'`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.914 (181 of 198) |
| stderr | 0.020 |
| samples | 198 (1 epoch) |
| truncated (stop_reason=max_tokens) | 8 |
| unparsed answers | 8 (the truncated samples; counted as failures above) |
| sample errors | 0 |

Card (RedHatAI's protocol, lm-evaluation-harness, 3 seeds averaged): 90.57 — different harness and
seed protocol, so not directly comparable, but consistent with this run.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 269 | 11,796 | 11,616 |
| median | 234 | 4,732 | 4,543 |
| max | 2,824 | 65,536 | 65,536 |

Reasoning dominates the output (98%); the distribution is heavy-tailed (median 4.7k vs mean 11.8k
output tokens — a few max-effort traces run to the 65,536 cap). Total run time about 12 min on
2x B200 (128 concurrent samples), after a server start that was itself slowed by /data read
contention from parallel sessions (see server_requirements.txt's header for the serving tree).

## Patches for upstream

None.
