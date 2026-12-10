# inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, Idavidrein/gpqa diamond split, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | None — no recipes.vllm.ai entry and no vLLM quick-start exists for any Zaya1.5 checkpoint; serve.sh uses plain vLLM defaults (TP=1 on one B200, 131072 context, zaya reasoning parser, thinking default on) |

**Protocol note.** No Zaya1.5 card reports benchmark numbers (the staging repo ships no README), so
there is no card anchor to compare against; these runs are the base-vs-quant comparison. Sampling is
temperature 1.0 / top_p 1.0: the checkpoints' generation_config.json sets no sampling keys, so vLLM's
defaults apply (sent explicitly per request). Thinking is on — the chat template's `enable_thinking`
kwarg set true server-side and per request — at the model's only "effort" (it has no levels). The base
checkpoint's `generation_config.json` / `tokenizer_config.json` were synced into the three quant repos
on 2026-12-08 (they differed only in `transformers_version` / `is_local` metadata); tokenizer and chat
template are byte-identical across all four checkpoints. The base is served from a directory that
symlink-excludes `draft-heads.safetensors` (tidar draft tensors no vLLM can load; the quants ship no
draft heads), so all four models run the identical autoregressive path with no speculative decoding.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context length, reasoning parser, thinking default).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (epochs, sampling params, max tokens, time limit, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs and TP/DP, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — per-request `extra_body.chat_template_kwargs.enable_thinking=true`,
  merged into every request via `--generate-config` (thinking on, on the request side too).

## Run

### Setup (once per host)

Create a server and a client environment as below. The commands use the paths that
`local_orchestrator.sh` activates; if you keep the environments elsewhere, change the paths there.
`server_requirements.txt` and `client_requirements.txt` are the exact `pip freeze` of the
environments that produced the results below (host details in their headers).

```bash
# server: vLLM from the local checkout /home/kylesayrs/vllm at ce41d432ff (branch
# consolidate-quant-targets), which carries ZAYA1 support and the fused-NVFP4 RoutedExperts fixes
# the quant checkpoints need — not in any vLLM release at run time; install the checkout with
# VLLM_USE_PRECOMPILED=1 uv pip install -e <checkout>, or match server_requirements.txt
python3.12 -m venv ~/.venvs/vllm-zaya && source ~/.venvs/vllm-zaya/bin/activate
pip install -r server_requirements.txt
# client (knowledge tasks): inspect-ai 0.3.263, inspect-evals 0.20.0 (neuralmagic fork), openai
# 3.14.0, instruction_following_eval from git (the ifeval checker; see local_env_notes.md)
python3.12 -m venv ~/.venvs/inspect && source ~/.venvs/inspect/bin/activate
pip install -r client_requirements.txt
```

Model weights and datasets are fetched from the Hugging Face Hub on first use into the usual cache
(`HF_HOME` if set). The GPQA dataset is gated: export `HF_TOKEN` in your shell before running (never
in the repo).

### Run the eval

```bash
./local_orchestrator.sh --limit 5     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=1.0, max_tokens=65536, client_timeout=7200, extra_body.chat_template_kwargs.enable_thinking=true, TP=1 DP=1, avg@3 — 3 single-pass epochs (the original 2026-12-08 run plus a 2026-12-09 2-epoch rerun), 64 samples in flight`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@3, all 594 samples across 3 epochs count; errors and unscored are 0) | 0.655 (389 of 594) |
| per-epoch accuracy (pass@1; epoch 1 = original run, 2–3 = rerun) | 0.672 / 0.657 / 0.636 (133 / 130 / 126 of 198) |
| stderr of the 3-pass mean (clustered per question: each question's 3-pass mean correctness, then the sample stderr over the 198 questions — the same questions are not counted as independent across passes) | 0.029 |
| samples | 594 (198 × 3 epochs) |
| sample errors | 0 |
| unparsed answers (count as wrong, included above) | 0 |
| generations truncated at max_tokens | 5 |

| tokens / sample (pooled over the 3 epochs) | input | output | reasoning |
|---|---|---|---|
| mean | 269 | 12,958 | 12,614 |
| median | 238 | 9,788 | 9,268 |
| p99 | 828 | 48,190 | 48,166 |
| max | 2,434 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens (the reasoning block is generated then the answer).


## Patches for upstream

None.
