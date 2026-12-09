# inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK — BFCL

| | |
|---|---|
| Task | `inspect_evals/bfcl` (4,981 samples: all V1, V2 and V3 categories of the Berkeley Function-Calling Leaderboard; gorilla repo commit dac44e7 pinned by the client env's fork branch) |
| Category | general-tool-usage (subclass: tool-use) |
| Exec tier | `agent` — no sandbox; native tool calling, multi-turn categories run stateful Python backends in-process |
| vLLM recipe | None — no recipes.vllm.ai entry and no vLLM quick-start exists for any Zaya1.5 checkpoint; serve.sh uses plain vLLM defaults (TP=1 on one B200, 131072 context, zaya reasoning parser, thinking default on, zaya tool parser + auto tool choice) |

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
  (parallelism, context length, reasoning parser, thinking default, zaya tool parser + auto tool choice).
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
(`HF_HOME` if set). The first run clones the gorilla repository at the pinned commit for the data and
the multi-turn backends (needs network). No Docker needed. The client venv for bfcl differs from the
knowledge tasks: it installs the neuralmagic/inspect_evals fork branch with the multi-turn-scorer fix
(see Patches for upstream) — `client_requirements.txt` is its exact freeze:

```bash
python3.12 -m venv ~/.venvs/inspect-bfcl && source ~/.venvs/inspect-bfcl/bin/activate
pip install "inspect-evals[bfcl] @ git+https://github.com/neuralmagic/inspect_evals@fix/bfcl-multi-turn-scorer-short-trajectories" \
  "inspect-ai==0.3.263" "openai==3.14.0" "agent-client-protocol==0.12.1"
```

### Run the eval

```bash
./local_orchestrator.sh --limit 5     # smoke test first; read the samples
./local_orchestrator.sh               # full run
inspect view --log-dir ./logs         # browse samples
```

## Results

With model generation config:

`temperature=1.0, top_p=1.0, max_tokens=65536 (per turn), time_limit=7200s, client_timeout=7200, extra_body.chat_template_kwargs.enable_thinking=true, TP=1 DP=1, epochs=1, 64 samples in flight`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, all 4981 samples count; errors and unscored are 0) | 0.644 (3206 of 4981) |
| stderr (binomial) | 0.007 |
| samples | 4981 (1 epoch) |
| sample errors | 0 |
| generations truncated at max_tokens | 2 |
| time-limit hits (7200 s) | 0 |
| turns truncated at max_tokens | 2 |
| per category (accuracy, samples) | exec_multiple 0.860 (50); exec_parallel 0.440 (50); exec_parallel_multiple 0.575 (40); exec_simple 0.970 (100); irrelevance 0.621 (240); live_irrelevance 0.636 (884); live_multiple 0.736 (1053); live_parallel 0.438 (16); live_parallel_multiple 0.458 (24); live_relevance 0.938 (16); live_simple 0.764 (258); multi_turn_base 0.720 (200); multi_turn_composite 0.030 (200); multi_turn_long_context 0.635 (200); multi_turn_miss_func 0.445 (200); multi_turn_miss_param 0.545 (200); multiple 0.890 (200); parallel 0.360 (200); parallel_multiple 0.585 (200); simple_java 0.370 (100); simple_javascript 0.280 (50); simple_python 0.920 (400); sql 0.440 (100) |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 5,540 | 637 | 545 |
| median | 917 | 358 | 275 |
| p99 | 62,650 | 4,044 | 3,754 |
| max | 128,380 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens (the reasoning block is generated then the answer).
Input tokens are cumulative over turns (multi-turn categories resend history).

## Patches for upstream

`inspect_evals/bfcl/score/multi_turn_scorer.py` (task version 7, inspect_evals 0.20.0) raises
`ValueError: zip() argument 2 is shorter than argument 1` instead of scoring 0 when a multi-turn
sample ends (time or message limit) with fewer turns than the ground truth has, so such samples
become sample errors excluded from accuracy. Reported as
https://github.com/UKGovernmentBEIS/inspect_evals/issues/2544; the fix (missing turns count as empty,
task version 8-B) is branch `fix/bfcl-multi-turn-scorer-short-trajectories` (commit f712a94) of
https://github.com/neuralmagic/inspect_evals, which this dir's client venv installs from (see
Setup). The branch also needs `agent-client-protocol==0.12.1` pinned: the 1.1.0 it pulls by default
breaks inspect-ai 0.3.263's ACP imports (`No module named 'acp.helpers'`).
