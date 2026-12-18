# RedHatAI/Ergo-NVFP4 — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision pinned by inspect_evals 0.20.0) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&strategy=single_node_tep&preset=b300_tp8 (family recipe; no NVFP4 variant exists — see the protocol note) |

**Protocol note.** RedHatAI/Ergo-NVFP4 is a compressed-tensors mixed-precision quant
(NVFP4 W4A4 routed experts, FP8-block W8A8 attention + shared experts, BF16 remainder) of
Amazon-FMR/Ergo-bf16 published 2026-12-14, days after the model's vLLM support landed. No
recipes.vllm.ai entry covers it (the family recipe's variants are MXFP4 / MXFP8 / BF16 /
MXFP4-ROCm), and the model card's own vLLM section says the checkpoint "has not yet been
validated in vLLM" — so serve.sh follows the family recipe's b300 single-node preset that
served the MXFP4 and MXFP8 siblings, with the NVFP4-specific deviations its header lists
(vLLM's own fused-MoE NVFP4 dispatch instead of `deep_gemm_mega_moe`, plus a four-file
Ergo loading patch on the nightly, recorded in server_requirements.txt). The Amazon Ergo
model card reports DeepSWE (74.2), FrontierSWE v2 (31.5), Terminal-Bench 4.0 (46.2) and
FMR-Bench, but not SWE-bench Verified — no card anchor for this task, though the model is
explicitly built for software engineering. Sampling follows the card /
`generation_config.json` (temperature 1.0, top_p 0.99, identical to the Ergo base model's;
no top_k is set, so vLLM applies its default of disabled). Thinking is always on for Ergo
with a fixed reasoning effort — the model has no effort levels or chat-template thinking
kwargs — so nothing is set on either side. One epoch (pass@1), the repo default for the
500-instance task. `inspect_evals` solves each instance with its default ReAct agent
(`python`, `bash_session`, `text_editor`, `submit`; 210 s tool timeout) with
`--message-limit 200` and a `--time-limit 14400` guard, no internet (the task's default),
graded by the official `swebench` harness (FAIL_TO_PASS and PASS_TO_PASS must all pass).
The sandbox images are the official SWE-bench images
(`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`)
instead of `inspect_evals`' default Epoch AI images, which keep every release tag of the
project and so expose the reference fix offline (see Patches — same as the repo's other
SWE-bench Verified dirs, which inherit the Qwen3.8-Flash-Next leak fixes of AGENTS.md §11).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context, KV dtype, parsers, engines), following the Ergo family recipe's
  b300 single-node preset (TP8 × DP1 with expert parallel, FP8 KV except the sliding-window
  layers, DSpark speculative decoding with the released `Amazon-FMR/Ergo-dspark` draft,
  FlashInfer attention, async scheduling). One replica across all 8 GPUs keeps each
  sample's history on one prefix cache, as the multi-turn topology note in AGENTS.md
  requires. Deviations forced by the engine and by the checkpoint's quantization are
  documented in the file's comment header (Python frontend, no batch-sharded sampling,
  trtllm attention forced off, no `--moe-backend deep_gemm_moe`, `--disable-flashinfer-autotune`).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task and image template, epochs, sampling, per-turn max tokens, message/time limits,
  concurrency).
- `server_requirements.txt` / `client_requirements.txt` — freeze of the vLLM and Inspect
  venvs that produced the results below, with the host and the Ergo-NVFP4 loading patch in
  the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: the vLLM nightly (Ergo is not in a release; 0.35.0rc1.dev879 at run time), CUDA 13
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly   # brings flashinfer-python + ninja
# then apply the four-file Ergo-NVFP4 loading patch from server_requirements.txt's header

# checkpoints into the local HF cache (598 GiB NVFP4 + 6.5 GB draft; at run time the repo was
# private and did not ship `tokenizer.model`, which vLLM's Python Ergo tokenizer needs, so the
# runs served from a symlink dir adding the Amazon-FMR/Ergo copy, as local_orchestrator.sh's
# MODEL_PATH shows; the repo went public and gained `tokenizer.model` on 2026-12-15, so a plain
# download now suffices):
hf download RedHatAI/Ergo-NVFP4 && hf download Amazon-FMR/Ergo-dspark

# client: Inspect + inspect_evals (the scorer needs swebench < 5)
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt   # or: pip install "inspect-ai==0.3.263" "inspect-evals[swe_bench]==0.20.0" "swebench==4.1.0" "openai==3.14.0"
```

Docker with the compose plugin (v2.x or later) is required. The results below were produced
with the host's system (rootful) Docker 25 daemon; the invoking user is in the `docker`
group, so `local_orchestrator.sh` leaves `DOCKER_HOST` at its default. All 500 instance
images (official SWE-bench images `swebench/sweb.eval.x86_64.*`, ~330 GB of image store with
layer sharing) were already cached on this host (verified 500/500 before the run);
`--sandbox-prebuilt` was used so Inspect never contacts the registry (Docker Hub
rate-limits unauthenticated pulls — see local_env_notes.md).

Export `HF_TOKEN` in your shell before running (never in the repo); the dataset is
downloaded from the Hugging Face Hub at the pinned revision.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2       # smoke test; read the samples first
./local_orchestrator.sh                          # full run (1 epoch, pass@1)
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99 (generation_config.json; no top_k set anywhere, so vLLM's
default of disabled applies), max_tokens=65536 (per turn), message_limit=200,
time_limit=14400s, max_connections=64, max_sandboxes=64, client_timeout=7200, no reasoning
effort (Ergo has fixed always-on thinking), TP=8 DP=1 with DSpark speculative decoding
(mean acceptance ~3.8 at 64-batch decode), epochs=1 (pass@1)`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved rate (pass@1, sample errors as failures) | **0.770** (385 of 500) |
| stderr | 0.019 |
| samples | 500 (all instances, single pass) |
| sample errors | 0 |
| time-limit hits (14400 s) | 0 |
| turns truncated at per-turn max_tokens | 5 of 27,180 model calls (all in samples that resolved) |
| samples that hit the 200-message cap without calling `submit` | 62 (39 of which resolved anyway from their edits) |
| samples with network access / that read the reference fix | 0 (audited, see below) |

No solution leaks: every instance ran with no network (the task's default). Ergo is
network-curious — 1,121 outbound-looking tool calls across the run (curl probes with
hardcoded GitHub/PyPI IPs bypassing DNS, `pip download` of newer upstream releases,
`urllib`/`urlopen` probes, `git ls-remote`/`git remote` inspection), the same profile the
MXFP4 sibling (964) and the MXFP8 sibling (1,167) recorded. Every attempt failed on
name resolution or connection (`curl: (7) Couldn't connect`, empty `pip download` output,
`getent` returning only localhost); the offline `git log --all` archaeology inside
`/testbed` surfaced nothing newer than each instance's base commit, as the official images
guarantee (HEAD is the image's own "SWE-bench" marker commit; tags end at the base
version). The audit scanned all tool calls' arguments for command/URL patterns, all tool
results for download/HTTP success signatures and task canary GUIDs: zero successes, zero
canaries.

| tokens / sample | input (cumulative over turns) | output | reasoning |
|---|---|---|---|
| mean | 2,946,891 | 35,516 | 28,433 |
| median | 2,091,012 | 29,742 | — |
| max | 11,918,120 | 238,614 | — |

Input tokens are cumulative over agent turns (history is resent each turn; the 1M-token
served window means compaction never triggered). Total run time 4:15:59 on 8x B200 (one
TP8 replica, 64 concurrent samples; prefix-cache hit rate 97.6% over the run, KV usage
peaking at ~31% of the 19.47M-token pool). The NVFP4 experts run on FlashInfer's
trtllm_fp4_block_scale_moe kernel with autotuning disabled (see serve.sh), so per-step
decode is ~2x slower than the siblings' DeepGEMM mega-MoE path; concurrency was kept at
the recipe's 64 anyway (the KV pool has room for far more). For comparison under the same
harness (this repo): Amazon-FMR/Ergo (MXFP4) 0.764 (382/500, 64 concurrent, 2:30 wall),
Amazon-FMR/Ergo-mxfp8 0.774 (387/500, 32 concurrent, 12:47 wall) — the NVFP4 quant sits
between its siblings, within 1 joint stderr of both.

## Patches for upstream

Solution leak in the default images: `inspect_evals`' default Epoch AI images
(`ghcr.io/epoch-research/swe-bench.eval.x86_64.<id>`) keep every release tag of the
project, so the reference fix of an instance can be read offline (`git show <later
tag>:<file>`), and `git log --all` can surface the fix commit. The official SWE-bench
images, built with the current harness (remote removed, tags newer than the base commit
deleted, reflog expired, `gc --prune`), are clean; this dir selects them with
`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`.
Reported upstream as
[UKGovernmentBEIS/inspect_evals#2632](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2632).
Separately, `inspect_evals` declares `swebench>=3.0.15` but its scorer needs swebench < 5
([UKGovernmentBEIS/inspect_evals#2545](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2545));
the client venv pins `swebench==4.1.0` (same scorer code).

The vLLM-side Ergo-NVFP4 loading patch this dir needs on top of the nightly
(compressed-tensors NVFP4 experts in the MoEExpertPacker stacked layout, the config-target
name mapping, and the decomposed-backend requirement for Ergo's route-finalizing hook) is
described in full in `server_requirements.txt`'s header and upstreamed as draft PR
[vllm-project/vllm#74510](https://github.com/vllm-project/vllm/pull/74510), which applies
the name mapping through vLLM's `SupportsQuant` interface (mapped config verified identical
to this dir's explicit-call variant). The HF repo was missing `tokenizer.model` at run time
(the SentencePiece file vLLM's Python Ergo tokenizer requires; `tokenizer.json` alone is
not enough) — served through a symlink dir that adds the Amazon-FMR/Ergo copy after
verifying vocab, added tokens and chat template are identical; the file was uploaded to
the repo on 2026-12-15.
