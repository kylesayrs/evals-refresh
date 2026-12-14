# Amazon-FMR/Ergo — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision pinned by inspect_evals 0.20.0) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&strategy=single_node_tep&preset=b300_tp8 |

**Protocol note.** The Amazon Ergo model card reports DeepSWE (74.2), FrontierSWE v2 (31.5),
Terminal-Bench 4.0 (46.2) and FMR-Bench, but not SWE-bench Verified — no card anchor for this
task, though the model is explicitly built for software engineering, so this is its home turf.
Sampling follows the card / `generation_config.json` (temperature 1.0, top_p 0.99; no top_k is
set, so vLLM applies its default of disabled). Thinking is always on for Ergo with a fixed
reasoning effort — the model has no effort levels or chat-template thinking kwargs — so nothing
is set on either side. One epoch (pass@1), the repo default for the 500-instance task.
`inspect_evals` solves each instance with its default ReAct agent (`python`, `bash_session`,
`text_editor`, `submit`; 210 s tool timeout) with `--message-limit 200` and a `--time-limit
14400` guard, no internet (the task's default), graded by the official `swebench` harness
(FAIL_TO_PASS and PASS_TO_PASS must all pass). The sandbox images are the official SWE-bench
images (`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`)
instead of `inspect_evals`' default Epoch AI images, which keep every release tag of the
project and so expose the reference fix offline (see Patches — same as the repo's other
SWE-bench Verified dirs, which inherit the Qwen3.8-Flash-Next leak fixes of AGENTS.md §11).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  context, KV dtype, parsers, engines), taken verbatim from the model's official vLLM recipe
  (b300 single-node preset: TP8 × DP1 with expert parallel, FP8 KV except sliding-window layers,
  DSpark speculative decoding with the released `Amazon-FMR/Ergo-dspark` draft, FlashInfer
  attention, async scheduling). One replica across all 8 GPUs keeps each sample's history on
  one prefix cache, as the multi-turn topology note in AGENTS.md requires.
  Deviations forced by the engine: the recipe's dedicated docker image carries the Rust
  frontend, its `--draft-kv-pool` flag, the `flashinfer_balanced_decode` /
  `flash_attn_balanced_decode` attention-config keys and `--enable-batch-sharded-sampling`,
  none of which work on the vLLM nightly wheel (main's validator misses the
  sharded-sampling + speculative-decoding combination, and the first sampling RPC hangs the
  engine), so this serve uses the Python frontend and omits exactly those
  (see the file's comment header).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task and image template, epochs, sampling, per-turn max tokens, message/time limits,
  concurrency).
- `server_requirements.txt` / `client_requirements.txt` — freeze of the vLLM and Inspect venvs
  that produced the results below, with the host in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: the vLLM nightly (Ergo is not in a release; 0.35.0rc1.dev879 at run time), CUDA 13
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly   # brings flashinfer-python + ninja

# checkpoints into the local HF cache (~626 GB MXFP4 + 6.5 GB draft):
hf download Amazon-FMR/Ergo && hf download Amazon-FMR/Ergo-dspark

# client: Inspect + inspect_evals (the scorer needs swebench < 5)
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt   # or: pip install "inspect-ai==0.3.263" "inspect-evals[swe_bench]==0.20.0" "swebench==4.1.0" "openai==3.14.0"
```

Docker with the compose plugin (v2.x or later) is required. The results below were produced
with the host's system (rootful) Docker 25 daemon; the invoking user is in the `docker` group,
so `local_orchestrator.sh` leaves `DOCKER_HOST` at its default. The 500 instance images
(official SWE-bench images `swebench/sweb.eval.x86_64.*`, ~330 GB of image store with layer
sharing) were pulled ahead of the run via `mirror.gcr.io` (Docker Hub's 100 anonymous pulls per
hour per IP); all 500 were already cached on this host.

Export `HF_TOKEN` in your shell before running (never in the repo); the dataset is downloaded
from the Hugging Face Hub at the pinned revision.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2       # smoke test; read the samples first
./local_orchestrator.sh                          # full run (1 epoch, pass@1)
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99 (generation_config.json; no top_k set anywhere, so vLLM's default
of disabled applies), max_tokens=65536 (per turn), message_limit=200, time_limit=14400s,
max_connections=64, max_sandboxes=64, client_timeout=7200, no reasoning effort (Ergo has fixed
always-on thinking), TP=8 DP=1 with DSpark speculative decoding, epochs=1 (pass@1)`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved rate (pass@1, sample errors as failures) | **0.764** (382 of 500) |
| stderr | 0.019 |
| samples | 500 (all instances, single pass) |
| sample errors | 0 |
| time-limit hits (14400 s) | 0 |
| samples that never called submit | 70 (all ended at the 200-message limit; 37 resolved anyway on their edits) |
| turns truncated at per-turn max_tokens | 0 of 27,939 model calls |
| samples with network access / that read the reference fix | 0 (audited, see below) |

No solution leaks: every instance ran with no network (the task's default). Ergo is
network-curious — 964 outbound-looking tool calls across the run (repeated `pip download` of
newer releases, `urllib`/`curl` probes of `raw.githubusercontent.com`, `git ls-remote` /
`git fetch` of upstream repos, GitHub API searches), the same profile the GLM-5.3-Flash REAP20
audit recorded (1,272). Every single attempt failed on name resolution (`gaierror(-3)`,
`Temporary failure in name resolution`); the offline `git log --all` archaeology inside
`/testbed` surfaced nothing newer than each instance's base commit, as the official images
guarantee. The audit scanned all 31,353 tool calls' arguments for command/URL patterns and all
tool results for HTTP-success signatures and task canary GUIDs: zero hits. Two model calls
died server-side on grammar-rejected DSpark draft tokens (strict tool-call schema); Inspect
retried both and the samples completed normally.

| tokens / sample | input (cumulative over turns) | output | reasoning |
|---|---|---|---|
| mean | 2,933,156 | 34,537 | 27,536 |
| median | 2,078,562 | 30,057 | 23,097 |
| max | 11,254,129 | 148,400 | 136,091 |

Input tokens are cumulative over agent turns (history is resent each turn; the 1M-token served
window means compaction never triggered, histories growing naturally to a median ~17k final
context). Ergo reasons lean for a frontier agentic model: 27.5k mean reasoning tokens/sample
vs 37.5k for GLM-5.3-Flash on the same task. Total run time 2:29:46 on 8x B200 (one TP8
replica, 64 concurrent samples, KV pool 16.3M tokens). For comparison under the same harness
(this repo): Qwen3.6-35B-A3B 0.654 (327), GLM-5.3-Flash-NVFP4 0.772 (386); the Ergo card
reports DeepSWE 74.2 / FrontierSWE 31.5 but not SWE-bench Verified — no card anchor.

## Patches for upstream

Solution leak in the default images: `inspect_evals`' default Epoch AI images
(`ghcr.io/epoch-research/swe-bench.eval.x86_64.<id>`) keep every release tag of the project, so
the reference fix of an instance can be read offline (`git show <later tag>:<file>`), and
`git log --all` can surface the fix commit. The official SWE-bench images, built with the
current harness (remote removed, tags newer than the base commit deleted, reflog expired, `gc
--prune`), are clean; this dir selects them with
`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`. Reported
upstream as [UKGovernmentBEIS/inspect_evals#2632](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2632).
Separately, `inspect_evals` declares `swebench>=3.0.15` but its scorer needs swebench < 5
([UKGovernmentBEIS/inspect_evals#2545](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2545));
the client venv pins `swebench==4.1.0` (same scorer code).
