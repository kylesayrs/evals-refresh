# inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8 — BFCL

| | |
|---|---|
| Task | `inspect_evals/bfcl` (4,981 samples: all V1, V2 and V3 categories of the Berkeley Function-Calling Leaderboard; gorilla repo commit dac44e7) |
| Category | general-tool-usage (subclass: tool-use) |
| Exec tier | `agent` — no results (see below) |
| vLLM recipe | None — no recipes.vllm.ai entry and no vLLM quick-start exists for any Zaya1.5 checkpoint |

**Not run — serving incompatibility (2026-12-09).** The checkpoint quantizes every `Linear`
with MXFP4 weights (group 32, imatrix_mse; compressed-tensors `mxfp4-pack-quantized`) and FP8
dynamic **group-128** activations. On the vLLM build that serves the other three Zaya1.5
checkpoints of this study (branch consolidate-quant-targets at ce41d432ff; mirroring upstream
vLLM main at the time), no kernel executes that dense-linear scheme on B200 (SM100):

- the 200 attention linears (q/k/v/o projections) route to the Humming MXFP4 kernel, whose
  input-schema check accepts only MXFP8 (group-32/e8m0) or 16-bit activations with MXFP4
  weights on SM100 — the declared FP8 dynamic group-128 schema is rejected with
  `ValueError: No compatible Humming input schema ...` in `process_weights_after_loading`;
- a selection defect defeats the scheme's own documented fallback
  (`CompressedTensorsW4A8Mxfp4` should fall back to W4A4 activations when no kernel supports
  the declared ones): `HummingMxFp4Kernel.can_implement` does not run the full schema check,
  so the kernel is selected and the failure moves from selection time to weight-processing
  time, where nothing catches it;
- the MoE experts (the large majority of the MXFP4 weights) would load and run fine — as
  `TrtLlmMxfp4Mxfp8ExpertsModular`, i.e. activations executed as MXFP8, which is what makes
  the dense-side refusal inconsistent rather than fundamental.

Skip was chosen over serving with a deviation (dense activations executed as MXFP8 to match
the MoE path, or as per-token FP8 — both verified servable with a one-line vLLM change) so the
study only measures the published checkpoints as declared. `serve.sh` / `run_eval.sh` /
`local_orchestrator.sh` / `assets/generate_config.json` describe the intended protocol, identical
to the sibling models' dirs; the run aborts at server start on this stack.

## Files

- `serve.sh` — deploys the model with a vLLM server (same protocol as the sibling models;
  fails at weight load on the stack above, see the note).
- `run_eval.sh` — runs the Inspect task against that server.
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs of the study (the server env is the one that reproduces the incompatibility).
- `local_orchestrator.sh` — local glue: venvs, GPU, serve, eval, teardown.

## Results

None — see the protocol note above.

## Patches for upstream

Two vLLM defects underlie the incompatibility (no inspect_evals defect in this dir):
1. `HummingMxFp4Kernel.can_implement` (vllm/model_executor/kernels/linear/mxfp4/humming.py)
   validates only the activation-key conversion, not the SM-dependent schema compatibility
   that `process_weights_after_loading` enforces, so kernels get selected that later fail
   hard; with a complete check, kernel selection would fall through and
   `CompressedTensorsW4A8Mxfp4`'s documented W4A4 fallback could engage.
2. The dense MXFP4+FP8-group-128 scheme itself has no SM100 kernel; either humming needs the
   input schema (it already supports MXFP8 inputs) or the checkpoint needs activations a
   kernel declares. The MoE path in the same build already executes the experts' FP8
   activations as MXFP8.
