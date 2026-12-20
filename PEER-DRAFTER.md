# Peer drafter on Ada — handover for re-applying to jesdga95/main

This branch (`peer-drafter-ada`) runs Muse Glimmer 1.5's DFlash 2 drafter
(5 layers, 1.78 GiB of NVFP4 from the `*.basalt` pack) on a second card —
an RTX 4080 SUPER (sm_89) — while the target runs on an RTX 5090. It is
not expected to be merged into the official `main`; the point is that an
agent can re-apply it on top of new upstream commits whenever needed.

## How to run it

```bash
# Workstation build dir: ~/basaltx/basalt
# Close the live engine first (--gpu 0 sees only the 5090); the peer run
# needs ~12.5–13 GiB free on the 5090 for the 16.37 GiB target weights.
./bin/basalt --model /mnt/2tbwindows/models/Muse-Glimmer-1.5-30B-NVFP4-Uncensored.basalt \
  --gpu 1,0 --gpu-mode peer --diag-drafter-gpu 1 \
  --max-context 8192 --kv fp8 --max-running 1 --max-new 64 --tokens "1,2,3"
```

`--gpu 1,0` renumbers the 5090 to device 0 (main) and the Ada to device 1
(drafter). The 5090-only baseline is the same command with `--gpu 1`.

## What was verified

- Peer run: **59 of 210 drafts accepted, identical to the 5090-only
  baseline** — the Ada drafter is numerically equivalent, just slower.
- Timing per window: draft **36.6 ms** (Ada) vs verify **11.0 ms**
  (5090-only draft is 2.05 ms).
- So single-request generation is slower (draft→verify is sequential);
  the win is ~1.78 GiB of VRAM headroom on the 5090 for KV / extra
  slots, and multi-slot overlap. Drafts are verified by the target, so
  drafter precision affects acceptance rate only, not correctness.

## Design decisions (learned the hard way)

- **This pair has no peer mapping**: `cudaDeviceCanAccessPeer` is 0 both
  ways and `cudaDeviceEnablePeerAccess` returns
  `cudaErrorPeerAccessUnsupported` (PCIe host bridge). Every kernel
  therefore takes only local addresses; `cudaMemcpyPeerAsync` works and
  is the bridge (device pointers alias without mapping, so staging
  copies are required).
- **Split**: the 5 draft layers live on the drafter card; `fc`, hidden
  norm, selector, and the commit's `k`/`v` + `k_norm` stay on the main
  card. Embeddings are made on the main card, copied to Ada; draft
  hidden rows are copied back for the head/selector on the main card.
- **Rings are staged**: main→Ada before the draft block and Ada→main
  after, because the block writes its own K/V cells into the rings.
  (`peer_dk`/`peer_dv` in `Shared`, staged via `peer_seg` in
  `draft_blocks`.)
- **Positions (`bpos`) must be staged too** — a main-card pointer leaked
  into the Ada launch and surfaced one kernel late as an illegal access
  in `gqa decode attention`.
- **`draft_go` event must be created on the main device's context** (it
  is recorded on the main stream). Creating it on the drafter's card
  gave a stale `invalid resource handle` and a draft race that dropped
  acceptance to 6/210.
- **GEMMs**: NVFP4 wide TMA kernels run only when the current device is
  Blackwell (`major >= 12`); Ada gets plain-load wide kernels
  (`TM=false`: `nvfp4_wide_ada` / `nvfp4_swiglu_wide_ada` in
  `window_gemm_nvfp4.cu`). A matrix on a peer card falls back to the
  cp.async kernel. The Ada wide kernels are correct but no faster, so
  the draft cost is Ada compute, not GEMM shape.
- **sm_89 compile**: `window_gemm.cu`, `window_gemm_nvfp4.cu`,
  `dense_ops.cu`, `gqa_attn.cu`, `logprobs.cu`, `nvfp4_planes.cu` get
  the peer arch flags; the wide/TMA file stays Blackwell-only.
  `narrow_bf16.cuh` has scalar E4M3/E2M1 fallbacks below sm_90.

## Files changed (23)

```
cmake/core_libs.cmake, cmake/cpu_prefill_libs.cmake
data/flags.toml, docs/configuration/{diagnostics.md,basalt_config.schema.json}
include/basalt/kernels/narrow_bf16.cuh, include/basalt/model/flag_table.inc
src/kernels/cuda/{dense_ops.cu, dense_ops_rows.cuh, window_gemm.cu,
  window_gemm.cuh, window_gemm_kernels.hpp, window_gemm_nvfp4.cu,
  window_gemm_nvfp4_wide.cu (new)}
src/models/museglimmer/{adapter.cpp, batch_draft.cpp, drafter.cpp,
  drafter.hpp, drafter_load.cpp, model.cpp, model.hpp, session.cpp,
  session_internal.hpp}
```

`--diag-drafter-gpu` is now `0x402` (deepseek41 + museglimmer).

## Re-applying onto a newer upstream

```bash
cd ~/basaltx/basalt   # or the local fork clone
git fetch origin
git checkout peer-drafter-ada
git rebase origin/main   # or: git merge origin/main
# rebuild and re-run the peer test above
```

Expected friction:

- `include/basalt/model/flag_table.inc` — generated; if it conflicts,
  regenerate from `data/flags.toml`:
  `python3.14 tools/flags/gen.py` (Python 3.9 lacks `tomllib`; use
  `/usr/local/bin/python3.14` on the Mac). Sync `tools/`,
  `serve/flag_table.py`, and `docs/` first if upstream moved them.
- `src/models/museglimmer/{model.cpp,session.cpp,batch_draft.cpp}` —
  check the `plan()` drafter-card pick, the peer allocation in
  `Shared::init`, and the staging in `draft_blocks` against any upstream
  changes to those functions.
- `src/kernels/cuda/window_gemm.cu` — check the `wide`/`ada_wide`
  dispatch in `gemm()` still matches the `Kernel` table.

## Build

```bash
PATH=/usr/local/cuda-13.5/bin:$PATH ninja -C build -j16 basalt
```

History note: an earlier GGUF-drafter idea was dropped in favor of
loading the pack's `dflash.*` NVFP4 tensors directly. Basalt-Ada's
(`KurrynDev13/Basalt-Ada`) `gqa_*` kernels were unchanged from base, so
the decode attention was already sm_89-safe; its wide NVFP4
`TM=false` plain-load variant was the model for the Ada wide kernels.
