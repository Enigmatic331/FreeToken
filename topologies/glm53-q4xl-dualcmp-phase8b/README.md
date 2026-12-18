# GLM-5.3 Dual-CMP 170HX Phase 6–8B Topology (`512K` FP8 KV)

Sanitized release baseline capturing the Phase 6–8B prefill & speculative decoding
optimizations layered on top of `glm53-q4xl-dualcmp-phase5` (`c198ce9`, upstream
`FlashML-org/FreeToken@8f49e0a`).

## Key Additions Over Phase 5

- **Phase 6:** Int8 quantized CE combine packets (`glm_ep_i8.py`) + OpenMP AVX2 host packet combine (`ce_combine_avx2.cpp`), 2-stream BF16 prefill overlap, SSE 15s keepalives (`FREETOKEN_OPENAI_SSE_KEEPALIVE_S`), and `MTP blk.78` CPU-cache memoization fixes.
- **Phase 7:** `DSA` sparse MMA `bf16` / `fp16` block-64 tiled causal prefill (`glm_dsa_sparse.py`, `BLOCK_H=32`), 3-way Rank-3 dynamic prefill EP routing (`moe.py`), and shared-expert stream overlap.
- **Phase 8 / 8B:** Dual-stage PP2 expert pipeline overlap with 3-slot CMP ring, async early doorbell, OpenMP AVX2 `pp2_ops.cpp` (`combine_2i8_to_bf16`, `combine_2i8_1bf16_to_bf16`, `combine_3bf16_to_bf16`, `doorbell_store_release`), `int8` DSA key prefill rescore (`dsv4/indexer.py`, `attention/dsa.py`), hotness-ordered steal (`hotness_order.json`, `placement-q4xl-v4-r3dyn.json`), and `Q3_K` support (`_BF16_ALLOW_Q3K`) in `expert_tier.py`.

## Building & Launching

1. Build the core FreeToken C++/CUDA extensions and compile the AVX2 `pp2_ops.so` shared library:

   ```bash
   pip install --no-build-isolation -e .
   g++ -O3 -march=native -fopenmp -shared -fPIC \
     python/freetoken/kernel/csrc/glm_pp2/pp2_ops.cpp \
     -o python/freetoken/kernel/csrc/glm_pp2/pp2_ops.so
   ```

2. Launch `512K` Phase 8B serving:

   ```bash
   export MODEL_PATH=/path/to/GLM-5.3-UD-Q4_K_XL-00001-of-00011.gguf
   export GPU_DEVICES="GPU-...,GPU-...,GPU-...,GPU-..."
   ./topologies/glm53-q4xl-dualcmp-phase8b/serve_glm53_q4xl_dualcmp_phase8b.sh
   ```

## Provenance

- **Upstream baseline:** `FlashML-org/FreeToken@8f49e0a` (and local Phase 5 baseline `c198ce9`).
- **Imported checkpoint:** `unsloth/GLM-5.3-GGUF` (`UD-Q4_K_XL` / `UD-Q3_K_XL`), not locally authored.
- **Adapted / newly implemented & AI-assisted local integration:** Phase 6–8B Triton/Python/AVX2 kernels (`glm_ep_i8.py`, `glm_dsa_sparse.py`, `pp2_ops.cpp`, `ce_combine_avx2.cpp`, `expert_parallel.py`, `expert_tier.py`, `prefill_ep.py`), `freetoken_mtpspec.py`, and launch/config templates. Published as a reproducible local baseline, not an upstream PR.
