# GLM-5.3 `UD-Q4_K_XL` Dual-CMP 170HX Phase 5 Topology (`512K` FP8 KV)

Sanitized local build baseline capturing the heterogeneous Dual-CMP 170HX production
serving stack for `GLM-5.3-UD-Q4_K_XL` (`467,289,116,837` bytes, `11/11` shards,
`glm-dsa`, `78` main layers = `3` dense + `75` MoE `256x8` + `1` MTP `blk.78`) over
upstream `FlashML-org/FreeToken` commit `8f49e0a`.

## Hardware Layout

| Logical Rank | Device Class | Role | Link / Notes |
| ---: | --- | --- | --- |
| `0` | RTX 4090 `48 GiB` (`sm_89`) | PP2 Stage 0 `[0, 46)`, `43` MoE layers + `695` dynamic cache slots | PCIe 4.0 x16 |
| `1` | RTX 4080 SUPER `32 GiB` (`sm_89`) | PP2 Stage 1 `[46, 78)`, `32` MoE layers + `335` dynamic cache slots + `MTP blk.78` dense/MLA/Q8_0 head | PCIe 4.0 x16 |
| `2` | CMP 170HX `80 GiB` (`sm_80`, `118` SMs) | Static Expert Tier 0 (`3,584` experts, `76.49 GiB`, zero dynamic refill) | PCIe 4.0 x4 (`6.47/6.60 GB/s`) |
| `3` | CMP 170HX `80 GiB` (`sm_80`, `104` SMs) | Static Expert Tier 1 (`3,584` experts, `76.48 GiB`) | PCIe 4.0 x16 (`25.43/24.72 GB/s`) |
| Host | 56C/112T AMD EPYC 7663 + `995 GiB` DDR4-2933 | Authoritative host expert banks + AVX2 `q8_K` CPU MoE (`C01`) + `blk.78` MTP CPU routed experts | `NCCL_P2P_DISABLE=1` |

- **Static residency:** `7,168 / 19,200` routed experts (`152.97 GiB` across Ranks 2 & 3, `70.35%` held-out `val_q4` static hit rate via `placement-q4xl-v3-mmq.json`), plus `1,030` dynamic LRU slots on Ranks 0 & 1 (`695,335,0,0`).
- **Context & KV:** `524,288` tokens (`512K`), `FP8` MLA KV cache, `16K` prefill chunks (`8K` EP blocks on Ranks 2 & 3 with `sm_80` BF16 Tensor Core prefill and `DSA` tiled causal `GROUPS_S=1`).
- **Speculative decoding:** Always-on GPU+CPU `MTP blk.78` (`overlay/freetoken_mtpspec.py`, `overlay/mtp_gpu.py`) with temperature-aware adaptive depth (`k in {1, 2}` greedy, `k=1` non-greedy single-sync top-256 rejection sampling).

## Measured Phase 5 Performance (`512K` FP8 KV)

Measured on the reference four-GPU EPYC rig against the promoted `512K` Phase 5 build:

- **Decode suite (`overall_mean_tps`):** `20.180 tok/s` (`science 3x512 = 20.218`, `speed 4x512 = 20.654` [`code 20.087`, `science 20.203`, `malay 21.305`, `planning 21.020`], `long_code_2048 = 19.006`, `oos_coding_1024 = 19.461`, `8K` sliding window `17.425`).
- **Non-greedy chat (`T=0.7, top_p=0.95`):** `20.013 tok/s` fresh mean (`0` MTP fallbacks).
- **Cold prompt processing (`MTP ON`):** `15K` needle `18.839 s` (`782.7 tok/s`), `64K` needle `82.302 s` cold (`763.9 tok/s`), `265,192`-token needle `405.322 s` (`654.3 tok/s`, `15.16 tok/s` decode).
- **Peak-prefill minimum free VRAM across `265K` sweep:** `[0.63, 0.74, 0.54, 0.67] GiB` on Ranks `0..3` with zero OOMs, Xids, or PCIe AER errors.

## Building & Launching

1. Build the C++/CUDA extensions (including the integrated `C01` AVX2 `q8_K` kernels under `python/freetoken/kernel/csrc/cpu_moe/` and `mmid.cu` updates) in a Python environment with PyTorch + CUDA toolkit installed:

   ```bash
   pip install --no-build-isolation -e .
   ```

2. Launch `512K` Phase 5 serving (`MODEL_PATH` required; override `GPU_DEVICES`, `HOST`, `PORT`, `PYTHON_BIN` as needed):

   ```bash
   export MODEL_PATH=/path/to/GLM-5.3-UD-Q4_K_XL-00001-of-00011.gguf
   export GPU_DEVICES="GPU-...,GPU-...,GPU-...,GPU-..."
   ./topologies/glm53-q4xl-dualcmp-phase5/serve_glm53_q4xl_dualcmp.sh
   ```

3. An alternate `384K` (`393,216`) template for symmetric dual `32 GiB` Ada GPUs (`cut=38`, `330,290,0,0` dynamic slots) is provided in `serve_glm53_dual4080s_384k.sh`.

## Provenance

Per local repository policy, provenance of every material layer is disclosed explicitly:

- **Upstream baseline:** `FlashML-org/FreeToken` at commit `8f49e0a`.
- **Imported checkpoint:** `unsloth/GLM-5.3-GGUF` (`UD-Q4_K_XL`, repository revision `346b3591c7f28d1a23716f97a065ecf12ec14771`), not locally authored.
- **Adapted / newly implemented & AI-assisted local integration:** heterogeneous Dual-CMP static/dynamic EP4 pipeline (`glm_moe_dsa` + `offload_cache` + `execution`), `Q39` server/prefill/output-budget hardening, `C01` AVX2 `q8_K` CPU MoE kernels, `HPKT`/`IDXW1` `DSA` graph & control-token guard overlays, `sm_80` BF16 Tensor Core prefill + `DSA` tiled prefill (`GROUPS_S=1`), and the adaptive `MTP blk.78` (`overlay/mtp_gpu.py`, `overlay/freetoken_mtpspec.py`) speculative sampling layer.
- This branch is published as an imported/adapted local build baseline for reproducibility, **not** as an upstream-ready pull request.
