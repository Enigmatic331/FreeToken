#include "exl3_moe_coop_instances.cuh"
#include "../exl3_moe_coop_kernel.cuh"

// Minimal Ergo build: instantiate mcg codebook (cb == 1) only for K = 2.
MoeCoopKernel exl3_moe_coop_kernel_a_k2(int cb, int Hi, bool wide)
{
    using namespace exl3_moe_coop_ns;
    const int smem = smem_a_bytes<2>(Hi);
    if (cb != 1) return { nullptr, 0 };
    if (wide) return { (void*) exl3_moe_coop_a_kernel<2, 1, true>, smem };
    return { (void*) exl3_moe_coop_a_kernel<2, 1, false>, smem };
}

MoeCoopKernel exl3_moe_coop_kernel_b_k2(int cb, bool wide)
{
    using namespace exl3_moe_coop_ns;
    const int smem = smem_b_bytes<2>();
    if (cb != 1) return { nullptr, 0 };
    if (wide) return { (void*) exl3_moe_coop_b_kernel<2, 1, true>, smem };
    return { (void*) exl3_moe_coop_b_kernel<2, 1, false>, smem };
}
