#include "exl3_moe_coop_instances.cuh"
#include "../exl3_moe_coop_kernel.cuh"

// Minimal Ergo build: instantiate mcg codebook (cb == 1) only for K = 3.
MoeCoopKernel exl3_moe_coop_kernel_a_k3(int cb, int Hi, bool wide)
{
    using namespace exl3_moe_coop_ns;
    const int smem = smem_a_bytes<3>(Hi);
    if (cb != 1) return { nullptr, 0 };
    if (wide) return { (void*) exl3_moe_coop_a_kernel<3, 1, true>, smem };
    return { (void*) exl3_moe_coop_a_kernel<3, 1, false>, smem };
}

MoeCoopKernel exl3_moe_coop_kernel_b_k3(int cb, bool wide)
{
    using namespace exl3_moe_coop_ns;
    const int smem = smem_b_bytes<3>();
    if (cb != 1) return { nullptr, 0 };
    if (wide) return { (void*) exl3_moe_coop_b_kernel<3, 1, true>, smem };
    return { (void*) exl3_moe_coop_b_kernel<3, 1, false>, smem };
}
