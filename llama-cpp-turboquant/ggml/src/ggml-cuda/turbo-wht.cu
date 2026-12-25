#include "common-reduce.cuh"
#include "turbo-quant.cuh"
#include "turbo-wht.cuh"

// ─── CUDA kernel ──────────────────────────────────────────────────────────────
//
// Templated on direction and group_size (128 or 64).
// 1 warp (32 lanes) per group, 4 warps (128 threads) per block.
// Pure register + warp-shuffle butterflies: ZERO shared memory and ZERO __syncthreads().
// direction: 0 = forward (signs1 → WHT → signs2), 1 = inverse (signs2 → WHT → signs1)

static constexpr int TURBO_WHT_WARPS_PER_BLOCK = 4;

template <int direction, int group_size>
static __global__ void k_turbo_wht_f32(const float * __restrict__ src,
                                        float * __restrict__ dst,
                                        const float * __restrict__ scale_inv,
                                        int64_t n_groups,
                                        int64_t head_dim,
                                        int64_t groups_per_head) {
    static_assert(group_size == 128 || group_size == 64, "group_size must be 128 or 64");

    const int64_t g = (int64_t)blockIdx.x * TURBO_WHT_WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (g >= n_groups) return;

    const int lane = threadIdx.x & 31;  // 0 .. 31

    const int64_t head_idx    = g / groups_per_head;
    const int64_t grp_in_head = g % groups_per_head;
    const int64_t base        = head_idx * head_dim + grp_in_head * group_size;

    const float * s_first  = (group_size == 128)
        ? ((direction == 0) ? TURBO_WHT_SIGNS1    : TURBO_WHT_SIGNS2)
        : ((direction == 0) ? TURBO_WHT_SIGNS1_64 : TURBO_WHT_SIGNS2_64);
    const float * s_second = (group_size == 128)
        ? ((direction == 0) ? TURBO_WHT_SIGNS2    : TURBO_WHT_SIGNS1)
        : ((direction == 0) ? TURBO_WHT_SIGNS2_64 : TURBO_WHT_SIGNS1_64);

    if constexpr (group_size == 128) {
        const int off = lane * 4;
        float v0 = src[base + off + 0];
        float v1 = src[base + off + 1];
        float v2 = src[base + off + 2];
        float v3 = src[base + off + 3];

        if (direction == 0 && scale_inv != nullptr) {
            v0 *= scale_inv[off + 0];
            v1 *= scale_inv[off + 1];
            v2 *= scale_inv[off + 2];
            v3 *= scale_inv[off + 3];
        }

        v0 *= s_first[off + 0];
        v1 *= s_first[off + 1];
        v2 *= s_first[off + 2];
        v3 *= s_first[off + 3];

        // Stage h=1 and h=2 in registers
        {
            const float a0 = v0 + v1, a1 = v0 - v1;
            const float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2;
            v1 = a1 + a3;
            v2 = a0 - a2;
            v3 = a1 - a3;
        }

        // Stages h=4, 8, 16, 32, 64 across the 32 warp lanes
#pragma unroll
        for (int delta = 1; delta <= 16; delta <<= 1) {
            const float p0 = ggml_cuda_shfl_xor(v0, delta, 32);
            const float p1 = ggml_cuda_shfl_xor(v1, delta, 32);
            const float p2 = ggml_cuda_shfl_xor(v2, delta, 32);
            const float p3 = ggml_cuda_shfl_xor(v3, delta, 32);
            const bool upper = (lane & delta) != 0;
            v0 = upper ? (p0 - v0) : (v0 + p0);
            v1 = upper ? (p1 - v1) : (v1 + p1);
            v2 = upper ? (p2 - v2) : (v2 + p2);
            v3 = upper ? (p3 - v3) : (v3 + p3);
        }

        constexpr float inv_sqrt = 0.08838834764831845f; // 1/sqrt(128)
        v0 *= inv_sqrt * s_second[off + 0];
        v1 *= inv_sqrt * s_second[off + 1];
        v2 *= inv_sqrt * s_second[off + 2];
        v3 *= inv_sqrt * s_second[off + 3];

        if (direction == 1 && scale_inv != nullptr) {
            v0 *= scale_inv[off + 0];
            v1 *= scale_inv[off + 1];
            v2 *= scale_inv[off + 2];
            v3 *= scale_inv[off + 3];
        }

        dst[base + off + 0] = v0;
        dst[base + off + 1] = v1;
        dst[base + off + 2] = v2;
        dst[base + off + 3] = v3;
    } else {
        // group_size == 64: 2 elements per lane
        const int off = lane * 2;
        float v0 = src[base + off + 0];
        float v1 = src[base + off + 1];

        if (direction == 0 && scale_inv != nullptr) {
            v0 *= scale_inv[off + 0];
            v1 *= scale_inv[off + 1];
        }

        v0 *= s_first[off + 0];
        v1 *= s_first[off + 1];

        // Stage h=1 in registers
        {
            const float a0 = v0 + v1;
            const float a1 = v0 - v1;
            v0 = a0;
            v1 = a1;
        }

        // Stages h=2, 4, 8, 16, 32 across the 32 warp lanes
#pragma unroll
        for (int delta = 1; delta <= 16; delta <<= 1) {
            const float p0 = ggml_cuda_shfl_xor(v0, delta, 32);
            const float p1 = ggml_cuda_shfl_xor(v1, delta, 32);
            const bool upper = (lane & delta) != 0;
            v0 = upper ? (p0 - v0) : (v0 + p0);
            v1 = upper ? (p1 - v1) : (v1 + p1);
        }

        constexpr float inv_sqrt = 0.125f; // 1/sqrt(64)
        v0 *= inv_sqrt * s_second[off + 0];
        v1 *= inv_sqrt * s_second[off + 1];

        if (direction == 1 && scale_inv != nullptr) {
            v0 *= scale_inv[off + 0];
            v1 *= scale_inv[off + 1];
        }

        dst[base + off + 0] = v0;
        dst[base + off + 1] = v1;
    }
}

// ─── Simple copy kernel for tail elements (identity pass-through) ────────────

static __global__ void k_turbo_wht_copy_tail(const float * __restrict__ src,
                                              float * __restrict__ dst,
                                              int64_t n_heads,
                                              int64_t head_dim,
                                              int64_t tail_offset,
                                              int tail_size) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_heads * tail_size) return;

    const int64_t head_idx  = i / tail_size;
    const int64_t tail_elem = i % tail_size;
    const int64_t offset    = head_idx * head_dim + tail_offset + tail_elem;
    dst[offset] = src[offset];
}

// ─── Dispatch ─────────────────────────────────────────────────────────────────

void ggml_cuda_turbo_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const ggml_tensor * scale_tensor = dst->src[1];  // InnerQ scale_inv (may be NULL)

    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    int direction;
    int group_size;
    memcpy(&direction, dst->op_params + 0, sizeof(int));
    memcpy(&group_size, dst->op_params + sizeof(int), sizeof(int));

    const int64_t head_dim        = src->ne[0];
    const int64_t n_heads         = ggml_nelements(src) / head_dim;

    GGML_ASSERT(group_size == 64 || group_size == 128);
    const int64_t groups_per_head = head_dim / group_size;
    const int     tail_size       = (int)(head_dim % group_size);
    const int64_t n_groups        = groups_per_head * n_heads;

    const float * src_ptr = (const float *) src->data;
    float       * dst_ptr = (float       *) dst->data;
    const float * scale_inv_ptr = scale_tensor ? (const float *) scale_tensor->data : nullptr;

    cudaStream_t stream = ctx.stream();

    // Process full groups: 1 warp (32 lanes) per group, 4 warps (128 threads) per block
    if (n_groups > 0) {
        const unsigned int n_blocks = (unsigned int)((n_groups + TURBO_WHT_WARPS_PER_BLOCK - 1) / TURBO_WHT_WARPS_PER_BLOCK);
        dim3 blocks(n_blocks);
        dim3 threads(TURBO_WHT_WARPS_PER_BLOCK * 32);
        if (group_size == 128) {
            if (direction == 0) {
                k_turbo_wht_f32<0, 128><<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, scale_inv_ptr, n_groups, head_dim, groups_per_head);
            } else {
                k_turbo_wht_f32<1, 128><<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, scale_inv_ptr, n_groups, head_dim, groups_per_head);
            }
        } else {
            if (direction == 0) {
                k_turbo_wht_f32<0, 64><<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, scale_inv_ptr, n_groups, head_dim, groups_per_head);
            } else {
                k_turbo_wht_f32<1, 64><<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, scale_inv_ptr, n_groups, head_dim, groups_per_head);
            }
        }
    }

    // Pass through tail elements unchanged (no rotation)
    // Not needed for 64-aligned dims but kept for completeness
    if (tail_size > 0) {
        const int64_t total_tail = n_heads * tail_size;
        const int block_sz = 256;
        const int n_blocks = (int)((total_tail + block_sz - 1) / block_sz);
        k_turbo_wht_copy_tail<<<n_blocks, block_sz, 0, stream>>>(
            src_ptr, dst_ptr, n_heads, head_dim, groups_per_head * group_size, tail_size);
    }
}
