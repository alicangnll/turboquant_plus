#pragma once

// TurboQuant shared LUTs and dequantizers for Metal
// Extracted from the TurboQuant+ ggml-metal.metal (Phase 2 port)
// (the quantizers live in quantize.h so that translation units which include
//  dequantize.h only do not define quantize symbols twice at link time)

#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#if defined(GGML_METAL_EMBED_LIBRARY)
__embed_ggml-common.h__
#else
#include "ggml-common.h"
#endif

// ----- TurboQuant quantize/dequantize with Fast Walsh-Hadamard rotation -----
// Uses O(d log d) WHT instead of O(d²) dense matvec (18× fewer operations)
// 512 bytes of sign arrays instead of 256KB of dense matrices
// ===== INLINED turbo-wht.h =====
// TurboQuant Fast Walsh-Hadamard rotation for Metal
// Replaces 256KB dense matrices with 512 bytes of sign arrays + O(d log d) butterfly
// Generated with seed=42 (rotation) and seed=1042 (QJL)
// --- TurboQuant LUTs ---
constant float turbo_centroids_2bit[4] = { -0.133462f, -0.039994f, 0.039994f, 0.133462f };
constant half  turbo_centroids_2bit_h[4] = { -0.133462h, -0.039994h, 0.039994h, 0.133462h };
constant float turbo_centroids_3bit[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f
};
constant half  turbo_centroids_3bit_h[8] = {
    -0.190685h, -0.117832h, -0.065717h, -0.021460h,
     0.021460h,  0.065717h,  0.117832h,  0.190685h
};
constant float turbo_centroids_4bit[16] = {
    -0.173926f, -0.117195f, -0.089527f, -0.068756f,
    -0.051262f, -0.035597f, -0.020989f, -0.006938f,
     0.006938f,  0.020989f,  0.035597f,  0.051262f,
     0.068756f,  0.089527f,  0.117195f,  0.173926f
};
constant half  turbo_centroids_4bit_h[16] = {
    -0.173926h, -0.117195h, -0.089527h, -0.068756h,
    -0.051262h, -0.035597h, -0.020989h, -0.006938h,
     0.006938h,  0.020989h,  0.035597h,  0.051262h,
     0.068756h,  0.089527h,  0.117195h,  0.173926h
};

// --- Midpoints for nearest-centroid lookup during quantization ---
constant float turbo_mid_2bit[3] = { -0.086728f, 0.0f, 0.086728f };
constant float turbo_mid_3bit[7] = { 
    -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f 
};
constant float turbo_mid_4bit[15] = {
    -0.145560f, -0.103361f, -0.079142f, -0.060009f,
    -0.043430f, -0.028293f, -0.013963f,  0.000000f,
     0.013963f,  0.028293f,  0.043430f,  0.060009f,
     0.079142f,  0.103361f,  0.145560f
};
constant half turbo_mag_3bit_h[4] = {
    0.021460h, 0.065717h, 0.117832h, 0.190685h
};
constant half2 turbo_mag_pairs_h[2] = {
    half2(0.021460h, 0.065717h),   // pair 0: mag indices 0,1
    half2(0.117832h, 0.190685h),   // pair 1: mag indices 2,3
};

// --- Rotation sign arrays ---
constant float turbo_wht_signs1[128] = {
    -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f};
constant float turbo_wht_signs2[128] = {
    1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f};

// --- Pre-packed half4 sign arrays for vectorized WHT (eliminates float→half conversion) ---
constant half4 turbo_wht_signs1_h4[32] = {
    half4(-1.0h, 1.0h, 1.0h, -1.0h), half4(-1.0h, 1.0h, -1.0h, 1.0h),
    half4(-1.0h, -1.0h, 1.0h, 1.0h), half4(1.0h, 1.0h, 1.0h, 1.0h),
    half4(1.0h, -1.0h, 1.0h, -1.0h), half4(1.0h, -1.0h, -1.0h, 1.0h),
    half4(1.0h, 1.0h, -1.0h, 1.0h), half4(1.0h, -1.0h, -1.0h, -1.0h),
    half4(-1.0h, 1.0h, 1.0h, -1.0h), half4(1.0h, 1.0h, -1.0h, 1.0h),
    half4(-1.0h, 1.0h, 1.0h, -1.0h), half4(-1.0h, 1.0h, -1.0h, 1.0h),
    half4(1.0h, 1.0h, 1.0h, -1.0h), half4(-1.0h, -1.0h, -1.0h, -1.0h),
    half4(1.0h, -1.0h, 1.0h, 1.0h), half4(1.0h, 1.0h, -1.0h, 1.0h),
    half4(-1.0h, -1.0h, 1.0h, -1.0h), half4(-1.0h, -1.0h, 1.0h, -1.0h),
    half4(-1.0h, -1.0h, 1.0h, -1.0h), half4(-1.0h, -1.0h, 1.0h, 1.0h),
    half4(1.0h, -1.0h, -1.0h, 1.0h), half4(1.0h, 1.0h, -1.0h, -1.0h),
    half4(1.0h, 1.0h, -1.0h, 1.0h), half4(1.0h, -1.0h, 1.0h, -1.0h),
    half4(-1.0h, 1.0h, 1.0h, -1.0h), half4(1.0h, -1.0h, 1.0h, -1.0h),
    half4(1.0h, 1.0h, 1.0h, 1.0h), half4(-1.0h, 1.0h, -1.0h, 1.0h),
    half4(1.0h, -1.0h, 1.0h, 1.0h), half4(-1.0h, -1.0h, -1.0h, -1.0h),
    half4(-1.0h, 1.0h, 1.0h, -1.0h), half4(1.0h, 1.0h, -1.0h, 1.0h)
};
constant half4 turbo_wht_signs2_h4[32] = {
    half4(1.0h, 1.0h, 1.0h, 1.0h), half4(-1.0h, 1.0h, 1.0h, -1.0h),
    half4(1.0h, -1.0h, -1.0h, -1.0h), half4(1.0h, -1.0h, -1.0h, -1.0h),
    half4(1.0h, 1.0h, -1.0h, -1.0h), half4(1.0h, -1.0h, 1.0h, -1.0h),
    half4(1.0h, -1.0h, -1.0h, 1.0h), half4(-1.0h, 1.0h, 1.0h, 1.0h),
    half4(1.0h, 1.0h, -1.0h, -1.0h), half4(-1.0h, 1.0h, -1.0h, -1.0h),
    half4(-1.0h, -1.0h, -1.0h, -1.0h), half4(1.0h, 1.0h, 1.0h, -1.0h),
    half4(1.0h, -1.0h, 1.0h, 1.0h), half4(1.0h, -1.0h, -1.0h, 1.0h),
    half4(-1.0h, -1.0h, -1.0h, -1.0h), half4(-1.0h, -1.0h, 1.0h, 1.0h),
    half4(1.0h, -1.0h, 1.0h, -1.0h), half4(-1.0h, -1.0h, -1.0h, 1.0h),
    half4(-1.0h, 1.0h, -1.0h, 1.0h), half4(-1.0h, -1.0h, 1.0h, 1.0h),
    half4(-1.0h, 1.0h, -1.0h, 1.0h), half4(1.0h, -1.0h, 1.0h, -1.0h),
    half4(-1.0h, -1.0h, -1.0h, 1.0h), half4(-1.0h, -1.0h, 1.0h, -1.0h),
    half4(1.0h, -1.0h, 1.0h, 1.0h), half4(1.0h, -1.0h, -1.0h, 1.0h),
    half4(-1.0h, 1.0h, -1.0h, 1.0h), half4(1.0h, -1.0h, -1.0h, 1.0h),
    half4(-1.0h, 1.0h, -1.0h, 1.0h), half4(1.0h, -1.0h, 1.0h, -1.0h),
    half4(1.0h, -1.0h, -1.0h, -1.0h), half4(-1.0h, -1.0h, 1.0h, -1.0h)
};

// --- QJL sign arrays ---
constant float turbo_qjl_wht_signs1[128] = {
    1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
constant float turbo_qjl_wht_signs2[128] = {
    1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f};

// --- Fast Walsh-Hadamard Transform (in-place, normalized) ---
// O(n log n) = 896 operations for n=128, vs O(n²) = 16384 for dense matvec
static void turbo_fwht_128(thread float * x) {
    for (int h = 1; h < 128; h *= 2) {
        for (int i = 0; i < 128; i += h * 2) {
            for (int j = i; j < i + h; j++) {
                float a = x[j];
                float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
}

// --- Forward rotation: signs1 → FWHT → signs2 ---
static void turbo_rotate_forward(thread float * x, constant float * s1, constant float * s2) {
    const float inv_sqrt = 0.088388347f; // 1/sqrt(128)
    for (int i = 0; i < 128; i++) x[i] *= s1[i];
    turbo_fwht_128(x);
    for (int i = 0; i < 128; i++) x[i] *= s2[i] * inv_sqrt;
}

static void turbo_rotate_inverse(thread float * x, constant float * s1, constant float * s2) {
    const float inv_sqrt = 0.088388347f; // 1/sqrt(128)
    for (int i = 0; i < 128; i++) x[i] *= s2[i];
    turbo_fwht_128(x);
    for (int i = 0; i < 128; i++) x[i] *= s1[i] * inv_sqrt;
}

// ===== END turbo-wht.h =====

// ----- turbo3 dequantize with per-thread block cache -----
// The rotation requires all 128 elements. Flash attention calls dequantize
// up to 32× per block (once per 4-element chunk). We cache the full
// dequantized block per thread and only recompute when the block pointer changes.

// turbo3 dequant — full block dequantize with inverse rotation
// Must process all 128 elements to apply WHT inverse rotation
// Half-precision vectorized WHT for faster dequant.
// Uses half4 vectors for 4-wide SIMD throughput on Apple GPU.
// Centroids fit in fp16 (max |val| = 0.19), butterfly stays in range.
static void turbo_fwht_128_half4(thread half4 * v) {
    // 32 half4 vectors = 128 elements
    // Stage h=1: butterfly between elements 0,1 and 2,3 within each half4
    for (int i = 0; i < 32; i++) {
        half4 a = v[i];
        v[i] = half4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
    }
    // Stage h=2: butterfly between elements 0,2 and 1,3 within each half4
    for (int i = 0; i < 32; i++) {
        half4 a = v[i];
        v[i] = half4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    }
    // Stages h=4,8,16,32,64: butterfly between half4 vectors
    for (int h = 4; h < 128; h *= 2) {
        int vec_stride = h / 4;  // distance in half4 units
        for (int i = 0; i < 32; i++) {
            int group_pos = i % (2 * vec_stride);
            if (group_pos < vec_stride) {
                int partner = i + vec_stride;
                half4 a = v[i];
                half4 b = v[partner];
                v[i]       = a + b;
                v[partner] = a - b;
            }
        }
    }
}

// ----- turbo2 dequantize -----
// 2-bit indices (4 centroids), no signs byte. Simpler than turbo3.
// Block size 32, nl=2 for non-vec (32/16), nl=8 for vec (32/4).

// Non-vec: 16 elements per call (il ∈ {0,1}), returns type4x4
template <typename type4x4>
void dequantize_turbo2_0(device const block_turbo2_0 * xb, short il, thread type4x4 & reg) {
    const float norm_b = float(xb->norm);
    const int off = il * 16;
    float4x4 res;
    for (int g = 0; g < 4; g++) {
        const int goff = off + g * 4;
        const uint8_t qb = xb->qs[goff / 4];
        res[g] = float4(
            float(turbo_centroids_2bit_h[(qb      ) & 0x03]),
            float(turbo_centroids_2bit_h[(qb >> 2) & 0x03]),
            float(turbo_centroids_2bit_h[(qb >> 4) & 0x03]),
            float(turbo_centroids_2bit_h[(qb >> 6)       ])
        ) * norm_b;
    }
    reg = (type4x4) res;
}

// Vec: 4 elements per call (il ∈ {0..7}), returns type4
template <typename type4>
void dequantize_turbo2_0_t4(device const block_turbo2_0 * xb, short il, thread type4 & reg) {
    const float norm_b = float(xb->norm);
    const int off = il * 4;

    // Simplest possible centroid-only dequant (Natural Space)
    reg = type4(
        float(turbo_centroids_2bit_h[(xb->qs[off/4] >> ((off%4)*2)) & 0x03]),
        float(turbo_centroids_2bit_h[(xb->qs[(off+1)/4] >> (((off+1)%4)*2)) & 0x03]),
        float(turbo_centroids_2bit_h[(xb->qs[(off+2)/4] >> (((off+2)%4)*2)) & 0x03]),
        float(turbo_centroids_2bit_h[(xb->qs[(off+3)/4] >> (((off+3)%4)*2)) & 0x03])
    ) * norm_b;
}

template <typename type4>
void dequantize_turbo2_0_t4_k(device const block_turbo2_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo2_0_t4(xb, il, reg);
}

// Natural-space K dequant: K is stored WHT-rotated, Q is also WHT-rotated in graph.
// _k_nat returns rotated values — same as _t4_k — ensuring Q_rot^T @ K_rot is correct.
template <typename type4>
void dequantize_turbo2_0_t4_k_nat(device const block_turbo2_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo2_0_t4_k(xb, il, reg);
}

// Block-32 dequant: no WHT needed (graph handles rotation). Just centroid lookup + norm scale.
// With QK_TURBO3=32: nl=2 for non-vec FA (32/16), nl=8 for vec FA (32/4).
// Much less redundant work than block-128.

// Optimized turbo3 dequant: batch byte reads, unrolled index extraction.
// Non-vec: 16 elements per call (il ∈ {0,1}), returns type4x4
template <typename type4x4>
void dequantize_turbo3_0(device const block_turbo3_0 * xb, short il, thread type4x4 & reg) {
    const float norm_b = float(xb->norm);
    const int off = il * 16;
    float4x4 res;
    for (int g = 0; g < 4; g++) {
        const int j = off + g * 4;
        const uint8_t q0 = (xb->qs[j/4] >> ((j%4)*2)) & 0x3;
        const uint8_t s0 = (xb->signs[j/8] >> (j%8)) & 1;
        const uint8_t q1 = (xb->qs[(j+1)/4] >> (((j+1)%4)*2)) & 0x3;
        const uint8_t s1 = (xb->signs[(j+1)/8] >> ((j+1)%8)) & 1;
        const uint8_t q2 = (xb->qs[(j+2)/4] >> (((j+2)%4)*2)) & 0x3;
        const uint8_t s2 = (xb->signs[(j+2)/8] >> ((j+2)%8)) & 1;
        const uint8_t q3 = (xb->qs[(j+3)/4] >> (((j+3)%4)*2)) & 0x3;
        const uint8_t s3 = (xb->signs[(j+3)/8] >> ((j+3)%8)) & 1;
        res[g] = float4(
            float(turbo_centroids_3bit_h[q0 | (s0 << 2)]),
            float(turbo_centroids_3bit_h[q1 | (s1 << 2)]),
            float(turbo_centroids_3bit_h[q2 | (s2 << 2)]),
            float(turbo_centroids_3bit_h[q3 | (s3 << 2)])
        ) * norm_b;
    }
    reg = (type4x4) res;
}

// Vec: 4 elements per call (il ∈ {0..7}), returns type4
template <typename type4>
void dequantize_turbo3_0_t4(device const block_turbo3_0 * xb, short il, thread type4 & reg) {
    const float norm_b = float(xb->norm);
    const int off = il * 4;
    float4 res;
    for (int i = 0; i < 4; i++) {
        const int j = off + i;
        const uint8_t q0 = (xb->qs[j/4] >> ((j%4)*2)) & 0x3;
        const uint8_t s0 = (xb->signs[j/8] >> (j%8)) & 0x1;
        res[i] = float(turbo_centroids_3bit_h[q0 | (s0 << 2)]);
    }
    reg = type4(res * norm_b);
}

// K-cache variant: same as _t4 (K is stored in WHT-rotated space, Q is rotated in graph)
template <typename type4>
void dequantize_turbo3_0_t4_k(device const block_turbo3_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo3_0_t4(xb, il, reg);
}

// Natural-space K dequant: K is stored WHT-rotated, Q is also WHT-rotated in graph.
// So _k_nat returns rotated values — same as _t4_k — ensuring Q_rot^T @ K_rot is correct.
template <typename type4>
void dequantize_turbo3_0_t4_k_nat(device const block_turbo3_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo3_0_t4_k(xb, il, reg);
}

// ----- turbo4 dequantize with per-thread block cache -----

static void turbo4_dequantize_full_block(device const block_turbo4_0 * xb, thread float * cache) {
    const float norm = float(xb->norm);

    // 4-bit nibble unpack — 2 elements per byte, simple and fast
    for (int j = 0; j < 128; j++) {
        uint8_t idx = (xb->qs[j / 2] >> ((j % 2) * 4)) & 0xF;
        cache[j] = turbo_centroids_4bit[idx] * norm;
    }
}

template <typename type4x4>
void dequantize_turbo4_0(device const block_turbo4_0 * xb, short il, thread type4x4 & reg) {
    const float norm = float(xb->norm);
    const int off = il * 16;
    float4x4 res;
    for (int g = 0; g < 4; g++) {
        const int goff = off + g * 4;
        const uint8_t qb0 = xb->qs[goff / 2];
        const uint8_t qb1 = xb->qs[(goff + 2) / 2];
        res[g] = float4(
            float(turbo_centroids_4bit_h[(qb0     ) & 0xF]),
            float(turbo_centroids_4bit_h[(qb0 >> 4) & 0xF]),
            float(turbo_centroids_4bit_h[(qb1     ) & 0xF]),
            float(turbo_centroids_4bit_h[(qb1 >> 4) & 0xF])
        ) * norm;
    }
    reg = (type4x4) res;
}

template <typename type4>
void dequantize_turbo4_0_t4(device const block_turbo4_0 * xb, short il, thread type4 & reg) {
    const float norm = float(xb->norm);
    const int off = il * 4;
    const uint8_t qb0 = xb->qs[off / 2];
    const uint8_t qb1 = xb->qs[(off + 2) / 2];
    reg = type4(
        float(turbo_centroids_4bit_h[(qb0     ) & 0xF]),
        float(turbo_centroids_4bit_h[(qb0 >> 4) & 0xF]),
        float(turbo_centroids_4bit_h[(qb1     ) & 0xF]),
        float(turbo_centroids_4bit_h[(qb1 >> 4) & 0xF])
    ) * norm;
}

// FA dequantizers: use standard (raw) dequantization.
// Rotation is handled at the graph level (Q and FA-Output) and storage level (K/V cache).
template <typename type4x4>
void dequantize_turbo4_0_k(device const block_turbo4_0 * xb, short il, thread type4x4 & reg) {
    dequantize_turbo4_0(xb, il, reg);
}

template <typename type4>
void dequantize_turbo4_0_t4_k(device const block_turbo4_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo4_0_t4(xb, il, reg);
}

// turbo4 is quantized in Natural Space (no WHT in set_rows), so _k_nat == _t4_k.
template <typename type4>
void dequantize_turbo4_0_t4_k_nat(device const block_turbo4_0 * xb, short il, thread type4 & reg) {
    dequantize_turbo4_0_t4_k(xb, il, reg);
}
