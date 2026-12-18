// Specialized 2048 x 512 IQ MoE. The generated header uses the pinned Strata
// quantization and dot helpers. Synchronization follows activation staging.
#include "live.hpp"
#ifdef Q_LIVE
#include <cuda/annotated_ptr>
#endif
#include "iq.cuh"

namespace strata::kernels {
namespace {
#ifdef Q_LIVE
using Args = qmoe::Live;
#else
using Args = qmoe::Call;
#endif
constexpr int F = Q_FORMAT;
constexpr bool GU = Q_GU;
constexpr int QB = F == 16   ? 66
                   : F == 17 ? 74
                   : F == 18 ? 98
                   : F == 19 ? 50
                   : F == 21 ? 110
                   : F == 22 ? 82
                             : 56;
constexpr int row_bytes = QB * (GU ? 8 : 2);
constexpr int xb = GU ? 64 : 16;

template <int C, int NT, int R, bool stage, bool pair>
__device__ __forceinline__ void dot_rows(Args a, int first, int cols, const uint8_t *blob,
                                         const block_q8_1 *x, float *res, const uint32_t *grid) {
    constexpr int lanes = GU ? 32 : 16;
    const int lane = threadIdx.x % lanes;
    constexpr int rows = NT / lanes;
    constexpr int batch = pair ? 2 : 1;
    constexpr int extent = GU ? 64 : R;
    static_assert(extent % (rows * batch) == 0);
#pragma unroll 1
    for (int r = 0; r < extent; r += rows * batch) {
        float sum[batch][C] = {};
#pragma unroll
        for (int k = 0; k < xb; k += lanes) {
            const int part = (lane + k) / 8, off = ((lane + k) % 8) * Fmt<F>::step;
#pragma unroll
            for (int b = 0; b < batch; ++b) {
                const int row = r + threadIdx.x / lanes + rows * b;
                const int id =
                    GU ? ((row & 31) + blockIdx.x * 32 + (row >> 5) * 512) : (blockIdx.x * R + row);
                const auto v = Split<F>::template load<stage>(blob + id * row_bytes, part, off, grid);
#pragma unroll
                for (int j = 0; j < C; ++j)
                    sum[b][j] += Split<F>::apply(v, x + j * xb + part * 8, off);
            }
        }
#pragma unroll
        for (int b = 0; b < batch; ++b) {
            const int row = r + threadIdx.x / lanes + rows * b;
#pragma unroll
            for (int j = 0; j < C; ++j) {
                float z = sum[b][j];
#pragma unroll
                for (int d = lanes / 2; d; d >>= 1)
                    z += __shfl_xor_sync(0xffffffffu, z, d);
                if constexpr (GU) {
                    if (!lane)
                        res[j * 64 + row] = z;
                } else if (j < cols && !lane) {
                    a.output[a.dest[first + j] * 2048 + blockIdx.x * R + row] = z;
                }
            }
        }
    }
}

#ifdef Q_GU1909
template <int NT, int M, int R, bool stage, bool pair, bool exact, bool dual = false>
__global__ void __launch_bounds__(NT, dual ? 2 : 1) expert(Args a) {
#else
template <int NT, int M, int R, bool stage, bool pair, bool exact>
__global__ void __launch_bounds__(NT) expert(Args a) {
#endif
    const int g = blockIdx.y;
    if (g >= *a.groups)
        return;
    int first = a.start[g], end = a.start[g + 1];
    if (first >= end)
        return;
    __shared__ uint32_t table[IqGridWords<F, stage>::value];
    __shared__ float res[GU ? M * 64 : 1];
#ifdef Q_GU1909
    __shared__ __align__(16) int words[M * xb * 9];
#else
    __shared__ int words[M * xb * 9];
#endif
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const auto *blob = reinterpret_cast<const uint8_t *>(a.ptr[g]) + (GU ? 0 : a.down);
#ifdef Q_LIVE
    // The first row in the group resolves back to a routed expert ID.
    int slot = a.layer * 256 + a.ids[a.dest[first]];
    if constexpr (GU)
        if (!blockIdx.x && !threadIdx.x)
            a.state->count[slot] = (end - first + 3) / 4;
    auto hint = a.state->keep[slot] ? cuda::access_property(cuda::access_property::persisting{})
                                    : cuda::access_property(cuda::access_property::streaming{});
    blob = cuda::associate_access_property(blob, hint);
#endif
    const auto *src = static_cast<const int *>(GU ? a.input : a.hidden);
    const auto *x = reinterpret_cast<const block_q8_1 *>(words);
    auto *hq = static_cast<block_q8_1 *>(a.hidden);
    // Load the codebook and the first activations before one common barrier.
    const auto *grid = stage_iq_grid<F, stage>(table, tid, NT);
    for (; first < end; first += M) {
        int cols = min(M, end - first);
        int count = cols;
        if constexpr (!exact) {
            if (cols > 2)
                count = cols <= 4 ? 4 : M;
        }
        for (int j = 0; j < count; ++j) {
            const int i = first + min(j, cols - 1);
            const int ofs = (GU ? a.token[i] : i) * xb * 9;
#ifdef Q_GU1909
            if constexpr (dual) {
                static_assert(xb * 9 % 4 == 0);
                for (int q = tid * 4; q < xb * 9; q += NT * 4)
                    *reinterpret_cast<uint4 *>(words + j * xb * 9 + q) =
                        *reinterpret_cast<const uint4 *>(src + ofs + q);
            } else
#endif
            {
                for (int q = tid; q < xb * 9; q += NT)
                    words[j * xb * 9 + q] = src[ofs + q];
            }
        }
        __syncthreads();
#define RUN(c) dot_rows<c, NT, R, stage, pair>(a, first, cols, blob, x, res, grid)
        if (cols == 1) {
            RUN(1);
        } else if (cols == 2) {
            RUN(2);
        } else if constexpr (M >= 4) {
            if (exact && cols == 3) {
                RUN(3);
            } else if (cols <= 4) {
                RUN(4);
            } else if constexpr (M >= 6) {
                if (exact && cols == 5) {
                    RUN(5);
                } else if (cols <= 6 && (exact || M == 6)) {
                    RUN(6);
                } else if constexpr (M == 8) {
                    if (exact && cols == 7) {
                        RUN(7);
                    } else {
                        RUN(8);
                    }
                }
            }
        }
#undef RUN
        if constexpr (GU) {
            __syncthreads();
            for (int j = warp; j < cols; j += NT / 32) {
                float gate = res[j * 64 + lane], up = res[j * 64 + 32 + lane];
                float val = __fmul_rn(gate / (1.0f + __expf(-gate)), up);
                float mx = fabsf(val), sum = val;
#pragma unroll
                for (int d = 16; d; d >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                    sum += __shfl_xor_sync(0xffffffffu, sum, d);
                }
                float scale = q8_1_finite(mx / 127.0f);
                auto *y = hq + (first + j) * 16 + blockIdx.x;
                y->qs[lane] = q8_1_quant(val, scale, mx);
                if (!lane)
                    y->ds = q8_1_ds(scale, sum);
            }
        }
        if (first + M < end)
            __syncthreads();
    }
}
} // namespace
void Q_IMPL(int v, int cap, Args a, cudaStream_t s) {
#ifdef Q_GU1909
    static_assert(GU);
    // Every Q8_1 row has a 2304-byte stride. Fall back if the base is unaligned.
    if (v == 19) {
        if ((reinterpret_cast<uintptr_t>(a.input) & 15) == 0) {
            expert<512, 4, 64, true, true, true, true><<<dim3(16, cap), 512, 0, s>>>(a);
            return;
        }
        v = 6;
    }
#endif
    switch (v) {
#define CASE(i, nt, m, r, stage, pair, exact)                                                              \
    case i:                                                                                                \
        expert<nt, m, r, stage, pair, exact><<<dim3(GU ? 16 : 2048 / r, cap), nt, 0, s>>>(a);              \
        break
        CASE(1, 256, 4, 64, true, true, true);
        CASE(2, 256, 6, 64, true, true, true);
        CASE(3, 256, 8, 64, true, true, false);
#ifndef Q_LIVE
        CASE(4, 256, 4, 64, true, false, true);
        CASE(5, 256, 6, 64, true, false, false);
#endif
        CASE(6, 512, 4, 64, true, true, true);
        CASE(7, 512, 6, 64, true, true, false);
        CASE(8, 512, 8, 64, true, false, false);
        CASE(9, 256, 4, 64, false, true, true);
#ifndef Q_LIVE
        CASE(10, 256, 2, 64, true, true, true);
        CASE(11, 128, 4, 32, true, true, true);
        CASE(12, 256, 4, 32, true, true, true);
        CASE(13, 512, 4, 128, true, true, true);
        // Same thread and lookup choices as 609. Keep the fragment for every active row.
        CASE(14, GU ? 512 : 256, 8, 64, GU, true, true);
#endif
    default:
        std::abort();
#undef CASE
    }
}
} // namespace strata::kernels
namespace qmoe {
#ifdef Q_LIVE
using Args = Live;
#else
using Args = Call;
#endif
void Q_FN(int v, int cap, Args a, cudaStream_t s) { strata::kernels::Q_IMPL(v, cap, a, s); }
} // namespace qmoe
