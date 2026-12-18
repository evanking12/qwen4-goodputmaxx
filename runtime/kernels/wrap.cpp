#include "entry.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
using namespace qmoe;
#define ARGS                                                                                               \
    const Layout &L, const Addr *ptr, const int *start, const int *groups, const int *dest,                \
        const int *token, int64_t cap, int64_t entries, const void *x, void *scratch, float *out,          \
        void *stream, int64_t gy
extern "C" void
    __real__ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l(
        ARGS);
extern "C" void
__wrap__ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l(
    ARGS) {
#ifdef Q_MULTI
    int config = current % 10000;
#elif defined(Q_DESKTOP)
    // The desktop binary never reads a runtime variant number or a policy file.
    static_assert(Q_DESKTOP == 609 || Q_DESKTOP == 614 || Q_DESKTOP == 1909);
    constexpr int config = Q_DESKTOP;
#else
    static int config = []() {
        const char *v = std::getenv("Q_MOE");
        int mode = v ? std::atoi(v) : 0;
        std::fprintf(stderr, "qmoe dispatch %d\n", mode);
        return mode;
    }();
#endif
    auto gu = get(true, L.gu_type), dn = get(false, L.d_type);
    if (!config || !gu || !dn || cap != entries || cap <= 0 || cap > 64 || cap % 8 || gy ||
        L.n_embd != 2048 || L.n_ff != 512 || L.gu_nib || L.had_block || L.tail_off) {
        __real__ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l(
            L, ptr, start, groups, dest, token, cap, entries, x, scratch, out, stream, gy);
        return;
    }
    int gv = config / 100, dv = config % 100;
    if (config == 1) {
        constexpr int g[] = {0, 10, 1, 6, 8, 3, 6, 3, 3}, d[] = {0, 4, 6, 9, 9, 2, 9, 2, 2};
        gv = g[cap / 8];
        dv = d[cap / 8];
    }
#ifdef Q_MULTI
    auto &note = seen;
    if (!note[cap / 8]) {
        note[cap / 8] = true;
#else
    static std::atomic<bool> note[9]{};
    if (!note[cap / 8].exchange(true, std::memory_order_relaxed)) {
#endif
        std::fprintf(stderr, "qmoe active T=%ld GU=%d DN=%d\n", cap / 8, gv, dv);
    }
    auto h = static_cast<uint8_t *>(scratch) + 3 * 2048 * cap;
    Call a{ptr, start, groups, dest, token, x, h, out, L.down_off};
    auto s = static_cast<cudaStream_t>(stream);
#ifdef Q_MULTI
    if (current >= 100000) {
        __real__ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l(
            L, ptr, start, groups, dest, token, cap, entries, x, scratch, out, stream, gy);
        CK(cudaMemcpyAsync(ctx->hidden, h, cap * 576, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(ctx->ref, out, cap * 8192, cudaMemcpyDeviceToDevice, s));
    }
    execute(a, cap, gv, dv, L.gu_type, L.d_type, s);
    if (current >= 100000) {
        compare<<<(cap * 144 + 255) / 256, 256, 0, s>>>((unsigned *)h, (unsigned *)ctx->hidden, cap * 144,
                                                        &ctx->stats, layer, L.gu_type, true);
        compare<<<cap * 8, 256, 0, s>>>((unsigned *)out, (unsigned *)ctx->ref, cap * 2048, &ctx->stats,
                                        layer, L.d_type, false);
    }
#else
    gu(gv, cap, a, s);
    dn(dv, cap, a, s);
#endif
    if (cudaGetLastError() != cudaSuccess)
        std::abort();
}
