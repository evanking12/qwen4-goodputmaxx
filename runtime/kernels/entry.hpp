#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace qmoe {
using Layout = strata::kernels::NativeExpertLayout;
using Addr = unsigned long long;
struct Call {
    const Addr *ptr;
    const int *start, *groups, *dest, *token;
    const void *input;
    void *hidden;
    float *output;
    size_t down;
};
using Launch = void (*)(int, int, Call, cudaStream_t);
#define Q_DECL(t) void run##t(int, int, Call, cudaStream_t)
Q_DECL(g16);
Q_DECL(g17);
Q_DECL(g19);
Q_DECL(g21);
Q_DECL(g22);
Q_DECL(g29);
Q_DECL(d16);
Q_DECL(d17);
Q_DECL(d18);
Q_DECL(d21);
Q_DECL(d22);
#undef Q_DECL
inline Launch get(bool gu, int fmt) {
    if (gu)
        switch (fmt) {
        case 16:
            return rung16;
        case 17:
            return rung17;
        case 19:
            return rung19;
        case 21:
            return rung21;
        case 22:
            return rung22;
        case 29:
            return rung29;
        }
    else
        switch (fmt) {
        case 16:
            return rund16;
        case 17:
            return rund17;
        case 18:
            return rund18;
        case 21:
            return rund21;
        case 22:
            return rund22;
        }
    return nullptr;
}
} // namespace qmoe
