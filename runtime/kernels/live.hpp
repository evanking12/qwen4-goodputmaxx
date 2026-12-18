#pragma once
#include "entry.hpp"
namespace qmoe {
constexpr int N = 40 * 256;
struct State {
    float score[N];
    unsigned char count[N], keep[N];
    int prior;
};
struct Live : Call {
    State *state;
    const int *ids;
    int layer;
};
using LiveLaunch = void (*)(int, int, Live, cudaStream_t);
#define DECL(id) void live##id(int, int, Live, cudaStream_t)
DECL(g16);
DECL(g17);
DECL(g19);
DECL(g21);
DECL(g22);
DECL(g29);
DECL(d16);
DECL(d17);
DECL(d18);
DECL(d21);
DECL(d22);
#undef DECL
inline LiveLaunch live_get(bool g, int f) {
    if (g)
        switch (f) {
        case 16:
            return liveg16;
        case 17:
            return liveg17;
        case 19:
            return liveg19;
        case 21:
            return liveg21;
        case 22:
            return liveg22;
        case 29:
            return liveg29;
        }
    else
        switch (f) {
        case 16:
            return lived16;
        case 17:
            return lived17;
        case 18:
            return lived18;
        case 21:
            return lived21;
        case 22:
            return lived22;
        }
    return nullptr;
}
} // namespace qmoe
