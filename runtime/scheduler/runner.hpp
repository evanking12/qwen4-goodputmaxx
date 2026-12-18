#pragma once
#include <cstdint>
namespace ctx6 {
// Written at the existing synchronization point, isolated per engine thread.
// Consume only if position AND all five picks agree with this window.
struct Runner {
    int64_t pos = -1;
    int32_t id[5]{}, alt[5]{};
    float p2[5]{};
    double surv[5]{}, premium=-1;
};
inline thread_local Runner runner;
}
