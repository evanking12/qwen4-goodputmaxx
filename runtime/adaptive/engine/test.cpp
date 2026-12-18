#include "feedback.hpp"
#include <cassert>
#include <limits>

int main() {
    qwen_d6::Feedback f;
    float p[5] = {1, 1, 1, 1, 1};
    assert(f.price() == 2.46);
    for (int n = 0; n <= 5; ++n) assert(f.width(p, n) == n+1);
    p[1] = std::numeric_limits<float>::quiet_NaN();
    assert(f.width(p, 5) == 2);
    p[0] = 0;
    assert(f.width(p, 5) == 1);
    p[0] = .27f;
    assert(f.width(p, 5) == 1);
    for (int i = 0; i < 60; ++i) f.observe(1, 2, 0, 14);
    assert(f.price() == 4.5 && f.width(p, 5) == 2);
    for (int i = 0; i < 60; ++i) f.observe(6, 5, 4, 3);
    assert(f.price() == 1.5 && f.width(p, 5) == 1);
    assert(f.rounds == 120 && f.wider == 60 && f.shorter == 60);
    assert(qwen_d6::Feedback{}.price() == 2.46);
}
