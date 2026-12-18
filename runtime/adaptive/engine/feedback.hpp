#pragma once
#include <algorithm>
#include <cstddef>
#include "calibration.hpp"

namespace qwen_d6 {
// Per-request state. A width of 1 checks only the target row.
// The caller retains control of prompt lookup, sampling, EOS and context limits.
struct Feedback {
    double millis = 32.0 * 2.46;
    double tokens = 32.0;
    unsigned rounds = 0, wider = 0, shorter = 0;

    double price() const { return std::clamp(millis / tokens, 1.5, 4.5); }

    int width(const float *prob, std::size_t n) const {
        const double value = price();
        double product = 1.0, survival = 1.0, progress = 0.0, best = 0.0;
        int rows = 1;
        for (std::size_t j = 0; j < 5 && j < n; ++j) {
            if (!(prob[j] > 0 && prob[j] <= 1.0f)) break;
            product *= prob[j];
            if (!(product > 0)) break;
            const int band = std::min(9, static_cast<int>(product * 10));
            survival = std::min(survival, calibration[j][band]);
            progress += survival;
            const double gain = value * progress - (cost[j + 1] - cost[0]);
            // Evaluate all prefixes because the marginal cost varies by row.
            if (gain > best) {
                rows = static_cast<int>(j) + 2;
                best = gain;
            }
        }
        return rows;
    }

    void observe(int stock, int rows, int accepted, double elapsed) {
        ++rounds;
        wider += rows > stock;
        shorter += rows < stock;
        millis = .92 * millis + elapsed;
        tokens = .92 * tokens + accepted + 1;
    }
};
} // namespace qwen_d6
