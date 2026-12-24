#pragma once
#include <chrono>
#include <cstdint>

namespace wb {
struct Timings {
    bool enabled = false;
    uint64_t calls[4]{}, ns[4]{};
};
inline thread_local Timings timings;
struct Timer {
    using Clock = std::chrono::steady_clock;
    enum Stage { Step, Apply, Legal, Features };
    Stage stage;
    Clock::time_point start{};
    explicit Timer(Stage s) : stage(s) {
        if (timings.enabled) start = Clock::now();
    }
    ~Timer() {
        if (timings.enabled) {
            timings.calls[stage]++;
            timings.ns[stage] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
        }
    }
};
}
