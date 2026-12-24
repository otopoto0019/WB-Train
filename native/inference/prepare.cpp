#define WB_EXPORTS
#include "../simulator/include/api.h"
#include <algorithm>
#include <cmath>
#include "../simulator/core/error.hpp"

int wb_prepare(const float *moves, size_t length, const float *table, size_t vocab,
               float *out, size_t capacity) {
    if (!moves || !table || !out || !vocab || length % 148 || length / 148 > capacity / 218) {
        last_error = "invalid worker input buffer";
        return 0;
    }
    for (size_t row = 0; row < length / 148; ++row, moves += 148, out += 218) {
        std::copy_n(moves, 108, out);
        for (int j = 0; j < 10; ++j) {
            const float *slot = moves + 108 + j*4;
            float *dst = out + 108 + j*11;
            float id = slot[0];
            if (!(id >= 0 && id < vocab) || id != std::floor(id)) {
                last_error = "invalid H2 card token";
                return 0;
            }
            std::copy_n(table + size_t(id)*8, 8, dst);
            std::copy_n(slot + 1, 3, dst + 8);
        }
    }
    return 1;
}
