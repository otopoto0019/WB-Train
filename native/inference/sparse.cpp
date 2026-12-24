#define WB_EXPORTS
#include "../simulator/include/api.h"
#include <vector>
#include <new>

#include <cstring>
size_t wb_sparse(float *data, size_t length) {
    if (!data || length > INT32_MAX) return length;
    static_assert(sizeof(float) == sizeof(uint32_t));
    auto nonzero = [](const float *x) {
        uint32_t bits;
        std::memcpy(&bits, x, sizeof(bits));
        return bits != 0;
    };
    size_t count = 0;
    for (size_t i = 0; i < length; ++i) count += nonzero(data + i);
    if (count * 2 >= length) return length;
    // Store indices separately until all source values have been consumed.
    try {
        std::vector<uint32_t> indices;
        indices.reserve(count);
        for (size_t i = 0; i < length; ++i) {
            if (!nonzero(data + i)) continue;
            if (indices.size() != i)
                std::memcpy(data + indices.size(), data + i, sizeof(float));
            indices.push_back(static_cast<uint32_t>(i));
        }
        if (count) std::memcpy(data + count, indices.data(), count * sizeof(uint32_t));
        return 2 * count;
    } catch (const std::bad_alloc &) {
        return length; // reserve failed before mutating the source
    }
}
