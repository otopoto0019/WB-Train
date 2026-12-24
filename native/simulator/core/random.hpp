#pragma once
#include "value.hpp"
#include <array>

namespace wb {
// MT19937 with integer-key initialization. The high bits and rejection
// sampling preserve the original simulator's seed and replay semantics.
class Random {
    std::array<uint32_t, 624> state;
    unsigned cursor = 624;
    uint32_t next() {
        if (cursor == 624) {
            for (unsigned i = 0; i < 624; i++) {
                uint32_t y = (state[i] & 0x80000000u) | (state[(i + 1) % 624] & 0x7fffffffu);
                state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
            }
            cursor = 0;
        }
        uint32_t x = state[cursor++];
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680u;
        x ^= (x << 15) & 0xefc60000u;
        return x ^ (x >> 18);
    }
    int below(int n) {
        if (n <= 0)
            throw std::invalid_argument("empty random range");
        unsigned bits = 0;
        for (int x = n; x; x >>= 1)
            ++bits;
        int k;
        do {
            k = int(next() >> (32 - bits));
        } while (k >= n);
        return k;
    }

  public:
    explicit Random(uint64_t seed) {
        state[0] = 19650218u;
        for (unsigned i = 1; i < 624; i++)
            state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
        unsigned i = 1, j = 0;
        for (unsigned k = 0; k < 1247; k++) {
            uint32_t prev = state[i - 1];
            uint32_t factor = k < 624 ? 1664525u : 1566083941u;
            state[i] ^= (prev ^ (prev >> 30)) * factor;
            if (k < 624) {
                state[i] += uint32_t(seed >> (32 * j)) + j;
                j = (seed >> 32) ? 1 - j : 0;
            } else
                state[i] -= i;
            if (++i == 624) {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 0x80000000u;
    }
    V randrange(V n) { return below(n.number()); }
    V choice(V v) { return v.at(below(v.size())); }
    void shuffle(V v) {
        for (int i = v.size() - 1; i > 0; --i)
            std::swap(v.data->seq[i], v.data->seq[below(i + 1)]);
    }
    V sample(V items, V count) {
        int n = items.size(), k = count.number();
        if (k < 0 || k > n)
            throw std::invalid_argument("invalid sample size");
        V result = seq();
        int limit = 21;
        if (k > 5) {
            int m = 1;
            while (m < 3 * k)
                m *= 4;
            limit += m;
        }
        if (n <= limit) {
            V pool = items.copy();
            for (int i = 0; i < k; i++) {
                int j = below(n - i);
                result.append(pool.at(j));
                pool.put(j, pool.at(n - i - 1));
            }
        } else {
            std::vector<bool> used(n);
            for (int i = 0; i < k; i++) {
                int j;
                do {
                    j = below(n);
                } while (used[j]);
                used[j] = true;
                result.append(items.at(j));
            }
        }
        return result;
    }
};
} // namespace wb
