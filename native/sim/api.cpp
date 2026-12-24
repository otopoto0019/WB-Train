#define WB_EXPORTS
#include "api.h"
#include "simulator.hpp"
namespace {
thread_local std::string last_error;
wb::V read_deck(const int *ids) {
    if (!ids)
        throw std::invalid_argument("null deck");
    auto v = wb::seq();
    for (int i = 0; i < 40; i++)
        v.append(ids[i]);
    return v;
}
} // namespace
struct WBGame {
    wb::Simulator sim;
    std::vector<uint8_t> snapshot;
    WBGame(uint64_t seed, const int *a, const int *b) : sim(seed, read_deck(a), read_deck(b)) {}
};
WBGame *wb_create(uint64_t seed, const int *a, const int *b) {
    try {
        return new WBGame(seed, a, b);
    } catch (const std::exception &e) {
        last_error = e.what();
        return nullptr;
    }
}
const char *wb_error() { return last_error.c_str(); }
static int advance_frame(WBGame *g, int action, WBFrame *out, bool forced) {
    try {
        if (!g || !out || action < -1)
            throw std::invalid_argument("invalid frame arguments");
        if (action != -1)
            g->sim.step(action);
        while (forced && !g->sim.done() && g->sim.count() == 1)
            g->sim.step(0);
        *out = {g->sim.actor(), g->sim.count(), g->sim.winner()};
        return 1;
    } catch (const std::exception &e) {
        last_error = e.what();
        return 0;
    }
}
int wb_advance(WBGame *g, int action, WBFrame *out) {
    return advance_frame(g, action, out, false);
}
int wb_decision(WBGame *g, int action, WBFrame *out) {
    return advance_frame(g, action, out, true);
}
int wb_features(WBGame *g, float *ctx, size_t n, float *moves, size_t m) {
    try {
        if (!g || !ctx || !moves || n < wb::h2::context_width ||
            m < size_t(g->sim.count()) * wb::h2::move_width)
            throw std::invalid_argument("invalid feature buffers");
        g->sim.features(ctx, moves);
        return 1;
    } catch (const std::exception &e) {
        last_error = e.what();
        return 0;
    }
}
namespace {
// Public snapshot only. Scalars and lengths use little-endian 32-bit words.
// Tags 0..6: null, false, true, int, UTF-8, sequence, dictionary.
using Bytes = std::vector<uint8_t>;
void word(Bytes &out, uint32_t n) {
    for (int shift = 0; shift < 32; shift += 8)
        out.push_back(uint8_t(n >> shift));
}
void encode(Bytes &out, const wb::V &v) {
    using wb::V;
    if (v.kind == V::Nil)
        out.push_back(0);
    else if (v.kind == V::Boolean)
        out.push_back(1 + v.n);
    else if (v.numeric()) {
        out.push_back(3);
        word(out, v.n);
    } else if (v.kind == V::Text) {
        out.push_back(4);
        word(out, v.size());
        out.insert(out.end(), v.data->text.begin(), v.data->text.end());
    } else if (v.kind == V::Map || v.kind == V::List || v.kind == V::Set) {
        out.push_back(v.kind == V::Map ? 6 : 5);
        word(out, v.size());
        for (auto &key : v.data->seq) {
            encode(out, key);
            if (v.kind == V::Map)
                encode(out, v.at(key));
        }
    } else
        throw std::invalid_argument("private record in snapshot");
}
} // namespace
const uint8_t *wb_snapshot(WBGame *g, size_t *bytes) {
    try {
        if (!g || !bytes)
            throw std::invalid_argument("invalid snapshot arguments");
        g->snapshot.clear();
        encode(g->snapshot, g->sim.transition());
        *bytes = g->snapshot.size();
        return g->snapshot.data();
    } catch (const std::exception &e) {
        last_error = e.what();
        return nullptr;
    }
}
// The standalone interactive CLI retains its human-readable display.
std::string cli_display(WBGame *g) { return g->sim.transition().json(); }
void wb_free(WBGame *g) { delete g; }

int wb_layout(WBGame *g, uint8_t sizes[9]) {
    if (!g || !sizes) return -1;
    std::fill_n(sizes, 9, 0);
    return g->sim.layout(sizes);
}

int wb_compact(WBGame *g, float *ctx, size_t n, float *moves, size_t m) {
    try {
        if (!g || !ctx || !moves || n < wb::h2::context_width ||
            m < size_t(g->sim.count(true)) * wb::h2::move_width)
            throw std::invalid_argument("invalid compact feature buffers");
        g->sim.features(ctx, moves, true);
        return 1;
    } catch (const std::exception &e) {
        last_error = e.what();
        return 0;
    }
}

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

void wb_timing(int enabled, uint64_t *calls, uint64_t *ns) {
    auto &t = wb::timings;
    if (calls && ns) {
        std::copy_n(t.calls, 4, calls);
        std::copy_n(t.ns, 4, ns);
    }
    t = {};
    t.enabled = enabled != 0;
}

int wb_step_batch(WBGame *const *games, const int *actions, WBFrame *out, size_t n) {
    if (!games || !actions || !out) {
        last_error = "null batch";
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!advance_frame(games[i], actions[i], &out[i], true))
            return 0;
    }
    return 1;
}

// Match the rectangular CPU sampler's draw order. All lengths count elements.
int wb_sample(const float *scores, size_t count, const float *noise, size_t draws,
              const int *sizes, size_t n, size_t stride, int *choices) {
    if (!scores || !noise || !sizes || !choices || !stride || n > draws / stride)
        return 0;
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        if (sizes[i] < 1 || size_t(sizes[i]) > stride || size_t(sizes[i]) > count - pos)
            return 0;
        double best = 0;
        float center = scores[pos];
        for (int j = 1; j < sizes[i]; ++j) center = std::max(center, scores[pos+j]);
        for (int j = 0; j < sizes[i]; ++j) {
            float x = scores[pos++];
            if (!std::isfinite(x)) return 0;
            double value = (double(x) - center) - std::log(noise[i * stride + j]);
            if (!j || value > best) {
                best = value;
                choices[i] = j;
            }
        }
    }
    return pos == count;
}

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
