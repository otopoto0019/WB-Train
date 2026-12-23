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
    std::string json;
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
const char *wb_state(WBGame *g) {
    try {
        if (!g)
            throw std::invalid_argument("null game");
        g->json = g->sim.transition().json();
        return g->json.c_str();
    } catch (const std::exception &e) {
        last_error = e.what();
        return nullptr;
    }
}
const char *wb_step(WBGame *g, int action) {
    try {
        if (!g)
            throw std::invalid_argument("null game");
        g->sim.step(action);
        return wb_state(g);
    } catch (const std::exception &e) {
        last_error = e.what();
        return nullptr;
    }
}
void wb_free(WBGame *g) { delete g; }
