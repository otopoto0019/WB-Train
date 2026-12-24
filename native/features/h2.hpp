#pragma once
#include <array>
#include <cmath>
#include "../simulator/core/value.hpp"
namespace wb::h2 {
#include "../simulator/data/vocab.inc"
constexpr int context_width = 1140, move_width = 148;
template <size_t N> bool contains(const int (&ids)[N], int id) {
    return std::binary_search(ids, ids + N, id);
}
inline int token(int id) {
    static const auto tokens = [] {
        std::unordered_map<int, int> result;
        int next = 1;
        for (int key : vocabulary)
            result.emplace(key, next++);
        return result;
    }();
    static_assert(std::size(vocabulary) < 1024); // ten bits in recent play history
    return id ? tokens.at(std::abs(id)) : 0;
}
inline float scale(int x) {
    static const auto values = [] {
        std::array<float, 625> a{};
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = float(std::log1p(double(i)));
        return a;
    }();
    if (x >= 0 && x < int(values.size()))
        return values[x];
    return float(std::copysign(std::log1p(std::abs(double(x))), x));
}
struct Slot {
    int id = 0;
    float extra[8]{}, detail[4]{};
    void init(int cid, int atk = 0, int hp = 0, bool drain = false) {
        id = cid;
        extra[3] = scale(1);
        extra[5] = scale(drain || contains(drains, id));
        detail[0] = float(token(id));
        detail[2] = scale(atk);
        detail[3] = scale(hp);
    }
    void put(float *row, int index) const {
        if (index < 0 || index >= 10)
            throw std::invalid_argument("too many targets");
        std::copy_n(extra, 8, row + 28 + 8 * index);
        std::copy_n(detail, 4, row + 108 + 4 * index);
    }
};
enum Zone { Hand, Own, Enemy, Leader, OwnAmulets, EnemyAmulets };
enum Op { Replace, End, Extra, Play, Alternative, Fuse, Act, Attack, Evo, Super };
constexpr std::string_view operations[] = {"replace", "end", "extra",  "play", "alternative",
                                           "fuse",    "act", "attack", "evo",  "super"};
constexpr std::string_view zones[] = {
    "手札", "自軍", "敵軍", "敵リーダー", "自陣アミュレット", "敵陣アミュレット"};
constexpr std::string_view forms[] = {"normal", "accelerate", "crystallize", "enhance"};
template <size_t N> int index_of(const std::string_view (&table)[N], const V &name) {
    for (size_t i = 0; i < N; ++i)
        if (name.data->text == table[i])
            return int(i);
    throw std::invalid_argument("unknown H2 label");
}
struct Layout {
    std::array<std::array<Slot, 9>, 6> table{};
    int own_size = 0, enemy_size = 0;
    // Mirrors action_context.resolve_action. Negative empty targets consume
    // their slot, while mode numbers only appear in the argument prefix.
    void targets(const V &action, int op, int id, float *row) const {
        int next = 1;
        for (int k = 2; k < action.size(); ++k) {
            V arg = action.at(k);
            int zone = Enemy, j = arg.n;
            if (arg.kind == V::List) {
                zone = index_of(zones, arg.at(0));
                j = arg.at(1).number();
            } else {
                if ((op == Play && contains(play_modes, id)) ||
                    ((op == Evo || op == Super) && contains(evo_modes, id)))
                    continue;
                if (j < 0) {
                    if (op == Attack || id == 90021310) {
                        zone = Leader;
                        j = 0;
                    } else {
                        ++next;
                        continue;
                    }
                } else if (op == Act) {
                    if (id == 10602210 || id == 10761210 || id == 10703210)
                        zone = Hand;
                    if (id == 10002210)
                        zone = Own;
                } else if ((op == Evo || op == Super) &&
                           (id == 10871120 || id == 10933110 || id == 10874120))
                    zone = Own;
                else if (op == Play) {
                    if (contains(hand_targets, id) || (id == 10642310 && k == 2))
                        zone = Hand;
                    else if (contains(ally_targets, id))
                        zone = Own;
                    else if (id == 10012310) {
                        zone = Own;
                        if (j >= own_size) {
                            zone = OwnAmulets;
                            j -= own_size;
                        }
                    } else if (id == 10701310 && j >= enemy_size) {
                        zone = EnemyAmulets;
                        j -= enemy_size;
                    }
                }
            }
            table.at(zone).at(j).put(row, next++);
        }
    }
};
} // namespace wb::h2
