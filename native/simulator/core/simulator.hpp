#include "../../profiling/timing.hpp"
#include <unordered_set>
#pragma once
#include "random.hpp"
#include "../../features/h2.hpp"
namespace wb {
#include "../data/constants.inc"

struct CardDef {
    int id, cost, atk, hp;
    const char *leader, *type, *abilities;
    V traits, enhances;
};
struct ById {
    std::unordered_map<int, V> values;
    V at(V id) const { return values.at(id.number()); }
};
struct Catalog {
    ById cards, enhances;
    Catalog() {
        static const CardDef defs[] = {
#include "../data/cards.inc"
        };
        for (auto &d : defs) {
            for (int sign : {1, -1}) {
                V v = record<CardInfoState>();
                auto &c = static_cast<CardInfoState &>(v.state());
                c.id = d.id;
                c.cost = d.cost;
                c.stats = seq({d.atk, d.hp});
                c.leader = d.leader;
                c.type = d.type;
                c.traits = d.traits;
                c.abilities = sign == 1 ? d.abilities : "";
                c.lines = c.abilities.splitlines();
                cards.values.emplace(sign * d.id, v);
            }
            enhances.values.emplace(d.id, d.enhances);
        }
    }
};
inline const Catalog catalog;
inline const auto &CARDS = catalog.cards, &ENHANCES = catalog.enhances;
template <typename F> V map_values(V values, F f) {
    V r = seq();
    for (V v : values.data->seq)
        r.append(f(v));
    return r;
}
template <typename F> V fallback(V v, F f) { return v ? v : f(); }
inline void replace_all(V dst, V src) { dst.data->seq = src.data->seq; }
inline V make_unit(V id, V stats) {
    V u = new_unit();
    u.put("id", id);
    u.put("atk", stats.at(0));
    u.put("hp", stats.at(1));
    return u;
}
inline V make_amulet(V id, V count) {
    V a = new_amulet();
    a.put("id", id);
    a.put("count", count);
    return a;
}
class Simulator {
    Random rng;
    V game = record<GameState>(), actions, current = seq(), history[2] = {seq(), seq()};
    int mulligan = 0;
    const GameState &root_state() const { return static_cast<const GameState &>(game.state()); }
    V owner(V u) { return root_state().players.at(u.at("owner") - 1); }
    void bind_unit(V player, V u) {
        u.put("owner", same(player, root_state().players.at(0)) ? 1 : 2);
        u.put("on_evolution", true);
        if (u.at("id") == 10812110 || u.at("id") == 10814120)
            u.put("on_buff", true);
    }
    void assign(V obj, V name, V value) {
        V old = obj.get(name);
        obj.put(name, value);
        if (name == "hp" && value < old && obj.at("kind") == "player" && obj.at("own_turn")) {
            obj.put("damaged", true);
            if (obj.at("crests").has(11154112))
                if (V bat = Game_summon(game, obj, 90051120))
                    bat.put("rush", true);
        }
        if ((name == "hp" || name == "atk") && old.kind != V::Nil && value > old && obj.get("on_buff")) {
            V p = owner(obj);
            if (!p.at("own_turn") || obj.get("buff_turn") == p.at("turn"))
                return;
            obj.put("buff_turn", p.at("turn"));
            if (obj.at("id") == 10812110)
                Game_summon(game, p, 90011110);
            if (obj.at("id") == 10814120)
                Game_to_hand(game, p, 90014110);
        }
    }
    V deal_damage(V target, V amount, V source = V()) {
        return target.at("kind") == "player" ? Player_damage(target, amount, source)
                                             : Unit_damage(target, amount, source);
    }
#include "../rules/rules.inc"
    V player(int index) const { return root_state().players.at(index); }
    int seat() const { return mulligan < 2 ? mulligan : root_state().active; }
    void legal() {
        Timer timer(Timer::Legal);
        fusions.clear();
        if (mulligan == 2) {
            actions = Game_moves(game);
            return;
        }
        actions = seq();
        int n = player(seat()).at("hand").size();
        for (int k = 0; k <= n; k++) {
            V choices = combinations(range(n), k);
            for (V slots : choices.data->seq)
                actions.append(seq({"replace"}) + slots);
        }
    }
    V visible(V p) const {
        V out = dict();
        for (auto key :
             {"hp", "max_hp", "pp", "maxpp", "ep", "sep", "turn", "extra", "evolved", "combo", "faith",
              "rally", "experiments", "drakes", "acted", "evidence_acted", "experiment_storm"})
            out.put(key, p.at(key));
        out.put("deck_size", p.at("deck").size());
        out.put("hand_size", p.at("hand").size());
        out.put("shadows", length(p.at("grave")) + p.at("bonus_shadows") - p.at("spent_shadows"));
        V board = seq(), amulets = seq(), crests = seq();
        for (V u : p.at("board").data->seq) {
            V row = dict();
            for (auto key :
                 {"id",         "atk",          "hp",    "granted_ward", "hidden",  "storm",
                  "attacks",    "last_words",   "bane",  "lost_ward",    "aura",    "intimidate",
                  "spell_used", "attack_limit", "fused", "turn_bonus",   "barrier", "attack_locked",
                  "revivals",   "rush",         "drain", "fresh",        "spent",   "evo"})
                row.put(key, u.at(key));
            board.append(row);
        }
        for (V a : p.at("amulets").data->seq)
            amulets.append(dict({{"id", a.at("id")},
                                 {"count", a.at("count")},
                                 {"used", a.at("used")},
                                 {"stage", a.at("stage")}}));
        for (V c : p.at("crests").data->seq)
            crests.append(seq({c, p.at("counts").get(c, -1)}));
        out.put("board", board);
        out.put("amulets", amulets);
        out.put("crests", crests);
        return out;
    }

  public:
    Simulator(uint64_t seed, V deck1, V deck2) : rng(seed) {
        game.put("players", seq({new_player(), new_player()}));
        game.put("active", 0);
        game.put("winner", V());
        game.put("last_public_play", V());
        for (int j = 0; j < 2; j++) {
            V p = player(j), deck = (j ? deck2 : deck1).copy();
            if (deck.size() != 40)
                throw std::invalid_argument("expected 40 cards");
            V counts = counter(deck), leader;
            for (V id : deck.data->seq) {
                if (!valid_ids.has(id) || counts.at(id) > 3)
                    throw std::invalid_argument("invalid deck card " + id.key());
                V cls = CARDS.at(id).at("class");
                if (cls != "ニュートラル") {
                    if (leader && leader != cls)
                        throw std::invalid_argument("mixed classes");
                    leader = cls;
                }
                if (FAITH.has(id))
                    p.at("faith_cards").add(id);
            }
            p.put("deck", deck);
            p.put("extra", j == 1);
            rng.shuffle(deck);
            for (int k = 0; k < 4; k++)
                p.at("hand").append(deck.pop());
        }
        legal();
    }
#include "../../features/features.inc"
    int actor() const {return seat();}
    int winner() const {return done()?root_state().winner.number():-1;}
    bool done() const { return root_state().winner.kind != V::Nil; }
    // Logical actions are [end, fusion masks..., other moves...].
    int count(bool compact = false) const {
        int total = actions.size();
        for (auto source : fusions) {
            int n = materials(source.mask);
            total += compact ? n : (1 << n) - 1;
        }
        return total;
    }
    int layout(uint8_t *sizes) const {
        int i = 0;
        for (auto source : fusions) sizes[i++] = materials(source.mask);
        return count(true);
    }
    V action_at(int index) const {
        if (!index) return actions.at(0);
        for (auto source : fusions) {
            int length = (1 << materials(source.mask)) - 1;
            if (index <= length) return unrank(source, index - 1).action();
            index -= length;
        }
        return actions.at(index);
    }
    V public_actions() const {
        if (fusions.empty())
            return actions;
        V all = seq();
        for (int i = 0; i < count(); ++i)
            all.append(action_at(i));
        return all;
    }
    void step(int index) {
        Timer timer(Timer::Step);
        if (done() || index < 0 || index >= count())
            throw std::invalid_argument("invalid action index");
        V move = action_at(index), op = move.at(0);
        int actor = seat();
        if (mulligan < 2) {
            Game_replace(game, player(actor), move.slice(1));
            if (++mulligan == 2)
                Game_start(game);
        } else {
            { Timer apply(Timer::Apply); Game_apply_legal(game, move); }
            if (op == "play" || op == "alternative") {
                V play = root_state().last_public_play;
                V entry = record<PlayState>();
                auto &row = static_cast<PlayState &>(entry.state());
                row.card_id = play.at(0).number();
                row.played_id = play.at(1).number();
                row.form = play.at(2);
                row.paid_pp = play.at(3).number();
                current.append(entry);
            }
            if (op == "end") {
                history[actor] = current;
                current = seq();
            }
        }
        legal();
    }
    V transition() {
        int actor = seat();
        V own = player(actor), hand = seq();
        for (V c : own.at("hand").data->seq) {
            V row = dict({{"id", integer(c)}, {"cost", mechanics_cost(c)}});
            if (c.kind == V::Card)
                for (V kv : live(c.items()))
                    row.put(kv.at(0), kv.at(1));
            hand.append(row);
        }
        V obs = dict({{"mulligan", mulligan < 2},
                      {"opponent_last_turn_plays", map_values(history[1 - actor],
                                                              [](V e) {
                                                                  return dict(
                                                                      {{"card_id", e.at("card_id")},
                                                                       {"played_id", e.at("played_id")},
                                                                       {"form", e.at("form")},
                                                                       {"paid_pp", e.at("paid_pp")}});
                                                              })},
                      {"self", visible(own)},
                      {"opponent", visible(player(1 - actor))},
                      {"hand", hand}});
        int reward = !done() ? 0 : root_state().winner == 0 ? 1 : -1;
        return dict({{"player", actor},
                     {"actions", public_actions()},
                     {"observation", obs},
                     {"done", done()},
                     {"winner", root_state().winner},
                     {"rewards", seq({reward, -reward})}});
    }
};
} // namespace wb
