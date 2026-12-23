#pragma once
#include "random.hpp"
namespace wb {
#include "constants.inc"
#include "objects.inc"
struct CardDef {
    int id, cost, atk, hp;
    const char *leader, *type, *abilities;
    V traits, enhances;
};
struct Catalog {
    V cards = dict(), enhances = dict();
    Catalog() {
        static const CardDef defs[] = {
#include "cards.inc"
        };
        for (auto &d : defs) {
            V card = dict({{"id", d.id},
                           {"cost", d.cost},
                           {"stats", seq({d.atk, d.hp})},
                           {"class", d.leader},
                           {"type", d.type},
                           {"abilities", d.abilities},
                           {"traits", d.traits}});
            cards.put(d.id, card);
            V silent = card.copy();
            silent.put("abilities", "");
            cards.put(-d.id, silent);
            enhances.put(d.id, d.enhances);
        }
    }
};
inline const Catalog catalog;
inline const V CARDS = catalog.cards, ENHANCES = catalog.enhances;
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
    V game = V::make(V::Object), actions, current = seq(), history[2] = {seq(), seq()};
    int mulligan = 0;
    V owner(V u) { return game.at("players").at(u.at("owner") - 1); }
    void bind_unit(V player, V u) {
        u.put("owner", same(player, game.at("players").at(0)) ? 1 : 2);
        u.put("on_evolution", true);
        if (u.at("id") == 10812110 || u.at("id") == 10814120)
            u.put("on_buff", true);
    }
    void assign(V obj, V name, V value) {
        V old = obj.get(name);
        obj.put(name, value);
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
#include "rules.inc"
    V player(int index) const { return game.at("players").at(index); }
    int seat() const { return mulligan < 2 ? mulligan : game.at("active").number(); }
    void legal() {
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
    bool done() const { return game.at("winner").kind != V::Nil; }
    int count() const { return actions.size(); }
    void step(int index) {
        if (done() || index < 0 || index >= count())
            throw std::invalid_argument("invalid action index");
        V move = actions.at(index), op = move.at(0);
        int actor = seat();
        if (mulligan < 2) {
            Game_replace(game, player(actor), move.slice(1));
            if (++mulligan == 2)
                Game_start(game);
        } else {
            Game_apply_legal(game, move);
            if (op == "play" || op == "alternative") {
                V play = game.at("last_public_play");
                current.append(dict({{"card_id", play.at(0)},
                                     {"played_id", play.at(1)},
                                     {"form", play.at(2)},
                                     {"paid_pp", play.at(3)}}));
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
                for (auto &kv : c.data->fields)
                    row.put(kv.first, kv.second);
            hand.append(row);
        }
        V obs = dict({{"mulligan", mulligan < 2},
                      {"opponent_last_turn_plays", history[1 - actor]},
                      {"self", visible(own)},
                      {"opponent", visible(player(1 - actor))},
                      {"hand", hand}});
        int reward = !done() ? 0 : game.at("winner") == 0 ? 1 : -1;
        return dict({{"player", actor},
                     {"actions", actions},
                     {"observation", obs},
                     {"done", done()},
                     {"winner", game.at("winner")},
                     {"rewards", seq({reward, -reward})}});
    }
};
} // namespace wb
