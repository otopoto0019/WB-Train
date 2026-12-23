V extra_cards_reanimate(V g, V p, V limit) {
    V card, eligible, highest;
    eligible = ([&]() {
        V tmp1 = seq();
        {
            for (V card : wb::live(p.at("destroyed_followers"))) {
                if ((CARDS.at(card).at("cost") <= limit)) {
                    tmp1.append(card);
                }
            }
        }
        return tmp1;
    }());
    if (eligible) {
        highest = maximum(([&]() {
            V tmp4 = seq();
            {
                for (V card : wb::live(eligible)) {
                    tmp4.append(CARDS.at(card).at("cost"));
                }
            }
            return tmp4;
        }()));
        Game_summon(g, p, rng.choice(([&]() {
            V tmp7 = seq();
            {
                for (V card : wb::live(eligible)) {
                    if ((CARDS.at(card).at("cost") == highest)) {
                        tmp7.append(card);
                    }
                }
            }
            return tmp7;
        }())));
    }
    return {};
}

V extra_cards_on_entry(V g, V p, V u) {
    V card, choices, k, min_cost;
    board_effects_entry(g, p, u);
    expansion_events_entry(g, p, u);
    follower_events_entry(g, p, u);
    rotation_more_entry(p, u);
    if ((u.at("id") == 10661110)) {
        Player_heal(p, 2);
    }
    if ((u.at("id") == 90061140)) {
        if (p.at("hand")) {
            min_cost = minimum(map_values(p.at("hand"), [&](V item) { return mechanics_cost(item); }));
            choices = ([&]() {
                V tmp1 = seq();
                {
                    for (V tmp4 : wb::live(enumerate(p.at("hand")))) {
                        V k = tmp4.at(0);
                        V card = tmp4.at(1);
                        if ((mechanics_cost(card) == min_cost)) {
                            tmp1.append(k);
                        }
                    }
                }
                return tmp1;
            }());
            (p.at("hand")).pop(rng.choice(choices));
        }
        mechanics_evolve(u);
    }
    return {};
}

V extra_cards_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V ally, candidates, enemy, fairy, follower, living, replacement, sister, soldier, token, v, unused,
        v_copy, zombie;
    // Only these source IDs have triggers in fusion_event.
    switch (i.n) {
    case 10071110: case 10071310: case 10072110: case 11072110:
    case 11073110: case 10671120: case 11072120: case 90074110:
    case 10933110: case 10934110: case 11072310: case 11073310:
    case 11074110: case 90073110: case 90073120: case 90073130:
    case 11074120:
        fusion_event(g, kind, p, q, i, u, target);
    }
    remaining_effects_event(g, kind, p, q, i, u, target, paid);
    late_events_event(g, kind, p, q, i, u, target, paid);
    board_effects_event(g, kind, p, q, i, u, target, paid);
    expansion_events_event(g, kind, p, q, i, u, target, paid);
    follower_events_event(g, kind, p, q, i, u, target, paid);
    rotation_more_event(g, kind, p, q, i, u, target, paid);
    if ((kind == "play")) {
        if ((i == 10614110)) {
            {
                for (V tmp1 : wb::live(range(V(3)))) {
                    unused = tmp1;
                    Game_summon(g, p, 90011120);
                }
            }
        }
        if ((i == 10724120)) {
            {
                for (V tmp3 : wb::live(range(V(2)))) {
                    unused = tmp3;
                    Game_summon(g, p, 90021120);
                }
            }
            {
                for (V tmp5 : wb::live(p.at("board"))) {
                    ally = tmp5;
                    if ((!same(ally, u) && (CARDS.at(ally.at("id")).at("class") == "ロイヤル"))) {
                        assign(ally, "atk", ally.at("atk") + V(1));
                        assign(ally, "hp", ally.at("hp") + V(3));
                        assign(ally, "granted_ward", true);
                    }
                }
            }
        }
        if ((i == 10551120)) {
            extra_cards_reanimate(g, p, 2);
        }
        if ((i == 10752120)) {
            if (target) {
                Unit_destroy(target);
                Game_deaths(g, p, q);
            }
            extra_cards_reanimate(g, p, 2);
        }
        if (((i == 10652110) && (paid == 8))) {
            extra_cards_reanimate(g, p, 9);
        }
        if ((i == 10951310)) {
            Game_summon(g, p, 90051130);
            Game_summon(g, p, 90051140);
        } else if ((i == 10671110)) {
            mechanics_draws(g, p, 3);
        } else if ((i == 11062310)) {
            {
                for (V tmp7 : wb::live(range(((paid == 8) ? V(4) : V(2))))) {
                    unused = tmp7;
                    Game_summon(g, p, 90061140);
                }
            }
        } else if ((i == 10672110)) {
            v_copy = Game_summon(g, p, i);
            if (v_copy) {
                mechanics_evolve(v_copy);
            }
            mechanics_evolve(u);
        } else if ((i == 10621310)) {
            {
                for (V tmp9 : wb::live(range(V(3)))) {
                    unused = tmp9;
                    soldier = Game_summon(g, p, 10621110);
                    if ((soldier && (paid == 7))) {
                        assign(soldier, "atk", soldier.at("atk") + V(2));
                        assign(soldier, "hp", soldier.at("hp") + V(2));
                    }
                }
            }
        } else if ((i == 10752310)) {
            {
                for (V tmp11 : wb::live(seq({90051130, 90051120, 90051110}))) {
                    token = tmp11;
                    follower = Game_summon(g, p, token);
                    if (follower) {
                        mechanics_evolve(follower);
                    }
                }
            }
        } else if ((i == 10812120)) {
            Game_summon(g, p, 10813110);
        } else if ((i == 10952120)) {
            if (target) {
                Unit_destroy(target);
            }
            deal_damage(q, 2, u);
        } else if ((i == 11011310)) {
            {
                for (V tmp13 : wb::live(range(((paid == 6) ? V(3) : V(1))))) {
                    unused = tmp13;
                    fairy = Game_summon(g, p, 90011110);
                    if (fairy) {
                        mechanics_evolve(fairy);
                    }
                }
            }
        } else if ((i == 11062110)) {
            Game_to_hand(g, p, 90061140);
        } else if (((i == 10841110) && (p.at("hp") <= 10))) {
            mechanics_evolve(u);
        } else if ((i == 10861120)) {
            sister = Game_summon(g, p, 10061110);
            if (sister) {
                assign(sister, "atk", sister.at("atk") + V(2));
                assign(sister, "hp", sister.at("hp") - V(2));
                assign(sister, "storm", true);
            }
        } else if ((i == 11041310)) {
            Game_draw(g, p);
            if (same(g.at("winner"), V())) {
                Player_heal(p, 1);
                if ((p.at("maxpp") >= 7)) {
                    assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
                }
            }
        } else if ((i == 90011310)) {
            Player_heal(p, 1);
        }
    } else if ((kind == "evo")) {
        if ((i == 10551120)) {
            extra_cards_reanimate(g, p, 2);
        }
        if ((i == 10072120)) {
            {
                for (V tmp15 : wb::live(range(((u.at("evo") == 2) ? V(2) : V(1))))) {
                    unused = tmp15;
                    Game_summon(g, p, i);
                }
            }
        }
        if ((i == 11062110)) {
            assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(1)))}));
        }
    } else if ((kind == "death")) {
        if (((i == 10862110) && u.at("last_words"))) {
            replacement = Game_summon(g, p, i);
            if (replacement) {
                assign(replacement, "last_words", false);
            }
        }
        if ((i == 90061140)) {
            deal_damage(q, 2, u);
        }
        if ((i == 10651120)) {
            Game_to_hand(g, p, 90051130);
        }
        if ((i == 10851120)) {
            Game_to_hand(g, p, 90051120);
        }
        if ((i == 10952110)) {
            living = ([&]() {
                V tmp17 = seq();
                {
                    for (V v : wb::live(q.at("board"))) {
                        if ((v.at("hp") > 0)) {
                            tmp17.append(v);
                        }
                    }
                }
                return tmp17;
            }());
            if (living) {
                Unit_destroy(rng.choice(living));
            }
            Player_heal(p, 2);
        }
        if (((i == 90051140) && u.at("last_words"))) {
            zombie = Game_summon(g, p, i);
            if (zombie) {
                assign(zombie, "last_words", false);
            }
        }
    } else if ((kind == "attack")) {
        if (((i == 11052120) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 4))) {
            assign(p, "spent_shadows", p.at("spent_shadows") + V(4));
            {
                for (V tmp20 : wb::live(q.at("board"))) {
                    enemy = tmp20;
                    deal_damage(enemy, 4, u);
                }
            }
        }
        if ((i == 11042120)) {
            candidates = ([&]() {
                V tmp22 = seq();
                {
                    for (V v : wb::live(p.at("board"))) {
                        if ((!same(v, u) && (!v.at("evo")))) {
                            tmp22.append(v);
                        }
                    }
                }
                return tmp22;
            }());
            if (candidates) {
                mechanics_evolve(rng.choice(candidates));
            }
        }
        if ((i == 10851120)) {
            deal_damage(p, 1, u);
            deal_damage(q, 1, u);
        }
    } else if (((kind == "end") && (i == 11012120))) {
        Game_to_hand(g, p, 90011310);
        Game_to_hand(g, p, 90011110);
    }
    return {};
}
