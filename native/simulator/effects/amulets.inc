V amulets_place(V g, V p, V i) {
    V a, merged, previous, amount_count;
    if (((length(p.at("board")) + length(p.at("amulets"))) >= 5)) {
        return V();
    }
    merged = ([&]() {
        V tmp1 = seq();
        {
            for (V a : wb::live(p.at("amulets"))) {
                if (((STACK).has(i) && ((STACK).get(a.at("id")) == STACK.at(i)))) {
                    tmp1.append(a);
                }
            }
        }
        return tmp1;
    }());
    amount_count = (RULES.at(i).at(0) + sum(([&]() {
                        V tmp4 = seq();
                        {
                            for (V a : wb::live(merged)) {
                                tmp4.append(a.at("count"));
                            }
                        }
                        return tmp4;
                    }())));
    (p.at("amulets")).append(make_amulet(i, amount_count));
    {
        for (V tmp7 : wb::live(merged)) {
            previous = tmp7;
            amulets_vanish(p, previous);
        }
    }
    return {};
}

V amulets_decrease(V g, V p, V q, V a, V n) {
    V c, pool, tokens, v, unused;
    assign(a, "count", a.at("count") - n);
    if ((a.at("count") > 0)) {
        return V();
    }
    (p.at("amulets")).remove(a);
    (p.at("grave")).append(a.at("id"));

    remaining_effects_amulet_destroyed(g, p, q, a);
    if ((a.at("id") == 10663210)) {
        remaining_effects_restore_amulets(g, p, 1);
    }
    if ((CRYSTALS).has(a.at("id"))) {
        Game_summon(g, p, CRYSTALS.at(a.at("id")));
    }
    tokens = dict({{10061210, 90061130}, {10062210, 90061110}, {10961210, 90061120}});
    if ((tokens).has(a.at("id"))) {
        Game_summon(g, p, tokens.at(a.at("id")));
    }
    if ((a.at("id") == 10661210)) {
        Game_draw(g, p);
        if ((q.at("board") && same(g.at("winner"), V()))) {
            Unit_destroy(rng.choice(q.at("board")));
        }
    }
    if ((seq({10503210, 10161210})).has(a.at("id"))) {
        mechanics_draws(g, p, 2);
    }
    if ((a.at("id") == 10903210)) {
        pool = as_list(as_set(p.at("destroyed_followers")));
        {
            for (V tmp1 : wb::live(rng.sample(pool, std::min<V>({4, V(length(pool))})))) {
                c = tmp1;
                Game_summon(g, p, c);
            }
        }
        {
            for (V tmp3 : wb::live(p.at("board"))) {
                v = tmp3;
                assign(v, "atk", v.at("atk") + V(3));
                assign(v, "hp", v.at("hp") + V(3));
            }
        }
    }
    if ((a.at("id") == 90021210)) {
        assign(q, "hp", q.at("hp") - V(2));
    }
    if ((a.at("id") == 10662210)) {
        {
            for (V tmp5 : wb::live(range(V(2)))) {
                unused = tmp5;
                if (same(g.at("winner"), V())) {
                    Game_draw(g, p);
                }
            }
        }
        {
            for (V tmp7 : wb::live(q.at("board"))) {
                v = tmp7;
                deal_damage(v, 2);
            }
        }
        Player_heal(p, 2);
    }
    if (((a.at("id") == 10961210) && q.at("board"))) {
        deal_damage(rng.choice(q.at("board")), 4);
    }
    Game_deaths(g, p, q);
    return {};
}

V amulets_enemy_selectable(V a) {
    return (!(STACK).has(a.at("id")) &&
            !(CARDS.at(a.at("id")).at("lines")).has("【オーラ】"));
}

V amulets_destroy(V g, V p, V q, V a) {
    if (((p.at("amulets")).has(a) && ((STACK).get(a.at("id")) != "土"))) {
        amulets_decrease(g, p, q, a, std::max<V>({1, V(a.at("count"))}));
    }
    return {};
}

V amulets_vanish(V p, V a) {
    (p.at("amulets")).remove(a);
    if ((a.at("id") == 11003210)) {
        Player_heal(p, 2);
    }

    remaining_effects_banished(game, p, a.at("id"));
    return {};
}

V amulets_add_stack(V g, V p, V kind, V amount_count) {
    V a, c, k, q;
    {
        for (V tmp4 : wb::live(p.at("amulets"))) {
            a = tmp4;
            if (((STACK).get(a.at("id")) == kind)) {
                assign(a, "count", a.at("count") + amount_count);
                if (((kind == "土") && (amount_count < 0))) {
                    {
                        for (V tmp3 : wb::live(enumerate(p.at("hand")))) {
                            k = tmp3.at(0);
                            c = tmp3.at(1);
                            if ((seq({10731310, 10733310})).has(c)) {
                                p.at("hand").put(k, mechanics_modified(c, "discount", 1));
                            }
                        }
                    }
                }
                if ((a.at("count") <= 0)) {
                    q = (same(p, g.at("players").at(0)) ? V(g.at("players").at(1))
                                                        : V(g.at("players").at(0)));
                    amulets_decrease(g, p, q, a, 0);
                }
                return V();
            }
        }
    }
    if (((amount_count > 0) && ((length(p.at("board")) + length(p.at("amulets"))) < 5))) {
        (p.at("amulets"))
            .append(make_amulet(((kind == "土") ? V(90031210) : V(90001210)), amount_count));
    }
    return {};
}

V amulets_permanent_act(V g, V p, V q, V a, V targets) {
    V enemy, u, v, unused, amount_count;
    if ((a.at("id") == 10163220)) {
        amulets_destroy(g, p, q, a);
        {
            for (V tmp1 : wb::live((p.at("board") + q.at("board")))) {
                v = tmp1;
                Unit_destroy(v);
            }
        }
        Game_deaths(g, p, q);
        return V();
    }

    if ((a.at("id") != 10602210)) {
        (p.at("amulets")).remove(a);
        (p.at("grave")).append(a.at("id"));

        remaining_effects_amulet_destroyed(g, p, q, a);
    }
    if (((a.at("id") == 10001210) && targets)) {
        enemy = q.at("board").at(targets.at(0));
        assign(enemy, "granted_ward", false);
        assign(enemy, "lost_ward", true);
    }
    if ((seq({10563210, 10761210})).has(a.at("id"))) {
        if ((a.at("id") == 10563210)) {
            late_events_refresh_hand(g, p);
        } else {
            if (targets) {
                (p.at("deck"))
                    .insert(rng.randrange((length(p.at("deck")) + V(1))),
                            (p.at("hand")).pop(targets.at(0)));
            }
            Game_draw(g, p);
        }
    }
    if ((a.at("id") == 10763210 || a.at("id") == 11144122) && targets) {
        deal_damage(q.at("board").at(targets.at(0)), a.at("id") == 11144122 ? 3 : 2);
        Game_deaths(g, p, q);
    }
    if (((a.at("id") == 10602210) && targets && q.at("deck"))) {
        p.at("hand").put(targets.at(0), rng.choice(q.at("deck")));
    }
    if (((a.at("id") == 10002210) && targets)) {
        assign(p.at("board").at(targets.at(0)), "rush", true);
    }
    if ((a.at("id") == 10562210)) {
        amount_count = 0;
        {
            for (V tmp3 : wb::live(p.at("board"))) {
                u = tmp3;
                if ((u.at("granted_ward") ||
                     ((!u.at("lost_ward")) &&
                      (CARDS.at(u.at("id")).at("lines")).has("【守護】")))) {
                    amount_count = amount_count + V(1);
                }
            }
        }
        {
            for (V tmp5 : wb::live(range(amount_count))) {
                unused = tmp5;
                if (same(g.at("winner"), V())) {
                    Game_draw(g, p);
                }
            }
        }
    }
    if ((a.at("id") == 10762210)) {
        {
            for (V tmp7 : wb::live(q.at("board"))) {
                u = tmp7;
                deal_damage(u, 1);
            }
        }
        Game_deaths(g, p, q);
    }
    if ((a.at("id") == 10963210)) {
        Game_draw(g, p);
        if (same(g.at("winner"), V())) {
            Player_heal(p, 1);
        }
    }
    return {};
}
