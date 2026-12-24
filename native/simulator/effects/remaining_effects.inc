V remaining_effects_steal_faith(V p, V amount) {
    if ((p.at("faith") < amount)) {
        return V(false);
    }
    assign(p, "faith", p.at("faith") - amount);
    return V(true);
}

V remaining_effects_amulet_destroyed(V g, V p, V q, V a) {
    V stage, u, v;
    (p.at("dead_amulets")).append(a.at("id"));
    if ((p.at("faith_cards")).has(10664120)) {
        assign(p, "faith", p.at("faith") + V(1));
    }
    {
        for (V tmp3 : wb::live(as_list(p.at("board")))) {
            u = tmp3;
            if ((u.at("id") == 10964120)) {
                stage = (u.get(V("amulet_step"), 0) % V(3));
                assign(u, "amulet_step", (stage + V(1)));
                if ((stage == 0)) {
                    {
                        for (V tmp1 : wb::live(rng.sample(q.at("board"),
                                                      std::min<V>({2, V(length(q.at("board")))})))) {
                            v = tmp1;
                            deal_damage(v, 3, u);
                        }
                    }
                }
                if ((stage == 1)) {
                    Player_heal(p, 2);
                }
                if ((stage == 2)) {
                    Game_summon(g, p, 90061110);
                }
            }
        }
    }
    return {};
}

V remaining_effects_restore_amulets(V g, V p, V n) {
    V c, choices;
    choices = as_list(as_set(([&]() {
        V tmp1 = seq();
        {
            for (V c : wb::live(p.at("dead_amulets"))) {
                if (((CARDS.at(c).at("cost") <= 2) &&
                     (CARDS.at(c).at("abilities")).has("【ラストワード】"))) {
                    tmp1.append(c);
                }
            }
        }
        return tmp1;
    }())));
    {
        for (V tmp4 : wb::live(rng.sample(choices, std::min<V>({V(n), V(length(choices))})))) {
            c = tmp4;
            amulets_place(g, p, c);
        }
    }
    return {};
}

V remaining_effects_banished(V g, V p, V card, V unit = V()) {
    V dead, q, u, v;
    q = (same(p, g.at("players").at(0)) ? V(g.at("players").at(1)) : V(g.at("players").at(0)));
    if ((q.at("own_turn") && (CARDS.at(card).at("type") == "フォロワー"))) {
        {
            for (V tmp1 : wb::live(as_list(q.at("board")))) {
                u = tmp1;
                if (((u.at("id") == 11064120) && !same(unit, V()))) {
                    Game_summon(g, q, unit.at("id"), unit);
                }
            }
        }
    }
    if ((!p.at("own_turn"))) {
        return V();
    }
    {
        for (V tmp6 : wb::live(as_list(p.at("board")))) {
            u = tmp6;
            if ((u.at("id") == 11052110)) {
                dead = ([&]() {
                    V tmp3 = seq();
                    {
                        for (V v : wb::live(p.at("board"))) {
                            if ((CARDS.at(v.at("id")).at("traits")).has("死者")) {
                                tmp3.append(v);
                            }
                        }
                    }
                    return tmp3;
                }());
                if (dead) {
                    v = rng.choice(dead);
                    assign(v, "atk", v.at("atk") + V(2));
                    assign(v, "hp", v.at("hp") + V(2));
                    assign(v, "rush", true);
                }
            }
            if ((u.at("id") == 11053110)) {
                Player_heal(p, 2);
            }
            if ((u.at("id") == 11054110)) {
                v = Game_summon(g, p, 90051110);
                if (v) {
                    assign(v, "atk", v.at("atk") + V(2));
                    assign(v, "hp", v.at("hp") + V(4));
                    assign(v, "granted_ward", true);
                }
            }
        }
    }
    return {};
}

V remaining_effects_sloth(V g, V p, V used, V harmful) {
    V c, k, mode, n, remaining, u, v;
    remaining = (as_set(range(V(3))) - used);
    if ((!remaining)) {
        return V();
    }
    mode = rng.choice(sorted(remaining));
    (used).add(mode);
    if ((mode == 0)) {
        n = (harmful ? V((-V(1))) : V(1));
        {
            for (V tmp3 : wb::live(enumerate(p.at("hand")))) {
                k = tmp3.at(0);
                c = tmp3.at(1);
                v = mechanics_modified(c, "discount", n);
                assign(v, "temporary", (c.get(V("temporary"), 0) + n));
                p.at("hand").put(k, v);
            }
        }
    }
    if ((mode == 1)) {
        n = (harmful ? V((-V(2))) : V(2));
        {
            for (V tmp4 : wb::live(p.at("board"))) {
                u = tmp4;
                assign(u, "atk", std::max<V>({0, V((u.at("atk") + n))}));
                assign(u, "hp", u.at("hp") + n);
            }
        }
    }
    if ((mode == 2)) {
        if (harmful) {
            assign(p, "hp", p.at("hp") - V(3));
        } else {
            Player_heal(p, 3);
        }
    }
    return {};
}

V remaining_effects_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V a, ally, c, k, keys, n, v, unused, x, y, z;
    if ((kind == "play")) {
        if ((i == 10554110)) {
            {
                for (V tmp1 : wb::live(seq({4, 2}))) {
                    n = tmp1;
                    extra_cards_reanimate(g, p, n);
                }
            }
        }
        if (((i == 10614120) && remaining_effects_steal_faith(p, 10))) {
            Game_to_hand(g, p, 90014330);
            assign(p, "evo_faith", p.at("evo_faith") + V(1));
        }
        if ((i == 10624120)) {
            Game_to_hand(g, p, 90024320);
        }
        if ((i == 10634120)) {
            {
                for (V tmp3 : wb::live(range(V(2)))) {
                    unused = tmp3;
                    ally = Game_summon(g, p, 10631110);
                    if (ally) {
                        assign(ally, "storm", true);
                    }
                }
            }
        }
        if ((i == 90034330)) {
            ally = Game_summon(g, p, 10631110);
            V tmp5 = 0;
            x = tmp5;
            y = tmp5;
            z = tmp5;
            {
                for (V tmp6 : wb::live(range(p.at("faith")))) {
                    unused = tmp6;
                    n = rng.randrange(V(3));
                    x = x + integer((n == 0));
                    y = y + integer((n == 1));
                    z = z + integer((n == 2));
                }
            }
            if (ally) {
                assign(ally, "atk", ally.at("atk") + x);
                assign(ally, "hp", ally.at("hp") + x);
            }
            Player_heal(p, y);
            deal_damage(q, z, u);
        }
        if ((i == 10664110)) {
            remaining_effects_restore_amulets(g, p, 2);
        }
        if (((i == 10814120) && (paid == 4))) {
            {
                for (V tmp8 : wb::live(as_list(p.at("board")))) {
                    v = tmp8;
                    assign(v, "atk", v.at("atk") + V(1));
                    assign(v, "hp", v.at("hp") + V(1));
                }
            }
        }
        if ((i == 10864110)) {
            keys = ([&]() {
                V tmp10 = seq();
                {
                    for (V tmp13 : wb::live(enumerate(p.at("deck")))) {
                        V k = tmp13.at(0);
                        V c = tmp13.at(1);
                        if (((CARDS.at(c).at("type") == "フォロワー") && (mechanics_cost(c) <= 2))) {
                            tmp10.append(k);
                        }
                    }
                }
                return tmp10;
            }());
            if ((keys && (length((p.at("board") + p.at("amulets"))) < 5))) {
                v = Game_summon(g, p, (p.at("deck")).pop(rng.choice(keys)));
                if ((v && (!v.at("evo")))) {
                    assign(v, "evo", 2);
                    assign(v, "atk", v.at("atk") + V(3));
                    assign(v, "hp", v.at("hp") + V(3));
                    Game_evolution_triggers(g, p, v);
                }
            }
        }
        if ((i == 11052110)) {
            Game_summon(g, p, 90051140);
        }
        if ((seq({11053110, 11054110})).has(i)) {
            v = Game_summon(g, p, 90051130);
            if (v) {
                assign(v, "bane", true);
            }
        }
        if (((i == 90024320) && target)) {
            deal_damage(target, ((paid == 1) ? V(3) : V(1)), u);
        }
    }
    if ((kind == "evo")) {
        if (((i == 10624120) && remaining_effects_steal_faith(p, 5))) {
            assign(p, "enhance_faith", p.at("enhance_faith") + V(1));
        }
        if ((i == 10634120)) {
            Game_to_hand(g, p, 90034330);
        }
        if ((i == 10964120)) {
            {
                for (V tmp14 : wb::live(as_list(p.at("amulets")))) {
                    a = tmp14;
                    amulets_destroy(g, p, q, a);
                }
            }
        }
        if ((i == 11052110)) {
            amulets_place(g, p, 90001210);
        }
        if ((i == 11054110)) {
            Game_to_hand(g, p, 11052310);
        }
    }
    if ((kind == "super")) {
        if (((i == 10864110) && !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
        if ((i == 10654110)) {
            assign(u, "attack_limit", 3);
        }
        if ((i == 11053110)) {
            v = Game_summon(g, p, 90051130);
            if (v) {
                assign(v, "bane", true);
            }
        }
    }
    if ((kind == "end")) {
        if (((i == 10574110) && u.at("evo"))) {
            if (!(q.at("crests")).has((i + V(2)))) {
                assign(q, "sloth_used", as_set());
            }
            mechanics_grant(q, (i + V(2)), 3);
            Game_banish(g, p, u);
        }
        if (((i == 10664120) && remaining_effects_steal_faith(p, 10))) {
            Game_to_hand(g, p, 90064320);
        }
    }
    if ((kind == "death")) {
        if ((i == 10812110)) {
            Game_to_hand(g, p, 90011110);
        }
        if ((i == 10861110)) {
            Game_draw(g, p);
        }
    }
    return {};
}
