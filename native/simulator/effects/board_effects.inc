V board_effects_lock(V v) {
    assign(v, "attack_locked", true);
    return {};
}

V board_effects_entry(V g, V p, V u) {
    V ally, q;
    q = (same(p, g.at("players").at(0)) ? V(g.at("players").at(1)) : V(g.at("players").at(0)));
    {
        for (V tmp2 : wb::live(as_list(p.at("board")))) {
            ally = tmp2;
            if ((CARDS.at(u.at("id")).at("traits")).has("アーティファクト")) {
                if ((ally.at("id") == 10771110)) {
                    Player_heal(p, 1);
                }
                if ((ally.at("id") == 10773110)) {
                    assign(u, "rush", true);
                }
                if ((ally.at("id") == 10774120)) {
                    expansion_events_hit(g, q.at("board"), 3, ally);
                }
            }
            if (((ally.at("id") == 10834120) && !same(u, ally))) {
                assign(u, "rush", true);
                mechanics_boost(p);
            }
            if (((ally.at("id") == 10824120) && (CARDS.at(u.at("id")).at("traits")).has("兵士"))) {
                assign(u, "atk", u.at("atk") + V(2));
                assign(u, "rush", true);
                assign(ally, "atk", ally.at("atk") + V(1));
            }
            if (((ally.at("id") == 10754110) && !same(u, ally) &&
                 (CARDS.at(u.at("id")).at("class") == "ナイトメア"))) {
                assign(u, "rush", true);
            }
            if (((ally.at("id") == 10754120) && p.at("own_turn") &&
                 (CARDS.at(u.at("id")).at("traits")).has("死者"))) {
                assign(u, "atk", u.at("atk") + V(1));
                V tmp1 = V(true);
                assign(u, "rush", tmp1);
                assign(u, "granted_ward", tmp1);
                deal_damage(q, 1, ally);
            }
        }
    }
    if (((u.at("id") == 10534110) && (p.at("crests")).has(10534112))) {
        assign(q, "max_hp", std::max<V>({0, V((q.at("max_hp") - V(2)))}));
        assign(q, "hp", std::min<V>({V(q.at("hp")), V(q.at("max_hp"))}));
    }
    return {};
}

V board_effects_targeted(V g, V p, V q, V u, V v) {
    V i;
    i = u.at("id");
    if ((seq({10712120, 11002110, 10731120, 10752110, 10831110, 10923110})).has(i)) {
        if (v) {
            deal_damage(v,
                        dict({{10712120, 4},
                              {11002110, 2},
                              {10731120, 1},
                              {10752110, 3},
                              {10831110, 1},
                              {10923110, 3}})
                            .at(i),
                        u);
        }
        if ((i == 10712120)) {
            assign(p, "combo", p.at("combo") + V(1));
        }
        if ((i == 11002110)) {
            Game_to_hand(g, p, 90001210);
        }
        if ((i == 10731120)) {
            amulets_add_stack(g, p, "土", 1);
        }
        if ((i == 10752110)) {
            Game_summon(g, p, 90051110);
        }
        if ((i == 10831110)) {
            mechanics_boost(p);
        }
        if ((i == 10923110)) {
            amulets_place(g, p, 90021210);
        }
    }
    if ((i == 10552120)) {
        if (v) {
            board_effects_lock(v);
        }
        Game_draw(g, p);
    }
    if ((seq({10762120, 10764120})).has(i)) {
        if (v) {
            Game_banish(g, q, v);
        }
        if ((length(p.at("amulets")) >= 3)) {
            Player_heal(p, 3);
        }
    }
    return {};
}

V board_effects_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V a, ally, c, idx, k, n, pool, rings, token, v, unused, value;
    if ((kind == "play")) {
        if (u) {
            board_effects_targeted(g, p, q, u, target);
        }
        if ((seq({10721310, 10723310})).has(i)) {
            if (target) {
                deal_damage(target, ((i == 10721310) ? V(3) : V(6)), u);
            }
            if ((p.at("rally") >= 10)) {
                if ((i == 10721310)) {
                    if (target) {
                        board_effects_lock(target);
                    }
                } else {
                    expansion_events_all_hit(q.at("board"), length(p.at("board")), u);
                }
            }
        }
        if (((i == 10721110) && target)) {
            deal_damage(target, 3, u);
        }
        if ((i == 10722120)) {
            mechanics_draws(g, p, 2);
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_summon(g, p, 90021110);
                }
            }
        }
        if ((i == 10733310)) {
            if (target) {
                Unit_destroy(target);
            }
            amulets_add_stack(g, p, "土", 2);
        }
        if ((i == 10734120)) {
            expansion_events_all_hit(q.at("board"), 6, u);
        }
        if (((i == 10742120) && (p.at("maxpp") == 10))) {
            mechanics_evolve(u);
        }
        if (((i == 10754120) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 10))) {
            assign(p, "spent_shadows", p.at("spent_shadows") + V(10));
            {
                for (V tmp3 : wb::live(range(V(3)))) {
                    unused = tmp3;
                    Game_summon(g, p, 90051140);
                }
            }
        }
        if ((seq({10754110, 10813310})).has(i)) {
            pool = as_list(as_set(([&]() {
                V tmp5 = seq();
                {
                    for (V c : wb::live(p.at("deck"))) {
                        if (((CARDS.at(c).at("type") == "フォロワー") && (CARDS.at(c).at("cost") <= 2) &&
                             ((i == 10813310) || (CARDS.at(c).at("class") == "ナイトメア")))) {
                            tmp5.append(integer(c));
                        }
                    }
                }
                return tmp5;
            }())));
            {
                for (V tmp12 : wb::live(rng.sample(pool, std::min<V>({2, V(length(pool))})))) {
                    c = tmp12;
                    if ((length((p.at("board") + p.at("amulets"))) >= 5)) {
                        break;
                    }
                    idx = rng.choice(([&]() {
                        V tmp8 = seq();
                        {
                            for (V tmp11 : wb::live(enumerate(p.at("deck")))) {
                                V k = tmp11.at(0);
                                V value = tmp11.at(1);
                                if ((value == c)) {
                                    tmp8.append(k);
                                }
                            }
                        }
                        return tmp8;
                    }()));
                    Game_summon(g, p, (p.at("deck")).pop(idx));
                }
            }
            if ((i == 10813310)) {
                {
                    for (V tmp14 : wb::live(p.at("board"))) {
                        v = tmp14;
                        assign(v, "atk", v.at("atk") + V(1));
                        assign(v, "hp", v.at("hp") + V(1));
                    }
                }
            }
        }
        if (((i == 10761110) && (length(p.at("amulets")) >= 3))) {
            Game_summon(g, p, i);
        }
        if ((i == 10761120)) {
            {
                for (V tmp19 : wb::live(range(V(2)))) {
                    unused = tmp19;
                    k = first(
                        ([&]() {
                            V tmp16 = seq();
                            {
                                for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                    if ((CARDS.at(p.at("deck").at(k)).at("type") == "アミュレット")) {
                                        tmp16.append(k);
                                    }
                                }
                            }
                            return tmp16;
                        }()),
                        V());
                    if (!same(k, V())) {
                        Game_draw_at(g, p, k);
                    }
                }
            }
        }
        if (((i == 10763110) && (length(p.at("amulets")) >= 3))) {
            mechanics_evolve(u);
            assign(u, "barrier", true);
        }
        if ((i == 10764110)) {
            amulets_place(g, p, 90064210);
        }
        if ((i == 10771120)) {
            {
                for (V tmp21 : wb::live(range(((length(p.at("artifacts")) >= 3) ? V(2) : V(1))))) {
                    unused = tmp21;
                    Game_summon(g, p, i);
                }
            }
        }
        if ((i == 10772120)) {
            if (target) {
                Unit_destroy(target);
            }
            if ((length(p.at("artifacts")) >= 3)) {
                Game_summon(g, p, 90071140);
                Game_summon(g, p, 90071150);
            }
        }
        if ((i == 10773110)) {
            Game_summon(g, p, 90071130);
            if ((paid == 5)) {
                Game_summon(g, p, 90071150);
            }
        }
        if ((seq({10773310, 10774110})).has(i)) {
            expansion_events_all_hit(q.at("board"), length(p.at("artifacts")), u);
            if ((i == 10773310)) {
                deal_damage(q, 1, u);
            }
        }
        if ((i == 10811110)) {
            {
                for (V tmp23 : wb::live(rng.sample(
                         q.at("board"),
                         std::max<V>({0, V((length(q.at("board")) - length(p.at("board"))))})))) {
                    v = tmp23;
                    Unit_destroy(v);
                }
            }
        }
        if ((i == 10824110)) {
            Game_summon(g, p, i);
            if ((p.at("rally") >= 20)) {
                deal_damage(q, 4, u);
            }
        }
        if ((i == 10824120)) {
            {
                for (V tmp25 : wb::live(range(V(3)))) {
                    unused = tmp25;
                    Game_summon(g, p, 90021110);
                }
            }
        }
        if ((i == 10832320)) {
            if (q.at("board")) {
                n = maximum(([&]() {
                    V tmp27 = seq();
                    {
                        for (V v : wb::live(q.at("board"))) {
                            tmp27.append(v.at("atk"));
                        }
                    }
                    return tmp27;
                }()));
                deal_damage(rng.choice(([&]() {
                    V tmp30 = seq();
                    {
                        for (V v : wb::live(q.at("board"))) {
                            if ((v.at("atk") == n)) {
                                tmp30.append(v);
                            }
                        }
                    }
                    return tmp30;
                }())),
                            8, u);
            }
            deal_damage(q, 2, u);
            if (expansion_events_earth(g, p, 2)) {
                Game_to_hand(g, p, i);
            }
        }
        if ((i == 10833110)) {
            {
                for (V tmp33 : wb::live(range(V(2)))) {
                    unused = tmp33;
                    Game_to_hand(g, p, 90031310);
                }
            }
        }
        if ((i == 10834110)) {
            {
                for (V tmp37 : wb::live(seq({seq({10, 90034340}), seq({20, 90034350})}))) {
                    n = tmp37.at(0);
                    token = tmp37.at(1);
                    if ((i.get(V("boosts"), 0) >= n)) {
                        Game_to_hand(g, p, token);
                    }
                }
            }
        }
        if ((i == 10871130)) {
            pool = ([&]() {
                V tmp38 = seq();
                {
                    for (V c : wb::live(p.at("destroyed_followers"))) {
                        if ((CARDS.at(c).at("traits")).has("アーティファクト")) {
                            tmp38.append(c);
                        }
                    }
                }
                return tmp38;
            }());
            if (pool) {
                Game_to_hand(g, p, rng.choice(pool));
            }
        }
        if ((i == 10873310)) {
            if (target) {
                deal_damage(target, 6, u);
            }
            if ((length(p.at("artifacts")) >= 3)) {
                assign(p, "ep", std::min<V>({2, V((p.at("ep") + V(1)))}));
            }
        }
        if ((i == 90034340)) {
            expansion_events_all_hit(q.at("board"), 5, u);
        }
        if ((i == 90024330)) {
            {
                for (V tmp41 : wb::live(range(V(2)))) {
                    unused = tmp41;
                    expansion_events_hit(g, q.at("board"), 4, u);
                }
            }
        }
        if (((i == 10823110) && (p.at("turn") >= (V(7) - g.at("active"))))) {
            mechanics_evolve(u);
        }
        if (((i == 10863110) && any(([&]() {
                 V tmp43 = seq();
                 {
                     for (V v : wb::live(p.at("board"))) {
                         tmp43.append(v.at("evo"));
                     }
                 }
                 return tmp43;
             }())))) {
            mechanics_evolve(u);
        }
        if ((i == 10874110)) {
            if (target) {
                assign(target, "granted_ward", true);
            }
            if ((paid == 9)) {
                mechanics_evolve(u);
                assign(u, "storm", true);
            }
        }
        if ((i == 10874120)) {
            Game_to_hand(g, p, 90071130);
        }
        if (((i == 10534110) && !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
        if ((i == 10524120)) {
            if (target) {
                Game_banish(g, q, target);
            }
            Game_to_hand(g, p, 90021350);
        }
        if ((seq({10921110, 10922110, 10923310, 10924110})).has(i)) {
            {
                for (V tmp46 : wb::live(range((((i == 10923310) && (paid == 6)) ? V(2) : V(1))))) {
                    unused = tmp46;
                    amulets_place(g, p, 90021210);
                }
            }
            if ((i == 10922110)) {
                Game_to_hand(g, p, 90021320);
            }
            if ((i == 10923310)) {
                expansion_events_all_hit(q.at("board"), ((paid == 6) ? V(4) : V(2)), u);
            }
            if ((i == 10924110)) {
                {
                    for (V tmp48 : wb::live(as_list(p.at("amulets")))) {
                        a = tmp48;
                        if ((a.at("id") == 90021210)) {
                            amulets_decrease(g, p, q, a, 5);
                        }
                    }
                }
            }
        }
        if ((i == 90021320)) {
            Player_heal(p, 2);
        }
        if ((i == 11064110)) {
            if (target) {
                Game_banish(g, q, target);
            }
            Game_summon(g, p, 90061140);
        }
        if ((i == 11024120)) {
            Game_to_hand(g, p, 90021350);
        }
        if ((i == 11021120)) {
            Game_to_hand(g, p, 90021340);
        }
    }
    if ((seq({"play", "evo"})).has(kind)) {
        if (((i == 10803110) && p.at("destroyed_followers"))) {
            Game_to_hand(g, p, rng.choice(p.at("destroyed_followers")));
        }
        if ((i == 10821130)) {
            ally = Game_summon(g, p, 90021120);
            if (ally) {
                assign(ally, ((kind == "play") ? V("rush") : V("granted_ward")), true);
            }
        }
        if (((i == 10851130) && (p.at("hp") > q.at("hp")))) {
            {
                for (V tmp50 : wb::live(range(V(2)))) {
                    unused = tmp50;
                    Game_summon(g, p, 90051120);
                }
            }
        }
        if ((i == 10834120)) {
            {
                for (V tmp52 : wb::live(range(((kind == "play") ? V(2) : V(1))))) {
                    unused = tmp52;
                    Game_summon(g, p, 90031120);
                }
            }
        }
    }
    if (((seq({"play", "super"})).has(kind) && (i == 10821110))) {
        Game_summon(g, p, 90021130);
        expansion_events_all_hit(q.at("board"), 3, u);
    }
    if ((kind == "evo")) {
        if ((i == 10761120)) {
            expansion_events_all_hit(q.at("board"), sum(([&]() {
                                         V tmp54 = seq();
                                         {
                                             for (V c : wb::live(p.at("hand"))) {
                                                 tmp54.append(
                                                     (CARDS.at(c).at("type") == "アミュレット"));
                                             }
                                         }
                                         return tmp54;
                                     }())),
                                     u);
        }
        if ((i == 10764110)) {
            rings = ([&]() {
                V tmp57 = seq();
                {
                    for (V a : wb::live(p.at("amulets"))) {
                        if ((a.at("id") == 90064210)) {
                            tmp57.append(a);
                        }
                    }
                }
                return tmp57;
            }());
            if (rings) {
                // Draw exactly once, even when only one ring is in play.
                V ring = rng.choice(rings);
                assign(ring, "count", ring.at("count") + 1);
            }
        }
        if ((i == 10771110)) {
            Game_summon(g, p, 90071150);
        }
        if ((i == 10774120)) {
            Game_summon(g, p, 90071140);
        }
        if ((i == 10824110)) {
            Game_to_hand(g, p, 90024330);
        }
        if ((i == 10822110)) {
            Game_to_hand(g, p, 90021350);
        }
        if ((i == 10921110)) {
            Game_to_hand(g, p, 90021330);
        }
        if ((i == 11064110)) {
            mechanics_grant(p, 11064112, 1);
        }
        if ((i == 11024120)) {
            if (!(p.at("crests")).has(11024122)) {
                assign(p, "gold_mode", 0);
            }
            mechanics_grant(p, 11024122, 2);
        }
        if ((i == 10833110)) {
            {
                for (V tmp62 : wb::live(enumerate(p.at("hand")))) {
                    k = tmp62.at(0);
                    c = tmp62.at(1);
                    if (((CARDS.at(c).at("type") == "スペル") &&
                         (CARDS.at(c).at("traits")).has("マナリア"))) {
                        p.at("hand").put(k, mechanics_modified(c, "discount", 1));
                    }
                }
            }
        }
    }
    if ((kind == "super")) {
        if ((i == 10734120)) {
            Game_summon(g, p, i);
        }
        if ((i == 10754110)) {
            {
                for (V tmp63 : wb::live(p.at("board"))) {
                    v = tmp63;
                    if ((!same(v, u) && (CARDS.at(v.at("id")).at("class") == "ナイトメア"))) {
                        assign(v, "atk", v.at("atk") + V(2));
                        assign(v, "hp", v.at("hp") + V(2));
                    }
                }
            }
        }
        if (((i == 10774120) && (length(p.at("artifacts")) >= 3))) {
            assign(u, "storm", true);
        }
        if ((i == 10824120)) {
            Game_summon(g, p, 90021110);
        }
        if ((i == 10534110)) {
            {
                for (V tmp65 : wb::live(range(V(10)))) {
                    unused = tmp65;
                    (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), integer(i));
                }
            }
        }
        if ((i == 10524120)) {
            mechanics_grant(p, 10524122, 4);
        }
        if (((seq({11024120, 11064110})).has(i) && (p.at("counts")).has((i + V(2))))) {
            p.at("counts").put((i + V(2)),
                               p.at("counts").at((i + V(2))) + ((i == 11024120) ? V(2) : V(1)));
        }
        if ((i == 10923110)) {
            {
                for (V tmp67 : wb::live(seq({90021310, 90021340}))) {
                    c = tmp67;
                    Game_to_hand(g, p, mechanics_modified(c, "discount", CARDS.at(c).at("cost")));
                }
            }
        }
        if (((i == 10833110) && !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
    }
    if (((kind == "end") && (i == 10742120))) {
        Player_heal(p, (u.at("evo") ? V(2) : V(1)));
    }
    if ((kind == "death")) {
        if (((i == 10734120) && expansion_events_earth(g, p, 2))) {
            deal_damage(q, 3, u);
        }
        if ((i == 10761110)) {
            Game_draw(g, p);
        }
        if ((i == 10763110)) {
            Player_heal(p, 3);
        }
    }
    return {};
}
