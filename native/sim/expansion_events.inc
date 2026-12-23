V expansion_events_hit(V g, V board, V n, V source = V()) {
    V live, u;
    live = ([&]() {
        V tmp1 = seq();
        {
            for (V u : wb::live(board)) {
                if ((u.at("hp") > 0)) {
                    tmp1.append(u);
                }
            }
        }
        return tmp1;
    }());
    if (live) {
        deal_damage(rng.choice(live), n, source);
    }
    return {};
}

V expansion_events_all_hit(V board, V n, V source = V()) {
    V u;
    {
        for (V tmp1 : wb::live(board)) {
            u = tmp1;
            deal_damage(u, n, source);
        }
    }
    return {};
}

V expansion_events_distribute(V g, V q, V n, V leader = V(false), V source = V()) {
    V assigned, follower, k, living, v;
    living = ([&]() {
        V tmp1 = seq();
        {
            for (V v : wb::live(q.at("board"))) {
                if ((v.at("hp") > 0)) {
                    tmp1.append(v);
                }
            }
        }
        return tmp1;
    }());
    {
        for (V tmp6 : wb::live(enumerate(living))) {
            k = tmp6.at(0);
            follower = tmp6.at(1);
            assigned = (((!leader) && (k == (length(living) - V(1))))
                            ? V(n)
                            : V(std::min<V>({V(n), V(follower.at("hp"))})));
            deal_damage(follower, assigned, source);
            n = n - assigned;
            if ((!n)) {
                break;
            }
        }
    }
    if (leader) {
        deal_damage(q, n, source);
    }
    return {};
}

V expansion_events_earth(V g, V p, V n) {
    V a;
    if (any(([&]() {
            V tmp1 = seq();
            {
                for (V a : wb::live(p.at("amulets"))) {
                    tmp1.append((((STACK).get(a.at("id")) == "土") && (a.at("count") >= n)));
                }
            }
            return tmp1;
        }()))) {
        amulets_add_stack(g, p, "土", (-n));
        return V(true);
    }
    return V(false);
}

V expansion_events_strongest(V g, V q) {
    V power, u;
    if (q.at("board")) {
        power = maximum(([&]() {
            V tmp1 = seq();
            {
                for (V u : wb::live(q.at("board"))) {
                    tmp1.append(u.at("atk"));
                }
            }
            return tmp1;
        }()));
        Unit_destroy(rng.choice(([&]() {
            V tmp4 = seq();
            {
                for (V u : wb::live(q.at("board"))) {
                    if ((u.at("atk") == power)) {
                        tmp4.append(u);
                    }
                }
            }
            return tmp4;
        }())));
    }
    return {};
}

V expansion_events_count_one(V p) {
    V u;
    return sum(([&]() {
        V tmp1 = seq();
        {
            for (V u : wb::live((p.at("board") + p.at("amulets")))) {
                tmp1.append((CARDS.at(u.at("id")).at("cost") == 1));
            }
        }
        return tmp1;
    }()));
    return {};
}

V expansion_events_entry(V g, V p, V u) {
    V a, ally, live, q, traits, v;
    q = (same(p, g.at("players").at(0)) ? V(g.at("players").at(1)) : V(g.at("players").at(0)));
    traits = CARDS.at(u.at("id")).at("traits");
    {
        for (V tmp5 : wb::live(as_list(p.at("board")))) {
            ally = tmp5;
            if (((traits).has("妖精") && (ally.at("id") == 10511120))) {
                deal_damage(q, 1, ally);
            }
            if (((traits).has("人形") && (ally.at("id") == 10972120))) {
                deal_damage(q, 1, ally);
            }
            if (((traits).has("海洋") && (ally.at("id") == 10542120))) {
                V tmp1 = V(true);
                assign(ally, "rush", tmp1);
                assign(ally, "bane", tmp1);
            }
            if (((traits).has("ゴーレム") && (ally.at("id") == 11032120))) {
                expansion_events_hit(g, q.at("board"), 3, ally);
            }
            if (((ally.at("id") == 10674110) && !same(ally, u) &&
                 (CARDS.at(u.at("id")).at("cost") >= 5))) {
                mechanics_evolve(u);
            }
            if (((traits).has("アーティファクト") && (ally.at("id") == 10974120))) {
                live = ([&]() {
                    V tmp2 = seq();
                    {
                        for (V v : wb::live(q.at("board"))) {
                            if ((v.at("hp") > 0)) {
                                tmp2.append(v);
                            }
                        }
                    }
                    return tmp2;
                }());
                if (live) {
                    Unit_destroy(rng.choice(live));
                }
            }
        }
    }
    if ((traits).has("妖精")) {
        {
            for (V tmp7 : wb::live(p.at("amulets"))) {
                a = tmp7;
                if ((a.at("id") == 10011210)) {
                    expansion_events_hit(g, q.at("board"), 1);
                }
            }
        }
    }
    return {};
}

V expansion_events_after_act(V g, V p, V q, V a) {
    V atk, c, evidence, health, hp, k, power, result, u;
    assign(p, "acted", true);
    evidence = ((STACK).get(a.at("id")) == "証拠");
    assign(p, "evidence_acted", p.at("evidence_acted") || evidence);
    {
        for (V tmp4 : wb::live(enumerate(p.at("hand")))) {
            k = tmp4.at(0);
            c = tmp4.at(1);
            if ((c == 11032110)) {
                p.at("hand").put(k, mechanics_modified(c, "discount", 1));
            }
            if ((evidence && (seq({11021110, 11022110, 11023110, 11024110})).has(c))) {
                V tmp1 = CARDS.at(c).at("stats");
                atk = tmp1.at(0);
                hp = tmp1.at(1);
                power = (atk + c.get(V("attack_bonus"), 0));
                health = (hp + c.get(V("health_bonus"), 0));
                result = mechanics_modified(c, "attack_bonus", ((health + V(1)) - power));
                p.at("hand").put(k, mechanics_modified(result, "health_bonus", (power - health)));
            }
        }
    }
    {
        for (V tmp5 : wb::live(p.at("board"))) {
            u = tmp5;
            if ((u.at("id") == 11032110)) {
                Player_heal(p, 1);
            }
            if ((seq({11034110, 11033110})).has(u.at("id"))) {
                expansion_events_hit(g, q.at("board"), ((u.at("id") == 11034110) ? V(3) : V(5)), u);
            }
        }
    }
    if (((p.at("crests")).has(11034112) && (!p.at("crest_pp")))) {
        assign(p, "crest_pp", true);
        assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(1)))}));
    }
    Game_deaths(g, p, q);
    return {};
}

V expansion_events_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V a, ally, attr, c, chosen, enemy, indices, k, kept, mode, n, power, token, tokens, v, unused,
        v_copy, min_cost;
    if ((seq({"play", "evo"})).has(kind)) {
        if ((seq({10511120, 10513110})).has(i)) {
            {
                for (V tmp1 : wb::live(range(((i == 10511120) ? V(1) : V(3))))) {
                    unused = tmp1;
                    Game_summon(g, p, 90011110);
                }
            }
        }
        if ((i == 10562120)) {
            Game_draw(g, p);
        }
        if ((i == 10563110)) {
            Player_heal(p, 1);
        }
        if (((i == 11032120) && expansion_events_earth(g, p, 1))) {
            Game_summon(g, p, 90031120);
        }
    }
    if ((seq({"play", "super"})).has(kind)) {
        if ((i == 10963110)) {
            Player_heal(p, 2);
        }
        if ((i == 10974120)) {
            Game_summon(g, p, 90074150);
        }
        if ((i == 10554120)) {
            {
                for (V tmp3 : wb::live(range(V(2)))) {
                    unused = tmp3;
                    n = length(p.at("hand"));
                    (p.at("deck")).extend(p.at("hand"));
                    (p.at("hand")).clear();
                    rng.shuffle(p.at("deck"));
                    mechanics_draws(g, p, n);
                    if (!same(g.at("winner"), V())) {
                        return V();
                    }
                    if ((maximum((counter(map_values(p.at("hand"),
                                                     [&](V item) { return mechanics_cost(item); })))
                                     .values(),
                                 0) >= 4)) {
                        expansion_events_all_hit(q.at("board"), 4, u);
                        deal_damage(q, 4, u);
                        Game_deaths(g, p, q);
                    }
                    if ((q.at("hp") <= 0)) {
                        return V();
                    }
                }
            }
        }
    }
    if ((kind == "play")) {
        if ((i == 10503310)) {
            mechanics_draws(g, p, 2);
            expansion_events_strongest(g, q);
            if ((paid == 10)) {
                expansion_events_all_hit(q.at("board"), 4, u);
                deal_damage(q, 4, u);
            }
        }
        if ((i == 10514110)) {
            assign(u, "atk", u.at("atk") + p.at("combo"));
            assign(u, "hp", u.at("hp") + p.at("combo"));
        }
        if (((i == 10521120) && (sum(([&]() {
                                     V tmp5 = seq();
                                     {
                                         for (V c : wb::live(p.at("hand"))) {
                                             tmp5.append((CARDS.at(c).at("type") == "スペル"));
                                         }
                                     }
                                     return tmp5;
                                 }())) >= 2))) {
            assign(u, "atk", u.at("atk") + V(1));
            assign(u, "hp", u.at("hp") + V(1));
            assign(u, "granted_ward", true);
        }
        if ((i == 10542120)) {
            Game_to_hand(g, p, 90041130);
        }
        if ((i == 10603110)) {
            {
                for (V tmp8 : wb::live(rng.sample(
                         seq({"storm", "bane", "intimidate", "drain", "aura", "barrier"}), 3))) {
                    attr = tmp8;
                    assign(u, attr, true);
                }
            }
        }
        if ((i == 10511310)) {
            expansion_events_distribute(g, q, 3, false, u);
            Game_to_hand(g, p, 90011110);
        }
        if ((i == 10753310)) {
            expansion_events_distribute(g, q, 6, false, u);
            if (((((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) - V(1)) >=
                 6)) {
                assign(p, "spent_shadows", p.at("spent_shadows") + V(6));
                deal_damage(q, 2, u);
            }
        }
        if (((i == 10532310) && expansion_events_earth(g, p, 2))) {
            {
                for (V tmp10 : wb::live(sorted(rng.sample(range(V(3)), 2)))) {
                    mode = tmp10;
                    if ((mode == 0)) {
                        Game_summon(g, p, 90031110);
                    }
                    if ((mode == 1)) {
                        Player_heal(p, 2);
                    }
                    if ((mode == 2)) {
                        amulets_add_stack(g, p, "土", 3);
                    }
                }
            }
        }
        if ((seq({10673110, 10672310, 10674110})).has(i)) {
            tokens = dict({{10673110, seq({i, i})},
                           {10672310, seq({10673110, 10671110, 10672110})},
                           {10674110, seq({10671110, 10672110})}});
            {
                for (V tmp12 : wb::live(tokens.at(i))) {
                    token = tmp12;
                    ally = Game_summon(g, p, token);
                    if ((ally && (i == 10672310))) {
                        assign(ally, "hp", ally.at("hp") + V(1));
                    }
                }
            }
        }
        if ((i == 10623110)) {
            if (target) {
                Unit_destroy(target);
            }
            if ((paid == 6)) {
                assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(3)))}));
                Game_to_hand(g, p, 10621110);
            }
        }
        if ((i == 10624110)) {
            {
                for (V tmp16 : wb::live(seq({seq({"bane", 0}), seq({"drain", 7}), seq({"storm", 8})}))) {
                    attr = tmp16.at(0);
                    min_cost = tmp16.at(1);
                    if ((paid >= min_cost)) {
                        ally = Game_summon(g, p, 10621110);
                        if (ally) {
                            assign(ally, attr, true);
                        }
                    }
                }
            }
        }
        if (((i == 10713110) && target)) {
            deal_damage(target, u.at("atk"), u);
        }
        if (((i == 10944110) && p.at("last_face"))) {
            assign(u, "storm", true);
        }
        if ((i == 10941110)) {
            if (p.at("last_face")) {
                assign(u, "storm", true);
            }
            if (i.get(V("no_last_words"), false)) {
                assign(u, "last_words", false);
            }
        }
        if ((i == 10943110)) {
            {
                for (V tmp17 : wb::live(range((p.at("last_face") ? V(2) : V(1))))) {
                    unused = tmp17;
                    expansion_events_hit(g, q.at("board"), 4, u);
                }
            }
        }
        if ((i == 10943310)) {
            expansion_events_distribute(g, q, (p.at("last_face") ? V(6) : V(3)), false, u);
        }
        if ((i == 10953110)) {
            expansion_events_all_hit(q.at("board"), 3, u);
            deal_damage(p, 3, u);
            deal_damage(q, 3, u);
        }
        if ((i == 10972120)) {
            {
                for (V tmp19 : wb::live(seq({90071120, 90071110}))) {
                    token = tmp19;
                    Game_summon(g, p, token);
                }
            }
        }
        if ((seq({11011110, 11013110, 11023310, 11032110, 11032310, 11034110})).has(i)) {
            amulets_place(g, p, 90001210);
        }
        if (((i == 11023310) && p.at("evidence_acted"))) {
            Game_summon(g, p, 11021110);
        }
        if (((i == 11032310) && p.at("acted"))) {
            expansion_events_hit(g, q.at("board"), 3, u);
        }
        if ((i == 11013310)) {
            expansion_events_hit(g, q.at("board"), 5, u);
            Game_to_hand(g, p,
                         ((expansion_events_count_one(p) >= 2)
                              ? V(mechanics_modified(V(11012110), "storm", 1))
                              : V(11012110)));
        }
        if ((i == 11014110)) {
            {
                for (V tmp21 : wb::live(seq({11013110, 11012110}))) {
                    token = tmp21;
                    Game_summon(g, p, token);
                }
            }
        }
        if ((i == 11033110)) {
            Game_summon(g, p, 11031110);
        }
        if ((i == 11034120)) {
            expansion_events_distribute(g, q, sum(([&]() {
                                            V tmp23 = seq();
                                            {
                                                for (V a : wb::live(p.at("amulets"))) {
                                                    if (((STACK).get(a.at("id")) == "土")) {
                                                        tmp23.append(a.at("count"));
                                                    }
                                                }
                                            }
                                            return tmp23;
                                        }())),
                                        true, u);
        }
        if ((i == 11041120)) {
            {
                for (V tmp26 : wb::live(range(((paid == 7) ? V(3) : V(1))))) {
                    unused = tmp26;
                    expansion_events_hit(g, q.at("board"), 3, u);
                }
            }
            if ((paid == 7)) {
                assign(u, "atk", u.at("atk") + V(5));
                assign(u, "hp", u.at("hp") + V(5));
            }
        }
        if ((i == 11044120)) {
            expansion_events_distribute(g, q, std::max<V>({0, V((q.at("max_hp") - q.at("hp")))}), false,
                                        u);
        }
        if (((seq({11021110, 11024110})).has(i) && ((i == 11024110) || (paid == 4)))) {
            v_copy = Game_summon(g, p, i, u);
            if ((i == 11024110)) {
                if ((u.at("atk") < u.at("hp"))) {
                    if (v_copy) {
                        assign(v_copy, "bane", true);
                    }
                    assign(u, "drain", true);
                }
                if ((u.at("atk") > u.at("hp"))) {
                    if (v_copy) {
                        assign(v_copy, "granted_ward", true);
                    }
                    assign(u, "storm", true);
                }
            }
        }
        if ((i == 11023110)) {
            {
                for (V tmp28 : wb::live(range(V(2)))) {
                    unused = tmp28;
                    v_copy = Game_summon(g, p, 11021110);
                    if (v_copy) {
                        assign(v_copy, "atk", u.at("atk"));
                        assign(v_copy, "hp", u.at("hp"));
                    }
                }
            }
        }
        if ((i == 11022110)) {
            if (target) {
                deal_damage(target, u.at("atk"), u);
            }
            amulets_place(g, p, 90001210);
        }
        if (((i == 11022310) && target)) {
            deal_damage(target, (p.at("evidence_acted") ? V(10) : V(5)), u);
        }
        if ((i == 11063110)) {
            if (target) {
                Game_banish(g, q, target);
            }
            {
                for (V tmp30 : wb::live(range(V(2)))) {
                    unused = tmp30;
                    Game_summon(g, p, 90061140);
                }
            }
        }
        if ((seq({11042310, 11043110, 11044110})).has(i)) {
            indices = ([&]() {
                V tmp32 = seq();
                {
                    for (V tmp35 : wb::live(enumerate(p.at("hand")))) {
                        V k = tmp35.at(0);
                        V c = tmp35.at(1);
                        if (((STACK).get(c) == "証拠")) {
                            tmp32.append(k);
                        }
                    }
                }
                return tmp32;
            }());
            if ((i == 11042310)) {
                expansion_events_hit(g, q.at("board"), 4, u);
            }
            if ((i == 11044110)) {
                replace_all(p.at("deck"), ([&]() {
                                V tmp36 = seq();
                                {
                                    for (V c : wb::live(p.at("deck"))) {
                                        if ((CARDS.at(c).at("cost") > 4)) {
                                            tmp36.append(c);
                                        }
                                    }
                                }
                                return tmp36;
                            }()));
            }
            chosen = ((i == 11044110) ? V(indices)
                                      : V(rng.sample(indices, std::min<V>({1, V(length(indices))}))));
            {
                for (V tmp39 : wb::live(reversed(chosen))) {
                    k = tmp39;
                    Game_discard(g, p, k);
                }
            }
            if ((chosen && (i == 11043110))) {
                assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
            }
            if ((chosen && (i == 11042310))) {
                k = first(([&]() {
                              V tmp41 = seq();
                              {
                                  for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                      if ((CARDS.at(p.at("deck").at(k)).at("cost") >= 5)) {
                                          tmp41.append(k);
                                      }
                                  }
                              }
                              return tmp41;
                          }()),
                          V());
                if (!same(k, V())) {
                    Game_draw_at(g, p, k);
                }
            }
            if ((i == 11044110)) {
                {
                    for (V tmp44 : wb::live(chosen)) {
                        unused = tmp44;
                        expansion_events_hit(g, q.at("board"), 8, u);
                    }
                }
            }
        }
    }
    if ((kind == "evo")) {
        if ((i == 10864120)) {
            mechanics_grant(p, 10864122, 1);
        }
        if ((i == 10502120)) {
            auto total = [&](V owner) {
                return sum(sorted(([&]() {
                                      V tmp46 = seq();
                                      {
                                          for (V c : wb::live(owner.at("hand"))) {
                                              tmp46.append(CARDS.at(c).at("cost"));
                                          }
                                      }
                                      return tmp46;
                                  }()),
                                  true)
                               .slice(0, 3));
            };
            if ((total(p) > total(q))) {
                {
                    for (V tmp49 : wb::live(q.at("board"))) {
                        enemy = tmp49;
                        Unit_destroy(enemy);
                    }
                }
            }
        }
        if ((seq({10521120, 10522120})).has(i)) {
            {
                for (V tmp51 : wb::live(range(((i == 10521120) ? V(1) : V(2))))) {
                    unused = tmp51;
                    Game_to_hand(g, p, 90021350);
                }
            }
        }
        if ((i == 10514110)) {
            {
                for (V tmp53 : wb::live(reversed(range(length(p.at("hand")))))) {
                    k = tmp53;
                    Game_discard(g, p, k);
                }
            }
            {
                for (V tmp55 :
                     wb::live(rng.sample(q.at("deck"), std::min<V>({6, V(length(q.at("deck")))})))) {
                    c = tmp55;
                    Game_to_hand(g, p,
                                 ((u.at("evo") == 2) ? V(mechanics_modified(c, "discount", 1)) : V(c)));
                }
            }
        }
        if ((i == 10544110)) {
            V tmp57 = V(true);
            assign(u, "lost_ward", tmp57);
            assign(u, "intimidate", tmp57);
        }
        if ((i == 10943110)) {
            Game_summon(g, p, 10942110);
        }
        if (((seq({11011110, 11013110})).has(i) && (expansion_events_count_one(p) >= 2))) {
            if ((i == 11011110)) {
                Player_heal(p, 2);
            } else {
                Game_summon(g, p, 11012110);
            }
        }
        if ((i == 11033110)) {
            assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(1)))}));
        }
        if (((i == 11034110) && !(p.at("crests")).has(11034112) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append(V(11034112));
        }
        if ((i == 11022110)) {
            Game_summon(g, p, 11021110);
        }
        if ((i == 11023110)) {
            {
                for (V tmp58 : wb::live(p.at("board"))) {
                    ally = tmp58;
                    if (!same(ally, u)) {
                        assign(ally, "bane", true);
                    }
                }
            }
        }
    }
    if ((kind == "super")) {
        if ((i == 10513110)) {
            {
                for (V tmp60 : wb::live(p.at("board"))) {
                    ally = tmp60;
                    if ((CARDS.at(ally.at("id")).at("traits")).has("妖精")) {
                        assign(ally, "bane", true);
                    }
                }
            }
        }
        if ((seq({10523110, 10624110, 11014110})).has(i)) {
            power = dict({{10523110, 3}, {10624110, 1}, {11014110, 2}}).at(i);
            {
                for (V tmp62 : wb::live(p.at("board"))) {
                    ally = tmp62;
                    if (!same(ally, u)) {
                        assign(ally, "atk", ally.at("atk") + power);
                        if ((i != 11014110)) {
                            assign(ally, "hp", ally.at("hp") + power);
                        }
                    }
                }
            }
        }
        if ((i == 10543110)) {
            kept = ([&]() {
                V tmp64 = seq();
                {
                    for (V c : wb::live(p.at("deck"))) {
                        if (!(seq({1, 3, 5, 7, 9})).has(mechanics_cost(c))) {
                            tmp64.append(c);
                        }
                    }
                }
                return tmp64;
            }());
            n = (length(p.at("deck")) - length(kept));
            replace_all(p.at("deck"), kept);
            expansion_events_distribute(g, q, n, false, u);
        }
        if ((i == 10674110)) {
            deal_damage(q, sum(([&]() {
                            V tmp67 = seq();
                            {
                                for (V v : wb::live(p.at("board"))) {
                                    tmp67.append((CARDS.at(v.at("id")).at("cost") >= 5));
                                }
                            }
                            return tmp67;
                        }())),
                        u);
        }
        if ((i == 10953110)) {
            mechanics_draws(g, p, 2);
            deal_damage(p, 1, u);
            deal_damage(q, 1, u);
        }
        if ((i == 10563110)) {
            Player_heal(p, 1);
        }
        if ((i == 11063110)) {
            mechanics_draws(g, p, 2);
            Player_heal(p, 2);
        }
        if ((i == 11044120)) {
            V tmp70 = V(true);
            assign(u, "storm", tmp70);
            assign(u, "granted_ward", tmp70);
        }
    }
    if (((seq({"end", "evo"})).has(kind) && (i == 10673110))) {
        expansion_events_distribute(g, q, 3, false, u);
    }
    if ((kind == "end")) {
        if (((i == 10564110) && u.at("evo"))) {
            {
                for (V tmp71 : wb::live((p.at("board") + q.at("board")))) {
                    v = tmp71;
                    if (!same(v, u)) {
                        assign(v, "atk", std::max<V>({0, V((v.at("atk") - V(1)))}));
                        assign(v, "hp", v.at("hp") - V(1));
                    }
                }
            }
        }
        if (((i == 10522120) && (sum(([&]() {
                                     V tmp73 = seq();
                                     {
                                         for (V c : wb::live(p.at("hand"))) {
                                             tmp73.append((CARDS.at(c).at("type") == "スペル"));
                                         }
                                     }
                                     return tmp73;
                                 }())) >= 2))) {
            expansion_events_all_hit(q.at("board"), 5, u);
        }
        if ((i == 10523110)) {
            Game_summon(g, p, 90021120);
        }
        if ((i == 10544110)) {
            if (u.at("evo")) {
                deal_damage(q, 8, u);
            } else {
                {
                    for (V tmp76 :
                         wb::live(rng.sample(q.at("board"), std::min<V>({2, V(length(q.at("board")))})))) {
                        enemy = tmp76;
                        deal_damage(enemy, 8, u);
                    }
                }
                Player_heal(p, 8);
            }
        }
        if (((i == 10713110) && (p.at("combo") >= 3))) {
            Game_draw(g, p);
        }
        if ((i == 10942110)) {
            assign(u, "atk", u.at("atk") - u.at("turn_bonus"));
            assign(u, "turn_bonus", 0);
        }
    }
    if (((kind == "attack") && (i == 10942110) && p.at("last_face"))) {
        assign(u, "atk", u.at("atk") + V(1));
        assign(u, "turn_bonus", u.at("turn_bonus") + V(1));
    }
    if ((kind == "death")) {
        if (((i == 10941110) && u.at("last_words"))) {
            Game_to_hand(g, p, mechanics_modified(i, "no_last_words", 1));
        }
        if ((i == 90074150)) {
            Player_heal(p, 2);
        }
        if ((i == 11021110)) {
            amulets_place(g, p, 90001210);
        }
    }
    return {};
}
