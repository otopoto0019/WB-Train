V late_events_buff_card(V c, V power, V health) {
    return mechanics_modified(mechanics_modified(c, "attack_bonus", power), "health_bonus", health);
}

V late_events_refresh_hand(V g, V p) {
    V k;
    {
        for (V tmp1 : wb::live(sorted(
                 rng.sample(range(length(p.at("hand"))), std::min<V>({2, V(length(p.at("hand")))})),
                 true))) {
            k = tmp1;
            (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), (p.at("hand")).pop(k));
        }
    }
    mechanics_draws(g, p, 2);
    return {};
}

V late_events_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V allies, ally, c, k, live, m, n, owner, pool, repeat, v, unused, value;
    if ((kind == "play")) {
        if (((i == 10032110) && expansion_events_earth(g, p, 1))) {
            Game_summon(g, p, 90031120);
        }
        if ((i == 10522110)) {
            Game_draw(g, p);
            Player_heal(p, 3);
        }
        if ((i == 10533110)) {
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_summon(g, p, 90031120);
                }
            }
        }
        if ((i == 10533310)) {
            pool = ([&]() {
                V tmp3 = seq();
                {
                    for (V c : wb::live(p.at("deck"))) {
                        if ((CARDS.at(c).at("type") == "フォロワー")) {
                            tmp3.append(c);
                        }
                    }
                }
                return tmp3;
            }());
            if (pool) {
                {
                    for (V tmp6 : wb::live(range(length(p.at("board"))))) {
                        k = tmp6;
                        Game_transform_unit(g, p, k, rng.choice(pool));
                    }
                }
            }
        }
        if (((i == 10534120) && target)) {
            deal_damage(target, 10, u);
        }
        if ((i == 10544120)) {
            Game_summon(g, p, 90041130);
        }
        if ((i == 10553110)) {
            {
                for (V tmp11 : wb::live(seq({p, q}))) {
                    owner = tmp11;
                    {
                        for (V tmp10 : wb::live(enumerate(owner.at("board")))) {
                            k = tmp10.at(0);
                            v = tmp10.at(1);
                            if (!same(v, u)) {
                                Game_transform_unit(g, owner, k, 90051110);
                            }
                        }
                    }
                }
            }
        }
        if ((i == 10564120)) {
            if ((!(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
                (p.at("crests")).append((i + V(2)));
            }
            late_events_refresh_hand(g, p);
        }
        if ((i == 10572110)) {
            Game_to_hand(g, p, 90073120);
        }
        if ((i == 10643310)) {
            expansion_events_all_hit(q.at("board"), mechanics_cost(i), u);
        }
        if ((i == 90044330)) {
            deal_damage(q, 1, u);
            Player_heal(p, 1);
        }
        if ((i == 10673310)) {
            allies = ([&]() {
                V tmp13 = seq();
                {
                    for (V v : wb::live(p.at("board"))) {
                        if (((CARDS.at(v.at("id")).at("cost") >= 5) && (!v.at("evo")))) {
                            tmp13.append(v);
                        }
                    }
                }
                return tmp13;
            }());
            if (allies) {
                mechanics_evolve(rng.choice(allies));
            }
            expansion_events_hit(g, q.at("board"), 6, u);
        }
        if ((i == 10714110)) {
            if (target) {
                assign(target, "hp", target.at("hp") - u.at("atk"));
            }
            assign(p, "combo", p.at("combo") + V(1));
        }
        if ((i == 10714120)) {
            {
                for (V tmp16 : wb::live(range(V(2)))) {
                    unused = tmp16;
                    Game_to_hand(g, p, 90011310);
                }
            }
        }
        if (((i == 10724110) && (p.at("rally") >= 20))) {
            mechanics_grant(p, (i + V(2)), 1);
            mechanics_evolve(u);
        }
        if (((i == 10734110) && expansion_events_earth(g, p, 1))) {
            mechanics_grant(p, (i + V(2)), 1);
        }
        if ((i == 10753110)) {
            Game_summon(g, p, 90051140);
            Game_summon(g, p, 90051110);
        }
        if ((i == 10844110)) {
            n = (p.at("drakes") - V(1));
            assign(u, "atk", u.at("atk") + n);
            assign(u, "hp", u.at("hp") + n);
            if ((n >= 2)) {
                mechanics_evolve(u);
            }
        }
        if (((i == 10853110) && target)) {
            assign(target, "hp", target.at("hp") - V(3));
        }
        if (((i == 10854120) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 20))) {
            assign(p, "spent_shadows", p.at("spent_shadows") + V(20));
            {
                for (V tmp20 : wb::live(enumerate(p.at("hand")))) {
                    k = tmp20.at(0);
                    c = tmp20.at(1);
                    if ((CARDS.at(c).at("class") == "ナイトメア")) {
                        p.at("hand").put(k, mechanics_modified(c, "discount", 2));
                    }
                }
            }
        }
        if ((i == 10901110)) {
            if (target) {
                deal_damage(target, 6, u);
            }
            expansion_events_hit(g, ([&]() {
                                     V tmp21 = seq();
                                     {
                                         for (V v : wb::live(q.at("board"))) {
                                             if (!same(v, target)) {
                                                 tmp21.append(v);
                                             }
                                         }
                                     }
                                     return tmp21;
                                 }()),
                                 2, u);
        }
        if ((i == 10901310)) {
            if (p.at("destroyed_followers")) {
                value = maximum(([&]() {
                    V tmp24 = seq();
                    {
                        for (V c : wb::live(p.at("destroyed_followers"))) {
                            tmp24.append(CARDS.at(c).at("cost"));
                        }
                    }
                    return tmp24;
                }()));
                c = rng.choice(([&]() {
                    V tmp27 = seq();
                    {
                        for (V c : wb::live(p.at("destroyed_followers"))) {
                            if ((CARDS.at(c).at("cost") == value)) {
                                tmp27.append(c);
                            }
                        }
                    }
                    return tmp27;
                }()));
                (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), c);
            }
            Game_draw(g, p);
        }
        if ((i == 10903110)) {
            Game_to_hand(g, p, 10901110);
            {
                for (V tmp33 :
                     wb::live(rng.sample(q.at("board"), std::min<V>({2, V(length(q.at("board")))})))) {
                    v = tmp33;
                    deal_damage(v, sum(([&]() {
                                    V tmp30 = seq();
                                    {
                                        for (V c : wb::live(p.at("hand"))) {
                                            tmp30.append((CARDS.at(c).at("class") == "ニュートラル"));
                                        }
                                    }
                                    return tmp30;
                                }())),
                                u);
                }
            }
        }
        if (((i == 10904110) && target)) {
            deal_damage(target, 9, u);
        }
        if (((i == 10913110) && (p.at("combo") >= 3))) {
            mechanics_draws(g, p, 2);
        }
        if ((i == 10913310)) {
            if (target) {
                Unit_destroy(target);
            }
            Game_draw(g, p);
        }
        if (((i == 10914120) && target)) {
            deal_damage(target, 4, u);
        }
        if ((i == 10922310)) {
            if (target) {
                deal_damage(target, 5, u);
            }
            if ((mechanics_cost(i) == 3)) {
                Game_to_hand(g, p, mechanics_modified(integer(i), "discount", 2));
            }
        }
        if ((i == 10931120)) {
            if (target) {
                deal_damage(target, 7, u);
            }
            deal_damage(q, 4, u);
        }
        if ((i == 10932110)) {
            {
                for (V tmp35 : wb::live(range(((paid == 8) ? V(3) : V(2))))) {
                    unused = tmp35;
                    ally = Game_summon(g, p, 10931110);
                    if ((ally && (paid == 8))) {
                        assign(ally, "granted_ward", true);
                    }
                }
            }
        }
        if ((i == 10942120)) {
            Player_heal(p, 3);
            assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(3)))}));
        }
        if ((i == 10954110)) {
            {
                for (V tmp37 : wb::live(range(V(3)))) {
                    unused = tmp37;
                    extra_cards_reanimate(g, p, 2);
                }
            }
            expansion_events_all_hit(q.at("board"), 2, u);
        }
    }
    if ((seq({"play", "super"})).has(kind)) {
        if ((i == 10604110)) {
            repeat = V(true);
            while ((repeat && (std::min<V>({V(p.at("hp")), V(q.at("hp"))}) > 0))) {
                repeat = V(false);
                {
                    for (V tmp42 : wb::live(sorted(rng.sample(range(V(4)), 2)))) {
                        m = tmp42;
                        if ((m == 0)) {
                            live = ([&]() {
                                V tmp39 = seq();
                                {
                                    for (V v : wb::live(q.at("board"))) {
                                        if ((v.at("hp") > 0)) {
                                            tmp39.append(v);
                                        }
                                    }
                                }
                                return tmp39;
                            }());
                            if (live) {
                                Unit_destroy(rng.choice(live));
                            }
                        } else if ((m == 1)) {
                            deal_damage(q, 2, u);
                        } else if ((m == 2)) {
                            assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(2)))}));
                        } else {
                            assign(u, "atk", u.at("atk") + V(4));
                            assign(u, "hp", u.at("hp") + V(4));
                            repeat = V(true);
                        }
                    }
                }
            }
        }
        if ((i == 11014120)) {
            {
                for (V tmp44 : wb::live(range(V(2)))) {
                    unused = tmp44;
                    if (!same(g.at("winner"), V())) {
                        break;
                    }
                    c = (p.at("deck") ? V(p.at("deck").at((-V(1)))) : V());
                    n = length(p.at("hand"));
                    Game_draw(g, p);
                    if (((length(p.at("hand")) > n) && !same(c, V()) &&
                         (CARDS.at(c).at("class") == "エルフ") &&
                         (CARDS.at(c).at("type") == "フォロワー") &&
                         (length((p.at("board") + p.at("amulets"))) < 5))) {
                        Game_summon(g, p, (p.at("hand")).pop(n));
                    }
                }
            }
        }
    }
    if ((kind == "evo")) {
        if ((i == 10553110)) {
            {
                for (V tmp46 : wb::live((p.at("board") + q.at("board")))) {
                    v = tmp46;
                    if (!same(v, u)) {
                        deal_damage(v, 1, u);
                    }
                }
            }
        }
        if ((i == 10644120)) {
            {
                for (V tmp48 : wb::live(range(((u.at("evo") == 2) ? V(3) : V(1))))) {
                    unused = tmp48;
                    Game_to_hand(g, p, 90044330);
                }
            }
        }
        if ((i == 10714110)) {
            mechanics_grant(p, (i + V(2)), 3);
        }
        if ((i == 10903110)) {
            assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(1)))}));
        }
        if ((i == 10974110)) {
            chosen_effects_draw_type(g, p, true);
            if (((length(p.at("deck")) == length(as_set(p.at("deck")))) &&
                 !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
                (p.at("crests")).append((i + V(2)));
            }
        }
        if (((i == 11054120) && !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
    }
    if ((kind == "super")) {
        if ((i == 10574120)) {
            pool = as_list(as_set(([&]() {
                V tmp50 = seq();
                {
                    for (V c : wb::live(p.at("deck"))) {
                        if (((CARDS.at(c).at("type") == "スペル") && (mechanics_cost(c) == 1))) {
                            tmp50.append(c);
                        }
                    }
                }
                return tmp50;
            }())));
            {
                for (V tmp53 : wb::live(rng.sample(pool, std::min<V>({2, V(length(pool))})))) {
                    c = tmp53;
                    Game_draw_at(g, p, (p.at("deck")).index(c));
                }
            }
        }
        if ((i == 10714120)) {
            mechanics_grant(p, (i + V(2)), 3);
        }
        if ((i == 10844120)) {
            mechanics_draws(g, p, 3);
        }
        if ((i == 10914110)) {
            assign(u, "storm", true);
        }
        if (((i == 10954110) && !(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
    }
    if ((kind == "end")) {
        if ((i == 10524110)) {
            if ((!u.at("evo"))) {
                expansion_events_all_hit(q.at("board"), 7, u);
            } else {
                {
                    for (V tmp58 : wb::live(range(V(3)))) {
                        unused = tmp58;
                        v = rng.choice((([&]() {
                                            V tmp55 = seq();
                                            {
                                                for (V v : wb::live((p.at("board") + q.at("board")))) {
                                                    if ((!same(v, u) && (v.at("hp") > 0))) {
                                                        tmp55.append(v);
                                                    }
                                                }
                                            }
                                            return tmp55;
                                        }()) +
                                        seq({p, q})));
                        if ((same(v, p) || same(v, q))) {
                            deal_damage(v, 7, u);
                        } else {
                            deal_damage(v, 7, u);
                        }
                        if ((std::min<V>({V(p.at("hp")), V(q.at("hp"))}) <= 0)) {
                            break;
                        }
                    }
                }
            }
        }
        if ((i == 10714120)) {
            expansion_events_distribute(g, q, u.at("atk"), false, u);
        }
        if ((i == 10854120)) {
            Player_heal(p, 4);
        }
    }
    if ((kind == "death")) {
        if ((i == 10844110)) {
            mechanics_grant(p, (i + V(2)), 2);
        }
        if ((i == 10704110)) {
            mechanics_grant(p, (i + V(2)), 2);
        }
        if ((i == 10914120)) {
            Game_summon(g, p, i);
        }
        if (((i == 11054120) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 2))) {
            assign(p, "spent_shadows", p.at("spent_shadows") + V(2));
            Game_draw(g, p);
        }
    }
    return {};
}

V late_events_end(V g, V p, V q) {
    V a, ally, c, card, eligible, j, k, owner, temp, v, zone;
    if ((p.at("crests")).has(11054122)) {
        assign(p, "bonus_shadows", p.at("bonus_shadows") + V(2));
    }
    if ((p.at("combo") >= 3)) {
        if ((p.at("crests")).has(10714122)) {
            Game_to_hand(g, p, 90011310);
        }
        if ((p.at("crests")).has(10714112)) {
            {
                for (V tmp3 : wb::live(enumerate(p.at("deck")))) {
                    j = tmp3.at(0);
                    c = tmp3.at(1);
                    if ((CARDS.at(c).at("type") == "フォロワー")) {
                        p.at("deck").put(j, late_events_buff_card(c, 1, 1));
                    }
                }
            }
        }
        {
            for (V tmp6 : wb::live(enumerate(p.at("hand")))) {
                k = tmp6.at(0);
                c = tmp6.at(1);
                if ((c == 10913310)) {
                    p.at("hand").put(k, mechanics_modified(c, "discount", 1));
                }
            }
        }
    }
    if ((q.at("crests")).has(10734112)) {
        ally = Game_summon(g, q, 10734110);
        if (ally) {
            mechanics_evolve(ally);
        }
    }
    if ((as_set(range(V(1), 9)) <= p.at("played_costs"))) {
        if (((p.at("deck")).has(10904110) && (length((p.at("board") + p.at("amulets"))) < 5))) {
            (p.at("deck")).remove(V(10904110));
            Game_summon(g, p, 10904110);
        }
        {
            for (V tmp7 : wb::live(as_list(p.at("amulets")))) {
                a = tmp7;
                if ((a.at("id") == 10903210)) {
                    amulets_decrease(g, p, q, a, std::max<V>({1, V(a.at("count"))}));
                }
            }
        }
    }
    if ((p.at("crests")).has(10954112)) {
        eligible = ([&]() {
            V tmp9 = seq();
            {
                for (V v : wb::live((p.at("board") + p.at("amulets")))) {
                    if ((((CARDS.at(v.at("id")).at("abilities")).has("【ラストワード】") &&
                          v.get(V("last_words"), true)) ||
                         v.get(V("revivals"), 0))) {
                        tmp9.append(v);
                    }
                }
            }
            return tmp9;
        }());
        if (eligible) {
            v = rng.choice(eligible);
            if (q.at("board")) {
                Unit_destroy(rng.choice(q.at("board")));
            }
            if ((p.at("amulets")).has(v)) {
                amulets_decrease(g, p, q, v, std::max<V>({1, V(v.at("count"))}));
            } else {
                Unit_destroy(v);
            }
        }
    }
    {
        for (V tmp12 : wb::live(as_list(p.at("board")))) {
            v = tmp12;
            if (v.get(V("vanish_at_end"), false)) {
                Game_banish(g, p, v);
            }
        }
    }

    {
        for (V tmp19 : wb::live(seq({p, q}))) {
            owner = tmp19;
            {
                for (V tmp17 : wb::live(seq({owner.at("hand"), owner.at("deck")}))) {
                    zone = tmp17;
                    {
                        for (V tmp16 : wb::live(enumerate(zone))) {
                            k = tmp16.at(0);
                            c = tmp16.at(1);
                            temp = c.get(V("temporary"), 0);
                            if (temp) {
                                card = mechanics_modified(c, "discount", (-temp));
                                assign(card, "temporary", 0);
                                zone.put(k, card);
                            }
                        }
                    }
                }
            }
        }
    }
    return {};
}
