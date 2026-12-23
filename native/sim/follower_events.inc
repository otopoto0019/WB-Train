V follower_events_entry(V g, V p, V u) {
    V ally;
    if ((u.at("id") == 90071130)) {
        Game_draw(g, p);
    }
    {
        for (V tmp1 : wb::live(as_list(p.at("board")))) {
            ally = tmp1;
            if (((ally.at("id") == 10632110) && (u.at("id") == 10631110))) {
                Player_heal(p, 1);
            }
            if (((ally.at("id") == 10541120) && (CARDS.at(u.at("id")).at("traits")).has("海洋"))) {
                Player_heal(p, 2);
            }
            if (((ally.at("id") == 10852110) && (u.at("id") == 90051120))) {
                assign(u, "rush", true);
            }
        }
    }
    return {};
}

V follower_events_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V a, ally, c, crest, damage, enemy, evidence, ghost, k, live, own, owner, strongest, summons, token,
        unit, v, unused, amount_count, victim;
    if (((kind == "end") && (i == 10642120))) {
        mechanics_evolve(u);
    }
    if (((kind == "end") && (i == 10962110))) {
        Player_heal(p, 1);
    }
    if (((kind == "attack") && (i == 10631110) && (p.at("crests")).has(10634112))) {
        assign(u, "atk", u.at("atk") + V(1));
    }
    if (((kind == "attack") && (i == 11061120))) {
        assign(u, "atk", u.at("atk") + V(2));
        assign(u, "hp", u.at("hp") + V(2));
        assign(u, "barrier", true);
    }
    if ((seq({"play", "evo"})).has(kind)) {
        if (((i == 10912120) && q.at("hand"))) {
            Game_to_hand(g, p, rng.choice(q.at("hand")));
        }
        if ((i == 10772110)) {
            Game_to_hand(g, p, 90071140);
        }
        if ((i == 10971120)) {
            Game_summon(g, p, 90071130);
        }
        if ((i == 11011120)) {
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_summon(g, p, i);
                }
            }
        }
        if ((i == 10852120)) {
            deal_damage(p, 1, u);
            deal_damage(q, 1, u);
            {
                for (V tmp3 : wb::live(q.at("board"))) {
                    enemy = tmp3;
                    deal_damage(enemy, 1, u);
                }
            }
        }
    }
    if ((kind == "play")) {
        if ((i == 10822310)) {
            if (q.at("board")) {
                strongest = maximum(([&]() {
                    V tmp5 = seq();
                    {
                        for (V v : wb::live(q.at("board"))) {
                            tmp5.append(v.at("atk"));
                        }
                    }
                    return tmp5;
                }()));
                victim = rng.choice(([&]() {
                    V tmp8 = seq();
                    {
                        for (V v : wb::live(q.at("board"))) {
                            if ((v.at("atk") == strongest)) {
                                tmp8.append(v);
                            }
                        }
                    }
                    return tmp8;
                }()));
                assign(victim, "hp", victim.at("hp") - V(10));
                assign(victim, "atk", std::max<V>({0, V((victim.at("atk") - V(10)))}));
            }
            if ((paid == 6)) {
                {
                    for (V tmp11 : wb::live(range(V(3)))) {
                        unused = tmp11;
                        Game_summon(g, p, 90022110);
                    }
                }
            }
        }
        if (((i == 10964110) && target)) {
            Unit_destroy(target);
        }
        if ((i == 10912110)) {
            Game_to_hand(
                g, p,
                ((p.at("combo") >= 3) ? V(mechanics_modified(V(90011110), "bane", 1)) : V(90011110)));
        }
        if ((i == 11071310)) {
            Game_to_hand(g, p,
                         mechanics_modified(V(90071120), rng.choice(seq({"bane", "granted_ward"})), 1));
        }
        if ((i == 10722310)) {
            {
                for (V tmp13 : wb::live(range(((p.at("rally") >= 10) ? V(2) : V(1))))) {
                    unused = tmp13;
                    Game_to_hand(g, p, mechanics_modified(V(90021120), "rush", 1));
                }
            }
        }
        if ((i == 10772310)) {
            {
                for (V tmp15 : wb::live(p.at("board"))) {
                    ally = tmp15;
                    assign(ally, "atk", ally.at("atk") + V(1));
                }
            }
            if ((p.at("turn") >= (V(7) - g.at("active")))) {
                {
                    for (V tmp19 : wb::live(enumerate(p.at("hand")))) {
                        k = tmp19.at(0);
                        c = tmp19.at(1);
                        if ((CARDS.at(c).at("type") == "フォロワー")) {
                            p.at("hand").put(k, mechanics_modified(c, "attack_bonus", 1));
                        }
                    }
                }
            }
        }
        if ((i == 10932310)) {
            ally = Game_summon(g, p, 10931110);
            if (ally) {
                assign(ally, "atk", ally.at("atk") + V(1));
            }
            Game_to_hand(g, p, mechanics_modified(V(10931110), "attack_bonus", 1));
        }
        if ((i == 10802310)) {
            if (q.at("hand")) {
                Game_to_hand(g, p, mechanics_modified(rng.choice(q.at("hand")), "discount", 1));
            }
            Game_draw(g, p);
        }
        if (((i == 10674120) && any(([&]() {
                 V tmp20 = seq();
                 {
                     for (V v : wb::live(p.at("board"))) {
                         tmp20.append((CARDS.at(v.at("id")).at("cost") >= 5));
                     }
                 }
                 return tmp20;
             }())))) {
            Game_to_hand(g, p, 90074320);
        }
        if ((i == 10711110)) {
            Game_summon(g, p, i, u);
        }
        if (((i == 10551110) && (paid == 6))) {
            assign(u, "hp", u.at("hp") + V(6));
            V tmp23 = V(true);
            assign(u, "bane", tmp23);
            assign(u, "barrier", tmp23);
        }
        if ((i == 11021310)) {
            {
                for (V tmp24 : wb::live(range(V(2)))) {
                    unused = tmp24;
                    ally = Game_summon(g, p, 90021120);
                    if (ally) {
                        mechanics_evolve(ally);
                        assign(ally, "barrier", true);
                    }
                }
            }
        }
        if ((i == 10813110)) {
            Game_summon(g, p, 10812120);
            {
                for (V tmp26 : wb::live(p.at("board"))) {
                    ally = tmp26;
                    assign(ally, "barrier", true);
                }
            }
        }
        if ((i == 10634110)) {
            {
                for (V tmp28 : wb::live(range(V(2)))) {
                    unused = tmp28;
                    Game_summon(g, p, 10631110);
                }
            }
        }
        if ((i == 10744110)) {
            {
                for (V tmp30 : wb::live(q.at("board"))) {
                    enemy = tmp30;
                    deal_damage(enemy, 9, u);
                }
            }
        }
        if (((i == 11004110) && target)) {
            deal_damage(target, 9, u);
        }
        if ((i == 10962110)) {
            assign(u, "hidden", true);
        }
        if ((i == 10532110)) {
            mechanics_grant(p, 10532112, 2);
        }
        if ((i == 10613110)) {
            Game_summon(g, p, 90011120);
        }
        if ((seq({10612310, 90054330, 10731310})).has(i)) {
            mechanics_draws(g, p, 2);
        }
        if ((i == 10731310)) {
            amulets_add_stack(g, p, "土", 1);
        }
        if (((i == 10654120) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 4))) {
            assign(p, "spent_shadows", p.at("spent_shadows") + V(4));
            mechanics_evolve(u);
        }
        if (((i == 10561120) && (paid == 4))) {
            Game_draw(g, p);
            assign(u, "bane", true);
        }
        if ((i == 10571120)) {
            k = first(([&]() {
                          V tmp32 = seq();
                          {
                              for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                  if ((CARDS.at(p.at("deck").at(k)).at("type") == "スペル")) {
                                      tmp32.append(k);
                                  }
                              }
                          }
                          return tmp32;
                      }()),
                      V());
            if (!same(k, V())) {
                Game_draw_at(g, p, k);
            }
        }
        summons = dict({{10633110, seq({10631110, 10631110})},
                        {10632110, seq({10631110, 10631110})},
                        {10631120, seq({10002120})},
                        {10541120, seq({90041130})},
                        {10941310, seq({90041110})},
                        {10663110, seq({i})},
                        {10552110, seq({90051130, 90051110})},
                        {10571110, seq({90071120, 90071110})},
                        {10852110, (seq({90051120}) * V(3))},
                        {11062120, seq({90061110})},
                        {10922120, (seq({90021120}) * V(2))}});
        {
            for (V tmp35 : wb::live((summons).get(i, seq({})))) {
                token = tmp35;
                ally = Game_summon(g, p, token);
                if ((ally && (i == 10571110) && (paid == 7))) {
                    assign(ally, "storm", true);
                }
                if ((ally && (i == 10922120) && (paid == 7))) {
                    assign(ally, "atk", ally.at("atk") + V(3));
                    assign(ally, "rush", true);
                }
            }
        }
        if (((i == 10922120) && (paid == 7))) {
            assign(u, "atk", u.at("atk") + V(3));
            assign(u, "rush", true);
        }
        if (((i == 10941310) && (paid == 3) && q.at("board"))) {
            deal_damage(rng.choice(q.at("board")), 3, u);
        }
        if (((seq({10873110, 10973110, 10861130, 10814110})).has(i) && target)) {
            Unit_destroy(target);
        }
        if (((i == 10561110) && target)) {
            deal_damage(target, 2, u);
        }
        if ((i == 10873110)) {
            Game_summon(g, p, 90071160);
        }
        if (((i == 10973110) && (length(as_set(p.at("deck"))) == length(p.at("deck"))))) {
            assign(u, "storm", true);
        }
        if ((i == 10814110)) {
            {
                for (V tmp37 : wb::live(p.at("board"))) {
                    ally = tmp37;
                    if (!same(ally, u)) {
                        assign(ally, "atk", ally.at("atk") + V(1));
                        assign(ally, "hp", ally.at("hp") + V(1));
                    }
                }
            }
        }
        if (((i == 10622110) && (paid == 4))) {
            assign(u, "atk", u.at("atk") + V(2));
            assign(u, "hp", u.at("hp") + V(2));
        }
        if ((i == 10573110)) {
            assign(p, "pp",
                   std::min<V>({V(p.at("maxpp")), V(((p.at("pp") + length(p.at("board"))) - V(1)))}));
        }
        if ((i == 10932120)) {
            amount_count = length(p.at("hand"));
            (p.at("deck")).extend(p.at("hand"));
            (p.at("hand")).clear();
            rng.shuffle(p.at("deck"));
            mechanics_draws(g, p, amount_count);
        }
        if ((i == 11031110)) {
            amulets_place(g, p, 90001210);
        }
        if ((i == 11053310)) {
            evidence = ([&]() {
                V tmp39 = seq();
                {
                    for (V a : wb::live(p.at("amulets"))) {
                        if (((STACK).get(a.at("id")) == "証拠")) {
                            tmp39.append(a);
                        }
                    }
                }
                return tmp39;
            }());
            damage = sum(([&]() {
                V tmp42 = seq();
                {
                    for (V a : wb::live(evidence)) {
                        tmp42.append(a.at("count"));
                    }
                }
                return tmp42;
            }()));
            {
                for (V tmp45 : wb::live(q.at("board"))) {
                    enemy = tmp45;
                    deal_damage(enemy, damage, u);
                }
            }
            {
                for (V tmp47 : wb::live(evidence)) {
                    a = tmp47;
                    amulets_vanish(p, a);
                }
            }
        }
        if ((i == 10952310)) {
            {
                for (V tmp52 : wb::live(range(((paid == 4) ? V(2) : V(1))))) {
                    unused = tmp52;
                    live = ([&]() {
                        V tmp49 = seq();
                        {
                            for (V enemy : wb::live(q.at("board"))) {
                                if ((enemy.at("hp") > 0)) {
                                    tmp49.append(enemy);
                                }
                            }
                        }
                        return tmp49;
                    }());
                    if (live) {
                        deal_damage(rng.choice(live), 3, u);
                    }
                    deal_damage(p, 1, u);
                    deal_damage(q, 1, u);
                    if ((std::min<V>({V(p.at("hp")), V(q.at("hp"))}) <= 0)) {
                        break;
                    }
                }
            }
        }
    } else if ((kind == "evo")) {
        if (((i == 10532110) && (p.at("crests")).has(10532112))) {
            (p.at("crests")).remove(V(10532112));
            (p.at("counts")).pop(V(10532112), V());
            {
                for (V tmp57 : wb::live((p.at("board") + q.at("board")))) {
                    unit = tmp57;
                    if ((!((unit.at("evo") == 2) && any(([&]() {
                               V tmp54 = seq();
                               {
                                   for (V own : wb::live(p.at("board"))) {
                                       tmp54.append(same(unit, own));
                                   }
                               }
                               return tmp54;
                           }()))))) {
                        deal_damage(unit, 3);
                    }
                }
            }
            Game_deaths(g, p, q);
        }
        if (((i == 10964110) && !(p.at("crests")).has(10964112) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append(V(10964112));
        }
        if ((i == 10552110)) {
            Game_summon(g, p, 90051140);
        }
        if ((i == 10052120)) {
            {
                for (V tmp59 : wb::live(range(V(2)))) {
                    unused = tmp59;
                    ghost = Game_summon(g, p, 90051130);
                    if ((ghost && (u.at("evo") == 2))) {
                        assign(ghost, "drain", true);
                    }
                }
            }
        }
        if ((i == 10633110)) {
            {
                for (V tmp61 : wb::live(p.at("board"))) {
                    ally = tmp61;
                    if ((ally.at("id") == 10631110)) {
                        assign(ally, "atk", ally.at("atk") + V(1));
                    }
                }
            }
        }
        if ((i == 11062120)) {
            {
                for (V tmp63 : wb::live(p.at("board"))) {
                    ally = tmp63;
                    if (!same(ally, u)) {
                        assign(ally, "atk", ally.at("atk") + V(1));
                        assign(ally, "hp", ally.at("hp") + V(1));
                    }
                }
            }
        }
    } else if ((kind == "super")) {
        if (((i == 10732110) && any(([&]() {
                 V tmp65 = seq();
                 {
                     for (V a : wb::live(p.at("amulets"))) {
                         tmp65.append((((STACK).get(a.at("id")) == "土") && (a.at("count") >= 2)));
                     }
                 }
                 return tmp65;
             }())))) {
            amulets_add_stack(g, p, "土", (-V(2)));
            {
                for (V tmp68 : wb::live(range(V(2)))) {
                    unused = tmp68;
                    Game_summon(g, p, i);
                }
            }
        }
        crest = (dict({{10634110, 10634112}, {10744110, 10744112}, {11004110, 11004112}})).get(i);
        owner = ((i == 10744110) ? V(q) : V(p));
        if ((crest && !(owner.at("crests")).has(crest) && (length(owner.at("crests")) < 5))) {
            (owner.at("crests")).append(crest);
        }
        if ((i == 10022120)) {
            {
                for (V tmp70 : wb::live(reversed(range(length(p.at("deck")))))) {
                    k = tmp70;
                    if ((p.at("deck").at(k) == i)) {
                        p.at("deck").put(k, mechanics_modified(p.at("deck").at(k), "storm", 1));
                        Game_draw_at(g, p, k);
                    }
                }
            }
        }
    }
    if (((kind == "super") && (i == 10631120))) {
        {
            for (V tmp72 : wb::live(p.at("board"))) {
                ally = tmp72;
                if (!same(ally, u)) {
                    assign(ally, "rush", true);
                }
            }
        }
    } else if ((kind == "death")) {
        if ((i == 10732110)) {
            amulets_add_stack(g, p, "土", 2);
        }
        if ((i == 10573110)) {
            mechanics_draws(g, p, 2);
        }
        if ((i == 10751120)) {
            Game_summon(g, p, 90051110);
        }
        if (((i == 10951120) && u.at("last_words"))) {
            ally = Game_summon(g, p, i);
            if (ally) {
                assign(ally, "atk", ally.at("atk") + V(1));
                assign(ally, "rush", true);
                assign(ally, "last_words", false);
            }
        }
    }
    return {};
}
