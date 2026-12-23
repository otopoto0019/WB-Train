V rotation_more_entry(V p, V u) {
    V others, v;
    if ((u.at("id") == 10931110)) {
        if ((p.at("experiments") >= 5)) {
            assign(u, "atk", u.at("atk") + V(3));
            assign(u, "hp", u.at("hp") + V(3));
        }
        assign(p, "experiments", p.at("experiments") + V(1));
    }
    if ((u.at("id") == 11012110)) {
        others = ([&]() {
            V tmp1 = seq();
            {
                for (V v : wb::live((p.at("board") + p.at("amulets")))) {
                    if (!same(v, u)) {
                        tmp1.append(v);
                    }
                }
            }
            return tmp1;
        }());
        if ((sum(([&]() {
                 V tmp4 = seq();
                 {
                     for (V v : wb::live(others)) {
                         tmp4.append((CARDS.at(v.at("id")).at("cost") == 1));
                     }
                 }
                 return tmp4;
             }())) >= 2)) {
            assign(u, "atk", u.at("atk") + V(2));
            assign(u, "hp", u.at("hp") + V(1));
        }
    }
    return {};
}

V rotation_more_event(V g, V kind, V p, V q, V i, V u, V target, V paid) {
    V card, enemy, j, knight, live, other, v, unused, v_copy, zone;
    if ((kind == "play")) {
        if ((seq({10553310, 11012310, 10622310})).has(i)) {
            if ((i == 11012310)) {
                amulets_place(g, p, 90001210);
            }
            mechanics_grant(p, (i + V(2)), 2);
            if (((i == 10622310) && (paid == 3) && (p.at("counts")).has((i + V(2))))) {
                p.at("counts").put((i + V(2)), p.at("counts").at((i + V(2))) + V(2));
            }
        }
        if ((i == 11033310)) {
            Game_to_hand(g, p, 90001210);
            if ((!(p.at("crests")).has(11033312) && (length(p.at("crests")) < 5))) {
                (p.at("crests")).append(V(11033312));
                assign(p, "inquiry_step", 0);
            }
        }
        if (((i == 10641120) && (paid == 6))) {
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_summon(g, p, i);
                }
            }
        }
        if (((i == 10512110) && (p.at("combo") >= 5))) {
            other = Game_summon(g, p, i);
            if (other) {
                mechanics_evolve(other);
            }
            mechanics_evolve(u);
        }
        if ((i == 10531110)) {
            amulets_add_stack(g, p, "土", 2);
        }
        if ((seq({10542110, 10802110})).has(i)) {
            if (target) {
                deal_damage(target, ((i == 10542110) ? V(7) : V(4)), u);
            }
            if ((i == 10542110)) {
                Game_summon(g, p, 90041120);
            }
        }
        if ((i == 10921310)) {
            {
                for (V tmp3 : wb::live(range(((paid == 6) ? V(5) : V(1))))) {
                    unused = tmp3;
                    knight = Game_summon(g, p, 90021120);
                    if (knight) {
                        assign(knight, "granted_ward", true);
                    }
                }
            }
        }
        if (((i == 10652120) && (paid == 7))) {
            assign(u, "storm", true);
        }
        if ((i == 11003110)) {
            {
                for (V tmp5 : wb::live(q.at("board"))) {
                    enemy = tmp5;
                    deal_damage(enemy, 2, u);
                }
            }
            {
                for (V tmp7 : wb::live(range(V(2)))) {
                    unused = tmp7;
                    Game_to_hand(g, p, 90001210);
                }
            }
        }
        if ((i == 10741310)) {
            assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
            {
                for (V tmp12 : wb::live(seq({p.at("hand"), p.at("deck")}))) {
                    zone = tmp12;
                    {
                        for (V tmp11 : wb::live(enumerate(zone))) {
                            j = tmp11.at(0);
                            card = tmp11.at(1);
                            if ((card == i)) {
                                zone.put(j, 10742310);
                            }
                        }
                    }
                }
            }
        }
        if ((i == 10933310)) {
            Game_summon(g, p, 10931110);
            {
                for (V tmp17 : wb::live(range(V(2)))) {
                    unused = tmp17;
                    live = ([&]() {
                        V tmp14 = seq();
                        {
                            for (V v : wb::live(q.at("board"))) {
                                if ((v.at("hp") > 0)) {
                                    tmp14.append(v);
                                }
                            }
                        }
                        return tmp14;
                    }());
                    if (live) {
                        deal_damage(rng.choice(live), 7, u);
                    }
                }
            }
        }
    }
    if ((seq({"play", "evo"})).has(kind)) {
        if ((i == 10662120)) {
            Game_summon(g, p, 90061110);
        }
        if ((i == 10811120)) {
            {
                for (V tmp19 : wb::live(range(V(2)))) {
                    unused = tmp19;
                    Game_summon(g, p, 90011110);
                }
            }
        }
    }
    if (((kind == "evo") && (i == 10802110))) {
        assign(u, "storm", true);
    }
    if (((kind == "super") && (i == 10531110))) {
        {
            for (V tmp21 : wb::live(range(V(2)))) {
                unused = tmp21;
                Game_summon(g, p, 90031120);
            }
        }
    }
    if ((kind == "death")) {
        if ((i == 10641120)) {
            Player_heal(p, 1);
        }
        if ((i == 10641110)) {
            mechanics_draws(g, p, 2);
        }
        if ((i == 10722110)) {
            Game_summon(g, p, 90021110);
        }
        if (((i == 10871110) && u.at("last_words"))) {
            v_copy = Game_summon(g, p, i);
            if (v_copy) {
                assign(v_copy, "last_words", false);
            }
        }
    }
    return {};
}

V rotation_more_end_effects(V g, V p, V q) {
    V a, skeleton, unit, v;
    if (((p.at("crests")).has(10964112) && any(([&]() {
             V tmp1 = seq();
             {
                 for (V v : wb::live((p.at("board") + p.at("amulets")))) {
                     tmp1.append((CARDS.at(v.at("id")).at("cost") >= 6));
                 }
             }
             return tmp1;
         }())))) {
        assign(q, "hp", q.at("hp") - V(1));
        Player_heal(p, 1);
    }
    {
        for (V tmp14 : wb::live(as_list(p.at("amulets")))) {
            a = tmp14;
            if ((a.at("id") == 10703210)) {
                if ((a.at("stage") == 0)) {
                    if (q.at("board")) {
                        deal_damage(rng.choice(q.at("board")), 2);
                    }
                } else if ((a.at("stage") == 1)) {
                    Player_heal(p, 2);
                } else {
                    assign(q, "hp", q.at("hp") - V(2));
                    amulets_decrease(g, p, q, a, std::max<V>({1, V(a.at("count"))}));
                }
                assign(a, "stage", a.at("stage") + V(1));
            }
            if (((a.at("id") == 90064210) && (length(p.at("amulets")) >= 3))) {
                {
                    for (V tmp4 : wb::live(q.at("board"))) {
                        v = tmp4;
                        deal_damage(v, 3);
                    }
                }
                assign(q, "hp", q.at("hp") - V(3));
            }
            if ((a.at("id") == 10863210)) {
                Game_draw(g, p);
                Player_heal(p, maximum(([&]() {
                                           V tmp6 = seq();
                                           {
                                               for (V v : wb::live(p.at("board"))) {
                                                   tmp6.append(v.at("evo"));
                                               }
                                           }
                                           return tmp6;
                                       }()),
                                       0));
            }
            if ((a.at("id") == 11002210)) {
                if (q.at("board")) {
                    Game_banish(g, q, rng.choice(q.at("board")));
                }
                amulets_place(g, q, 90001210);
            }
            if ((a.at("id") == 10603210)) {
                {
                    for (V tmp12 : wb::live((p.at("board") + q.at("board")))) {
                        unit = tmp12;
                        if (!(CARDS.at(unit.at("id")).at("traits")).has("アサイラント")) {
                            if ((!((unit.at("evo") == 2) && any(([&]() {
                                       V tmp9 = seq();
                                       {
                                           for (V v : wb::live(p.at("board"))) {
                                               tmp9.append(same(unit, v));
                                           }
                                       }
                                       return tmp9;
                                   }()))))) {
                                deal_damage(unit, 2);
                            }
                        }
                    }
                }
                Game_deaths(g, p, q);
            }
        }
    }
    if (((p.at("crests")).has(10553312) && same(g.at("winner"), V()))) {
        Game_draw(g, p);
        if ((same(g.at("winner"), V()) &&
             (maximum((counter(map_values(p.at("hand"), [&](V item) { return mechanics_cost(item); })))
                          .values(),
                      0) >= 4))) {
            skeleton = Game_summon(g, p, 90051110);
            if (skeleton) {
                assign(skeleton, "granted_ward", true);
            }
        }
    }
    return {};
}

V rotation_more_after_act(V g, V p, V q) {
    if ((!(p.at("crests")).has(11033312) || !same(g.at("winner"), V()))) {
        return V();
    }
    if ((p.at("inquiry_step") == 0)) {
        if (q.at("board")) {
            deal_damage(rng.choice(q.at("board")), 3);
        }
        Game_deaths(g, p, q);
    } else if ((p.at("inquiry_step") == 1)) {
        Player_heal(p, 2);
    } else {
        assign(p, "ep", std::min<V>({2, V((p.at("ep") + V(1)))}));
        (p.at("crests")).remove(V(11033312));
    }
    assign(p, "inquiry_step", p.at("inquiry_step") + V(1));
    return {};
}
