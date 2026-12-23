V card_modes_selections(V i, V p) {
    V both, m, v, amount_count;
    both = (((i == 10623310) && (p.at("pp") >= 3)) || ((i == 10633310) && (p.at("pp") >= 6)) ||
            ((i == 10771310) && (length(p.at("artifacts")) >= 3)) ||
            ((i == 10823310) && (length((p.at("board") + p.at("amulets"))) >= 2)) ||
            ((i == 10912310) && (p.at("combo") >= 2)) ||
            ((i == 10962310) && any(([&]() {
                 V tmp1 = seq();
                 {
                     for (V v : wb::live((p.at("board") + p.at("amulets")))) {
                         tmp1.append((CARDS.at(v.at("id")).at("cost") >= 6));
                     }
                 }
                 return tmp1;
             }()))));
    if (both) {
        return seq({seq({0, 1})});
    }
    if ((seq({10852310, 11043310})).has(i)) {
        return as_list(combinations(range(V(4)), 2));
    }
    amount_count = ((seq({10514120, 10803310, 10804110, 10864120})).has(i) ? V(3) : V(2));
    return ([&]() {
        V tmp4 = seq();
        {
            for (V m : wb::live(range(amount_count))) {
                tmp4.append(seq({m}));
            }
        }
        return tmp4;
    }());
    return {};
}

V card_modes_apply(V g, V p, V q, V i, V u, V modes, V evolution = V(false)) {
    V a, allies, ally, k, m, owner, v, unused;
    if ((i == 10504110)) {
        {
            for (V tmp1 : wb::live(reversed(range(length(p.at("hand")))))) {
                k = tmp1;
                Game_discard(g, p, k);
            }
        }
    }
    if ((i == 10723110)) {
        {
            for (V tmp3 : wb::live(range(V(3)))) {
                unused = tmp3;
                Game_summon(g, p, 90021110);
            }
        }
    }
    if ((i == 10743110)) {
        expansion_events_strongest(g, q);
    }
    if (((i == 10733110) && (!expansion_events_earth(g, p, 1)))) {
        return V();
    }
    if ((i == 10864120)) {
        deal_damage(u, 3, u);
    }
    {
        for (V tmp32 : wb::live(modes)) {
            m = tmp32;
            if ((i == 10031110)) {
                if ((m == 0)) {
                    mechanics_boost(p, 2);
                } else if (expansion_events_earth(g, p, 1)) {
                    assign(u, "atk", u.at("atk") + V(2));
                    assign(u, "hp", u.at("hp") + V(2));
                    assign(u, "granted_ward", true);
                }
            } else if ((i == 10504110)) {
                if ((m == 0)) {
                    mechanics_draws(g, p, 8);
                } else {
                    {
                        for (V tmp5 : wb::live(range(V(2)))) {
                            unused = tmp5;
                            if (!same(g.at("winner"), V())) {
                                break;
                            }
                            if (p.at("deck")) {
                                p.at("deck").put((-V(1)), mechanics_modified(p.at("deck").at((-V(1))),
                                                                             "discount", 8));
                            }
                            Game_draw(g, p);
                        }
                    }
                }
            } else if ((i == 10514120)) {
                if ((m == 0)) {
                    {
                        for (V tmp7 : wb::live(range(V(2)))) {
                            unused = tmp7;
                            Game_to_hand(g, p, 90011110);
                        }
                    }
                } else if ((m == 1)) {
                    assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(2)))}));
                } else {
                    expansion_events_distribute(g, q, 3, false, u);
                }
            } else if ((i == 10564110)) {
                if ((m == 0)) {
                    mechanics_evolve(u);
                } else {
                    allies = ([&]() {
                        V tmp9 = seq();
                        {
                            for (V v : wb::live(p.at("board"))) {
                                if ((!same(v, u) && (!v.at("evo")) &&
                                     (v.at("granted_ward") ||
                                      ((!v.at("lost_ward")) &&
                                       ((CARDS.at(v.at("id")).at("abilities")).splitlines())
                                           .has("【守護】"))))) {
                                    tmp9.append(v);
                                }
                            }
                        }
                        return tmp9;
                    }());
                    if (allies) {
                        v = rng.choice(allies);
                        mechanics_evolve(v);
                        assign(v, "atk", v.at("atk") + V(1));
                        assign(v, "hp", v.at("hp") + V(1));
                    }
                }
            } else if ((i == 10613310)) {
                if ((m == 0)) {
                    expansion_events_strongest(g, q);
                } else {
                    Game_summon(g, p, 90011120);
                }
            } else if ((i == 10623310)) {
                if ((m == 0)) {
                    Game_draw(g, p);
                } else {
                    expansion_events_hit(g, q.at("board"), 3, u);
                }
            } else if ((i == 10633310)) {
                {
                    for (V tmp12 : wb::live(range((m + V(1))))) {
                        unused = tmp12;
                        ally = Game_summon(g, p, 10631110);
                        if (ally) {
                            assign(ally, "atk", ally.at("atk") + V(1));
                            assign(ally, "storm", (m == 0));
                        }
                    }
                }
            } else if ((i == 10723110)) {
                {
                    for (V tmp14 : wb::live(p.at("board"))) {
                        v = tmp14;
                        if (same(v, u)) {
                            continue;
                        }
                        if ((m == 0)) {
                            assign(v, "atk", v.at("atk") + V(1));
                            assign(v, "rush", true);
                        } else {
                            assign(v, "hp", v.at("hp") + V(1));
                            assign(v, "granted_ward", true);
                        }
                    }
                }
            } else if ((i == 10733110)) {
                if ((m == 0)) {
                    expansion_events_all_hit(q.at("board"), 3, u);
                } else {
                    mechanics_draws(g, p, 2);
                }
            } else if ((i == 10743110)) {
                if ((m == 0)) {
                    mechanics_evolve(u);
                } else {
                    assign(u, "hidden", true);
                }
            } else if ((i == 10771310)) {
                Game_to_hand(g, p, seq({90071130, 90071140}).at(m));
            } else if ((i == 10803310)) {
                if ((m == 0)) {
                    expansion_events_hit(g, q.at("board"), 3, u);
                } else if ((m == 1)) {
                    extra_cards_reanimate(g, p, 2);
                } else {
                    {
                        for (V tmp16 : wb::live(p.at("board"))) {
                            v = tmp16;
                            assign(v, "atk", v.at("atk") + V(1));
                        }
                    }
                }
            } else if ((i == 10804110)) {
                {
                    for (V tmp22 : wb::live(seq({p, q}))) {
                        owner = tmp22;
                        if ((m == 0)) {
                            {
                                for (V tmp18 : wb::live(as_list(owner.at("board")))) {
                                    v = tmp18;
                                    if (!same(v, u)) {
                                        Game_banish(g, owner, v);
                                    }
                                }
                            }
                        } else if ((m == 1)) {
                            {
                                for (V tmp20 : wb::live(as_list(owner.at("amulets")))) {
                                    a = tmp20;
                                    amulets_vanish(owner, a);
                                }
                            }
                        } else {
                            (owner.at("crests")).clear();
                            (owner.at("counts")).clear();
                        }
                    }
                }
            } else if ((seq({10823310, 10962310})).has(i)) {
                if ((m == 0)) {
                    expansion_events_hit(g, q.at("board"), ((i == 10823310) ? V(4) : V(3)), u);
                } else {
                    Player_heal(p, 2);
                }
            } else if ((i == 10852310)) {
                if ((m == 0)) {
                    deal_damage(q, 1, u);
                } else if ((m == 1)) {
                    Player_heal(p, 2);
                } else if ((m == 2)) {
                    expansion_events_hit(g, q.at("board"), 3, u);
                } else {
                    assign(p, "bonus_shadows", p.at("bonus_shadows") + V(4));
                }
            } else if ((i == 10854110)) {
                if (evolution) {
                    if ((m == 0)) {
                        mechanics_draws(g, p, 2);
                    } else {
                        assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(2)))}));
                    }
                } else if ((m == 0)) {
                    deal_damage(q, 4, u);
                    Player_heal(p, 4);
                } else {
                    expansion_events_all_hit(q.at("board"), 5, u);
                    assign(p, "ep", std::min<V>({2, V((p.at("ep") + V(1)))}));
                }
            } else if ((i == 10864120)) {
                if ((m == 0)) {
                    expansion_events_all_hit(q.at("board"), 3, u);
                } else if ((m == 1)) {
                    deal_damage(q, 3, u);
                } else {
                    Player_heal(p, 3);
                }
            } else if ((i == 10912310)) {
                if ((m == 0)) {
                    expansion_events_hit(g, q.at("board"), 4, u);
                } else {
                    Game_to_hand(g, p, 90011310);
                    Game_to_hand(g, p, 90011110);
                }
            } else if ((i == 10944120)) {
                if ((m == 0)) {
                    Game_draw(g, p);
                    Player_heal(p, 3);
                } else {
                    {
                        for (V tmp24 : wb::live(q.at("board"))) {
                            v = tmp24;
                            assign(v, "hp", v.at("hp") - V(4));
                        }
                    }
                }
            } else if ((i == 10954120)) {
                if ((m == 0)) {
                    assign(u, "storm", true);
                    deal_damage(p, 2, u);
                } else {
                    assign(u, "granted_ward", true);
                    expansion_events_all_hit(q.at("board"), 8, u);
                }
            } else if ((i == 10971310)) {
                if ((m == 0)) {
                    expansion_events_all_hit(q.at("board"), 5, u);
                } else {
                    {
                        for (V tmp26 : wb::live(range(V(2)))) {
                            unused = tmp26;
                            Game_summon(g, p, 90071150);
                        }
                    }
                }
            } else if ((i == 11031120)) {
                if ((m == 0)) {
                    if (expansion_events_earth(g, p, 1)) {
                        expansion_events_hit(g, q.at("board"), 2, u);
                    }
                } else {
                    amulets_add_stack(g, p, "土", 2);
                }
            } else if ((i == 11043310)) {
                if ((m == 0)) {
                    Game_summon(g, p, 11012110);
                } else if ((m == 1)) {
                    {
                        for (V tmp28 : wb::live(p.at("board").slice(0, 2))) {
                            v = tmp28;
                            assign(v, "atk", v.at("atk") + V(1));
                        }
                    }
                } else if ((m == 2)) {
                    {
                        for (V tmp30 : wb::live(range(V(3)))) {
                            unused = tmp30;
                            Game_to_hand(g, p, 90001210);
                        }
                    }
                } else {
                    expansion_events_hit(g, q.at("board"), 4, u);
                }
            } else if ((i == 11063310)) {
                if ((m == 0)) {
                    expansion_events_hit(g, q.at("board"), 4, u);
                    mechanics_grant(p, 11063312, 2);
                } else {
                    Game_summon(g, p, 90061140);
                }
            }
            if ((!same(g.at("winner"), V()) || (std::min<V>({V(p.at("hp")), V(q.at("hp"))}) <= 0))) {
                break;
            }
        }
    }
    Game_deaths(g, p, q);
    return {};
}
