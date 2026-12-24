V chosen_effects_domain(V i, V action) {
    if ((action == "play")) {
        return (PLAY).get(i);
    }
    if (((action == "super") && (SUPER).has(i))) {
        return SUPER.at(i);
    }
    return (EVOLVE).get(i);
}

V chosen_effects_options(V p, V q, V i, V action, V j, V selectable) {
    V a, c, k, keys, selection, v, amount_count, zone;
    zone = chosen_effects_domain(i, action);
    if (((action == "play") && (CARDS.at(i).at("type") != "スペル") &&
         (length((p.at("board") + p.at("amulets"))) >= 5))) {
        return seq({});
    }
    if (((i == 10734110) && (!any(([&]() {
             V tmp1 = seq();
             {
                 for (V a : wb::live(p.at("amulets"))) {
                     tmp1.append((((STACK).get(a.at("id")) == "土") && (a.at("count") >= 1)));
                 }
             }
             return tmp1;
         }()))))) {
        return seq({seq({action, j})});
    }
    if ((((i == 10914110) && (p.at("combo") >= 2)) ||
         ((i == 10972110) && (length(p.at("deck")) != length(as_set(p.at("deck"))))) ||
         ((i == 11022120) && (!p.at("amulets"))))) {
        return seq({seq({action, j})});
    }
    if (zone == "own_field") {
        keys = seq();
        for (int n = 0; n < p.at("board").size(); ++n) keys.append(seq({"自軍", n}));
        for (int n = 0; n < p.at("amulets").size(); ++n) keys.append(seq({"自陣アミュレット", n}));
    } else if ((seq({"ally", "experiment", "golem", "unevolved"})).has(zone)) {
        keys = ([&]() {
            V tmp4 = seq();
            {
                for (V tmp7 : wb::live(enumerate(p.at("board")))) {
                    V k = tmp7.at(0);
                    V v = tmp7.at(1);
                    if ((((action == "play") || (k != j) || (zone != "ally")) &&
                         ((zone != "unevolved") || (!v.at("evo"))) &&
                         ((zone != "experiment") || (absolute(v.at("id")) == 10931110)) &&
                         ((zone != "golem") || (CARDS.at(v.at("id")).at("traits")).has("ゴーレム")))) {
                        tmp4.append(seq({"自軍", k}));
                    }
                }
            }
            return tmp4;
        }());
    } else if ((zone).has("hand")) {
        keys = ([&]() {
            V tmp8 = seq();
            {
                for (V tmp11 : wb::live(enumerate(p.at("hand")))) {
                    V k = tmp11.at(0);
                    V c = tmp11.at(1);
                    if (((!((action == "play") && (k == j))) &&
                         ((zone != "hand_follower") || (CARDS.at(c).at("type") == "フォロワー")) &&
                         ((zone != "hand_boost") ||
                          (CARDS.at(c).at("abilities")).has("【スペルブースト時】")) &&
                         ((zone != "artifact_hand") ||
                          ((CARDS.at(c).at("type") == "フォロワー") && (mechanics_cost(c) <= 5) &&
                           (CARDS.at(c).at("traits")).has("アーティファクト"))))) {
                        tmp8.append(seq({"手札", k}));
                    }
                }
            }
            return tmp8;
        }());
    } else {
        keys = ([&]() {
            V tmp12 = seq();
            {
                for (V k : wb::live(selectable)) {
                    tmp12.append(seq({"敵軍", k}));
                }
            }
            return tmp12;
        }());
        if ((zone == "enemy_or_leader")) {
            (keys).append(seq({"敵リーダー", 0}));
        }
        if ((seq({"field", "field_follower"})).has(zone)) {
            (keys).extend(([&]() {
                V tmp15 = seq();
                {
                    for (V k : wb::live(range(length(p.at("board"))))) {
                        if (((action == "play") || (k != j))) {
                            tmp15.append(seq({"自軍", k}));
                        }
                    }
                }
                return tmp15;
            }()));
        }
        if ((zone == "field")) {
            (keys).extend(([&]() {
                V tmp18 = seq();
                {
                    for (V k : wb::live(range(length(p.at("amulets"))))) {
                        tmp18.append(seq({"自陣アミュレット", k}));
                    }
                }
                return tmp18;
            }()));
            (keys).extend(([&]() {
                V tmp21 = seq();
                {
                    for (V tmp24 : wb::live(enumerate(q.at("amulets")))) {
                        V k = tmp24.at(0);
                        V a = tmp24.at(1);
                        if (amulets_enemy_selectable(a)) {
                            tmp21.append(seq({"敵陣アミュレット", k}));
                        }
                    }
                }
                return tmp21;
            }()));
        }
    }
    amount_count = (dict({{11141110, 2}, {10664120, 3}, {10502110, 3}, {10844120, 2}})).get(i, 1);
    if (((action != "play") || (CARDS.at(i).at("type") != "スペル"))) {
        amount_count = std::min<V>({V(amount_count), V(length(keys))});
    }
    return ([&]() {
        V tmp25 = seq();
        {
            for (V selection : wb::live(combinations(keys, amount_count))) {
                tmp25.append((seq({action, j}) + selection));
            }
        }
        return tmp25;
    }());
    return {};
}

V chosen_effects_draw_type(V g, V p, V predicate) {
    V k;
    k = first(([&]() {
                  V tmp1 = seq();
                  {
                      for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                          if ((predicate ? chosen_effects_bane_nemesis(CARDS.at(p.at("deck").at(k)))
                                         : CARDS.at(p.at("deck").at(k)).at("type") == "スペル")) {
                              tmp1.append(k);
                          }
                      }
                  }
                  return tmp1;
              }()),
              V());
    if (!same(k, V())) {
        Game_draw_at(g, p, k);
    }
    return {};
}

V chosen_effects_resolve(V g, V p, V q, V i, V action, V j, V selection, V u = V()) {
    V c, card, chosen, discarded, enemy, ids, indices, k, n, other, owner, token, v, unused, zone, zones;
    if ((seq({10664110, 10664120, 10663210, 90064320})).has(i)) {
        zones = dict({{"敵軍", seq({q, q.at("board")})},
                      {"自軍", seq({p, p.at("board")})},
                      {"敵陣アミュレット", seq({q, q.at("amulets")})},
                      {"自陣アミュレット", seq({p, p.at("amulets")})}});
        chosen = ([&]() {
            V tmp1 = seq();
            {
                for (V tmp4 : wb::live(selection)) {
                    V zone = tmp4.at(0);
                    V k = tmp4.at(1);
                    tmp1.append(seq({zone, zones.at(zone).at(0), zones.at(zone).at(1).at(k)}));
                }
            }
            return tmp1;
        }());
        if (((action == "play") && (i == 10663210))) {
            amulets_place(g, p, i);
        }
        if (((action == "play") && (i == 10664120))) {
            Game_summon(g, p, i);
        }
        {
            for (V tmp9 : wb::live(chosen)) {
                zone = tmp9.at(0);
                owner = tmp9.at(1);
                v = tmp9.at(2);
                other = (same(owner, p) ? V(q) : V(p));
                if ((zone).has("アミュレット")) {
                    amulets_destroy(g, owner, other, v);
                } else {
                    Unit_destroy(v);
                }
                if ((zone == "自陣アミュレット")) {
                    if ((i == 10663210)) {
                        assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(2)))}));
                    }
                    if ((i == 10664110)) {
                        {
                            for (V tmp5 : wb::live(q.at("board"))) {
                                enemy = tmp5;
                                deal_damage(enemy, 3, u);
                            }
                        }
                    }
                    if ((i == 90064320)) {
                        deal_damage(q, 2, u);
                        Game_to_hand(g, p, i);
                    }
                }
            }
        }
        Game_deaths(g, p, q);
        return V();
    }
    if ((action == "play")) {
        if ((CARDS.at(i).at("type") == "フォロワー")) {
            u = Game_summon(g, p, i);
        }
        if ((CARDS.at(i).at("type") == "アミュレット")) {
            amulets_place(g, p, i);
        }
    }
    v = V();
    indices = seq({});
    {
        for (V tmp12 : wb::live(selection)) {
            zone = tmp12.at(0);
            k = tmp12.at(1);
            if ((zone == "手札")) {
                (indices).append((k - integer(((action == "play") && (k > j)))));
            } else if ((zone == "敵軍")) {
                v = q.at("board").at(k);
            } else if ((zone == "自軍")) {
                v = p.at("board").at(k);
            }
        }
    }
    discarded = seq({});
    if ((seq({10572310, 10574120, 10643110, 10842120, 10844120, 10544120, 10502110, 10972310})).has(i)) {
        {
            for (V tmp13 : wb::live(sorted(indices, true))) {
                k = tmp13;
                (discarded).append(Game_discard(g, p, k));
            }
        }
    }
    if (((seq({10061130, 10913110, 10942120, 10741120})).has(i) && v)) {
        n = dict({{10061130, 1}, {10913110, 1}, {10942120, 3}, {10741120, 2}}).at(i);
        assign(v, "atk", v.at("atk") + n);
        assign(v, "hp", v.at("hp") + n);
        if ((i == 10913110)) {
            assign(v, "rush", true);
        }
    } else if (((seq({10741120, 10853110})).has(i) && indices)) {
        k = indices.at(0);
        card = mechanics_modified(p.at("hand").at(k), "attack_bonus", ((i == 10741120) ? V(2) : V(3)));
        p.at("hand").put(k,
                         ((i == 10741120) ? V(mechanics_modified(card, "health_bonus", 2)) : V(card)));
    } else if (((i == 90014330) && v)) {
        mechanics_evolve(v);
    } else if (((i == 11064120) && v)) {
        Game_banish(g, q, v);
    } else if (((i == 10861110) && v)) {
        Game_silence(g, v);
        deal_damage(v, 2, u);
    } else if (((i == 10641310) && v)) {
        assign(v, "atk", v.at("atk") + V(2));
        assign(v, "hp", v.at("hp") + V(2));
    } else if (((i == 10653110) && v)) {
        Unit_destroy(v);
        mechanics_evolve(u);
    } else if ((i == 10572310)) {
        ids = as_list(as_set(p.at("destroyed_followers")));
        {
            for (V tmp15 : wb::live(rng.sample(ids, std::min<V>({2, V(length(ids))})))) {
                c = tmp15;
                Game_to_hand(g, p, c);
            }
        }
    } else if ((i == 10574120)) {
        chosen_effects_draw_type(g, p, false);
    } else if ((i == 10643110)) {
        expansion_events_hit(g, q.at("board"), 6, u);
    } else if ((i == 10842120)) {
        Game_draw(g, p);
        Player_heal(p, 1);
    } else if ((i == 10844120)) {
        {
            for (V tmp17 : wb::live(q.at("board"))) {
                enemy = tmp17;
                deal_damage(enemy, 4, u);
            }
        }
        deal_damage(q, 4, u);
    } else if ((seq({10761210, 10853310})).has(i)) {
        if (indices) {
            (p.at("deck"))
                .insert(rng.randrange((length(p.at("deck")) + V(1))), (p.at("hand")).pop(indices.at(0)));
        }
        {
            for (V tmp19 : wb::live(range(((i == 10761210) ? V(1) : V(2))))) {
                unused = tmp19;
                if (!same(g.at("winner"), V())) {
                    break;
                }
                if (((i == 10853310) && (p.at("turn") >= (V(7) - g.at("active"))) && p.at("deck"))) {
                    p.at("deck").put((-V(1)),
                                     mechanics_modified(p.at("deck").at((-V(1))), "discount", 1));
                }
                Game_draw(g, p);
            }
        }
    } else if ((i == 10972310)) {
        chosen_effects_draw_type(g, p, true);
        if ((length(p.at("deck")) == length(as_set(p.at("deck"))))) {
            mechanics_draws(g, p, 2);
        }
    } else if ((i == 10843310)) {
        if (v) {
            deal_damage(v, 1, u);
        } else {
            deal_damage(q, 1, u);
        }
        (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), integer(i));
        if ((p.at("maxpp") >= 7)) {
            Game_draw(g, p);
        }
    } else if (((i == 10972110) && (length(p.at("deck")) == length(as_set(p.at("deck")))))) {
        if (v) {
            deal_damage(v, 4, u);
        }
        Player_heal(p, 4);
    } else if ((i == 10914110)) {
        {
            for (V tmp21 :
                 wb::live(((p.at("combo") >= 3) ? V(q.at("board")) : V((v ? V(seq({v})) : V(seq({}))))))) {
                enemy = tmp21;
                deal_damage(enemy, 4, u);
            }
        }
    } else if (((i == 11022120) && v)) {
        Game_banish(g, q, v);
    } else if (((seq({10763210, 10563210})).has(i) && v)) {
        deal_damage(v, ((i == 10763210) ? V(4) : V(5)), u);
    } else if (((seq({10573310, 10534120})).has(i) && selection)) {
        V tmp23 = selection.at(0);
        zone = tmp23.at(0);
        k = tmp23.at(1);
        owner = ((zone).startswith(V("自")) ? V(p) : V(q));
        token = ((i == 10534120) ? V(90061130) : V(90074140));
        if ((zone).has("アミュレット")) {
            (owner.at("amulets")).pop(k);
            Game_transform_unit(g, owner, V(), token);
        } else {
            Game_transform_unit(g, owner, k, token);
        }
    } else if (((i == 10931120) && indices)) {
        k = indices.at(0);
        p.at("hand").put(k,
                         hand_card(p.at("hand").at(k), (p.at("hand").at(k).get(V("boosts"), 0) + V(4))));
    } else if (((i == 10932110) && v)) {
        assign(v, "bane", true);
    } else if ((i == 10502110)) {
        {
            for (V tmp24 : wb::live(as_list(p.at("hand").slice(0, 3)))) {
                c = tmp24;
                Game_to_hand(g, p, c);
            }
        }
    } else if ((i == 10544120)) {
        assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
        if ((!(p.at("crests")).has((i + V(2))) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append((i + V(2)));
        }
    } else if (((i == 10734110) && expansion_events_earth(g, p, 1) && v)) {
        Unit_destroy(v);
    } else if (((i == 10032110) && v)) {
        mechanics_evolve(v);
        assign(v, "atk", v.at("atk") + V(3));
        assign(v, "hp", v.at("hp") + V(3));
    } else if (((i == 10533110) && v)) {
        assign(v, "storm", true);
    } else if (((i == 10572110) && indices)) {
        Game_summon(g, p, p.at("hand").at(indices.at(0)));
    } else if (((i == 10753110) && v)) {
        Unit_destroy(v);
        if (q.at("board")) {
            Unit_destroy(rng.choice(q.at("board")));
        }
    }
    Game_deaths(g, p, q);
    return {};
}

V chosen_effects_bane_nemesis(V c) {
    return ((c.at("class") == "ネメシス") && (c.at("type") == "フォロワー") &&
            (c.at("lines")).has("【必殺】"));
}
