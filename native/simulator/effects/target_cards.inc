V target_cards_options(V p, V q, V j, V selectable) {
    V choices, follower, hand, i, k, mode, moves, spell, targets, u, amount_count;
    i = p.at("hand").at(j);
    follower = (CARDS.at(i).at("type") == "フォロワー");
    spell = (CARDS.at(i).at("type") == "スペル");
    if ((follower && ((length(p.at("board")) + length(p.at("amulets"))) >= 5))) {
        return seq({});
    }
    hand = ([&]() {
        V tmp1 = seq();
        {
            for (V k : wb::live(range(length(p.at("hand"))))) {
                if ((k != j)) {
                    tmp1.append(k);
                }
            }
        }
        return tmp1;
    }());
    if ((seq({10051310, 10732310})).has(i)) {
        return ([&]() {
            V tmp4 = seq();
            {
                for (V mode : wb::live(seq({0, 1}))) {
                    tmp4.append(seq({"play", j, mode}));
                }
            }
            return tmp4;
        }());
    }
    if (((i == 10973310) && (length(as_set(p.at("deck"))) == length(p.at("deck"))))) {
        return seq({seq({"play", j})});
    }
    if ((((i == 10971110) && (length(as_set(p.at("deck"))) != length(p.at("deck")))) ||
         ((i == 10762110) && (length(p.at("amulets")) < 3)))) {
        return seq({seq({"play", j})});
    }
    if ((i == 90021310)) {
        choices = ([&]() {
            V tmp7 = seq();
            {
                for (V k : wb::live((seq({(-V(1))}) + selectable))) {
                    tmp7.append(seq({k}));
                }
            }
            return tmp7;
        }());
    } else if ((i == 90074320)) {
        choices = ([&]() {
            V tmp10 = seq();
            {
                for (V tmp13 : wb::live(enumerate(p.at("board")))) {
                    V k = tmp13.at(0);
                    V u = tmp13.at(1);
                    if ((CARDS.at(u.at("id")).at("cost") >= 5)) {
                        tmp10.append(seq({k}));
                    }
                }
            }
            return tmp10;
        }());
    } else if ((seq({10953310, 11061310, 90021340, 90021330, 90034350})).has(i)) {
        choices = ([&]() {
            V tmp14 = seq();
            {
                for (V k : wb::live(range(length(p.at("board"))))) {
                    tmp14.append(seq({k}));
                }
            }
            return tmp14;
        }());
    } else if ((seq({10521110, 10644110, 10642110})).has(i)) {
        choices = ([&]() {
            V tmp17 = seq();
            {
                for (V k : wb::live(hand)) {
                    tmp17.append(seq({k}));
                }
            }
            return tmp17;
        }());
    } else if ((i == 10862310)) {
        if ((p.at("pp") >= 5)) {
            return seq({seq({"play", j})});
        }
        choices = ([&]() {
            V tmp20 = seq();
            {
                for (V k : wb::live(selectable)) {
                    if ((q.at("board").at(k).at("hp") <= 3)) {
                        tmp20.append(seq({k}));
                    }
                }
            }
            return tmp20;
        }());
    } else if ((i == 10521310)) {
        choices = ([&]() {
            V tmp23 = seq();
            {
                for (V k : wb::live(hand)) {
                    if ((CARDS.at(p.at("hand").at(k)).at("type") == "スペル")) {
                        tmp23.append(seq({k}));
                    }
                }
            }
            return tmp23;
        }());
    } else if ((seq({10711310, 10942310})).has(i)) {
        choices = combinations(hand, (spell ? V(2) : V(std::min<V>({2, V(length(hand))}))));
    } else if ((seq({10902110, 10751310})).has(i)) {
        amount_count = (spell ? V(2) : V(std::min<V>({2, V(length(p.at("board")))})));
        choices = combinations(range(length(p.at("board"))), amount_count);
    } else if ((i == 11042110)) {
        choices = combinations(selectable, (spell ? V(2) : V(std::min<V>({2, V(length(selectable))}))));
    } else if ((i == 10642310)) {
        choices =
            (spell ? V(product(hand, selectable))
                   : V(((hand || selectable)
                            ? V(product(fallback(hand, [&]() -> V { return seq({(-V(1))}); }),
                                        fallback(selectable, [&]() -> V { return seq({(-V(1))}); })))
                            : V(seq({seq({})})))));
    } else if ((seq({10703110, 10021310, 10711120, 10811130, 10621120, 10641110})).has(i)) {
        choices = ([&]() {
            V tmp26 = seq();
            {
                for (V k : wb::live(hand)) {
                    tmp26.append(seq({k}));
                }
            }
            return tmp26;
        }());
    } else {
        choices = ([&]() {
            V tmp29 = seq();
            {
                for (V k : wb::live(selectable)) {
                    if (((i != 10672120) || (q.at("board").at(k).at("hp") <= 3))) {
                        tmp29.append(seq({k}));
                    }
                }
            }
            return tmp29;
        }());
    }
    moves = ([&]() {
        V tmp32 = seq();
        {
            for (V targets : wb::live(choices)) {
                tmp32.append((seq({"play", j}) + targets));
            }
        }
        return tmp32;
    }());
    return fallback(moves, [&]() -> V { return (spell ? V(seq({})) : V(seq({seq({"play", j})}))); });
    return {};
}

V target_cards_resolve(V g, V p, V q, V i, V j, V targets, V paid = 0) {
    V a, ally, c, card, discarded, eligible, idx, k, living, source, spell, u, unit, v, unused, victim,
        victims;
    source = ((CARDS.at(i).at("type") == "フォロワー") ? V(Game_summon(g, p, i)) : V());
    if ((seq({10521110, 10644110, 10642110})).has(i)) {
        spell = V(false);
        if (targets) {
            k = targets.at(0);
            discarded = Game_discard(g, p, (k - integer((k > j))));
            spell = (CARDS.at(discarded).at("type") == "スペル");
        }
        if ((i == 10521110)) {
            Player_heal(p, (spell ? V(6) : V(3)));
        } else if ((i == 10644110)) {
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_to_hand(g, p, 10642310);
                }
            }
        }
    } else if ((i == 90021310)) {
        if ((targets.at(0) == (-V(1)))) {
            assign(q, "hp", q.at("hp") - V(1));
        } else {
            deal_damage(q.at("board").at(targets.at(0)), 1);
        }
    } else if (((seq({90021330, 90021340, 90034350})).has(i) && targets)) {
        v = p.at("board").at(targets.at(0));
        if ((i == 90021330)) {
            assign(v, "atk", v.at("atk") + V(1));
            assign(v, "rush", true);
        } else if ((i == 90021340)) {
            assign(v, "hp", v.at("hp") + V(1));
            assign(v, "granted_ward", true);
        } else {
            assign(v, "attack_limit", 2);
            assign(v, "double_attack", true);
            assign(v, "spent", (v.at("attacks") >= 2));
        }
    } else if (((i == 90074320) && targets)) {
        Game_to_hand(g, p, mechanics_modified(p.at("board").at(targets.at(0)).at("id"), "discount", 3));
    } else if (((i == 11061310) && targets)) {
        ally = p.at("board").at(targets.at(0));
        assign(ally, "atk", ally.at("atk") + V(2));
        assign(ally, "hp", ally.at("hp") + V(2));
        assign(ally, "barrier", true);
    } else if (((i == 10953310) && targets)) {
        assign(p.at("board").at(targets.at(0)), "revivals",
               p.at("board").at(targets.at(0)).at("revivals") + V(1));
    } else if ((i == 10973310)) {
        victims = (targets ? V(seq({q.at("board").at(targets.at(0))}))
                           : V(((length(as_set(p.at("deck"))) == length(p.at("deck"))) ? V(q.at("board"))
                                                                                       : V(seq({})))));
        {
            for (V tmp3 : wb::live(victims)) {
                victim = tmp3;
                Unit_destroy(victim);
            }
        }
    } else if ((seq({10971110, 10762110})).has(i)) {
        if (targets) {
            deal_damage(q.at("board").at(targets.at(0)), 5, source);
        }
    } else if ((i == 10051310)) {
        if ((targets.at(0) == 0)) {
            k = first(([&]() {
                          V tmp5 = seq();
                          {
                              for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                  if ((CARDS.at(p.at("deck").at(k)).at("type") == "フォロワー")) {
                                      tmp5.append(k);
                                  }
                              }
                          }
                          return tmp5;
                      }()),
                      V());
            if (!same(k, V())) {
                Game_draw_at(g, p, k);
            }
        } else {
            extra_cards_reanimate(g, p, 2);
        }
    } else if ((i == 10732310)) {
        if ((targets.at(0) == 0)) {
            amulets_add_stack(g, p, "土", 4);
        } else {
            if (any(([&]() {
                    V tmp8 = seq();
                    {
                        for (V a : wb::live(p.at("amulets"))) {
                            tmp8.append((((STACK).get(a.at("id")) == "土") && (a.at("count") >= 2)));
                        }
                    }
                    return tmp8;
                }()))) {
                amulets_add_stack(g, p, "土", (-V(2)));
                {
                    for (V tmp11 : wb::live(q.at("board"))) {
                        v = tmp11;
                        deal_damage(v, 2);
                    }
                }
            }
        }
    } else if ((i == 10862310)) {
        if (targets) {
            Game_banish(g, q, q.at("board").at(targets.at(0)));
        } else if ((paid >= 5)) {
            {
                for (V tmp13 : wb::live(as_list(q.at("board")))) {
                    u = tmp13;
                    if ((u.at("hp") <= 3)) {
                        Game_banish(g, q, u);
                    }
                }
            }
        }
    } else if ((seq({10521310, 10942310})).has(i)) {
        {
            for (V tmp15 : wb::live(sorted(targets, true))) {
                k = tmp15;
                Game_discard(g, p, (k - integer((k > j))));
            }
        }
        {
            for (V tmp20 : wb::live(range(((i == 10521310) ? V(2) : V(1))))) {
                unused = tmp20;
                living = ([&]() {
                    V tmp17 = seq();
                    {
                        for (V u : wb::live(q.at("board"))) {
                            if ((u.at("hp") > 0)) {
                                tmp17.append(u);
                            }
                        }
                    }
                    return tmp17;
                }());
                if (living) {
                    deal_damage(rng.choice(living), 3);
                }
            }
        }
        if ((i == 10942310)) {
            assign(q, "hp", q.at("hp") - V(3));
        }
    } else if ((seq({10711310, 10021310, 10621120, 10711120, 10811130})).has(i)) {
        {
            for (V tmp22 : wb::live(sorted(targets, true))) {
                k = tmp22;
                card = (p.at("hand")).pop((k - integer((k > j))));
                (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), card);
            }
        }
        if ((i == 10711310)) {
            mechanics_draws(g, p, 2);
        } else if ((i == 10711120)) {
            {
                for (V tmp24 : wb::live(range(V(2)))) {
                    unused = tmp24;
                    Game_to_hand(g, p, 90011110);
                }
            }
        } else if ((i == 10811130)) {
            Game_draw(g, p);
        } else {
            {
                for (V tmp30 : wb::live(range(V(2)))) {
                    unused = tmp30;
                    eligible = ([&]() {
                        V tmp26 = seq();
                        {
                            for (V tmp29 : wb::live(enumerate(p.at("deck")))) {
                                V idx = tmp29.at(0);
                                V c = tmp29.at(1);
                                if (((CARDS.at(c).at("class") == "ロイヤル") &&
                                     (CARDS.at(c).at("type") == "フォロワー"))) {
                                    tmp26.append(idx);
                                }
                            }
                        }
                        return tmp26;
                    }());
                    if (eligible) {
                        Game_draw_at(g, p, rng.choice(eligible));
                    }
                }
            }
        }
    } else if ((seq({10902110, 10751310})).has(i)) {
        {
            for (V tmp32 : wb::live(targets)) {
                k = tmp32;
                u = p.at("board").at(k);
                assign(u, "hp", u.at("hp") + ((i == 10902110) ? V(3) : V(1)));
                if ((i == 10902110)) {
                    assign(u, "atk", u.at("atk") + V(3));
                }
            }
        }
        if ((i == 10751310)) {
            Game_draw(g, p);
        }
    } else if ((seq({10672120, 10652310})).has(i)) {
        if (targets) {
            unit = q.at("board").at(targets.at(0));
            Game_banish(g, q, unit);
            if ((i == 10652310)) {
                Game_summon(g, p, unit.at("id"), unit);
            }
        }
    } else if ((i == 11042110)) {
        {
            for (V tmp34 : wb::live(targets)) {
                k = tmp34;
                Unit_destroy(q.at("board").at(k));
            }
        }
        {
            for (V tmp36 : wb::live(range(V(2)))) {
                unused = tmp36;
                Game_to_hand(g, p, 90001210);
            }
        }
    } else if ((seq({10642310, 10703110, 10641110})).has(i)) {
        if ((targets && (targets.at(0) >= 0))) {
            k = targets.at(0);
            Game_discard(g, p, (k - integer((k > j))));
        }
        if (((i == 10642310) && (length(targets) > 1) && (targets.at(1) >= 0))) {
            Unit_destroy(q.at("board").at(targets.at(1)));
        } else if ((i == 10703110)) {
            {
                for (V tmp38 : wb::live(q.at("board"))) {
                    unit = tmp38;
                    deal_damage(unit, 2, source);
                }
            }
        }
    }
    Game_deaths(g, p, q);
    return {};
}
