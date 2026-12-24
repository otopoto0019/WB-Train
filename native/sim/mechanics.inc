V mechanics_cost(V i) {
    V reduction;
    reduction = ((CARDS.at(i).at("abilities")).has("【スペルブースト時】これのコストを-1する。")
                     ? V(i.get(V("boosts"), 0))
                     : V(0));
    return std::max<V>({0, V(((CARDS.at(i).at("cost") - reduction) - i.get(V("discount"), 0)))});
    return {};
}

V mechanics_modified(V i, V attr, V value) {
    V card;
    card = hand_card(i, i.get(V("boosts"), 0));
    assign(card, attr, (card.get(attr, 0) + value));
    return card;
}

V mechanics_boost(V p, V amount_count = 1) {
    V i, k;
    {
        for (V tmp3 : wb::live(enumerate(p.at("hand")))) {
            k = tmp3.at(0);
            i = tmp3.at(1);
            if ((CARDS.at(i).at("abilities")).has("【スペルブースト時】")) {
                p.at("hand").put(k, hand_card(i, (i.get(V("boosts"), 0) + amount_count)));
            }
        }
    }
    return {};
}

V mechanics_grant(V p, V which, V amount_count) {
    if ((!(p.at("crests")).has(which) && (length(p.at("crests")) < 5))) {
        (p.at("crests")).append(which);
        p.at("counts").put(which, amount_count);
    }
    return {};
}

V mechanics_tick(V g, V p) {
    V ally, k, own, q, unit;
    {
        for (V tmp6 : wb::live(as_list(p.at("counts")))) {
            k = tmp6;
            p.at("counts").put(k, p.at("counts").at(k) - V(1));
            if ((p.at("counts").at(k) == 0)) {
                p.at("counts").pop(k);
                (p.at("crests")).remove(k);
                if (k == 11114112) festa_summon(p, snow, 1, true, true);
                if ((k == 11074122)) {
                    Game_summon(g, p, 11074120);
                }
                if ((k == 10844112)) {
                    Game_to_hand(g, p,
                                 mechanics_modified(V(10844110), "discount",
                                                    (CARDS.at(10844110).at("cost") - V(2))));
                }
                if ((k == 10704112)) {
                    ally = Game_summon(g, p, 10704110);
                    if (ally) {
                        mechanics_evolve(ally);
                    }
                }
                if ((k == 10864122)) {
                    ally = Game_summon(g, p, 10864120);
                    if (ally) {
                        mechanics_evolve(ally);
                    }
                }
                if ((k == 10532112)) {
                    q = g.at("players").at((V(1) - g.at("active")));
                    {
                        for (V tmp4 : wb::live((p.at("board") + q.at("board")))) {
                            unit = tmp4;
                            if ((!((unit.at("evo") == 2) && any(([&]() {
                                       V tmp1 = seq();
                                       {
                                           for (V own : wb::live(p.at("board"))) {
                                               tmp1.append(same(unit, own));
                                           }
                                       }
                                       return tmp1;
                                   }()))))) {
                                deal_damage(unit, 3);
                            }
                        }
                    }
                    Game_deaths(g, p, q);
                }
                if ((seq({10712312, 10713312})).has(k)) {
                    Game_to_hand(g, p, ((k == 10712312) ? V(10713310) : V(10712310)));
                }
            }
        }
    }
    return {};
}

V mechanics_evolve(V u) {
    if ((!u.at("evo"))) {
        assign(u, "evo", 1);
        assign(u, "atk", u.at("atk") + V(2));
        assign(u, "hp", u.at("hp") + V(2));
        if (u.has("on_evolution")) {
            Game_evolution_triggers(game, owner(u), u);
        }
    }
    return {};
}

V mechanics_draws(V g, V p, V amount_count) {
    V unused;
    {
        for (V tmp1 : wb::live(range(amount_count))) {
            unused = tmp1;
            if (same(g.at("winner"), V())) {
                Game_draw(g, p);
            }
        }
    }
    return {};
}

V mechanics_event(V g, V kind, V p, V q, V i, V u = V(), V target = V(), V paid = 0) {
    V a, card, damage, gifts, leader, owner, summons, unit, v, unused, amount_count, min_cost;
    extra_cards_event(g, kind, p, q, i, u, target, paid);
    if (((kind == "end") && (i == 10461120) && u.at("evo") && (p.at("board")).has(u))) {
        {
            for (V tmp1 : wb::live((p.at("board") + q.at("board")))) {
                v = tmp1;
                deal_damage(v, 2, u);
            }
        }
        Game_deaths(g, p, q);
    }
    if ((kind == "play")) {
        if ((seq({10552310, 10951110})).has(i)) {
            min_cost = std::min<V>({V(p.at("hp")), V(q.at("hp"))});
            {
                for (V tmp3 : wb::live(seq({p, q}))) {
                    leader = tmp3;
                    if (((i == 10951110) || (leader.at("hp") == min_cost))) {
                        deal_damage(leader, ((i == 10951110) ? V(2) : V(3)), u);
                    }
                }
            }
        }
        if (((i == 10601120) && !same(target, V()))) {
            Unit_destroy(target);
        }
        if ((i == 10651310)) {
            mechanics_draws(g, p, 2);
            if ((same(g.at("winner"), V()) &&
                 (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 4))) {
                assign(p, "spent_shadows", p.at("spent_shadows") + V(4));
                Player_heal(p, 2);
            }
            (p.at("grave")).append(integer(i));
        }
        if ((i == 11051310)) {
            Game_to_hand(g, p, 90051130);
        }
        if ((i == 11052310)) {
            amulets_place(g, p, 90001210);
        }
        if ((seq({11001110, 11052310})).has(i)) {
            Game_to_hand(g, p, 90001210);
        }
        if ((i == 10732120)) {
            amulets_add_stack(g, p, "土", 2);
        }
        if ((i == 10032310)) {
            {
                for (V tmp7 : wb::live(seq({p, q}))) {
                    owner = tmp7;
                    {
                        for (V tmp5 : wb::live(owner.at("board"))) {
                            unit = tmp5;
                            if ((!same(owner, p) || (unit.at("evo") != 2))) {
                                deal_damage(unit, 2, u);
                            }
                        }
                    }
                }
            }
        }
        if (((seq({10032310, 10731110})).has(i) && any(([&]() {
                 V tmp9 = seq();
                 {
                     for (V a : wb::live(p.at("amulets"))) {
                         tmp9.append(((STACK).get(a.at("id")) == "土"));
                     }
                 }
                 return tmp9;
             }())))) {
            amulets_add_stack(g, p, "土", (-V(1)));
            if ((i == 10032310)) {
                Game_draw(g, p);
            } else {
                mechanics_evolve(u);
            }
        }
        if (((i == 10621110) && (paid == 3))) {
            assign(u, "atk", u.at("atk") + V(1));
            assign(u, "hp", u.at("hp") + V(1));
        }
        if ((i == 10622120)) {
            {
                for (V tmp12 : wb::live(q.at("board"))) {
                    unit = tmp12;
                    if ((unit.at("hp") == 1)) {
                        Unit_destroy(unit);
                    }
                }
            }
        }
        if ((i == 10822120)) {
            {
                for (V tmp14 : wb::live(q.at("board"))) {
                    unit = tmp14;
                    deal_damage(unit, 6, u);
                }
            }
        }
        if (((i == 10941120) && (p.at("maxpp") >= 7))) {
            mechanics_evolve(u);
        }
        gifts = dict({{10071120, seq({90071120, 1})},
                      {10611110, seq({90011120, 1})},
                      {10612110, seq({90011120, 1})},
                      {10872120, seq({90071160, 1})},
                      {10831120, seq({90031310, 1})}});
        if ((gifts).has(i)) {
            V tmp16 = gifts.at(i);
            card = tmp16.at(0);
            amount_count = tmp16.at(1);
            {
                for (V tmp17 : wb::live(range(amount_count))) {
                    unused = tmp17;
                    Game_to_hand(g, p, card);
                }
            }
        }
        summons = dict({{10562110, seq({i, 3})},
                        {10631310, seq({10631110, 2})},
                        {10842110, seq({i, 1})},
                        {10721120, seq({90021110, 1})},
                        {10744120, seq({90041120, 1})}});
        if ((summons).has(i)) {
            V tmp19 = summons.at(i);
            card = tmp19.at(0);
            amount_count = tmp19.at(1);
            {
                for (V tmp20 : wb::live(range(amount_count))) {
                    unused = tmp20;
                    Game_summon(g, p, card);
                }
            }
        }
        if ((i == 10721120)) {
            Game_to_hand(g, p, 90021120);
        }
        if ((i == 10011120)) {
            assign(p, "combo", p.at("combo") + V(1));
        }
        if (((seq({10011130, 10611120})).has(i) && (p.at("combo") >= 3))) {
            mechanics_evolve(u);
        }
        if (((i == 10712110) && (p.at("combo") >= 3))) {
            assign(u, "storm", true);
        }
        if (((i == 10911110) && (p.at("combo") >= 3))) {
            Game_draw(g, p);
        }
        if (((i == 10012110) && (p.at("combo") >= 3) && !same(target, V()))) {
            deal_damage(target, 3, u);
        }
        if ((i == 10801120)) {
            assign(p, "ep", std::min<V>({2, V((p.at("ep") + V(1)))}));
        }
        if ((i == 10804120)) {
            assign(p, "sep", std::min<V>({2, V((p.at("sep") + V(2)))}));
        }
        if (((i == 10051130) &&
             (((length(p.at("grave")) + p.at("bonus_shadows")) - p.at("spent_shadows")) >= 4))) {
            assign(u, "storm", true);
            assign(p, "spent_shadows", p.at("spent_shadows") + V(4));
        }
        if ((seq({10571310, 10532120})).has(i)) {
            Game_draw(g, p);
        }
        if ((i == 10832110)) {
            mechanics_draws(g, p, 2);
            if (same(g.at("winner"), V())) {
                Game_draw(g, q);
            }
        }
        if (((seq({10131320, 10831310})).has(i) && target)) {
            deal_damage(target, (V(2) + i.get(V("boosts"), 0)), u);
        }
        if ((i == 10832310)) {
            Player_heal(p, 2);
            mechanics_boost(p);
        }
        if ((i == 10833310)) {
            mechanics_draws(g, p, 2);
            if ((i.get(V("boosts"), 0) >= 5)) {
                Player_heal(p, 2);
                assign(p, "pp", std::min<V>({V(p.at("maxpp")), V((p.at("pp") + V(2)))}));
            }
        }
        if ((i == 10531120)) {
            {
                for (V tmp22 :
                     wb::live(rng.sample(q.at("board"), std::min<V>({3, V(length(q.at("board")))})))) {
                    v = tmp22;
                    deal_damage(v, 3, u);
                }
            }
            mechanics_boost(p, 3);
        }
        if (((seq({10632120, 10042120})).has(i) && (seq({6, 7})).has(paid))) {
            {
                for (V tmp24 : wb::live(range(((i == 10632120) ? V(2) : V(1))))) {
                    unused = tmp24;
                    Game_summon(g, p, ((i == 10632120) ? V(i) : V(90041120)));
                }
            }
        }
        if ((i == 10744120)) {
            mechanics_grant(p, 10744122, 2);
        }
        if ((i == 10712310)) {
            Player_heal(p, 1);
        }
        if (((i == 10713310) && q.at("board"))) {
            deal_damage(rng.choice(q.at("board")), 2, u);
        }
        if (((seq({10712310, 10713310})).has(i) && (p.at("combo") >= 3))) {
            mechanics_grant(p, (i + V(2)), 1);
        }
        if ((i == 10512310)) {
            damage = ((p.at("combo") >= 3) ? V(2) : V(1));
            deal_damage(q, damage, u);
            {
                for (V tmp26 : wb::live(q.at("board"))) {
                    v = tmp26;
                    deal_damage(v, damage, u);
                }
            }
        }
        if ((i == 10513310)) {
            mechanics_draws(g, p, p.at("combo"));
        }
        if ((i == 10522310)) {
            {
                for (V tmp28 : wb::live(range(((paid == 4) ? V(4) : V(2))))) {
                    unused = tmp28;
                    Game_summon(g, p, 90021110);
                }
            }
        }
        if ((i == 10551310)) {
            if (target) {
                deal_damage(target, 5, u);
            }
            (p.at("deck")).insert(rng.randrange((length(p.at("deck")) + V(1))), integer(i));
        }
        if ((i == 10561310)) {
            if (p.at("hand")) {
                // RNG consumption must not depend on compiler argument order.
                V slot = rng.randrange(length(p.at("deck")) + 1);
                V hand_index = rng.randrange(length(p.at("hand")));
                p.at("deck").insert(slot, p.at("hand").pop(hand_index));
            }
            mechanics_draws(g, p, 3);
        }
        if ((i == 10611310)) {
            {
                for (V tmp30 : wb::live(q.at("board"))) {
                    v = tmp30;
                    deal_damage(v, 4, u);
                }
            }
            {
                for (V tmp32 : wb::live(range(V(2)))) {
                    unused = tmp32;
                    Game_summon(g, p, 90011120);
                }
            }
        }
        if (((i == 90031310) && q.at("board"))) {
            deal_damage(rng.choice(q.at("board")), 3, u);
        }
    } else if ((kind == "evo")) {
        if ((i == 10511110)) {
            Game_draw(g, p);
        }
        if ((i == 10611110)) {
            Game_summon(g, p, 90011120);
        }
    } else if ((kind == "super")) {
        if ((i == 10702110)) {
            {
                for (V tmp34 : wb::live(range(V(2)))) {
                    unused = tmp34;
                    Game_summon(g, p, i);
                }
            }
        }
        if (((i == 10744120) && (p.at("counts")).has(10744122))) {
            p.at("counts").put(V(10744122), p.at("counts").at(10744122) + V(2));
        }
    } else if (((kind == "attack") && (i == 10011130))) {
        Player_heal(p, 2);
    } else if ((kind == "death")) {
        if ((i == 11051110)) {
            amulets_place(g, p, 90001210);
        }
        if ((seq({11051110, 11041110, 11061110, 11071110})).has(i)) {
            {
                for (V tmp36 : wb::live(range(((seq({11061110, 11071110})).has(i) ? V(2) : V(1))))) {
                    unused = tmp36;
                    Game_to_hand(g, p, 90001210);
                }
            }
        }
        if ((seq({10052110, 10751110})).has(i)) {
            Game_to_hand(g, p, 90051120);
        }
        if ((i == 10872110)) {
            Game_to_hand(g, p, 90071140);
        }
        if ((i == 10702110)) {
            Game_draw(g, p);
        }
        if ((seq({10532120, 10632120})).has(i)) {
            mechanics_boost(p);
        }
    } else if ((kind == "end")) {
        if ((i == 90051130)) {
            Game_banish(g, p, u);
        }
        if ((i == 10842110)) {
            Game_to_hand(g, p, 90041130);
        }
        if ((i == 10704120)) {
            Game_draw(g, p);
        }
        if ((i == 90011120)) {
            mechanics_evolve(u);
        }
    }
    return {};
}
