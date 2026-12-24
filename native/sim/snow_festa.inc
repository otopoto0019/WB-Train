// Set 11. Keep target zones and trigger order in sync with engine/snow_festa.py.
static constexpr int snow = 90001120, knight = 90001130, wild = 90001140,
                     onion = 90032110, crystal = 11144122;

bool snowman(V u) {
    int id = std::abs(u.at("id").number());
    return id == snow || id == knight || id == wild || u.at("snowman");
}

void festa_buff(V u, int n) {
    assign(u, "atk", u.at("atk") + V(n));
    assign(u, "hp", u.at("hp") + V(n));
}

void festa_permanent(V p, int crest) {
    V crests = p.at("crests");
    if (!crests.has(crest) && crests.size() < 5)
        crests.append(crest);
}

void festa_summon(V p, int id = snow, int n = 1, bool evolved = false, bool storm = false) {
    for (int k = 0; k < std::min(n, 5); ++k) {
        V v = Game_summon(game, p, id == onion ? mechanics_modified(id, "snowman", 1) : V(id));
        if (!v) break;
        if (evolved) mechanics_evolve(v);
        if (storm) v.put("storm", true);
    }
}

void festa_tutor(V p, V kind = "フォロワー", int low = 0, int high = 99, bool free = false) {
    V deck = p.at("deck");
    for (int k = deck.size()-1; k >= 0; --k) {
        V c = deck.at(k);
        int price = mechanics_cost(c).number();
        if (CARDS.at(c).at("type") == kind && low <= price && price <= high) {
            if (free)
                deck.put(k, mechanics_modified(mechanics_modified(c, "discount", price), "temporary", price));
            Game_draw_at(game, p, k);
            break;
        }
    }
}

void festa_play(V p, V q, V i, V j, V targets, V paid) {
    V hand = p.at("hand"), deck = p.at("deck"), board = p.at("board"), enemy = q.at("board");
    V enemies = seq();
    if (i != 11103310)
        for (V t : live(targets))
            if (t.at(0) == "敵軍") enemies.append(enemy.at(t.at(1)));
    V u = CARDS.at(i).at("type") == "フォロワー" ? Game_summon(game, p, i) : V();
    bool overflow = p.at("maxpp") >= 7;
    switch (i.number()) {
    case 11101310: case 11143310: case 11163310: {
        int k = targets.at(0).at(1).number();
        k -= k > j.number();
        if (i == 11101310) hand.put(k, mechanics_modified(hand.at(k), "health_bonus", 2));
        else if (i == 11143310) hand.put(k, mechanics_modified(hand.at(k), "discount", 2));
        else {
            deck.insert(rng.randrange(deck.size()+1), hand.pop(k));
            mechanics_grant(p, 11163312, 3);
        }
        break;
    }
    case 11102110: festa_summon(p, 11161120, 2); break;
    case 11102310: deal_damage(enemies ? enemies.at(0) : q, 1); break;
    case 11103110:
        if (enemies) Unit_damage(enemies.at(0), 3, u);
        if (paid == 5) Game_summon(game, p, 11101110);
        break;
    case 11103310:
        if (targets.at(0) == 0) festa_summon(p, snow, 2);
        else mechanics_grant(p, 11103312, 4);
        break;
    case 11104110:
        if (enemies) Game_transform_unit(game, q, targets.at(0).at(1), snow);
        break;
    case 11111110:
        for (int k = 0; k < 2; ++k) Game_to_hand(game, p, 90011110);
        break;
    case 11111310: mechanics_grant(p, 11111312, 2); break;
    case 11112110:
        if (targets) board.at(targets.at(0).at(1)).put("barrier", true);
        break;
    case 11112120: if (paid == 2) festa_summon(p); break;
    case 11112310:
        Unit_damage(enemies.at(0), 4);
        festa_tutor(p, "スペル");
        break;
    case 11113110: festa_summon(p); break;
    case 11113310: {
        V t = targets.at(0);
        V v = (t.at(0) == "自軍" ? board : p.at("amulets")).pop(t.at(1));
        if (v.at("id") == 90051130) remaining_effects_banished(game, p, v.at("id"), v);
        else Game_to_hand(game, p, absolute(v.at("id")));
        if (p.at("combo") >= 3) Game_draw(game, p);
        break;
    }
    case 11114110: festa_summon(p, snow, 1, true); break;
    case 11114120:
        mechanics_draws(game, p, 2);
        p.put("pp", std::min(p.at("maxpp"), p.at("pp")+V(2)));
        break;
    case 11121110:
        Game_to_hand(game, p, 90021330);
        Game_to_hand(game, p, 90021340);
        Game_to_hand(game, q, 90021350);
        break;
    case 11121120:
        Game_draw(game, p);
        if (game.at("winner").kind == V::Nil) Game_draw(game, q);
        Player_heal(p, 2);
        Player_heal(q, 2);
        break;
    case 11121310:
        Game_draw(game, p);
        if (paid == 2) Game_to_hand(game, p, 90021310);
        break;
    case 11122110: festa_summon(p, snow, paid == 3 ? 2 : 1); break;
    case 11122120: festa_summon(p, knight, paid == 7 ? 2 : 1, true); break;
    case 11122310:
        Unit_destroy(enemies.at(0));
        Game_summon(game, p, 10221120);
        break;
    case 11123110:
        if (paid >= 4) {
            p.put("pp", std::min(p.at("maxpp"), p.at("pp")+V(paid == 6 ? 3 : 1)));
            Game_to_hand(game, p, knight);
            if (paid == 6) Game_to_hand(game, p, wild);
        }
        break;
    case 11123310:
        festa_summon(p, snow, paid == 5 ? 2 : 1, paid >= 3);
        if (paid == 5)
            for (V v : live(board)) if (snowman(v)) festa_buff(v, 1);
        break;
    case 11124110:
        if (paid == 9) {
            festa_summon(p, wild);
            festa_summon(p, knight);
            u.put("blizzard", true);
        }
        break;
    case 11124120: if (paid == 4) mechanics_grant(p, 11124122, 2); break;
    case 11131110: festa_summon(p, snow, i.get("boosts", 0).number()); break;
    case 11131120: festa_summon(p, snow, 2); break;
    case 11131310: Unit_destroy(enemies.at(0)); break;
    case 11132110:
        festa_summon(p, wild, 2);
        festa_summon(p, knight, 2);
        break;
    case 11132120:
        Game_draw(game, p);
        mechanics_boost(p);
        break;
    case 11132310: board.at(targets.at(0).at(1)).put("ignore_ward", true); break;
    case 11133310: festa_summon(p, i.get("boosts", 0) >= 5 ? wild : knight); break;
    case 11134110: festa_summon(p, onion, 3); break;
    case 11134120:
        for (V c : live(hand)) deck.append(integer(c));
        hand.clear();
        rng.shuffle(deck);
        mechanics_draws(game, p, 6);
        mechanics_boost(p, 6);
        break;
    case 11141110:
        for (V v : live(enemies)) Unit_damage(v, 9, u);
        mechanics_draws(game, p, 2);
        break;
    case 11141120: festa_summon(p, 90041130, 2); break;
    case 11141310:
        if (V v = Game_summon(game, p, 90041120)) v.put("requires_overflow", true);
        break;
    case 11142110: p.put("maxpp", std::min(V(10), p.at("maxpp")+V(1))); break;
    case 11142120: if (overflow) Game_draw(game, p); break;
    case 11142310:
        Game_summon(game, p, 90041120);
        expansion_events_all_hit(q.at("board"), 5);
        Player_damage(q, 5);
        break;
    case 11143110: if (overflow) festa_summon(p, wild); break;
    case 11144110:
        for (int k = 0; k < deck.size(); ++k) {
            V c = deck.at(k), price = mechanics_cost(c);
            if (price >= 6) deck.put(k, mechanics_modified(c, "discount", price-V(5)));
        }
        if (paid <= 5) expansion_events_all_hit(q.at("board"), 5, u);
        break;
    case 11144120:
        for (int k = 0; k < (overflow ? 2 : 1); ++k) amulets_place(game, p, crystal);
        break;
    case 11151110: case 11152110: Player_damage(p, 1); break;
    case 11151120: if (enemies) Unit_destroy(enemies.at(0)); break;
    case 11151310:
        Unit_damage(enemies.at(0), 4);
        Player_damage(p, 1);
        break;
    case 11152120: mechanics_draws(game, p, p.at("damaged") ? 2 : 1); break;
    case 11152310:
        extra_cards_reanimate(game, p, 7);
        Player_damage(p, 3);
        break;
    case 11153310: festa_summon(p, p.at("damaged") ? wild : knight); break;
    case 11154110:
        mechanics_grant(p, 11154112, 3);
        Player_damage(p, 1);
        Player_damage(q, 1);
        break;
    case 11154120:
        Player_damage(p, 1);
        Game_to_hand(game, p, 90054120);
        break;
    case 11161110: festa_summon(p, knight, 2); break;
    case 11161120:
        if (paid == 6) {
            festa_buff(u, 2);
            u.put("storm", true);
        }
        break;
    case 11161310:
        Player_heal(p, 1);
        if (paid == 3) mechanics_draws(game, p, 2);
        break;
    case 11162110: Player_heal(p, 1); break;
    case 11162120:
        for (V v : live(enemy.copy())) if (v.at("hp") <= 3) Game_banish(game, q, v);
        break;
    case 11162310: {
        V units = board+enemy, pool = seq();
        if (units) {
            V high = maximum(map_values(units, [](V v) { return v.at("atk"); }));
            for (V v : live(units)) if (v.at("atk") == high) pool.append(v);
            Unit_destroy(rng.choice(pool));
        }
        break;
    }
    case 11163110:
        if (paid == 6 && !u.at("evo")) {
            u.put("evo", 2);
            festa_buff(u, 3);
            Game_evolution_triggers(game, p, u);
        }
        break;
    case 11164120: festa_tutor(p, "フォロワー", 5); break;
    case 11171110: assign(u, "hp", u.at("hp")+V(p.at("artifacts").size())); break;
    case 11171120: Game_to_hand(game, p, 90071150); break;
    case 11171310:
        for (int c : {90071160, 90071140, 90071150}) Game_summon(game, p, c);
        break;
    case 11172110:
        Game_summon(game, p, 90071120);
        Game_to_hand(game, p, 90071120);
        break;
    case 11172120: Game_to_hand(game, p, mechanics_modified(90072120, "barrier", 1)); break;
    case 11172310:
        for (int k = 0; k < 3; ++k) Game_to_hand(game, p, 90071110);
        break;
    case 11173110:
        if (paid >= 4) {
            mechanics_evolve(u);
            if (paid == 10) {
                int high = -1;
                for (V c : live(deck))
                    if (CARDS.at(c).at("type") == "フォロワー")
                        high = std::max(high, mechanics_cost(c).number());
                festa_tutor(p, "フォロワー", high, high, true);
            }
        }
        break;
    case 11173310:
        if (p.at("hp") > q.at("hp")) Player_damage(q, 2);
        else if (p.at("hp") < q.at("hp")) Player_heal(p, 3);
        break;
    case 11174110:
        festa_permanent(p, 11174112);
        Game_summon(game, p, 90074120);
        Game_summon(game, p, 90074130);
        break;
    case 11174120:
        for (int k = hand.size()-1; k >= 0; --k) Game_discard(game, p, k);
        break;
    }
}

void festa_evolution(V p, V q, V u, V targets) {
    int id = u.at("id").number();
    bool super_evo = u.at("evo") == 2;
    V board = p.at("board"), hand = p.at("hand");
    V k = targets ? targets.at(0).at(1) : V();
    switch (id) {
    case 11102110: if (targets) board.at(k).put("barrier", true); break;
    case 11103110: case 11142120: case 11164120:
        if (targets) Unit_damage(q.at("board").at(k), id == 11103110 ? 3 : 2, u);
        break;
    case 11104110: {
        int n = 0;
        for (V c : live(hand+p.at("deck"))) n += CARDS.at(c).at("class") == "ニュートラル";
        if (n >= 12) festa_permanent(p, 11104112);
        break;
    }
    case 11111110: festa_buff(u, board.size()+p.at("amulets").size()-1); break;
    case 11113110:
        Game_to_hand(game, p, wild);
        Game_to_hand(game, p, knight);
        break;
    case 11114110:
        mechanics_grant(p, 11114112, 2);
        if (super_evo && p.at("counts").has(11114112)) {
            p.at("counts").pop(11114112);
            p.at("crests").remove(11114112);
            festa_summon(p, snow, 1, true, true);
        }
        break;
    case 11124120: festa_summon(p); break;
    case 11131120: case 11171120: festa_summon(p, knight); break;
    case 11132110:
        if (super_evo)
            for (V v : live(board)) if (snowman(v)) festa_buff(v, 1);
        break;
    case 11132120:
        Game_draw(game, p);
        mechanics_boost(p);
        break;
    case 11133110:
        if (super_evo && expansion_events_earth(game, p, 2)) {
            mechanics_draws(game, p, 2);
            Player_heal(p, 2);
        }
        break;
    case 11134110: mechanics_grant(p, 11134112, 3); break;
    case 11141120:
        for (V v : live(board))
            if (CARDS.at(v.at("id")).at("traits").has("海洋")) assign(v, "hp", v.at("hp")+V(2));
        break;
    case 11142110: p.put("maxpp", std::min(V(10), p.at("maxpp")+V(1))); break;
    case 11144120: amulets_place(game, p, crystal); break;
    case 11152110: if (targets) q.at("board").at(k).put("attack_locked", true); break;
    case 11152120: Game_summon(game, p, 11161120); break;
    case 11154110:
        for (int n = 0; n < (super_evo ? 2 : 1); ++n) {
            Player_damage(p, 1);
            Player_damage(q, 1);
        }
        break;
    case 11154120:
        Player_damage(p, 1);
        Game_to_hand(game, p, 90054110);
        break;
    case 11164110:
        amulets_place(game, p, 90064220);
        if (super_evo) Player_heal(p, 3);
        break;
    case 11172110:
        for (V v : live(board))
            if (CARDS.at(v.at("id")).at("traits").has("人形")) v.put("granted_ward", true);
        break;
    case 11172120: if (targets) Game_summon(game, p, hand.at(k)); break;
    case 11174110:
        if (super_evo)
            for (int c : {90071120, 90071110}) Game_to_hand(game, p, mechanics_modified(c, "bane", 1));
        break;
    }
}

void festa_entry(V p, V u, bool played) {
    if (snowman(u)) {
        V counts = p.at("counts");
        if (counts.has(11124122)) counts.put(11124122, counts.at(11124122)+V(1));
        for (V ally : live(p.at("board").copy())) {
            if (ally.at("id") == 11113110) {
                assign(u, "atk", u.at("atk")+V(1));
                u.put("rush", true);
            }
            if (ally.at("id") == 11122120) Game_draw(game, p);
        }
    }
    if (p.at("crests").has(11174112) && CARDS.at(u.at("id")).at("traits").has("人形")) {
        u.put("storm", true);
        u.put("granted_ward", true);
    }
    if (played) {
        for (V ally : live(p.at("board"))) {
            if (ally.at("id") == 11104120 && !same(ally, u)) {
                V step = ally.at("gift_step");
                if (step == 0) u.put("rush", true);
                if (step == 1) {
                    u.put("granted_ward", true);
                    u.put("barrier", true);
                }
                if (step == 2) festa_buff(u, 3);
                ally.put("gift_step", step+V(1));
            }
        }
    }
}

void festa_attack(V p, V q, V u, V defender) {
    if (p.at("crests").has(11103312) && !p.at("attack_healed")) {
        p.put("attack_healed", true);
        Player_heal(p, 1);
    }
    if (p.at("crests").has(11134112) && snowman(u))
        assign(u, "atk", u.at("atk")+V(1));
    if (u.at("id") == onion) mechanics_boost(p);
    if (u.at("id") == 11153110) {
        Player_damage(p, 1);
        if (defender) {
            u.put("attack_limit", std::max(V(2), u.at("attack_limit")));
            u.put("spent", u.at("attacks") >= u.at("attack_limit"));
        }
    }
    if (u.at("id") == 90074130 && defender) Unit_damage(defender, u.at("atk"), u);
    if (u.at("blizzard")) expansion_events_all_hit(q.at("board"), u.at("atk"), u);
}

void festa_death(V p, V q, V u) {
    if (!u.at("last_words")) return;
    switch (u.at("id").number()) {
    case 11101110: festa_tutor(p, "フォロワー", 2, 2); break;
    case 11111120: Player_damage(q, 6); break;
    case 11131110: mechanics_boost(p); break;
    case 11133110: amulets_add_stack(game, p, "土", 1); break;
    case 11151110: Player_damage(q, 5); break;
    case 90054110: Player_damage(q, 2); break;
    case 90054120: Player_heal(p, 2); break;
    case 11174120: Game_summon(game, p, 11174120); break;
    }
}

void festa_end(V p, V q) {
    for (V u : live(p.at("board").copy())) {
        if (u.at("id") == 11131120) {
            int n = 0;
            for (V v : live(p.at("board"))) n += snowman(v);
            mechanics_boost(p, n);
        } else if (u.at("id") == 11163110) {
            Player_heal(p, u.at("evo") ? 2 : 1);
        } else if (u.at("id") == 11174120) {
            for (V v : live(q.at("board"))) Unit_destroy(v);
        }
    }
    if (p.at("crests").has(11111312))
        for (V v : live(q.at("board"))) assign(v, "hp", v.at("hp")-V(5));
    if (p.at("counts").has(11124122))
        expansion_events_hit(game, q.at("board"), p.at("counts").at(11124122));
    if (p.at("crests").has(11163312)) {
        Game_draw(game, p);
        Player_heal(p, 1);
    }
}

// Lloyd can occupy one slot of a multi-target ability. Apply this after
// eligibility (including aura and health restrictions) and before choosing.
V lloyd_targets(V p, V q, V actions) {
    V slots = seq();
    for (int k = 0; k < q.at("board").size(); ++k)
        if (q.at("board").at(k).at("id") == 90074120) slots.append(k);
    if (!slots) return actions;
    auto priority = [&](V move) {
        V op = move.at(0), j = move.at(1);
        int first = 2, n = 0;
        if (move.at(2).kind == V::List) {
            for (V t : live(move.slice(2)))
                n += t.at(0) == "敵軍" && slots.has(t.at(1));
            return n;
        }
        if (op == "play") {
            V i = p.at("hand").at(j);
            if (i == 10642310) first = 3;
            else if (!ENEMY_TARGET.has(i) &&
                     !seq({10012110, 90021310, 10973310, 10971110, 10762110, 10862310,
                           10672120, 10652310, 11042110}).has(i)) return 0;
        } else if (op == "act") {
            if (!seq({10001210, 10763210, crystal}).has(p.at("amulets").at(j).at("id"))) return 0;
        } else if (op == "evo" || op == "super") {
            V id = p.at("board").at(j).at("id");
            if (EVO.has(id) || seq({10871120, 10933110, 10874120}).has(id)) return 0;
        } else return 0;
        for (int k = first; k < move.size(); ++k) n += slots.has(move.at(k));
        return n;
    };
    std::map<std::pair<std::string, int>, int> best;
    auto key = [](V m) { return std::make_pair(m.at(0).key(), m.at(1).number()); };
    std::vector<int> scores;
    for (V m : live(actions)) {
        int n = m.size() > 2 ? priority(m) : 0;
        scores.push_back(n);
        if (n) best[key(m)] = std::max(n, best[key(m)]);
    }
    V result = seq();
    for (int k = 0; k < actions.size(); ++k) {
        V m = actions.at(k);
        if (m.size() <= 2 || scores[k] == best[key(m)]) result.append(m);
    }
    return result;
}
