V Unit_destroy(V self) {
    if (((self.at("id") != 10654110) &&
         (!((self.at("evo") == 2) && self.get(V("owner"), V()) && owner(self).at("own_turn"))))) {
        assign(self, "hp", 0);
    }
    return {};
}

V Unit_damage(V self, V amount, V source = V()) {
    if (((amount <= 0) ||
         ((self.at("evo") == 2) && self.get(V("owner"), V()) && owner(self).at("own_turn")))) {
        return V(0);
    }
    if (self.at("barrier")) {
        assign(self, "barrier", false);
        return V(0);
    }
    if ((self.at("id") == 10711110)) {
        amount = std::min<V>({3, V(amount)});
    }
    assign(self, "hp", self.at("hp") - amount);
    if (!same(source, V())) {
        assign(source, "hidden", false);
    }
    return amount;
}

V Player_damage(V self, V amount, V source = V()) {
    if ((amount > 0)) {
        assign(self, "hp", self.at("hp") - amount);
        if (!same(source, V())) {
            assign(source, "hidden", false);
        }
    }
    return {};
}

V Player_heal(V self, V amount) {
    V ally, q, restored;
    restored = std::min<V>({V(amount), V((self.at("max_hp") - self.at("hp")))});
    if ((restored <= 0)) {
        return V();
    }
    assign(self, "hp", self.at("hp") + restored);
    if (self.at("own_turn")) {
        for (V a : wb::live(self.at("amulets")))
            if (a.at("id") == 90064220)
                for (V v : wb::live(self.at("board"))) festa_buff(v, 1);
        {
            for (V tmp1 : wb::live(as_list(self.at("board")))) {
                ally = tmp1;
                if (ally.at("id") == 11162110) {
                    q = player(1-root_state().active);
                    expansion_events_hit(game, q.at("board"), 3, ally);
                    Game_deaths(game, self, q);
                }
                if ((ally.at("id") == 10563110)) {
                    Game_summon(game, self, 10061120);
                }
                if ((ally.at("id") == 10963110)) {
                    q = game.at("players").at((V(1) - game.at("active")));
                    if (q.at("board")) {
                        Unit_destroy(rng.choice(q.at("board")));
                    }
                    Game_deaths(game, self, q);
                }
                if ((ally.at("id") == 10961110)) {
                    mechanics_evolve(ally);
                }
            }
        }
        if (((self.at("crests")).has(10744112) && (!self.at("heal_penalty_used")))) {
            assign(self, "heal_penalty_used", true);
            assign(self, "hp", self.at("hp") - V(1));
        }
    }
    return {};
}

V Game_replace(V self, V p, V indexes) {
    V i, old;
    old = ([&]() {
        V tmp1 = seq();
        {
            for (V i : wb::live(indexes)) {
                tmp1.append(p.at("hand").at(i));
            }
        }
        return tmp1;
    }());
    {
        for (V tmp4 : wb::live(indexes)) {
            i = tmp4;
            p.at("hand").put(i, (p.at("deck")).pop());
        }
    }
    (p.at("deck")).extend(old);
    rng.shuffle(p.at("deck"));
    return {};
}

V Game_draw(V self, V p, V neutral = V(false)) {
    V idx, j;
    if (neutral) {
        idx = first(([&]() {
                        V tmp1 = seq();
                        {
                            for (V j : wb::live(range((length(p.at("deck")) - V(1)), (-V(1)), (-V(1))))) {
                                if ((CARDS.at(p.at("deck").at(j)).at("class") == "ニュートラル")) {
                                    tmp1.append(j);
                                }
                            }
                        }
                        return tmp1;
                    }()),
                    V());
        if (same(idx, V())) {
            return V();
        }
    } else if ((!p.at("deck"))) {
        assign(self, "winner", (same(p, self.at("players").at(0)) ? V(1) : V(0)));
        return V();
    } else {
        idx = (-V(1));
    }
    return Game_draw_at(self, p, idx);
}

V Game_draw_at(V self, V p, V idx) {
    V ally, card, delta, q;
    card = (p.at("deck")).pop(idx);
    if ((card == 10522110)) {
        delta = (mechanics_cost(card) - V(3));
        card = mechanics_modified(card, "discount", delta);
        assign(card, "temporary", (card.get(V("temporary"), 0) + delta));
    }
    Game_to_hand(self, p, card);
    if ((p.at("own_turn") && (p.at("crests")).has(10564122) &&
         (range(V(1), 7)).has(mechanics_cost(card)))) {
        Game_summon(self,
                    ((mechanics_cost(card) % V(2))
                         ? V(p)
                         : V(self.at("players").at((V(1) - self.at("active"))))),
                    rng.choice(seq({10061120, 90061110})));
    }
    if (p.at("own_turn")) {
        {
            for (V tmp1 : wb::live(p.at("board"))) {
                ally = tmp1;
                if ((ally.at("id") == 10562120)) {
                    q = self.at("players").at((V(1) - self.at("active")));
                    expansion_events_all_hit(q.at("board"), 1, ally);
                    Game_deaths(self, p, q);
                }
                if ((ally.at("id") == 10561120)) {
                    assign(ally, "rush", true);
                }
            }
        }
    }
    return card;
}

V Game_discard(V self, V p, V k) {
    V c;
    c = (p.at("hand")).pop(k);
    (p.at("grave")).append(integer(c));
    if ((((c == 10641310) && (mechanics_cost(c) == 4)) ||
         ((c == 10643310) && (seq({5, 7})).has(mechanics_cost(c))))) {
        Game_to_hand(self, p,
                     mechanics_modified(integer(c), "discount",
                                        ((CARDS.at(c).at("cost") - mechanics_cost(c)) + V(2))));
    }
    if ((c == 10644120)) {
        Game_summon(self, p, integer(c));
    }
    if ((c == 90044330)) {
        Player_heal(p, 1);
        assign(self.at("players").at((V(1) - self.at("active"))), "hp",
               self.at("players").at((V(1) - self.at("active"))).at("hp") - V(1));
    }
    return c;
}

V Game_banish(V self, V p, V v) {
    V x;
    if ((!any(([&]() {
            V tmp1 = seq();
            {
                for (V x : wb::live(p.at("board"))) {
                    tmp1.append(same(x, v));
                }
            }
            return tmp1;
        }())))) {
        return V();
    }
    replace_all(p.at("board"), ([&]() {
                    V tmp4 = seq();
                    {
                        for (V x : wb::live(p.at("board"))) {
                            if (!same(x, v)) {
                                tmp4.append(x);
                            }
                        }
                    }
                    return tmp4;
                }()));
    remaining_effects_banished(self, p, absolute(v.at("id")), v);
    return {};
}

V Game_silence(V self, V v) {
    V attr, key;
    key = (-absolute(v.at("id")));

    assign(v, "id", key);
    {
        for (V tmp1 :
             wb::live(seq({"hidden", "rush", "drain", "bane", "aura", "intimidate", "barrier", "storm",
                       "granted_ward", "attack_locked", "vanish_at_end", "last_words", "blizzard", "ignore_ward", "requires_overflow"}))) {
            attr = tmp1;
            assign(v, attr, false);
        }
    }
    assign(v, "revivals", 0);
    assign(v, "attack_limit", 1);
    assign(v, "spent", (v.at("attacks") >= 1));
    assign(v, "on_buff", V());
    return {};
}

V Game_make_unit(V c) {
    V attr, unit;
    unit = make_unit(integer(c), CARDS.at(c).at("stats"));
    assign(unit, "fused", boolean(c.get(V("materials"), seq({}))));
    assign(unit, "hp", unit.at("hp") + c.get(V("health_bonus"), 0));
    assign(unit, "atk", unit.at("atk") + c.get(V("attack_bonus"), 0));
    {
        for (V tmp1 : wb::live(seq({"rush", "bane", "storm", "granted_ward"}))) {
            attr = tmp1;
            if (c.get(attr, false)) {
                assign(unit, attr, true);
            }
        }
    }
    assign(unit, "hidden", (CARDS.at(c).at("lines")).has("【潜伏】"));
    assign(unit, "snowman", c.get("snowman", false));
    assign(unit, "barrier", c.get("barrier", false) || (CARDS.at(c).at("lines")).has("【バリア】"));
    return unit;
}

V Game_transform_unit(V self, V p, V k, V c) {
    V unit;
    unit = Game_make_unit(c);
    bind_unit(p, unit);
    if (same(k, V())) {
        (p.at("board")).append(unit);
    } else {
        p.at("board").put(k, unit);
    }
    return unit;
}

V Game_to_hand(V self, V p, V card) {
    if ((card < 0)) {
        card = absolute(card);
    }
    (((length(p.at("hand")) < 9) ? V(p.at("hand")) : V(p.at("grave")))).append(card);
    return {};
}

V Game_start(V self) {
    V a, p, u, unit;
    p = self.at("players").at(self.at("active"));
    V tmp1 = seq({p.at("face"), false});
    assign(p, "last_face", tmp1.at(0));
    assign(p, "face", tmp1.at(1));
    V tmp2 = V(false);
    assign(p, "acted", tmp2);
    assign(p, "evidence_acted", tmp2);
    assign(p, "crest_pp", tmp2);
    V tmp3 = V(false);
    assign(p, "crest_evolved", tmp3);
    assign(p, "orca_given", tmp3);
    assign(p, "experiment_storm", false);
    assign(p, "damaged", false);
    assign(p, "attack_healed", false);
    assign(p, "alice_used", false);
    assign(p, "own_turn", true);
    assign(p, "heal_penalty_used", false);
    assign(self.at("players").at((V(1) - self.at("active"))), "own_turn", false);
    assign(p, "turn", p.at("turn") + V(1));
    if ((p.at("crests")).has(10744112)) {
        assign(p, "hp", p.at("hp") - V(2));
        if ((p.at("hp") <= 0)) {
            assign(self, "winner", (V(1) - self.at("active")));
            return V();
        }
    }
    assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
    assign(p, "pp", p.at("maxpp"));
    if (((self.at("active") == 1) && (p.at("turn") == 6))) {
        assign(p, "extra", true);
    }
    assign(p, "evolved", false);
    assign(p, "combo", 0);
    {
        for (V tmp5 : wb::live(p.at("board"))) {
            u = tmp5;
            V tmp4 = V(false);
            assign(u, "spent", tmp4);
            assign(u, "fresh", tmp4);
            assign(u, "attacks", 0);
            assign(u, "spell_used", false);
        }
    }
    if (p.at("crests").has(11134112)) festa_summon(p, onion);
    if ((p.at("crests")).has(11012312)) {
        Game_summon(self, p, 11012110);
    }
    if ((p.at("crests")).has(11064112)) {
        Game_summon(self, p, 90061140);
    }
    if ((p.at("crests")).has(11063312)) {
        Player_heal(p, 1);
        Game_to_hand(self, p, 90001210);
    }
    if ((p.at("crests")).has(10574112)) {
        remaining_effects_sloth(self, p, p.at("sloth_used"), true);
    }
    {
        for (V tmp7 : wb::live(as_list(p.at("board")))) {
            unit = tmp7;
            if ((unit.at("id") == 10574110)) {
                if ((!unit.has("sloth_used"))) {
                    assign(unit, "sloth_used", as_set());
                }
                remaining_effects_sloth(self, p, unit.at("sloth_used"), false);
            }
        }
    }
    Game_deaths(self, p, self.at("players").at((V(1) - self.at("active"))));
    mechanics_tick(self, p);
    {
        for (V tmp9 : wb::live(as_list(p.at("amulets")))) {
            a = tmp9;
            if (!same(self.at("winner"), V())) {
                return V();
            }
            assign(a, "used", false);
            if ((!(p.at("amulets")).has(a) || (STACK).has(a.at("id")) || (PERMANENT).has(a.at("id")))) {
                continue;
            }
            amulets_decrease(self, p, self.at("players").at((V(1) - self.at("active"))), a, 1);
        }
    }
    if (!same(self.at("winner"), V())) {
        return V();
    }
    Game_draw(self, p);
    Game_deaths(self, p, self.at("players").at((V(1) - self.at("active"))));
    return {};
}

V Game_moves(V self) {
    V a, blockers, charge, form, guards, i, j, k, modes, out, p, q, selectable, storm, targets, u, v,
        visible;
    const auto &state = static_cast<const GameState &>(self.state());
    if (state.winner.kind != V::Nil) {
        return seq({});
    }
    p = state.players.at(state.active);
    q = state.players.at(1 - state.active);
    const auto &acting = static_cast<const PlayerState &>(p.state());
    const auto &opposing = static_cast<const PlayerState &>(q.state());
    out = seq({seq({"end"})});
    collect_fusions(p);
    {
        for (V tmp11 : wb::live(enumerate(acting.amulets))) {
            j = tmp11.at(0);
            a = tmp11.at(1);
            charge = RULES.at(a.at("id")).at(1);
            if ((a.at("used") || same(charge, V()) || (V(acting.pp) < charge))) {
                continue;
            }
            if ((seq({10001210, 10763210, 11144122})).has(a.at("id"))) {
                targets = ([&]() {
                    V tmp2 = seq();
                    {
                        for (V tmp5 : wb::live(enumerate(opposing.board))) {
                            V k = tmp5.at(0);
                            V v = tmp5.at(1);
                            if (((!v.at("hidden")) && (!v.at("aura")) &&
                                 !(CARDS.at(v.at("id")).at("lines"))
                                      .has("【オーラ】"))) {
                                tmp2.append(k);
                            }
                        }
                    }
                    return tmp2;
                }());
            } else if ((a.at("id") == 10002210)) {
                targets = range(length(acting.board));
            } else if ((seq({10602210, 10761210, 10703210})).has(a.at("id"))) {
                targets = range(length(acting.hand));
            } else {
                targets = V();
            }
            if (same(targets, V())) {
                (out).append(seq({"act", j}));
            } else {
                (out).extend(fallback(([&]() {
                                          V tmp6 = seq();
                                          {
                                              for (V k : wb::live(targets)) {
                                                  tmp6.append(seq({"act", j, k}));
                                              }
                                          }
                                          return tmp6;
                                      }()),
                                      [&]() -> V { return seq({seq({"act", j})}); }));
            }
        }
    }
    if (acting.extra) {
        (out).append(seq({"extra"}));
    }
    selectable = ([&]() {
        V tmp12 = seq();
        {
            for (V tmp15 : wb::live(enumerate(opposing.board))) {
                V j = tmp15.at(0);
                V v = tmp15.at(1);
                if (((!v.at("hidden")) && (!v.at("aura")) &&
                     !(CARDS.at(v.at("id")).at("lines")).has("【オーラ】"))) {
                    tmp12.append(j);
                }
            }
        }
        return tmp12;
    }());
    {
        for (V tmp44 : wb::live(enumerate(acting.hand))) {
            j = tmp44.at(0);
            i = tmp44.at(1);
            if (((ALTERNATE).has(i) && (V(acting.pp) < mechanics_cost(i)))) {
                form = ALTERNATE.at(i);
                if (((V(acting.pp) >= CARDS.at(form).at("cost")) &&
                     (!(CRYSTALS).has(form) || (length((acting.board + acting.amulets)) < 5)))) {
                    (out).append(seq({"alternative", j}));
                }
                continue;
            }
            if (((CORES).has(i) || (mechanics_cost(i) > V(acting.pp)))) {
                continue;
            }
            if (((acting.crests).has(10554112) && (CARDS.at(i).at("type") == "フォロワー"))) {
                if ((length((acting.board + acting.amulets)) < 5)) {
                    (out).append(seq({"play", j}));
                }
                continue;
            }
            if ((PLAY).has(i)) {
                (out).extend(chosen_effects_options(p, q, i, "play", j, selectable));
                continue;
            }
            if ((mode_ids).has(i)) {
                if (((CARDS.at(i).at("type") == "スペル") ||
                     (length((acting.board + acting.amulets)) < 5))) {
                    (out).extend(([&]() {
                        V tmp16 = seq();
                        {
                            for (V modes : wb::live(card_modes_selections(i, p))) {
                                tmp16.append((seq({"play", j}) + modes));
                            }
                        }
                        return tmp16;
                    }()));
                }
                continue;
            }
            if ((target_ids).has(i)) {
                (out).extend(target_cards_options(p, q, j, selectable));
                continue;
            }
            if ((seq({10653310, 90021350, 11103310})).has(i)) {
                (out).extend(([&]() {
                    V tmp19 = seq();
                    {
                        for (V k : wb::live(seq({0, 1}))) {
                            tmp19.append(seq({"play", j, k}));
                        }
                    }
                    return tmp19;
                }()));
                continue;
            }
            if ((i == 10531310)) {
                (out).extend(([&]() {
                    V tmp22 = seq();
                    {
                        for (V k : wb::live(range(length(acting.hand)))) {
                            if ((k != j)) {
                                tmp22.append(seq({"play", j, k}));
                            }
                        }
                    }
                    return tmp22;
                }()));
                continue;
            }
            if ((seq({10052310, 10632310, 10012310})).has(i)) {
                targets = ([&]() {
                    V tmp25 = seq();
                    {
                        for (V tmp28 : wb::live(enumerate(acting.board))) {
                            V k = tmp28.at(0);
                            V u = tmp28.at(1);
                            if (((i != 10632310) || (absolute(u.at("id")) == 10631110))) {
                                tmp25.append(k);
                            }
                        }
                    }
                    return tmp25;
                }());
                if ((i == 10012310)) {
                    (targets).extend(([&]() {
                        V tmp29 = seq();
                        {
                            for (V k : wb::live(range(length(acting.amulets)))) {
                                tmp29.append((length(acting.board) + k));
                            }
                        }
                        return tmp29;
                    }()));
                }
                (out).extend(fallback(([&]() {
                                          V tmp32 = seq();
                                          {
                                              for (V k : wb::live(targets)) {
                                                  tmp32.append(seq({"play", j, k}));
                                              }
                                          }
                                          return tmp32;
                                      }()),
                                      [&]() -> V {
                                          return ((CARDS.at(i).at("type") != "スペル")
                                                      ? V(seq({seq({"play", j})}))
                                                      : V(seq({})));
                                      }));
                continue;
            }
            if (((ENEMY_TARGET).has(i) || ((i == 10012110) && (p.at("combo") >= 2)))) {
                if (((CARDS.at(i).at("type") != "スペル") &&
                     (length((acting.board + acting.amulets)) >= 5))) {
                    continue;
                }
                targets = as_list(selectable);
                if ((i == 10701310)) {
                    (targets).extend(([&]() {
                        V tmp35 = seq();
                        {
                            for (V tmp38 : wb::live(enumerate(opposing.amulets))) {
                                V k = tmp38.at(0);
                                V a = tmp38.at(1);
                                if (amulets_enemy_selectable(a)) {
                                    tmp35.append((length(opposing.board) + k));
                                }
                            }
                        }
                        return tmp35;
                    }()));
                }
                (out).extend(fallback(([&]() {
                                          V tmp39 = seq();
                                          {
                                              for (V k : wb::live(targets)) {
                                                  tmp39.append(seq({"play", j, k}));
                                              }
                                          }
                                          return tmp39;
                                      }()),
                                      [&]() -> V {
                                          return ((CARDS.at(i).at("type") != "スペル")
                                                      ? V(seq({seq({"play", j})}))
                                                      : V(seq({})));
                                      }));
            } else if (((CARDS.at(i).at("type") == "スペル") ||
                        ((length(acting.board) + length(acting.amulets)) < 5))) {
                (out).append(seq({"play", j}));
            }
        }
    }

    visible = ([&]() {
        V tmp45 = seq();
        {
            for (V tmp48 : wb::live(enumerate(opposing.board))) {
                V j = tmp48.at(0);
                V v = tmp48.at(1);
                if (((!v.at("hidden")) && (!v.at("intimidate")) &&
                     !(CARDS.at(v.at("id")).at("lines")).has("【威圧】"))) {
                    tmp45.append(j);
                }
            }
        }
        return tmp45;
    }());
    guards = ([&]() {
        V tmp49 = seq();
        {
            for (V tmp52 : wb::live(enumerate(opposing.board))) {
                V j = tmp52.at(0);
                V u = tmp52.at(1);
                if (((visible).has(j) &&
                     (u.at("granted_ward") ||
                      ((!u.at("lost_ward")) &&
                       (CARDS.at(u.at("id")).at("lines")).has("【守護】"))))) {
                    tmp49.append(j);
                }
            }
        }
        return tmp49;
    }());
    {
        for (V tmp58 : wb::live(enumerate(acting.board))) {
            j = tmp58.at(0);
            u = tmp58.at(1);
            if (((!p.at("evolved")) && (!u.at("evo")))) {
                if ((p.at("ep") && (p.at("turn") >= (V(5) - self.at("active"))))) {
                    (out).extend(Game_evolution_moves(self, "evo", j, u, p, selectable));
                }
                if ((p.at("sep") && (p.at("turn") >= (V(7) - self.at("active"))))) {
                    (out).extend(Game_evolution_moves(self, "super", j, u, p, selectable));
                }
            }
            if ((u.at("spent") || u.at("attack_locked") ||
                 (seq({10523110, 11064120})).has(u.at("id")))) {
                continue;
            }
            if (u.at("requires_overflow") && acting.maxpp < 7) continue;
            storm =
                (u.at("storm") || (CARDS.at(u.at("id")).at("lines")).has("【疾走】"));
            blockers = ((seq({10851110, 10944110, 11124110})).has(u.at("id")) || u.at("ignore_ward") ? V(seq({})) : V(guards));
            if (((!u.at("fresh")) || storm || u.at("evo") || u.at("rush") ||
                 (CARDS.at(u.at("id")).at("lines")).has("【突進】"))) {
                (out).extend(([&]() {
                    V tmp53 = seq();
                    {
                        V tmp54 = fallback(blockers, [&]() -> V { return visible; });
                        for (int tmp55 = 0; tmp55 < tmp54.size(); ++tmp55) {
                            V k = tmp54.data->seq.at(tmp55);
                            tmp53.append(seq({"attack", j, k}));
                        }
                    }
                    return tmp53;
                }()));
            }
            if (((!blockers) && (storm || (!u.at("fresh"))))) {
                (out).append(seq({"attack", j, (-V(1))}));
            }
        }
    }
    return lloyd_targets(p, q, out);
}

V Game_evolution_moves(V self, V action, V j, V unit, V player, V enemies) {
    V board, k, modes, selection, targets, v, amount_count;
    if (chosen_effects_domain(unit.at("id"), action)) {
        return chosen_effects_options(player, self.at("players").at((V(1) - self.at("active"))),
                                      unit.at("id"), action, j, enemies);
    }
    if ((EVO).has(unit.at("id"))) {
        return ([&]() {
            V tmp1 = seq();
            {
                for (V modes : wb::live(card_modes_selections(unit.at("id"), player))) {
                    tmp1.append((seq({action, j}) + modes));
                }
            }
            return tmp1;
        }());
    }
    if (((action == "super") && (unit.at("id") == 10933110) && unit.at("fused"))) {
        return fallback(([&]() {
                            V tmp4 = seq();
                            {
                                for (V tmp7 : wb::live(enumerate(player.at("board")))) {
                                    V k = tmp7.at(0);
                                    V v = tmp7.at(1);
                                    if ((absolute(v.at("id")) == 10931110)) {
                                        tmp4.append(seq({action, j, k}));
                                    }
                                }
                            }
                            return tmp4;
                        }()),
                        [&]() -> V { return seq({seq({action, j})}); });
    }
    if ((unit.at("id") == 10874120)) {
        return fallback(([&]() {
                            V tmp8 = seq();
                            {
                                for (V tmp11 : wb::live(enumerate(player.at("board")))) {
                                    V k = tmp11.at(0);
                                    V v = tmp11.at(1);
                                    if (((k != j) && (!v.at("evo")))) {
                                        tmp8.append(seq({action, j, k}));
                                    }
                                }
                            }
                            return tmp8;
                        }()),
                        [&]() -> V { return seq({seq({action, j})}); });
    }
    targets = enemies;
    if ((seq({10042110, 10062110})).has(unit.at("id"))) {
        if ((action == "super")) {
            return seq({seq({action, j})});
        }
        if ((unit.at("id") == 10062110)) {
            board = self.at("players").at((V(1) - self.at("active"))).at("board");
            targets = ([&]() {
                V tmp12 = seq();
                {
                    for (V k : wb::live(enemies)) {
                        if ((board.at(k).at("hp") <= 3)) {
                            tmp12.append(k);
                        }
                    }
                }
                return tmp12;
            }());
        }
        amount_count = 1;
    } else if ((seq({10712120, 10552120, 11002110, 10731120, 10752110, 10831110, 10923110, 10722120,
                     10821120, 11043110, 10652120, 10722110, 10561110, 10861130, 10663110, 10622110,
                     10751120}))
                   .has(unit.at("id"))) {
        amount_count = 1;
    } else if ((unit.at("id") == 10541110)) {
        amount_count = ((action == "super") ? V(2) : V(1));
    } else if (((action == "super") &&
                (seq({10764120, 10012120, 10614110, 10724120, 10862110})).has(unit.at("id")))) {
        amount_count = 1;
    } else if (((action == "super") && (unit.at("id") == 10871120))) {
        amount_count = 1;
        targets = ([&]() {
            V tmp15 = seq();
            {
                for (V k : wb::live(range(length(player.at("board"))))) {
                    if ((k != j)) {
                        tmp15.append(k);
                    }
                }
            }
            return tmp15;
        }());
    } else {
        return seq({seq({action, j})});
    }
    return ([&]() {
        V tmp18 = seq();
        {
            for (V selection :
                 wb::live(combinations(targets, std::min<V>({V(amount_count), V(length(targets))})))) {
                tmp18.append((seq({action, j}) + selection));
            }
        }
        return tmp18;
    }());
    return {};
}

V Game_evolution_triggers(V self, V p, V u) {
    V ally, c, enemy, guards, k, live, q, v, unused;
    if (p.at("own_turn") && p.at("crests").has(11104112) && !p.at("alice_used") &&
        CARDS.at(u.at("id")).at("class") == "ニュートラル") {
        p.put("alice_used", true);
        for (V unit : wb::live(p.at("board").copy())) festa_buff(unit, 1);
        p.put("ep", std::min(V(2), p.at("ep")+V(1)));
    }
    if ((u.at("id") == 10461120)) {
        assign(u, "attack_locked", true);
    }

    q = (same(p, self.at("players").at(0)) ? V(self.at("players").at(1)) : V(self.at("players").at(0)));
    {
        for (V tmp3 : wb::live(enumerate(p.at("hand")))) {
            k = tmp3.at(0);
            c = tmp3.at(1);
            if ((c == 10612310)) {
                p.at("hand").put(k, mechanics_modified(c, "discount", 1));
            }
            if (((u.at("evo") == 2) && (c == 10862120))) {
                p.at("hand").put(k, mechanics_modified(c, "discount", 3));
            }
            if (((u.at("evo") == 2) && (c == 10721110))) {
                p.at("hand").put(k, mechanics_modified(c, "discount", (mechanics_cost(c) - V(1))));
            }
        }
    }
    if (((u.at("id") == 10554110) && (u.at("evo") == 2) && !(p.at("crests")).has((u.at("id") + V(2))) &&
         (length(p.at("crests")) < 5))) {
        (p.at("crests")).append((u.at("id") + V(2)));
    }
    {
        for (V tmp4 : wb::live(as_list(p.at("board")))) {
            ally = tmp4;
            if ((ally.at("id") == 10613110)) {
                Player_heal(p, 1);
            }
        }
    }
    if ((p.at("faith_cards")).has(10614120)) {
        assign(p, "faith", p.at("faith") + V(1));
    }
    if (p.at("evo_faith")) {
        assign(q, "hp", q.at("hp") - p.at("evo_faith"));
    }
    if ((u.at("id") == 10554110)) {
        live = ([&]() {
            V tmp6 = seq();
            {
                for (V v : wb::live((p.at("board") + q.at("board")))) {
                    if (!same(v, u)) {
                        tmp6.append(v);
                    }
                }
            }
            return tmp6;
        }());
        {
            for (V tmp9 : wb::live(rng.sample(live, std::min<V>({6, V(length(live))})))) {
                v = tmp9;
                Unit_destroy(v);
            }
        }
    }
    if ((u.at("id") == 10653110)) {
        ally = Game_summon(self, p, 90051120);
        if (ally) {
            mechanics_evolve(ally);
        }
    }
    if ((u.at("id") == 10724110)) {
        {
            for (V tmp11 : wb::live(range(V(2)))) {
                unused = tmp11;
                Game_summon(self, p, 90021120);
            }
        }
    }
    if ((u.at("id") == 10863110)) {
        {
            for (V tmp13 : wb::live(range(V(2)))) {
                unused = tmp13;
                expansion_events_hit(self, q.at("board"), 1, u);
            }
        }
    }
    if ((u.at("id") == 10874110)) {
        guards = ([&]() {
            V tmp15 = seq();
            {
                for (V v : wb::live(q.at("board"))) {
                    if ((v.at("granted_ward") ||
                         ((!v.at("lost_ward")) &&
                          (CARDS.at(v.at("id")).at("lines")).has("【守護】")))) {
                        tmp15.append(v);
                    }
                }
            }
            return tmp15;
        }());
        {
            for (V tmp18 : wb::live(rng.sample(guards, std::min<V>({2, V(length(guards))})))) {
                v = tmp18;
                Unit_destroy(v);
            }
        }
    }
    if ((u.at("id") == 10654120)) {
        Game_to_hand(self, p, 90054330);
    }
    if ((u.at("id") == 10642120)) {
        {
            for (V tmp20 : wb::live(q.at("board"))) {
                enemy = tmp20;
                deal_damage(enemy, 3, u);
            }
        }
        deal_damage(q, 3, u);
        Game_deaths(self, p, q);
    }
    return {};
}

V Game_summon(V self, V p, V i, V copy_from = V()) {
    V a, ally, c, card, k, key, other, trap, unit, value, was_played;
    if (((i < 0) && same(copy_from, V()))) {
        i = absolute(i);
    }
    if (((length(p.at("board")) + length(p.at("amulets"))) < 5)) {
        unit = Game_make_unit(i);
        was_played = same(self.get(V("play_source"), V()), i);
        if (!same(copy_from, V())) {
            {
                for (V tmp3 : wb::live((copy_from).items())) {
                    key = tmp3.at(0);
                    value = tmp3.at(1);
                    if (!(seq({"owner", "on_buff", "on_evolution", "fresh", "spent", "attacks"}))
                             .has(key)) {
                        assign(unit, key, (value.kind == V::Set ? V((value).copy()) : V(value)));
                    }
                }
            }
        }
        if (was_played) {
            assign(self, "play_source", V());
            if ((p.at("crests")).has(11004112)) {
                assign(unit, "revivals", unit.at("revivals") + V(1));
                assign(unit, "attack_locked", true);
            }
        }
        if (((i == 10931110) && p.at("own_turn") && (p.at("crests")).has(10934112) &&
             (!p.at("experiment_storm")))) {
            V tmp4 = V(true);
            assign(unit, "storm", tmp4);
            assign(p, "experiment_storm", tmp4);
        }
        if ((CARDS.at(i).at("traits")).has("アーティファクト")) {
            (p.at("artifacts")).add(integer(i));
        }
        if ((!was_played)) {
            assign(p, "rally", p.at("rally") + V(1));
        }
        (p.at("board")).append(unit);
        bind_unit(p, unit);
        {
            for (V tmp5 : wb::live(p.at("amulets"))) {
                a = tmp5;
                if ((a.at("id") == 10022210)) {
                    assign(unit, "atk", unit.at("atk") + V(1));
                    assign(unit, "hp", unit.at("hp") + V(1));
                }
            }
        }
        if (((p.at("crests")).has(10841132) && (CARDS.at(i).at("traits")).has("海洋"))) {
            assign(unit, "atk", unit.at("atk") + V(1));
            assign(unit, "hp", unit.at("hp") + V(1));
        }
        if ((i == 10631110)) {
            if ((p.at("faith_cards")).has(10634120)) {
                assign(p, "faith", p.at("faith") + V(1));
            }
            {
                for (V tmp9 : wb::live(enumerate(p.at("hand")))) {
                    k = tmp9.at(0);
                    c = tmp9.at(1);
                    if ((c == 10634120)) {
                        p.at("hand").put(k, mechanics_modified(c, "discount", 1));
                    }
                }
            }
        }
        if ((i == 10844110)) {
            assign(p, "drakes", p.at("drakes") + V(1));
        }
        {
            for (V tmp10 : wb::live(as_list(p.at("board")))) {
                ally = tmp10;
                if (((ally.at("id") == 10753110) && (CARDS.at(i).at("traits")).has("死者"))) {
                    assign(unit, "storm", true);
                }
                if (((ally.at("id") == 10724110) && !same(ally, unit) && p.at("own_turn"))) {
                    assign(unit, "rush", true);
                }
                if (((ally.at("id") == 10533110) && (CARDS.at(i).at("traits")).has("ゴーレム") &&
                     expansion_events_earth(self, p, 1))) {
                    mechanics_evolve(unit);
                }
            }
        }
        if ((p.at("own_turn") && (p.at("crests")).has(10724112))) {
            assign(self.at("players").at((V(1) - self.at("active"))), "hp",
                   self.at("players").at((V(1) - self.at("active"))).at("hp") - V(1));
        }
        if ((CARDS.at(i).at("cost") >= 5)) {
            {
                for (V tmp14 : wb::live(enumerate(p.at("hand")))) {
                    k = tmp14.at(0);
                    c = tmp14.at(1);
                    if ((c == 10673310)) {
                        card = mechanics_modified(c, "discount", 1);
                        assign(card, "temporary", (c.get(V("temporary"), 0) + V(1)));
                        p.at("hand").put(k, card);
                    }
                }
            }
        }
        festa_entry(p, unit, bool(was_played));
        extra_cards_on_entry(self, p, unit);
        if ((was_played && (p.at("crests")).has(10974112) && (!p.at("crest_evolved")))) {
            assign(p, "crest_evolved", true);
            mechanics_evolve(unit);
        }
        other = (same(p, self.at("players").at(0)) ? V(self.at("players").at(1))
                                                   : V(self.at("players").at(0)));
        {
            for (V tmp15 : wb::live(as_list(other.at("amulets")))) {
                trap = tmp15;
                if ((trap.at("id") == 10911210)) {
                    Unit_destroy(unit);
                    amulets_decrease(self, other, p, trap, std::max<V>({V(trap.at("count")), 1}));
                }
            }
        }
        return unit;
    }
    return {};
}

V Game_deaths(V self, V p, V q) {
    V fallen, leader, other, owner, player, unit, v, unused, watcher, x;
    fallen = seq({});
    {
        for (V tmp8 : wb::live(seq({seq({p, q}), seq({q, p})}))) {
            owner = tmp8.at(0);
            other = tmp8.at(1);
            {
                for (V tmp4 : wb::live(owner.at("board").slice(0))) {
                    unit = tmp4;
                    if ((unit.at("hp") <= 0)) {
                        assign(owner, "board", ([&]() {
                                   V tmp1 = seq();
                                   {
                                       for (V x : wb::live(owner.at("board"))) {
                                           if (!same(x, unit)) {
                                               tmp1.append(x);
                                           }
                                       }
                                   }
                                   return tmp1;
                               }()));
                        if ((unit.at("id") == 90051130)) {
                            remaining_effects_banished(self, owner, unit.at("id"), unit);
                            continue;
                        }
                        (owner.at("destroyed_followers")).append(absolute(unit.at("id")));
                        (owner.at("grave")).append(absolute(unit.at("id")));
                        (fallen).append(seq({unit, owner, other}));
                    }
                }
            }
        }
    }
    {
        for (V tmp19 : wb::live(fallen)) {
            unit = tmp19.at(0);
            owner = tmp19.at(1);
            other = tmp19.at(2);
            if ((!same(self.at("winner"), V()) || (std::min<V>({V(p.at("hp")), V(q.at("hp"))}) <= 0))) {
                break;
            }
            if ((absolute(unit.at("id")) == 90051110)) {
                {
                    for (V tmp11 : wb::live(seq({p, q}))) {
                        leader = tmp11;
                        {
                            for (V tmp9 : wb::live(as_list(leader.at("board")))) {
                                watcher = tmp9;
                                if ((watcher.at("id") == 10553110)) {
                                    Player_heal(leader, 1);
                                }
                            }
                        }
                    }
                }
            }
            festa_death(owner, other, unit);
            mechanics_event(self, "death", owner, other, unit.at("id"), unit);
            {
                for (V tmp13 : wb::live(range(unit.at("revivals")))) {
                    unused = tmp13;
                    Game_summon(self, owner, unit.at("id"));
                }
            }
            if ((seq({10001120, 10021120})).has(unit.at("id"))) {
                Game_draw(self, owner);
            }
            if ((unit.at("id") == 10601110)) {
                assign(other, "hp", other.at("hp") - V(1));
            }
            if ((unit.at("id") == 10651110)) {
                Game_draw(self, owner);
                assign(owner, "hp", owner.at("hp") - V(1));
            }
            if ((unit.at("id") == 11051120)) {
                assign(owner, "hp", owner.at("hp") - V(2));
            }
            if ((unit.at("id") == 10841120)) {
                {
                    for (V tmp15 : wb::live(range(V(3)))) {
                        unused = tmp15;
                        if (same(self.at("winner"), V())) {
                            Game_draw(self, owner);
                        }
                    }
                }
            }
            if ((unit.at("id") == 10022110)) {
                Game_summon(self, owner, KNIGHT);
            }
        }
    }
    if ((fallen && same(self.at("winner"), V()) && (std::min<V>({V(p.at("hp")), V(q.at("hp"))}) > 0) &&
         any(([&]() {
             V tmp20 = seq();
             {
                 for (V player : wb::live(seq({p, q}))) {
                     {
                         for (V v : wb::live(player.at("board"))) {
                             tmp20.append((v.at("hp") <= 0));
                         }
                     }
                 }
             }
             return tmp20;
         }())))) {
        Game_deaths(self, p, q);
    }
    return {};
}

V Game_apply_legal(V self, V m) {
    V a, active, ally, boost, c, card, charge, damage, dealt, defender, drain, drawn, enemy,
        enhanced_cost, form, i, idx, j, k, live, matching_cost, matching_one, op, other, own, p, paid, q,
        returned, selected_enemy, super_evo, suppressed, target, targets, token, tokens, trigger_march,
        u, unit, v, unused, value, was_enhanced;
    const auto &state = static_cast<const GameState &>(self.state());
    p = state.players.at(state.active);
    q = state.players.at(1 - state.active);
    op = m.at(0);
    if ((op == "fuse")) {
        fusion_apply(self, p, q, m.at(1), m.slice(2));
    } else if ((op == "act")) {
        a = p.at("amulets").at(m.at(1));
        charge = RULES.at(a.at("id")).at(1);
        assign(p, "pp", p.at("pp") - charge);
        assign(a, "used", true);
        if ((a.at("id") == 10703210)) {
            if ((length(m) > 2)) {
                Game_discard(self, p, m.at(2));
            }
            assign(a, "count", a.at("count") + V(1));
        } else if ((PERMANENT).has(a.at("id"))) {
            amulets_permanent_act(self, p, q, a, m.slice(2));
        } else if ((STACK).has(a.at("id"))) {
            if ((STACK.at(a.at("id")) == "土")) {
                assign(a, "count", a.at("count") + V(1));
            } else {
                Game_draw(self, p);
                amulets_add_stack(self, p, "証拠", (-V(1)));
            }
        } else {
            amulets_decrease(self, p, q, a, charge);
        }
        expansion_events_after_act(self, p, q, a);
        rotation_more_after_act(self, p, q);
        {
            for (V tmp2 : wb::live(p.at("board"))) {
                unit = tmp2;
                if ((unit.at("id") == 11031110)) {
                    assign(unit, "atk", unit.at("atk") + V(1));
                    assign(unit, "hp", unit.at("hp") + V(1));
                }
                if ((unit.at("id") == 10062120)) {
                    assign(unit, "storm", true);
                }
            }
        }
    } else if ((op == "end")) {
        {
            for (V tmp4 : wb::live(p.at("amulets"))) {
                a = tmp4;
                if ((a.at("id") == 10072210)) {
                    Game_to_hand(self, p, 90071110);
                }
            }
        }
        {
            for (V tmp6 : wb::live(as_list(p.at("board")))) {
                u = tmp6;
                mechanics_event(self, "end", p, q, u.at("id"), u);
            }
        }
        festa_end(p, q);
        if ((p.at("hp") <= 12)) {
            {
                for (V tmp10 : wb::live(enumerate(p.at("hand")))) {
                    k = tmp10.at(0);
                    c = tmp10.at(1);
                    if ((c == 10954120)) {
                        p.at("hand").put(k, mechanics_modified(c, "discount", 1));
                    }
                }
            }
        }
        if ((p.at("crests")).has(11024122)) {
            c = seq({90021310, 90021320}).at((p.at("gold_mode") % V(2)));
            Game_to_hand(self, p, mechanics_modified(c, "discount", CARDS.at(c).at("cost")));
            assign(p, "gold_mode", p.at("gold_mode") + V(1));
        }
        if ((p.at("crests")).has(10524122)) {
            Game_to_hand(self, p, 90021350);
        }
        late_events_end(self, p, q);
        rotation_more_end_effects(self, p, q);
        if ((p.at("crests")).has(10744122)) {
            Game_summon(self, p, 90041120);
        }
        {
            for (V tmp11 : wb::live(q.at("board"))) {
                u = tmp11;
                if ((seq({90071110, 90071120})).has(u.at("id"))) {
                    Unit_destroy(u);
                }
            }
        }
        Game_deaths(self, p, q);
        if (!same(self.at("winner"), V())) {
            return V();
        }
        {
            for (V tmp13 : wb::live(p.at("board"))) {
                ally = tmp13;
                assign(ally, "attack_locked", false);
                assign(ally, "atk", ally.at("atk") - ally.get(V("orca_bonus"), 0));
                assign(ally, "orca_bonus", 0);
                assign(ally, "attack_limit",
                       (((ally.at("id") == 10654110) && (ally.at("evo") == 2))
                            ? V(3)
                            : V((ally.get(V("double_attack"), false) ? V(2) : V(1)))));
            }
        }
        {
            for (V tmp15 : wb::live(q.at("board"))) {
                enemy = tmp15;
                if ((enemy.at("id") == 10962110)) {
                    assign(enemy, "hidden", false);
                }
            }
        }
        if ((std::min<V>({V(p.at("hp")), V(q.at("hp"))}) > 0)) {
            assign(self, "active", (V(1) - self.at("active")));
            Game_start(self);
        }
    } else if ((op == "extra")) {
        assign(p, "extra", false);
        assign(p, "pp", p.at("pp") + V(1));
    } else if ((seq({"play", "alternative"})).has(op)) {
        i = (p.at("hand")).pop(m.at(1));
        if ((op == "alternative")) {
            i = ALTERNATE.at(i);
        }
        assign(self, "play_source", i);
        (p.at("played_costs")).add(CARDS.at(i).at("cost"));
        matching_one = any(([&]() {
            V tmp17 = seq();
            {
                for (V v :
                     wb::live((((p.at("board") + q.at("board")) + p.at("amulets")) + q.at("amulets")))) {
                    tmp17.append((CARDS.at(v.at("id")).at("cost") == 1));
                }
            }
            return tmp17;
        }()));
        matching_cost = any(([&]() {
            V tmp20 = seq();
            {
                for (V v :
                     wb::live((((p.at("board") + q.at("board")) + p.at("amulets")) + q.at("amulets")))) {
                    tmp20.append((CARDS.at(v.at("id")).at("cost") == CARDS.at(i).at("cost")));
                }
            }
            return tmp20;
        }()));
        {
            for (V tmp25 : wb::live(enumerate(p.at("hand")))) {
                k = tmp25.at(0);
                c = tmp25.at(1);
                if ((c == 10914120)) {
                    card = mechanics_modified(c, "discount", 1);
                    assign(card, "temporary", (c.get(V("temporary"), 0) + V(1)));
                    p.at("hand").put(k, card);
                }
            }
        }
        assign(p, "combo", p.at("combo") + V(1));
        suppressed = ((p.at("crests")).has(10554112) && (CARDS.at(i).at("type") == "フォロワー"));
        enhanced_cost = maximum(([&]() {
                                    V tmp26 = seq();
                                    {
                                        for (V value : wb::live(ENHANCES.at(i))) {
                                            if ((value <= p.at("pp"))) {
                                                tmp26.append(value);
                                            }
                                        }
                                    }
                                    return tmp26;
                                }()),
                                0);
        was_enhanced = boolean((enhanced_cost && (!suppressed)));
        paid = (was_enhanced ? V(enhanced_cost) : V(mechanics_cost(i)));
        trigger_march = ((p.at("crests")).has(10622312) && was_enhanced);
        form = "normal";
        if ((op == "alternative")) {
            form = ((CRYSTALS).has(i) ? V("crystallize") : V("accelerate"));
        } else if (was_enhanced) {
            form = "enhance";
        }
        assign(self, "last_public_play",
               seq({integer(((op == "alternative") ? V(FORM_PARENT.at(i)) : V(i))), integer(i), form,
                    paid}));
        assign(p, "pp", p.at("pp") - paid);
        if ((CARDS.at(i).at("type") == "スペル")) {
            if ((i != 10651310)) {
                (p.at("grave")).append(integer(i));
            }
            mechanics_boost(p);
            {
                for (V tmp29 : wb::live(p.at("board"))) {
                    unit = tmp29;
                    if ((unit.at("id") == 10572120)) {
                        mechanics_evolve(unit);
                    }
                }
            }
        }
        std::vector<V> watchers;
        for (V watcher : wb::live(p.at("board")))
            if (watcher.at("id") == 11114120) watchers.push_back(watcher);
        if (suppressed) {
            ally = Game_summon(self, p, i);
            if (ally) {
                mechanics_evolve(ally);
            }
        } else if (i.number()/100000 == 111 && i != crystal) {
            festa_play(p, q, i, m.at(1), m.slice(2), paid);
            Game_deaths(self, p, q);
        } else if ((PLAY).has(i)) {
            chosen_effects_resolve(self, p, q, i, "play", m.at(1), m.slice(2));
        } else if ((mode_ids).has(i)) {
            u = ((CARDS.at(i).at("type") == "フォロワー") ? V(Game_summon(self, p, i)) : V());
            card_modes_apply(self, p, q, i, u, m.slice(2));
        } else if ((target_ids).has(i)) {
            target_cards_resolve(self, p, q, i, m.at(1), m.slice(2), paid);
        } else if ((CHOICES).has(i)) {
            k = ((length(m) > 2) ? V(m.at(2)) : V());
            if ((i == 10653310)) {
                if ((k == 0)) {
                    assign(p, "ep", std::min<V>({2, V((p.at("ep") + V(1)))}));
                } else {
                    {
                        for (V tmp31 : wb::live(q.at("board"))) {
                            unit = tmp31;
                            deal_damage(unit, 2);
                        }
                    }
                }
            } else if ((i == 90021350)) {
                if ((k == 0)) {
                    Game_draw(self, p);
                } else if (q.at("board")) {
                    deal_damage(rng.choice(q.at("board")), 2);
                }
            } else if ((i == 10523310)) {
                {
                    for (V tmp33 : wb::live(range(((paid == 5) ? V(4) : V(2))))) {
                        unused = tmp33;
                        Game_to_hand(self, p, 90021350);
                    }
                }
            } else if ((i == 10531310)) {
                if (!same(k, V())) {
                    Game_discard(self, p, (k - integer((k > m.at(1)))));
                }
                mechanics_draws(self, p, 2);
            } else if ((seq({10052310, 10632310})).has(i)) {
                if (!same(k, V())) {
                    Unit_destroy(p.at("board").at(k));
                }
                mechanics_draws(self, p, 2);
            } else if ((i == 10012310)) {
                if (!same(k, V())) {
                    returned = ((k < length(p.at("board")))
                                    ? V((p.at("board")).pop(k))
                                    : V((p.at("amulets")).pop((k - length(p.at("board"))))));
                    if ((returned.at("id") != 90051130)) {
                        Game_to_hand(self, p, absolute(returned.at("id")));
                    } else {
                        remaining_effects_banished(self, p, returned.at("id"), returned);
                    }
                }
                if (q.at("board")) {
                    deal_damage(rng.choice(q.at("board")), 2);
                }
            } else if ((i == 10671310)) {
                if (!same(k, V())) {
                    deal_damage(q.at("board").at(k), 4);
                }
                if (any(([&]() {
                        V tmp35 = seq();
                        {
                            for (V u : wb::live(p.at("board"))) {
                                tmp35.append((CARDS.at(u.at("id")).at("cost") >= 5));
                            }
                        }
                        return tmp35;
                    }()))) {
                    Game_draw(self, p);
                }
            }
            Game_deaths(self, p, q);
        } else if (((FORM_PARENT).has(i) && !(CRYSTALS).has(i))) {
            if ((seq({10671112, 10672112, 10673112})).has(i)) {
                {
                    for (V tmp38 : wb::live(range(((i == 10672112) ? V(2) : V(1))))) {
                        unused = tmp38;
                        Game_summon(self, p, FORM_PARENT.at(i));
                    }
                }
            } else if ((i == 10844122)) {
                assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
            } else if ((i == 10901112)) {
                expansion_events_hit(self, q.at("board"), 2);
            }
            Game_deaths(self, p, q);
        } else if ((RULES).has(i)) {
            amulets_place(self, p, i);
            assign(self, "new_amulet", (p.at("amulets") ? V(p.at("amulets").at((-V(1)))) : V()));
            if ((i == 10031210)) {
                Game_draw(self, p);
            }
            if ((i == 10072210)) {
                Game_to_hand(self, p, 90071110);
            }
            if ((i == 10011210)) {
                Game_to_hand(self, p, 90011110);
            }
            if ((i == 10002210)) {
                idx = first(([&]() {
                                V tmp40 = seq();
                                {
                                    for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                        if ((CARDS.at(p.at("deck").at(k)).at("type") == "フォロワー")) {
                                            tmp40.append(k);
                                        }
                                    }
                                }
                                return tmp40;
                            }()),
                            V());
                if (!same(idx, V())) {
                    Game_draw_at(self, p, idx);
                }
            }
            if ((i == 10963210)) {
                {
                    for (V tmp43 : wb::live((p.at("board") + q.at("board")))) {
                        v = tmp43;
                        Unit_destroy(v);
                    }
                }
                Game_deaths(self, p, q);
            }
            if (((i == 10762210) && (paid == 4))) {
                {
                    for (V tmp45 : wb::live(q.at("board"))) {
                        v = tmp45;
                        deal_damage(v, 1);
                    }
                }
                Game_deaths(self, p, q);
            }
        } else if (((ADDITIONAL).has(i) || (CARDS_HANDLED).has(i))) {
            selected_enemy = ((length(m) == 3) ? V(q.at("board").at(m.at(2))) : V());
            u = ((CARDS.at(i).at("type") == "フォロワー") ? V(Game_summon(self, p, i)) : V());
            mechanics_event(self, "play", p, q, i, u, selected_enemy, paid);
            Game_deaths(self, p, q);
        } else if ((i == 10541310)) {
            idx = first(([&]() {
                            V tmp47 = seq();
                            {
                                for (V j : wb::live(reversed(range(length(p.at("deck")))))) {
                                    if ((CARDS.at(p.at("deck").at(j)).at("type") == "フォロワー")) {
                                        tmp47.append(j);
                                    }
                                }
                            }
                            return tmp47;
                        }()),
                        V());
            if (!same(idx, V())) {
                drawn = Game_draw_at(self, p, idx);
                if (q.at("board")) {
                    deal_damage(rng.choice(q.at("board")), mechanics_cost(drawn));
                    Game_deaths(self, p, q);
                }
            }
        } else if ((i == 10542310)) {
            targets = (p.at("board") + q.at("board"));
            {
                for (V tmp53 : wb::live(targets)) {
                    u = tmp53;
                    if ((!((u.at("evo") == 2) && any(([&]() {
                               V tmp50 = seq();
                               {
                                   for (V own : wb::live(p.at("board"))) {
                                       tmp50.append(same(u, own));
                                   }
                               }
                               return tmp50;
                           }()))))) {
                        deal_damage(u, length(targets));
                    }
                }
            }
            Game_deaths(self, p, q);
        } else if ((i == 10543310)) {
            {
                for (V tmp58 : wb::live(range(V(2)))) {
                    unused = tmp58;
                    live = ([&]() {
                        V tmp55 = seq();
                        {
                            for (V u : wb::live(q.at("board"))) {
                                if ((u.at("hp") > 0)) {
                                    tmp55.append(u);
                                }
                            }
                        }
                        return tmp55;
                    }());
                    if (live) {
                        deal_damage(rng.choice(live), 2);
                    }
                }
            }
            if ((p.at("maxpp") >= 7)) {
                assign(q, "hp", q.at("hp") - V(2));
            }
            Game_deaths(self, p, q);
        } else if ((i == 10661310)) {
            {
                for (V tmp63 : wb::live(range(V(2)))) {
                    unused = tmp63;
                    idx = first(
                        ([&]() {
                            V tmp60 = seq();
                            {
                                for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                                    if ((CARDS.at(p.at("deck").at(k)).at("type") == "アミュレット")) {
                                        tmp60.append(k);
                                    }
                                }
                            }
                            return tmp60;
                        }()),
                        V());
                    if (!same(idx, V())) {
                        Game_draw_at(self, p, idx);
                    }
                }
            }
        } else if ((i == 10742310)) {
            Player_heal(p, 3);
            if ((p.at("maxpp") >= 7)) {
                Game_draw(self, p);
            }
        } else if ((seq({10743310, 10842310})).has(i)) {
            targets = ((i == 10743310)
                           ? V(as_list(q.at("board")))
                           : V(rng.sample(q.at("board"), std::min<V>({1, V(length(q.at("board")))}))));
            {
                for (V tmp65 : wb::live(targets)) {
                    unit = tmp65;
                    deal_damage(unit, ((i == 10743310) ? V(5) : V(4)));
                }
            }
            assign(q, "hp", q.at("hp") - ((i == 10743310) ? V(3) : V(4)));
            Game_deaths(self, p, q);
        } else if ((i == 10812310)) {
            if ((length(m) > 2)) {
                Unit_destroy(q.at("board").at(m.at(2)));
            }
            Player_heal(p, 2);
            Game_deaths(self, p, q);
        } else if ((i == 10872310)) {
            {
                for (V tmp67 : wb::live(range(V(2)))) {
                    unused = tmp67;
                    if (same(self.at("winner"), V())) {
                        Game_draw(self, p);
                    }
                }
            }
            if ((p.at("turn") >= (V(7) - self.at("active")))) {
                Player_heal(p, 2);
            }
        } else if ((i == 10931310)) {
            {
                for (V tmp69 : wb::live(range(V(3)))) {
                    unused = tmp69;
                    Game_to_hand(self, p, 10031320);
                }
            }
        } else if ((i == 10042310)) {
            assign(p, "maxpp", std::min<V>({10, V((p.at("maxpp") + V(1)))}));
            if ((p.at("maxpp") == 10)) {
                Game_draw(self, p);
            }
        } else if ((i == 10031310)) {
            Game_draw(self, p);
        } else if ((i == 10102310)) {
            Game_draw(self, p);
            if (same(self.at("winner"), V())) {
                Game_draw(self, p);
            }
        } else if ((seq({10031320, 11031310})).has(i)) {
            {
                for (V tmp71 : wb::live(range(((i == 11031310) ? V(3) : V(1))))) {
                    unused = tmp71;
                    token = Game_summon(self, p, 90031110);
                    if (token) {
                        assign(token, "storm", was_enhanced);
                    }
                }
            }
        } else if ((i == 10041310)) {
            if ((length(m) > 2)) {
                deal_damage(q.at("board").at(m.at(2)), ((p.at("maxpp") >= 7) ? V(4) : V(2)));
            }
            Game_deaths(self, p, q);
        } else if ((i == 10701310)) {
            if ((length(m) > 2)) {
                (void)((m.at(2) < length(q.at("board")))
                           ? V(Game_banish(self, q, q.at("board").at(m.at(2))))
                           : V(amulets_vanish(q,
                                              q.at("amulets").at((m.at(2) - length(q.at("board")))))));
            }
        } else {
            boost = (((i == 10001110) && was_enhanced) ? V(3)
                                                       : V(integer(((i == 10501110) && matching_one))));
            u = Game_summon(self, p, i);
            assign(u, "atk", u.at("atk") + boost);
            assign(u, "hp", u.at("hp") + boost);
            if ((seq({10841130, 10011110})).has(i)) {
                tokens = ((i == 10841130) ? V(seq({90041130})) : V((seq({90011110}) * V(2))));
                {
                    for (V tmp73 : wb::live(tokens)) {
                        token = tmp73;
                        Game_to_hand(self, p, token);
                    }
                }
            }
            if (((i == 10742110) && (length(m) == 3))) {
                Unit_destroy(q.at("board").at(m.at(2)));
                Game_deaths(self, p, q);
            }
            if (((i == 10741110) && was_enhanced)) {
                {
                    for (V tmp75 : wb::live(range(V(2)))) {
                        unused = tmp75;
                        Game_summon(self, p, i);
                    }
                }
            }
            if ((i == 10961120)) {
                {
                    for (V tmp77 : wb::live(range(V(2)))) {
                        unused = tmp77;
                        Game_summon(self, p, i);
                    }
                }
            }
            if ((i == 10041130)) {
                deal_damage(q, 6, u);
            }
            if ((i == 10051120)) {
                deal_damage(p, 1, u);
            }
            if ((i == 10061110)) {
                Player_heal(p, 5);
            }
            if (((i == 10041110) && (length(m) == 3))) {
                deal_damage(q.at("board").at(m.at(2)), 1, u);
                Game_deaths(self, p, q);
            }
        }
        if ((CARDS.at(i).at("type") == "スペル")) {
            if (((p.at("crests")).has(10833112) && (CARDS.at(i).at("traits")).has("マナリア"))) {
                assign(q, "hp", q.at("hp") - V(1));
            }
            {
                for (V tmp79 : wb::live(as_list(p.at("amulets")))) {
                    a = tmp79;
                    if ((a.at("id") == 90021210)) {
                        amulets_decrease(self, p, q, a, 1);
                    }
                }
            }
            {
                for (V tmp83 : wb::live(as_list(p.at("board")))) {
                    ally = tmp83;
                    if (((!ally.at("spell_used")) && (seq({10822110, 11021120})).has(ally.at("id")))) {
                        assign(ally, "spell_used", true);
                        if ((ally.at("id") == 10822110)) {
                            expansion_events_hit(self, q.at("board"), 2, ally);
                        } else {
                            expansion_events_all_hit(q.at("board"), 2, ally);
                            deal_damage(q, 2, ally);
                        }
                        Game_deaths(self, p, q);
                    }
                    if (((ally.at("id") == 10574120) && ally.at("evo"))) {
                        Game_summon(self, p, 90074140);
                    }
                    if ((ally.at("id") == 10571120)) {
                        {
                            for (V tmp81 : wb::live(q.at("board"))) {
                                enemy = tmp81;
                                deal_damage(enemy, 3, ally);
                            }
                        }
                        Game_deaths(self, p, q);
                    }
                }
            }
        }
        for (V watcher : watchers) {
            expansion_events_hit(self, q.at("board"), 2, watcher);
            Game_deaths(self, p, q);
        }
        if (matching_cost) {
            {
                for (V tmp85 : wb::live(as_list(p.at("amulets")))) {
                    a = tmp85;
                    if (((a.at("id") == 10503210) && !same(a, self.get(V("new_amulet"), V())))) {
                        amulets_decrease(self, p, q, a, 1);
                    }
                }
            }
        }
        assign(self, "new_amulet", V());
        assign(self, "play_source", V());
        if ((CARDS.at(i).at("type") == "フォロワー")) {
            assign(p, "rally", p.at("rally") + V(1));
        }
        if (was_enhanced) {
            if ((p.at("faith_cards")).has(10624120)) {
                assign(p, "faith", p.at("faith") + V(1));
            }
            {
                for (V tmp87 : wb::live(p.at("board"))) {
                    ally = tmp87;
                    assign(ally, "atk", ally.at("atk") + p.at("enhance_faith"));
                    assign(ally, "hp", ally.at("hp") + p.at("enhance_faith"));
                }
            }
        }
        if ((trigger_march && same(self.at("winner"), V()))) {
            Game_summon(self, p, 10621110);
        }
    } else if ((seq({"evo", "super"})).has(op)) {
        u = p.at("board").at(m.at(1));
        super_evo = (op == "super");
        assign(u, "evo", (super_evo ? V(2) : V(1)));
        assign(p, "evolved", true);
        assign(p, "sep", p.at("sep") - integer(super_evo));
        assign(p, "ep", p.at("ep") - integer((!super_evo)));
        boost = ((super_evo ? V(3) : V(2)) + ((u.at("id") == 10801110) ? V(5) : V(0)));
        assign(u, "atk", u.at("atk") + boost);
        assign(u, "hp", u.at("hp") + boost);
        Game_evolution_triggers(self, p, u);
        mechanics_event(self, "evo", p, q, u.at("id"), u);
        if (super_evo) {
            mechanics_event(self, "super", p, q, u.at("id"), u);
        }
        if ((length(m) == 2)) {
            Game_deaths(self, p, q);
        }
        if ((super_evo && (u.at("id") == 10042110))) {
            {
                for (V tmp89 : wb::live(q.at("board"))) {
                    enemy = tmp89;
                    deal_damage(enemy, 4, u);
                }
            }
            Game_deaths(self, p, q);
        }
        if ((super_evo && (u.at("id") == 10062110))) {
            {
                for (V tmp91 : wb::live(as_list(q.at("board")))) {
                    enemy = tmp91;
                    if ((enemy.at("hp") <= 3)) {
                        Game_banish(self, q, enemy);
                    }
                }
            }
        }
        if (u.at("id").number()/100000 == 111) {
            festa_evolution(p, q, u, m.slice(2));
            Game_deaths(self, p, q);
        } else if (chosen_effects_domain(u.at("id"), op)) {
            chosen_effects_resolve(self, p, q, u.at("id"), op, m.at(1), m.slice(2), u);
        } else if ((EVO).has(u.at("id"))) {
            card_modes_apply(self, p, q, u.at("id"), u, m.slice(2), true);
        } else if (((seq({10712120, 10552120, 11002110, 10731120, 10752110, 10831110, 10923110}))
                        .has(u.at("id")) ||
                    ((u.at("id") == 10764120) && super_evo))) {
            board_effects_targeted(self, p, q, u,
                                   ((length(m) > 2) ? V(q.at("board").at(m.at(2))) : V()));
            Game_deaths(self, p, q);
        } else if ((length(m) > 2)) {
            if ((u.at("id") == 10874120)) {
                mechanics_evolve(p.at("board").at(m.at(2)));
            } else if ((u.at("id") == 10821120)) {
                assign(q.at("board").at(m.at(2)), "attack_locked", true);
            } else if ((u.at("id") == 10933110)) {
                assign(p.at("board").at(m.at(2)), "drain", true);
            } else if ((u.at("id") == 10062110)) {
                Game_banish(self, q, q.at("board").at(m.at(2)));
            } else if ((u.at("id") == 10871120)) {
                assign(p.at("board").at(m.at(2)), "hidden", true);
            } else if ((u.at("id") == 10012120)) {
                returned = (q.at("board")).pop(m.at(2));
                if ((returned.at("id") != 90051130)) {
                    Game_to_hand(self, q, absolute(returned.at("id")));
                } else {
                    remaining_effects_banished(self, q, returned.at("id"), returned);
                }
            } else {
                {
                    for (V tmp93 : wb::live(m.slice(2))) {
                        k = tmp93;
                        target = q.at("board").at(k);
                        damage = (dict({{10722120, 3},
                                        {11043110, 4},
                                        {10561110, 2},
                                        {10622110, 3},
                                        {10751120, 3},
                                        {10541110, 5},
                                        {10652120, 4},
                                        {10722110, 3},
                                        {10042110, 4}}))
                                     .get(u.at("id"));
                        if (same(damage, V())) {
                            Unit_destroy(target);
                        } else {
                            deal_damage(target, damage, u);
                        }
                    }
                }
                Game_deaths(self, p, q);
            }
        }
        if (((u.at("id") == 10841130) && !(p.at("crests")).has(10841132) &&
             (length(p.at("crests")) < 5))) {
            (p.at("crests")).append(V(10841132));
        }
        if ((u.at("id") == 10001120)) {
            Game_draw(self, p);
        }
        if ((u.at("id") == 10701110)) {
            Game_draw(self, p, true);
        }
        if ((u.at("id") == 10002110)) {
            Player_heal(p, (super_evo ? V(4) : V(2)));
        }
    } else if ((op == "attack")) {
        u = p.at("board").at(m.at(1));
        assign(u, "attacks", u.at("attacks") + V(1));
        assign(u, "spent",
               (u.at("attacks") >=
                std::max<V>(
                    {V(u.at("attack_limit")),
                     V((dict({{10924120, 3}, {10614110, 2}, {11061120, 2}})).get(u.at("id"), 1))})));
        assign(u, "hidden", false);
        if ((m.at(2) < 0)) {
            assign(p, "face", true);
        }
        defender = ((m.at(2) >= 0) ? V(q.at("board").at(m.at(2))) : V());
        festa_attack(p, q, u, defender);
        if ((u.at("id") == 10843110)) {
            assign(u, "barrier", true);
            if (defender) {
                assign(u, "attack_limit", std::max<V>({2, V(u.at("attack_limit"))}));
                assign(u, "spent", (u.at("attacks") >= u.at("attack_limit")));
            }
        }
        if (((u.at("id") == 10823110) && defender)) {
            {
                for (V tmp95 : wb::live(range((u.at("evo") ? V(3) : V(1))))) {
                    unused = tmp95;
                    if ((defender.at("hp") > 0)) {
                        deal_damage(defender, 3, u);
                    }
                }
            }
        }
        if ((defender && (p.at("crests")).has(10864112) && (u.at("evo") == 2))) {
            assign(u, "attack_limit", std::max<V>({V(u.at("attack_limit")), 2}));
            assign(u, "spent", (u.at("attacks") >= u.at("attack_limit")));
        }
        if ((defender && (u.at("id") == 10654110))) {
            Unit_destroy(defender);
        }
        if ((defender && (defender.at("id") == 10654110))) {
            Unit_destroy(u);
        }
        if ((defender && (u.at("id") == 10704110))) {
            assign(u, "barrier", true);
            assign(defender, "attack_locked", true);
            assign(defender, "vanish_at_end", true);
        }
        if ((defender && (u.at("id") == 10854120))) {
            deal_damage(defender, 4, u);
        }
        if ((defender && (defender.at("id") == 10854120) && (u.at("evo") != 2))) {
            deal_damage(u, 4, defender);
        }
        if (((p.at("crests")).has(10544122) && (CARDS.at(u.at("id")).at("traits")).has("海洋"))) {
            assign(u, "atk", u.at("atk") + V(1));
            assign(u, "orca_bonus", (u.get(V("orca_bonus"), 0) + V(1)));
            if ((!p.at("orca_given"))) {
                Game_to_hand(self, p, 90041130);
                assign(p, "orca_given", true);
            }
        }
        mechanics_event(self, "attack", p, q, u.at("id"), u);
        Game_deaths(self, p, q);
        if (((!any(([&]() {
                 V tmp97 = seq();
                 {
                     for (V v : wb::live(p.at("board"))) {
                         tmp97.append(same(v, u));
                     }
                 }
                 return tmp97;
             }()))) &&
             (std::min<V>({V(p.at("hp")), V(q.at("hp"))}) > 0))) {
            return V();
        }
        if ((!same(defender, V()) && (!any(([&]() {
                V tmp100 = seq();
                {
                    for (V v : wb::live(q.at("board"))) {
                        tmp100.append(same(v, defender));
                    }
                }
                return tmp100;
            }()))))) {
            if ((std::min<V>({V(p.at("hp")), V(q.at("hp"))}) > 0)) {
                return V();
            }
        }
        if ((std::min<V>({V(p.at("hp")), V(q.at("hp"))}) <= 0)) {
            assign(self, "winner",
                   ((p.at("hp") <= 0) ? V((V(1) - self.at("active"))) : V(self.at("active"))));
            return V();
        }
        drain =
            (u.at("drain") || (CARDS.at(u.at("id")).at("lines")).has("【ドレイン】"));
        if ((m.at(2) < 0)) {
            assign(q, "hp", q.at("hp") - u.at("atk"));
            if (drain) {
                Player_heal(p, u.at("atk"));
            }
        } else {
            v = defender;
            dealt = deal_damage(v, u.at("atk"));
            if ((u.at("evo") != 2)) {
                deal_damage(u, v.at("atk"));
            }
            if (drain) {
                Player_heal(p, dealt);
            }
            if ((u.at("bane") ||
                 (CARDS.at(u.at("id")).at("lines")).has("【必殺】"))) {
                Unit_destroy(v);
            }
            if ((v.at("bane") ||
                 (CARDS.at(v.at("id")).at("lines")).has("【必殺】"))) {
                Unit_destroy(u);
            }
            if (((u.at("evo") == 2) && (v.at("hp") <= 0))) {
                assign(q, "hp", q.at("hp") - V(1));
            }
            Game_deaths(self, p, q);
        }
    }
    Game_deaths(self, p, q);
    V tmp103 = seq(
        {self.at("players").at(self.at("active")), self.at("players").at((V(1) - self.at("active")))});
    active = tmp103.at(0);
    other = tmp103.at(1);
    if ((same(self.at("winner"), V()) && (std::min<V>({V(active.at("hp")), V(other.at("hp"))}) <= 0))) {
        assign(self, "winner",
               ((active.at("hp") <= 0) ? V((V(1) - self.at("active"))) : V(self.at("active"))));
    }
    return {};
}
