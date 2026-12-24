V fusion_accepts(V i, V c) {
    if ((CORES).has(i)) {
        return ((CARDS.at(c).at("type") == "アミュレット") &&
                (CARDS.at(c).at("traits")).has("アーティファクト"));
    }
    if (((CORES).values()).has(i)) {
        return (CARDS.at(c).at("traits")).has("アーティファクト");
    }
    if ((AMULET).has(i)) {
        return (CARDS.at(c).at("type") == "アミュレット");
    }
    if ((i == 90073110)) {
        return (seq({90073120, 90073130})).has(c);
    }
    return V(true);
}

// Keep the public ordering: source, material count, lexicographic hand positions.
struct FusionChoice {
    int source;
    uint16_t mask;

    template<class F> void each_slot(F emit) const {
        emit(source);
        for (unsigned bits = mask, k = 0; bits; bits >>= 1, ++k)
            if (bits & 1u)
                emit(int(k));
    }

    V action() const {
        V a = seq({"fuse"});
        each_slot([&](int slot) { a.append(slot); });
        return a;
    }
};
std::vector<FusionChoice> fusions;

// Each source stores the entire allowed set. Rank only the selected
// subset in public order (cardinality, then lexicographic positions).
static int choose(int n, int k) {
    int result = 1;
    for (int i = 1; i <= k; ++i)
        result = result * (n - i + 1) / i;
    return result;
}
static int materials(unsigned mask) {
    int n = 0;
    while (mask) {
        mask &= mask - 1;
        ++n;
    }
    return n;
}
static FusionChoice unrank(FusionChoice source, int index) {
    int n = materials(source.mask), k = 1;
    if (index < 0 || index >= (1 << n) - 1)
        throw std::out_of_range("fusion rank");
    while (index >= choose(n, k)) {
        index -= choose(n, k);
        ++k;
    }
    uint16_t selected = 0;
    for (int j = 0; k && j < 9; ++j) {
        if (!(source.mask & (1 << j))) continue;
        int block = choose(--n, k - 1);
        if (index < block) {
            selected |= 1 << j;
            --k;
        } else index -= block;
    }
    return {source.source, selected};
}

void collect_fusions(V p) {
    const auto &hand = p.at("hand").data->seq;
    if (hand.size() > 9)
        throw std::invalid_argument("hand exceeds nine slots");
    for (int j = 0; j < int(hand.size()); ++j) {
        V card = hand[j];
        if (!FUSIBLE.has(card) || card.get(V("fusion_turn"), V()) == p.at("turn"))
            continue;
        unsigned allowed = 0;
        for (int k = 0; k < int(hand.size()); ++k)
            if (k != j && fusion_accepts(card, hand[k]))
                allowed |= 1u << k;
        if (allowed) fusions.push_back({j, uint16_t(allowed)});
    }
}

V fusion_apply(V g, V p, V q, V j, V ks) {
    V ally, c, cards, has_amulet, i, k, live, remaining, transform, v, value;
    i = p.at("hand").at(j);
    cards = ([&]() {
        V tmp1 = seq();
        {
            for (V k : wb::live(ks)) {
                tmp1.append(p.at("hand").at(k));
            }
        }
        return tmp1;
    }());
    remaining = hand_card(i, i.get(V("boosts"), 0));
    assign(remaining, "materials",
           (i.get(V("materials"), seq({})) +
            as_list(map_values(cards, [&](V item) { return integer(item); }))));
    assign(remaining, "fusion_turn", p.at("turn"));
    transform = (CORES).get(i);
    if (((CORES).values()).has(i)) {
        value = sum(([&]() {
            V tmp4 = seq();
            {
                for (V c : wb::live(cards)) {
                    tmp4.append(mechanics_cost(c));
                }
            }
            return tmp4;
        }()));
        if (value) {
            transform = seq({90073110, 90073120, 90073130}).at((std::min<V>({3, V(value)}) - V(1)));
        }
    }
    if (((i == 90073110) && (as_set(seq({90073120, 90073130})) <= as_set(remaining.at("materials"))))) {
        transform = 90074110;
    }
    p.at("hand").put(j, fallback(transform, [&]() -> V { return remaining; }));
    {
        for (V tmp7 : wb::live(reversed(ks))) {
            k = tmp7;
            (p.at("hand")).pop(k);
        }
    }
    if ((AMULET).has(i)) {
        amulets_place(g, p, 90001210);
    }
    if (((i == 10934110) && (p.at("pp") >= 2))) {
        assign(p, "pp", p.at("pp") - V(2));
        Game_summon(g, p, 10931110);
    }
    has_amulet = any(([&]() {
        V tmp9 = seq();
        {
            for (V c : wb::live(cards)) {
                tmp9.append((CARDS.at(c).at("type") == "アミュレット"));
            }
        }
        return tmp9;
    }()));
    {
        for (V tmp17 : wb::live(as_list(p.at("board")))) {
            ally = tmp17;
            if ((ally.at("id") == 11074120)) {
                assign(ally, "rush", true);
            }
            if ((has_amulet && (ally.at("id") == 11072110))) {
                {
                    for (V tmp12 : wb::live(q.at("board"))) {
                        v = tmp12;
                        deal_damage(v, 1, ally);
                    }
                }
            }
            if ((has_amulet && (ally.at("id") == 11073110))) {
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
                    Unit_destroy(rng.choice(live));
                }
                Player_heal(p, 2);
            }
        }
    }
    if ((p.at("counts")).has(11074122)) {
        p.at("counts").put(V(11074122), p.at("counts").at(11074122) - V(1));
        if ((p.at("counts").at(11074122) == 0)) {
            (p.at("counts")).pop(V(11074122));
            (p.at("crests")).remove(V(11074122));
            Game_summon(g, p, 11074120);
        }
    }
    Game_deaths(g, p, q);
    return {};
}

V fusion_event(V g, V kind, V p, V q, V i, V u, V target) {
    V a, ally, c, k, v, unused;
    if ((kind == "play")) {
        if ((seq({10071110, 10071310})).has(i)) {
            Game_to_hand(g, p, 90071210);
        }
        if ((seq({10072110, 10071310})).has(i)) {
            Game_to_hand(g, p, 90071220);
        }
        if (((i == 10071310) && target)) {
            Unit_destroy(target);
        }
        if ((seq({11072110, 11073110})).has(i)) {
            {
                for (V tmp1 : wb::live(range(V(2)))) {
                    unused = tmp1;
                    Game_to_hand(g, p, 90001210);
                }
            }
        }
        if ((i == 10671120)) {
            ally = Game_summon(g, p, 90073110);
            if (ally) {
                V tmp3 = V(true);
                assign(ally, "bane", tmp3);
                assign(ally, "granted_ward", tmp3);
            }
        }
        if ((i == 11072120)) {
            {
                for (V tmp4 : wb::live(seq({90072110, 90071140}))) {
                    c = tmp4;
                    Game_summon(g, p, c);
                }
            }
        }
        if ((i == 90074110)) {
            {
                for (V tmp6 : wb::live(q.at("board"))) {
                    v = tmp6;
                    deal_damage(v, 5, u);
                }
            }
            Player_heal(p, 5);
        }
        if ((seq({10933110, 10934110})).has(i)) {
            if ((i == 10933110)) {
                mechanics_draws(g, p, 2);
            }
            {
                for (V tmp8 : wb::live(range(((i == 10933110) ? V(1) : V(2))))) {
                    unused = tmp8;
                    Game_summon(g, p, 10931110);
                }
            }
        }
        if ((i == 11072310)) {
            {
                for (V tmp10 : wb::live(q.at("board"))) {
                    v = tmp10;
                    deal_damage(v, (i.get(V("materials"), seq({})) ? V(8) : V(4)), u);
                }
            }
        }
        if ((i == 11073310)) {
            Player_heal(p, 2);
            if (any(([&]() {
                    V tmp12 = seq();
                    {
                        for (V a : wb::live(p.at("amulets"))) {
                            tmp12.append((((STACK).get(a.at("id")) == "証拠") && (a.at("count") >= 2)));
                        }
                    }
                    return tmp12;
                }()))) {
                amulets_add_stack(g, p, "証拠", (-V(2)));

                expansion_events_strongest(g, q);
            }
        }
        if ((i == 11074110)) {
            if (target) {
                {
                    for (V tmp15 : wb::live(q.at("board"))) {
                        v = tmp15;
                        if ((absolute(v.at("id")) == absolute(target.at("id")))) {
                            Unit_destroy(v);
                        }
                    }
                }
            }
            if (i.get(V("materials"), seq({}))) {
                assign(q, "max_hp", ((q.at("max_hp") + V(1)) / V(2)));
                assign(q, "hp", std::min<V>({V(q.at("hp")), V(q.at("max_hp"))}));
            }
        }
    } else if ((kind == "end")) {
        if ((i == 90073110)) {
            Player_heal(p, 3);
        }
        if ((i == 90073120)) {
            deal_damage(q, 3, u);
        }
        if ((i == 90073130)) {
            {
                for (V tmp17 : wb::live(q.at("board"))) {
                    v = tmp17;
                    deal_damage(v, 3, u);
                }
            }
        }
    } else if (((kind == "evo") && (i == 11072110))) {
        k = first(([&]() {
                      V tmp19 = seq();
                      {
                          for (V k : wb::live(reversed(range(length(p.at("deck")))))) {
                              if ((CARDS.at(p.at("deck").at(k)).at("abilities")).has("【融合】")) {
                                  tmp19.append(k);
                              }
                          }
                      }
                      return tmp19;
                  }()),
                  V());
        if (!same(k, V())) {
            Game_draw_at(g, p, k);
        }
    } else if ((kind == "super")) {
        if ((i == 11074120)) {
            assign(u, "storm", true);
        }
        if (((i == 10934110) && !(p.at("crests")).has(10934112) && (length(p.at("crests")) < 5))) {
            (p.at("crests")).append(V(10934112));
        }
    } else if (((kind == "death") && (i == 11074120))) {
        mechanics_grant(p, 11074122, 2);
    }
    return {};
}
