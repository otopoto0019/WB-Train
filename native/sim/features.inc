// Direct encoding of a decision into caller-owned H2 arrays.
void features(float *context, float *rows, bool compact = false) {
    Timer timer(Timer::Features);
    using namespace h2;
    std::fill_n(context, context_width, 0.f);
    std::fill_n(rows, size_t(count(compact)) * move_width, 0.f);
    float *out = context;
    auto add = [&](int x) { *out++ = scale(x); };
    int actor = seat();
    auto &own = static_cast<PlayerState &>(player(actor).state());
    auto &enemy = static_cast<PlayerState &>(player(1 - actor).state());
    Layout layout;
    auto &table = layout.table;
    layout.own_size = own.board.size();
    layout.enemy_size = enemy.board.size();
    std::array<bool, 5> attacks{};
    for (auto &a : actions.data->seq)
        if (a.at(0).data->text == "attack")
            attacks.at(a.at(1).number()) = true;
    add(actor);
    add(mulligan < 2);
    for (int side : {0, 1}) {
        auto &p = side ? enemy : own;
        if (p.board.size() > 5 || p.amulets.size() > 5 || p.crests.size() > 5)
            throw std::invalid_argument("zone exceeds H2 limit");
        add(p.hp);
        add(p.max_hp);
        add(p.pp);
        add(p.maxpp);
        add(p.ep);
        add(p.sep);
        add(p.turn);
        add(p.extra);
        add(p.evolved);
        add(p.combo);
        add(p.faith);
        add(p.rally);
        add(p.experiments);
        add(p.drakes);
        add(p.acted);
        add(p.evidence_acted);
        add(p.experiment_storm);
        add(p.deck.size());
        add(p.hand.size());
        add(p.grave.size() + p.bonus_shadows - p.spent_shadows);
        int j = 0;
        for (auto &v : p.board.data->seq) {
            auto &u = static_cast<UnitState &>(v.state());
            add(token(u.id));
            add(u.id < 0);
            add(u.atk);
            add(u.hp);
            add(u.granted_ward);
            add(u.hidden);
            add(u.storm);
            add(u.attacks);
            add(u.last_words);
            add(u.bane);
            add(u.lost_ward);
            add(u.aura);
            add(u.intimidate);
            add(u.spell_used);
            add(u.attack_limit);
            add(u.fused);
            add(u.turn_bonus);
            add(u.barrier);
            add(u.attack_locked);
            add(u.revivals);
            add(u.rush);
            add(u.drain);
            add(u.fresh);
            add(u.spent);
            add(u.evo);
            Slot &slot = table[Own + side][j];
            slot.init(u.id, u.atk, u.hp, u.drain);
            slot.extra[1] = scale(u.fused);
            slot.extra[4] = scale(!side && attacks[j]);
            ++j;
        }
        out += 25 * (5 - j);
        j = 0;
        for (auto &v : p.amulets.data->seq) {
            auto &a = static_cast<AmuletState &>(v.state());
            add(token(a.id));
            add(a.count.number());
            add(a.used);
            add(a.stage);
            table[OwnAmulets + side][j++].init(a.id);
        }
        out += 4 * (5 - j);
        for (auto &c : p.crests.data->seq) {
            add(token(c.n));
            add(p.counts.get(c, -1).number());
        }
        out += 2 * (5 - p.crests.size());
    }
    table[Leader][0].init(0, 0, enemy.hp);
    if (own.hand.size() > 9)
        throw std::invalid_argument("hand exceeds H2 limit");
    auto hand_slot = [&](Slot &s, V c, int id, int price) {
        auto &info = static_cast<CardInfoState &>(CARDS.at(id).state());
        const auto *h = c.kind == V::Card ? &static_cast<HandState &>(c.state()) : nullptr;
        int boosts = h ? h->boosts.value_or(0) : 0;
        int atk = h ? h->attack_bonus.value_or(0) : 0, hp = h ? h->health_bonus.value_or(0) : 0;
        bool fused = h && h->materials, now = h && h->fusion_turn == own.turn;
        s.init(id);
        s.detail[1] = scale(price);
        s.extra[0] = scale(boosts);
        s.extra[1] = scale(fused);
        s.extra[2] = scale(now);
        s.extra[6] = scale(info.stats.at(0).n + atk);
        s.extra[7] = scale(info.stats.at(1).n + hp);
        if (id == c.n) {
            add(token(id));
            add(price);
            add(boosts);
            add(atk);
            add(hp);
            add(fused);
            add(now);
        }
    };
    int pos = 0;
    for (auto &c : own.hand.data->seq)
        hand_slot(table[Hand][pos++], c, c.n, mechanics_cost(c).number());
    out += 7 * (9 - pos);
    auto &past = history[1 - actor].data->seq;
    for (auto &entry : past) {
        int index = token(static_cast<PlayState &>(entry.state()).played_id);
        if (index >= 625) throw std::invalid_argument("non-playable effect in history");
        ++out[index];
    }
    for (int i = 0; i < 625; ++i)
        if (out[i])
            out[i] = scale(int(out[i]));
    out += 625;
    for (int i = 0; i < 4 && i < int(past.size()); ++i) {
        auto &play = static_cast<PlayState &>(past[past.size() - 1 - i].state());
        for (int id : {token(play.card_id), token(play.played_id)})
            for (int b = 0; b < 10; ++b)
                *out++ = (id >> b) & 1;
        out[index_of(forms, play.form)] = 1;
        out += 4;
        add(play.paid_pp);
    }
    for (auto &a : actions.data->seq) {
        float *row = rows;
        rows += move_width;
        // Fusion rows follow end. No V lists or per-candidate label lookups.
        if (&a == &actions.data->seq.front()) {
            for (auto source : fusions) {
                int n = materials(source.mask);
                int length = compact ? n : (1 << n) - 1;
                for (int rank = 0; rank < length; ++rank) {
                    auto choice = unrank(source, rank);
                    rows[Fuse] = 1;
                    int slot = 0;
                    choice.each_slot([&](int j) {
                        rows[10 + 2 * slot] = scale(1);
                        rows[11 + 2 * slot] = scale(j);
                        table[Hand].at(j).put(rows, slot++);
                    });
                    rows += move_width;
                }
            }
        }
        if (a.size() > 10)
            throw std::invalid_argument("too many arguments");
        int op = index_of(operations, a.at(0));
        row[op] = 1;
        for (int k = 1; k < a.size(); ++k) {
            auto arg = a.at(k);
            float *dest = row + 10 + 2 * (k - 1);
            if (arg.kind == V::List) {
                dest[0] = scale(2 + index_of(zones, arg.at(0)));
                dest[1] = scale(arg.at(1).number());
            } else {
                dest[0] = scale(1);
                dest[1] = scale(arg.number());
            }
        }
        if (a.size() == 1)
            continue;
        if (op == Replace) {
            for (int k = 1; k < a.size(); ++k)
                table[Hand].at(a.at(k).number()).put(row, k);
            continue;
        }
        int j = a.at(1).number(), zone = (op == Play || op == Alternative) ? Hand
                                         : op == Act                       ? OwnAmulets
                                                                           : Own;
        const Slot &src = table[zone].at(j);
        if (op == Alternative) {
            int id = alternatives.at(src.id);
            Slot alt;
            hand_slot(alt, own.hand.at(j), id, CARDS.at(id).at("cost").number());
            alt.put(row, 0);
        } else
            src.put(row, 0);
        layout.targets(a, op, src.id, row);
    }
}
