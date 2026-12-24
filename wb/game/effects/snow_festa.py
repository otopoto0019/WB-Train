"""トゥインクル・スノーフェスタ (set 11)."""
from wb.game import amulets
from wb.game.catalog import CARDS
from wb.game.mechanics import boost, cost, draws, evolve, grant, modified
from wb.game.effects import expansion_events, remaining_effects

SNOW, KNIGHT, WILD = 90001120, 90001130, 90001140
ONION, CRYSTAL = 90032110, 11144122


def snowman(u):
    return abs(u.id) in (SNOW, KNIGHT, WILD) or getattr(u, 'snowman', False)


def buff(u, n):
    u.atk += n
    u.hp += n


def permanent(p, crest):
    if crest not in p.crests and len(p.crests) < 5:
        p.crests.append(crest)


def summon(g, p, card=SNOW, count=1, evolved=False, storm=False):
    for _ in range(min(count, 5)):
        v = g.summon(p, modified(card, 'snowman', 1) if card == ONION else card)
        if not v:
            break
        if evolved:
            evolve(v)
        if storm:
            v.storm = True


def tutor(g, p, kind='フォロワー', low=0, high=99, free=False):
    for k in reversed(range(len(p.deck))):
        c = p.deck[k]
        if CARDS[c]['type'] == kind and low <= cost(c) <= high:
            if free:
                n = cost(c)
                p.deck[k] = modified(modified(c, 'discount', n), 'temporary', n)
            g.draw_at(p, k)
            break


def play(g, p, q, i, j, targets, paid):
    from wb.game.effects.extra_cards import reanimate
    hand = p.hand
    enemies = [q.board[k] for zone, k in targets if zone == '敵軍'] if i != 11103310 else []
    u = g.summon(p, i) if CARDS[i]['type'] == 'フォロワー' else None
    if i in (11101310, 11143310, 11163310):
        k = targets[0][1]
        k -= int(k > j)
        if i == 11101310:
            hand[k] = modified(hand[k], 'health_bonus', 2)
        elif i == 11143310:
            hand[k] = modified(hand[k], 'discount', 2)
        else:
            p.deck.insert(g.rng.randrange(len(p.deck)+1), hand.pop(k))
            grant(p, 11163312, 3)
    elif i == 11102110:
        summon(g, p, 11161120, 2)
    elif i == 11102310:
        (enemies[0] if enemies else q).damage(1)
    elif i == 11103110:
        if enemies:
            enemies[0].damage(3, u)
        if paid == 5:
            g.summon(p, 11101110)
    elif i == 11103310:
        if targets[0] == 0:
            summon(g, p, count=2)
        else:
            grant(p, 11103312, 4)
    elif i == 11104110 and enemies:
        g.transform_unit(q, targets[0][1], SNOW)
    elif i == 11111110:
        for _ in range(2):
            g.to_hand(p, 90011110)
    elif i == 11111310:
        grant(p, 11111312, 2)
    elif i == 11112110 and targets:
        p.board[targets[0][1]].barrier = True
    elif i == 11112120 and paid == 2:
        summon(g, p)
    elif i == 11112310:
        enemies[0].damage(4)
        tutor(g, p, 'スペル')
    elif i == 11113110:
        summon(g, p)
    elif i == 11113310:
        zone, k = targets[0]
        v = (p.board if zone == '自軍' else p.amulets).pop(k)
        if v.id == 90051130:
            remaining_effects.banished(g, p, v.id, v)
        else:
            g.to_hand(p, abs(v.id))
        if p.combo >= 3:
            g.draw(p)
    elif i == 11114110:
        summon(g, p, evolved=True)
    elif i == 11114120:
        draws(g, p, 2)
        p.pp = min(p.maxpp, p.pp+2)
    elif i == 11121110:
        g.to_hand(p, 90021330)
        g.to_hand(p, 90021340)
        g.to_hand(q, 90021350)
    elif i == 11121120:
        g.draw(p)
        if g.winner is None:
            g.draw(q)
        p.heal(2)
        q.heal(2)
    elif i == 11121310:
        g.draw(p)
        if paid == 2:
            g.to_hand(p, 90021310)
    elif i == 11122110:
        summon(g, p, count=2 if paid == 3 else 1)
    elif i == 11122120:
        summon(g, p, KNIGHT, 2 if paid == 7 else 1, evolved=True)
    elif i == 11122310:
        enemies[0].destroy()
        g.summon(p, 10221120)
    elif i == 11123110 and paid >= 4:
        p.pp = min(p.maxpp, p.pp + (3 if paid == 6 else 1))
        g.to_hand(p, KNIGHT)
        if paid == 6:
            g.to_hand(p, WILD)
    elif i == 11123310:
        summon(g, p, SNOW, 2 if paid == 5 else 1, paid >= 3)
        if paid == 5:
            for v in p.board:
                if snowman(v):
                    buff(v, 1)
    elif i == 11124110 and paid == 9:
        summon(g, p, WILD)
        summon(g, p, KNIGHT)
        u.blizzard = True
    elif i == 11124120 and paid == 4:
        grant(p, 11124122, 2)
    elif i == 11131110:
        summon(g, p, count=getattr(i, 'boosts', 0))
    elif i == 11131120:
        summon(g, p, count=2)
    elif i == 11131310:
        enemies[0].destroy()
    elif i == 11132110:
        summon(g, p, WILD, 2)
        summon(g, p, KNIGHT, 2)
    elif i == 11132120:
        g.draw(p)
        boost(p)
    elif i == 11132310:
        p.board[targets[0][1]].ignore_ward = True
    elif i == 11133310:
        summon(g, p, WILD if getattr(i, 'boosts', 0) >= 5 else KNIGHT)
    elif i == 11134110:
        summon(g, p, ONION, 3)
    elif i == 11134120:
        p.deck.extend(map(int, hand))
        hand.clear()
        g.rng.shuffle(p.deck)
        draws(g, p, 6)
        boost(p, 6)
    elif i == 11141110:
        for v in enemies:
            v.damage(9, u)
        draws(g, p, 2)
    elif i == 11141120:
        summon(g, p, 90041130, 2)
    elif i == 11141310:
        v = g.summon(p, 90041120)
        if v:
            v.requires_overflow = True
    elif i == 11142110:
        p.maxpp = min(10, p.maxpp+1)
    elif i == 11142120 and p.maxpp >= 7:
        g.draw(p)
    elif i == 11142310:
        g.summon(p, 90041120)
        for v in q.board:
            v.damage(5)
        q.damage(5)
    elif i == 11143110 and p.maxpp >= 7:
        summon(g, p, WILD)
    elif i == 11144110:
        for k, c in enumerate(p.deck):
            if cost(c) >= 6:
                p.deck[k] = modified(c, 'discount', cost(c)-5)
        if paid <= 5:
            for v in q.board:
                v.damage(5, u)
    elif i == 11144120:
        for _ in range(2 if p.maxpp >= 7 else 1):
            amulets.place(g, p, CRYSTAL)
    elif i in (11151110, 11152110):
        p.damage(1)
    elif i == 11151120 and enemies:
        enemies[0].destroy()
    elif i == 11151310:
        enemies[0].damage(4)
        p.damage(1)
    elif i == 11152120:
        draws(g, p, 2 if p.damaged else 1)
    elif i == 11152310:
        reanimate(g, p, 7)
        p.damage(3)
    elif i == 11153310:
        summon(g, p, WILD if p.damaged else KNIGHT)
    elif i == 11154110:
        grant(p, 11154112, 3)
        p.damage(1)
        q.damage(1)
    elif i == 11154120:
        p.damage(1)
        g.to_hand(p, 90054120)
    elif i == 11161110:
        summon(g, p, KNIGHT, 2)
    elif i == 11161120 and paid == 6:
        buff(u, 2)
        u.storm = True
    elif i == 11161310:
        p.heal(1)
        if paid == 3:
            draws(g, p, 2)
    elif i == 11162110:
        p.heal(1)
    elif i == 11162120:
        for v in list(q.board):
            if v.hp <= 3:
                g.banish(q, v)
    elif i == 11162310:
        units = p.board+q.board
        if units:
            high = max(v.atk for v in units)
            g.rng.choice([v for v in units if v.atk == high]).destroy()
    elif i == 11163110 and paid == 6 and not u.evo:
        u.evo = 2
        buff(u, 3)
        g.evolution_triggers(p, u)
    elif i == 11164120:
        tutor(g, p, low=5)
    elif i == 11171110:
        u.hp += len(p.artifacts)
    elif i == 11171120:
        g.to_hand(p, 90071150)
    elif i == 11171310:
        for c in (90071160, 90071140, 90071150):
            g.summon(p, c)
    elif i == 11172110:
        g.summon(p, 90071120)
        g.to_hand(p, 90071120)
    elif i == 11172120:
        g.to_hand(p, modified(90072120, 'barrier', 1))
    elif i == 11172310:
        for _ in range(3):
            g.to_hand(p, 90071110)
    elif i == 11173110 and paid >= 4:
        evolve(u)
        if paid == 10:
            high = max((cost(c) for c in p.deck if CARDS[c]['type'] == 'フォロワー'), default=-1)
            tutor(g, p, low=high, high=high, free=True)
    elif i == 11173310:
        if p.hp > q.hp:
            q.damage(2)
        elif p.hp < q.hp:
            p.heal(3)
    elif i == 11174110:
        permanent(p, 11174112)
        g.summon(p, 90074120)
        g.summon(p, 90074130)
    elif i == 11174120:
        for k in reversed(range(len(hand))):
            g.discard(p, k)


def evolution(g, p, q, u, targets):
    i = u.id
    super_evo = u.evo == 2
    if i == 11102110 and targets:
        p.board[targets[0][1]].barrier = True
    elif i in (11103110, 11142120, 11164120) and targets:
        q.board[targets[0][1]].damage(3 if i == 11103110 else 2, u)
    elif i == 11104110 and sum(CARDS[c]['class'] == 'ニュートラル' for c in p.hand+p.deck) >= 12:
        permanent(p, 11104112)
    elif i == 11111110:
        buff(u, len(p.board)+len(p.amulets)-1)
    elif i == 11113110:
        g.to_hand(p, WILD)
        g.to_hand(p, KNIGHT)
    elif i == 11114110:
        grant(p, 11114112, 2)
        if super_evo and 11114112 in p.counts:
            p.counts.pop(11114112)
            p.crests.remove(11114112)
            summon(g, p, evolved=True, storm=True)
    elif i == 11124120:
        summon(g, p)
    elif i in (11131120, 11171120):
        summon(g, p, KNIGHT)
    elif i == 11132110 and super_evo:
        for v in p.board:
            if snowman(v):
                buff(v, 1)
    elif i == 11132120:
        g.draw(p)
        boost(p)
    elif i == 11133110 and super_evo and expansion_events.earth(g, p, 2):
        draws(g, p, 2)
        p.heal(2)
    elif i == 11134110:
        grant(p, 11134112, 3)
    elif i == 11141120:
        for v in p.board:
            if '海洋' in CARDS[v.id]['traits']:
                v.hp += 2
    elif i == 11142110:
        p.maxpp = min(10, p.maxpp+1)
    elif i == 11144120:
        amulets.place(g, p, CRYSTAL)
    elif i == 11152110 and targets:
        q.board[targets[0][1]].attack_locked = True
    elif i == 11152120:
        g.summon(p, 11161120)
    elif i == 11154110:
        for _ in range(2 if super_evo else 1):
            p.damage(1)
            q.damage(1)
    elif i == 11154120:
        p.damage(1)
        g.to_hand(p, 90054110)
    elif i == 11164110:
        amulets.place(g, p, 90064220)
        if super_evo:
            p.heal(3)
    elif i == 11172110:
        for v in p.board:
            if '人形' in CARDS[v.id]['traits']:
                v.granted_ward = True
    elif i == 11172120 and targets:
        g.summon(p, p.hand[targets[0][1]])
    elif i == 11174110 and super_evo:
        for c in (90071120, 90071110):
            g.to_hand(p, modified(c, 'bane', 1))


def entry(g, p, u, played):
    if snowman(u):
        if 11124122 in p.counts:
            p.counts[11124122] += 1
        for ally in list(p.board):
            if ally.id == 11113110:
                u.atk += 1
                u.rush = True
            if ally.id == 11122120:
                g.draw(p)
    if 11174112 in p.crests and '人形' in CARDS[u.id]['traits']:
        u.storm = u.granted_ward = True
    if played:
        for ally in p.board:
            if ally.id == 11104120 and ally is not u:
                step = getattr(ally, 'gift_step', 0)
                if step == 0:
                    u.rush = True
                elif step == 1:
                    u.granted_ward = u.barrier = True
                elif step == 2:
                    buff(u, 3)
                ally.gift_step = step+1


def attack(g, p, q, u, defender):
    if 11103312 in p.crests and not p.attack_healed:
        p.attack_healed = True
        p.heal(1)
    if 11134112 in p.crests and snowman(u):
        u.atk += 1
    if u.id == ONION:
        boost(p)
    if u.id == 11153110:
        p.damage(1)
        if defender:
            u.attack_limit = max(2, u.attack_limit)
            u.spent = u.attacks >= u.attack_limit
    if u.id == 90074130 and defender:
        defender.damage(u.atk, u)
    if getattr(u, 'blizzard', False):
        for v in q.board:
            v.damage(u.atk, u)


def death(g, p, q, u):
    if not u.last_words:
        return
    i = u.id
    if i == 11101110:
        tutor(g, p, low=2, high=2)
    elif i == 11111120:
        q.damage(6)
    elif i == 11131110:
        boost(p)
    elif i == 11133110:
        amulets.add_stack(g, p, '土', 1)
    elif i == 11151110:
        q.damage(5)
    elif i == 90054110:
        q.damage(2)
    elif i == 90054120:
        p.heal(2)
    elif i == 11174120:
        g.summon(p, i)


def end(g, p, q):
    for u in list(p.board):
        if u.id == 11131120:
            boost(p, sum(map(snowman, p.board)))
        elif u.id == 11163110:
            p.heal(2 if u.evo else 1)
        elif u.id == 11174120:
            for v in q.board:
                v.destroy()
    if 11111312 in p.crests:
        for v in q.board:
            v.hp -= 5
    if 11124122 in p.counts:
        expansion_events.hit(g, q.board, p.counts[11124122])
    if 11163312 in p.crests:
        g.draw(p)
        p.heal(1)


def lloyd_targets(p, q, actions, enemy_target):
    """Prefer all eligible Lloyds, retaining other slots for multi-target effects."""
    slots = {k for k, v in enumerate(q.board) if v.id == 90074120}
    if not slots:
        return actions

    def priority(move):
        op, j, *args = move
        if isinstance(args[0], tuple):
            return sum(zone == '敵軍' and k in slots for zone, k in args)
        if op == 'play':
            i = p.hand[j]
            if i == 10642310:
                args = args[1:]  # discard, then enemy
            elif i not in enemy_target and i not in (10012110, 90021310, 10973310, 10971110,
                                                       10762110, 10862310, 10672120, 10652310, 11042110):
                return 0
        elif op == 'act':
            if p.amulets[j].id not in (10001210, 10763210, CRYSTAL):
                return 0
        elif op in ('evo', 'super'):
            from wb.game import card_modes
            if p.board[j].id in card_modes.EVO or p.board[j].id in (10871120, 10933110, 10874120):
                return 0
        else:
            return 0
        return sum(k in slots for k in args)

    scores = {m: priority(m) for m in actions if len(m) > 2}
    best = {}
    for m, n in scores.items():
        best[m[:2]] = max(n, best.get(m[:2], 0))
    return [m for m in actions if len(m) <= 2 or scores[m] == best[m[:2]]]
