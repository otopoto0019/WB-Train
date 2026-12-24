"""Deck Portal set 11 and rotation regression cases."""
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wb.game.battle import Game
from wb.game.catalog import ALTERNATE, CARDS, EFFECTS, ROOT, ROTATION, SNOW_FESTA, deck, implemented
from wb.game.mechanics import HandCard, cost
from wb.environment.native_env import NativeEnv, lib
from wb.environment.python_env import HISTORY_SIZE, VOCAB, ShadowverseEnv


class Rotation(unittest.TestCase):
    def test_set_and_related_cards(self):
        self.assertEqual(len(SNOW_FESTA), 78)
        self.assertEqual(len(ROTATION), 518)
        self.assertFalse(any(c['cardSetNumber'] == 5 for c in ROTATION.values()))
        self.assertIn(10131320, ROTATION)
        self.assertTrue(all(map(implemented, ROTATION)))
        for i, card in CARDS.items():
            self.assertLess(VOCAB[abs(i)], HISTORY_SIZE)
            self.assertTrue(set(card['relatedCardIds']) <= CARDS.keys())
            self.assertTrue(set(card['effectIds']) <= EFFECTS.keys())
        self.assertEqual(set(VOCAB.values()), set(range(1, len(VOCAB)+1)))

    def test_bundled_and_expired(self):
        for name in ('p1.json', 'p2.json', 'w_zikkentai.json'):
            cards = deck(ROOT/name, False)
            self.assertTrue(SNOW_FESTA.intersection(cards))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'deck.json'
            for i in (10501110, 10503210, 90001120, 11144122):
                invalid = [i] + cards[1:]
                path.write_text(json.dumps({'class': 'ウィッチ', 'cards': invalid}))
                for manual in (False, True):
                    with self.assertRaisesRegex(ValueError, str(i)):
                        deck(path, manual)
                if lib:
                    with self.assertRaisesRegex(ValueError, str(i)):
                        NativeEnv(_decks=(invalid, cards)).reset(0)


class FestaRules(unittest.TestCase):
    def setUp(self):
        self.g = Game(17)
        self.p, self.q = self.g.players
        self.p.own_turn = True
        self.p.turn = 8
        self.p.hand.clear()

    def play(self, card, pp, *args):
        self.p.hand.insert(0, card)
        self.p.pp = self.p.maxpp = pp
        self.g.step(('play', 0, *args))

    def test_snowman_entry_and_enhance(self):
        self.play(11113110, 3)
        self.play(11123310, 5)
        self.assertEqual([(v.atk, v.hp, v.evo, v.rush) for v in self.p.board[1:]],
                         [(3, 2, 0, True), (5, 4, 1, True), (5, 4, 1, True)])
        self.assertEqual(self.g.last_public_play, (11123310, 11123310, 'enhance', 5))

    def test_crest_and_super_evolution(self):
        self.play(11114110, 4)
        self.g.step(('super', 0))
        self.assertNotIn(11114112, self.p.crests)
        self.assertEqual([v.evo for v in self.p.board], [2, 1, 1])
        self.assertTrue(self.p.board[-1].storm)

    def test_hand_target_after_removal(self):
        self.p.hand = [11134120]
        self.play(11101310, 1, ('手札', 1))
        self.play(11143310, 3, ('手札', 1))
        self.assertEqual(cost(self.p.hand[0]), 8)
        self.assertEqual(self.p.hand[0].health_bonus, 2)

    def test_choice_and_ward(self):
        self.play(11103310, 2, 0)
        self.play(11124110, 9)
        self.g.summon(self.q, 90001130)
        self.assertIn(('attack', 2, -1), self.g.moves())
        self.g.step(('attack', 2, -1))
        self.assertFalse(self.q.board)
        self.assertEqual(self.q.hp, 17)

    def test_boost_and_onion(self):
        self.p.hand = [HandCard(11133310, 4)]
        self.play(11134110, 6)
        self.g.step(('evo', 0))
        self.g.summon(self.q, 10002120)
        self.g.step(('attack', 1, 0))
        self.assertEqual(self.q.board[0].hp, 8)
        self.play(self.p.hand.pop(), 2)
        self.assertEqual(self.p.board[-1].id, 90001140)

    def test_filene_crystals(self):
        self.assertNotIn(11144120, ALTERNATE)
        self.play(11144120, 7)
        self.assertEqual([a.id for a in self.p.amulets], [11144122]*2)
        self.g.summon(self.q, 10002120)
        self.g.step(('act', 0, 0))
        self.assertEqual(self.q.board[0].hp, 7)
        self.assertEqual(len(self.p.board), 1)
        self.assertEqual(len(self.p.amulets), 1)

    def test_damage_and_healing(self):
        self.play(11154110, 5)
        self.assertTrue(self.p.board[-1].rush)
        self.play(11153310, 2)
        self.assertEqual(self.p.board[-1].id, 90001140)
        self.play(11164110, 5)
        self.g.step(('super', 3))
        self.assertEqual((self.p.hp, self.p.board[0].atk), (20, 5))

    def test_lloyd_and_multiple_targets(self):
        for i in (10002120, 90074120, 10002120):
            self.g.summon(self.q, i)
        self.p.hand = [11102310, 11141110]
        self.p.maxpp = self.p.pp = 9
        self.assertEqual([m for m in self.g.moves() if m[0] == 'play'], [
            ('play', 0, ('敵軍', 1)),
            ('play', 1, ('敵軍', 0), ('敵軍', 1)),
            ('play', 1, ('敵軍', 1), ('敵軍', 2)),
        ])

    def test_puppets_and_revival(self):
        self.play(11174110, 9)
        self.assertTrue(all(v.storm and v.granted_ward for v in self.p.board[1:]))
        self.play(11174120, 10)
        self.p.board[-1].destroy()
        self.g.deaths(self.p, self.q)
        self.assertEqual(self.p.board[-1].hp, 15)


@unittest.skipUnless(lib, 'build wb_sim first')
class FestaParity(unittest.TestCase):
    def test_all_classes(self):
        classes = sorted({c['class'] for c in ROTATION.values()} - {'ニュートラル'})
        for seed, leader in enumerate(classes):
            pool = [i for i in sorted(SNOW_FESTA) if CARDS[i]['class'] in (leader, 'ニュートラル')]
            rng = random.Random(seed)
            decks = [rng.sample(pool*3, 40) for _ in range(2)]
            py, native = ShadowverseEnv(_decks=decks), NativeEnv(_decks=decks)
            self.addCleanup(native.close)
            a, b = py.reset(seed), native.reset(seed)
            for step in range(2000):
                self.assertEqual(a, b, (leader, step))
                if a.done:
                    break
                k = rng.randrange(len(a.actions))
                a, b = py.step(k), native.step(k)
            self.assertTrue(a.done)
