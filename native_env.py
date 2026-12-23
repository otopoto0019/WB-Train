"""Optional Python client of the standalone WB C ABI. No game rules live here."""
import ctypes as ct
import json
import operator
import os
import secrets
import sys
from types import SimpleNamespace
import weakref

from play_log import LoggedEnv, LogMixin
from rl_api import ROOT, Transition, ShadowverseEnv, deck

LIBRARY = ROOT / "build" / ("wb_sim.dll" if sys.platform == "win32" else
                            "libwb_sim.dylib" if sys.platform == "darwin" else "libwb_sim.so")
Deck = ct.c_int * 40


def _load():
    lib = ct.CDLL(str(LIBRARY))
    for name, result, args in (
        ("wb_create", ct.c_void_p, [ct.c_uint64, Deck, Deck]),
        ("wb_free", None, [ct.c_void_p]),
        ("wb_error", ct.c_char_p, []),
        ("wb_state", ct.c_char_p, [ct.c_void_p]),
        ("wb_step", ct.c_char_p, [ct.c_void_p, ct.c_int]),
    ):
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


mode = os.environ.get("WB_SIMULATOR", "auto")
if mode not in ("auto", "python", "cpp"):
    raise ValueError("WB_SIMULATOR must be auto, python or cpp")
lib = _load() if mode == "cpp" or (mode == "auto" and LIBRARY.exists()) else None


def _tuple(v):
    return tuple(map(_tuple, v)) if isinstance(v, list) else v


class NativeEnv:
    def __init__(self, p1=ROOT / "p1.json", p2=ROOT / "p2.json", *, _decks=None):
        if lib is None:
            raise RuntimeError("Build wb_sim first")
        decks = _decks if _decks is not None else (deck(p1, False), deck(p2, False))
        if any(len(cards) != 40 for cards in decks):
            raise ValueError("expected 40 cards per deck")
        self.decks = tuple(Deck(*cards) for cards in decks)
        self._handle = None

    def close(self):
        if self._handle:
            self._release()
            self._handle = None

    def reset(self, seed=None):
        self.close()
        self.seed = secrets.randbits(64) if seed is None else operator.index(seed)
        if abs(self.seed) >= 2**64:
            raise ValueError("seed must fit in 64 bits")
        self._handle = lib.wb_create(abs(self.seed), *self.decks)
        if not self._handle:
            raise ValueError(lib.wb_error().decode())
        self._release = weakref.finalize(self, lib.wb_free, self._handle)
        return self._decode(lib.wb_state(self._handle))

    def step(self, action_index):
        if not self._handle or self._done:
            raise RuntimeError("Call reset() before stepping a new episode.")
        if isinstance(action_index, bool):
            raise TypeError("Expected an integer action index.")
        k = operator.index(action_index)
        if not 0 <= k < self._count:
            raise ValueError("Action index outside current legal actions.")
        return self._decode(lib.wb_step(self._handle, k))

    def _decode(self, raw):
        if raw is None:
            message = lib.wb_error().decode()
            self.close()
            raise RuntimeError(message)
        data = json.loads(raw)
        obs = data["observation"]
        for key in ("self", "opponent"):
            obs[key]["crests"] = list(map(tuple, obs[key]["crests"]))
        for c in obs["hand"]:
            if "materials" in c:
                c["materials"] = tuple(c["materials"])
        data["actions"] = _tuple(data["actions"])
        data["rewards"] = tuple(data["rewards"])
        self._count = len(data["actions"])
        self._done = data["done"]
        return Transition(**data)


def _player(snapshot):
    obj = SimpleNamespace(**snapshot)
    obj.board = [SimpleNamespace(**u) for u in obj.board]
    obj.amulets = [SimpleNamespace(**a) for a in obj.amulets]
    return obj


class NativeLoggedEnv(LogMixin, NativeEnv):
    def _decode(self, raw):
        from battle import Game
        t = super()._decode(raw)
        # Game.label reads only the visible hand and public boards.
        players = [_player(t.observation[key]) for key in ("self", "opponent")]
        players[0].hand = [c["id"] for c in t.observation["hand"]]
        if t.player:
            players.reverse()
        self._game = SimpleNamespace(seed=self.seed, active=t.player, players=players)
        self._game.label = Game.label.__get__(self._game)
        return t


class NativeWorkerEnv(NativeEnv):
    """Adapt a public transition to the H2 encoder without exposing hidden cards."""
    def reset(self, seed=None):
        import worker_h2
        self.zones = [worker_h2.ZoneCache(), worker_h2.ZoneCache()]
        return super().reset(seed)

    def _decode(self, raw):
        from mechanics import HandCard
        from worker_h2 import LiveView
        t = super()._decode(raw)
        obs = t.observation
        own, other = (_player(obs[key]) for key in ("self", "opponent"))
        for p in (own, other):
            p.counts = dict(p.crests)
            p.crests = list(p.counts)
            p.deck = range(p.deck_size)
            p.grave, p.spent_shadows, p.bonus_shadows = (), 0, p.shadows
        other.hand = range(other.hand_size)
        own.hand = []
        for row in obs["hand"]:
            card = row["id"]
            if len(row) > 2:
                card = HandCard(card)
                vars(card).update((k, v) for k, v in row.items() if k not in ("cost", "id"))
            own.hand.append(card)
        past = tuple((p["card_id"], p["played_id"], p["form"], p["paid_pp"])
                     for p in obs["opponent_last_turn_plays"])
        view = LiveView(own, other, obs["mulligan"], past, self.zones)
        return Transition(t.player, view, t.actions, t.rewards, t.done, t.winner)


Environment = NativeEnv if lib else ShadowverseEnv
TrainingLog = NativeLoggedEnv if lib else LoggedEnv


def rollout_class(direct):
    if not direct:
        return Environment
    if lib:
        return NativeWorkerEnv
    from worker_h2 import WorkerEnv
    return WorkerEnv
