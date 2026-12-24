"""Optional Python client of the standalone WB C ABI. No game rules live here."""
import ctypes as ct
import operator
import os
import secrets
import struct
import sys
from types import SimpleNamespace
import weakref

import numpy as np

from play_log import LoggedEnv, LogMixin
from rl_api import ROOT, Transition, ShadowverseEnv, deck

LIBRARY = ROOT / "build" / ("wb_sim.dll" if sys.platform == "win32" else
                            "libwb_sim.dylib" if sys.platform == "darwin" else "libwb_sim.so")
Deck = ct.c_int * 40


class Frame(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("player", "count", "winner")]


class BinaryFeatures:
    """Caller-owned float32 arrays. They remain valid after step or close."""
    __slots__ = ("context", "moves", "layout")

    def __init__(self, count):
        self.layout = ()
        self.context = np.empty(1140, dtype=np.float32)
        self.moves = np.empty((count, 148), dtype=np.float32)


def _snapshot(raw):
    # Tags and little-endian word layout are defined by api.cpp::encode.
    pos = 0

    def read():
        nonlocal pos
        tag = raw[pos]
        pos += 1
        if tag <= 2:
            return (None, False, True)[tag]
        n, = struct.unpack_from("<i", raw, pos)
        pos += 4
        if tag == 3:
            return n
        if tag == 4:
            pos += n
            return raw[pos-n:pos].decode()
        if tag == 5:
            return [read() for _ in range(n)]
        if tag == 6:
            return {read(): read() for _ in range(n)}
        raise ValueError("unknown snapshot tag")

    data = read()
    if pos != len(raw):
        raise ValueError("unexpected data after snapshot")
    return data


def _load():
    lib = ct.CDLL(str(LIBRARY))
    for name, result, args in (
        ("wb_create", ct.c_void_p, [ct.c_uint64, Deck, Deck]),
        ("wb_free", None, [ct.c_void_p]),
        ("wb_error", ct.c_char_p, []),
        ("wb_advance", ct.c_int, [ct.c_void_p, ct.c_int, ct.POINTER(Frame)]),
        ("wb_features", ct.c_int, [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]),
        ("wb_snapshot", ct.c_void_p, [ct.c_void_p, ct.POINTER(ct.c_size_t)]),
    ):
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    if hasattr(lib, "wb_sparse"):
        lib.wb_sparse.argtypes = [ct.c_void_p, ct.c_size_t]
        lib.wb_sparse.restype = ct.c_size_t
    if hasattr(lib, "wb_decision"):
        lib.wb_decision.argtypes = lib.wb_advance.argtypes
    if hasattr(lib, "wb_prepare"):
        lib.wb_prepare.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                                   ct.c_void_p, ct.c_size_t]
    if hasattr(lib, "wb_layout"):
        lib.wb_layout.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint8)]
        lib.wb_compact.argtypes = lib.wb_features.argtypes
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
        return self._advance(-1)

    def step(self, action_index):
        if not self._handle or self._done:
            raise RuntimeError("Call reset() before stepping a new episode.")
        if isinstance(action_index, bool):
            raise TypeError("Expected an integer action index.")
        k = operator.index(action_index)
        if not 0 <= k < self._count:
            raise ValueError("Action index outside current legal actions.")
        return self._advance(k)

    def _fail(self):
        message = lib.wb_error().decode()
        self.close()
        raise RuntimeError(message)

    def _advance(self, action):
        frame = Frame()
        advance = getattr(self, "_decision", lib.wb_advance)
        if not advance(self._handle, action, ct.byref(frame)):
            self._fail()
        self._count, self._done = frame.count, frame.winner >= 0
        return self._decode(frame)

    def _decode(self, frame):
        size = ct.c_size_t()
        raw = lib.wb_snapshot(self._handle, ct.byref(size))
        if not raw:
            self._fail()
        data = _snapshot(ct.string_at(raw, size.value))
        obs = data["observation"]
        for key in ("self", "opponent"):
            obs[key]["crests"] = list(map(tuple, obs[key]["crests"]))
        for c in obs["hand"]:
            if "materials" in c:
                c["materials"] = tuple(c["materials"])
        data["actions"] = _tuple(data["actions"])
        data["rewards"] = tuple(data["rewards"])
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


class PendingFeatures:
    """Valid until the next step of this worker-owned game."""
    __slots__ = ("env", "count", "layout", "encode")

    def __init__(self, env, count, layout, encode):
        self.env, self.count, self.layout, self.encode = env, count, layout, encode


def write_group(states, contexts, moves):
    """Encode directly into contiguous, caller-owned CPU float32 matrices."""
    import torch
    for tensor, width in ((contexts, 1140), (moves, 148)):
        if (tensor.device.type != "cpu" or tensor.dtype != torch.float32 or
                not tensor.is_contiguous() or tensor.ndim != 2 or tensor.size(1) != width):
            raise ValueError("invalid native output buffer")
    if len(contexts) != len(states) or len(moves) != sum(t.observation.count for t in states):
        raise ValueError("wrong native row count")
    c, m = contexts.data_ptr(), moves.data_ptr()
    for t in states:
        obs = t.observation
        if not obs.encode(obs.env._handle, c, 1140, m, 148 * obs.count):
            obs.env._fail()
        c += 1140 * 4
        m += 148 * obs.count * 4


class NativeWorkerEnv(NativeEnv):
    """Internal H2 decisions use indices only. Forced moves skip encoding."""
    def enable_forced_steps(self):
        self._decision = getattr(lib, "wb_decision", lib.wb_advance)

    def _decode(self, frame):
        features = None
        if not self._done and frame.count > 1:
            count, encode = frame.count, lib.wb_features
            layout = ()
            threshold = getattr(self, "compact_threshold", 1 << 30)
            if frame.player in getattr(self, "compact_seats", ()):
                threshold = 2
            if count >= threshold and hasattr(lib, "wb_layout"):
                sizes = (ct.c_uint8 * 9)()
                count = lib.wb_layout(self._handle, sizes)
                layout = tuple(n for n in sizes if n)
                encode = lib.wb_compact
            if getattr(self, "defer_features", False):
                features = PendingFeatures(self, count, layout, encode)
            else:
                features = BinaryFeatures(count)
                features.layout = layout
                c, m = features.context, features.moves
                if not encode(self._handle, c.ctypes.data, c.size, m.ctypes.data, m.size):
                    self._fail()
        winner = frame.winner if self._done else None
        reward = 0 if winner is None else 1 if winner == 0 else -1
        return Transition(frame.player, features, range(frame.count),
                          (reward, -reward), self._done, winner)


class SnapshotWorkerEnv(NativeEnv):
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
        return SnapshotWorkerEnv if os.getenv("WB_FEATURES") == "python" else NativeWorkerEnv
    from worker_h2 import WorkerEnv
    return WorkerEnv


def profile_native(directory):
    """Collect inclusive native stages on the worker's simulation thread."""
    if not hasattr(lib, "wb_timing"):
        return
    import csv
    from multiprocessing.util import Finalize
    counters = ct.c_uint64 * 4
    lib.wb_timing.argtypes = [ct.c_int, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    lib.wb_timing.restype = None
    lib.wb_timing(1, None, None)

    def save():
        calls, ns = counters(), counters()
        lib.wb_timing(0, calls, ns)
        with (directory / f"native-{os.getpid()}.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["stage", "calls", "total_ns"])
            writer.writerows(zip(("step", "apply", "legal", "features"), calls, ns))
    Finalize(None, save, exitpriority=11)


def advance_group(active, numbers, choices):
    """Mixed worker only. Logging and older libraries use single steps."""
    n = len(numbers)
    if len(choices) != n:
        raise ValueError("one action per game required")
    if n < 2 or not hasattr(active[numbers[0]][0], "_decision") or not hasattr(lib, "wb_step_batch"):
        for number, choice in zip(numbers, choices):
            game = active[number]
            game[1] = game[0].step(choice)
        return
    batch = lib.wb_step_batch
    batch.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int), ct.POINTER(Frame), ct.c_size_t]
    games = [active[number] for number in numbers]
    handles = (ct.c_void_p * n)(*(g[0]._handle for g in games))
    actions = (ct.c_int * n)(*choices)
    frames = (Frame * n)()
    if not batch(handles, actions, frames, n):
        raise RuntimeError(lib.wb_error().decode())
    for game, frame in zip(games, frames):
        env = game[0]
        env._count, env._done = frame.count, frame.winner >= 0
        game[1] = env._decode(frame)
