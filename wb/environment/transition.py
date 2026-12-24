from dataclasses import dataclass

@dataclass(frozen=True)
class Transition:
    player: int                 # Seat whose perspective is returned (0 or 1).
    observation: dict
    actions: tuple              # Choose an index in this tuple.
    rewards: tuple              # Always in seat order.
    done: bool
    winner: int or None
