"""What the occupancy says, once it can be trusted, for the FSM (K89).

A function of the answers of the A-03 model and of the settings: no clock, no database. One
estimate is of a window of 5 minutes, so estimates that count are taken from windows that do not
overlap; `confirm_count` of them in a row, all of one kind, make the room empty or occupied.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from app.a03.predict import INTERVAL_S, WINDOW_SAMPLES, OccupancyAnswer
from app.control.fsm import Presence

# Why the FSM did not use the occupancy in a cycle
Reason = Literal["policy_display", "unavailable", "stale", "quality", "unconfirmed"]
WINDOW_S = WINDOW_SAMPLES * INTERVAL_S


@dataclass(frozen=True)
class OccupancyConfig:
    policy: str
    confirm_count: int
    max_age_s: int
    allowed_quality: frozenset[str]


@dataclass(frozen=True)
class Sample:
    """One estimate that counts towards the confirmation: its window end and what it said."""

    window_end: datetime
    occupied: bool


@dataclass(frozen=True)
class OccupancyView:
    level: str | None  # what the newest estimate said, for the log
    presence: Presence | None  # what the FSM is given; None when it is not known or not used
    reason: Reason | None  # why `presence` is None; None when it is used


def read(
    history: tuple[Sample, ...],
    answer: OccupancyAnswer | None,
    window_end: datetime | None,
    now: datetime,
    config: OccupancyConfig,
) -> tuple[tuple[Sample, ...], OccupancyView]:
    """The history kept for the next cycle and what the FSM is to be told.

    The history is emptied by an estimate that is missing, old or of a quality that is not
    allowed, and by one of the other kind than the last, because "in a row" means no break.
    """
    level = None if answer is None else answer.level
    if answer is None or answer.level is None or window_end is None:
        return (), OccupancyView(level, None, "unavailable")
    if (now - window_end).total_seconds() > config.max_age_s:
        return (), OccupancyView(level, None, "stale")
    if answer.quality not in config.allowed_quality:
        return (), OccupancyView(level, None, "quality")

    sample = Sample(window_end, answer.level != "low")
    if history and history[-1].occupied != sample.occupied:
        history = ()
    if not history or (sample.window_end - history[-1].window_end).total_seconds() >= WINDOW_S:
        history = (*history, sample)[-config.confirm_count :]

    if len(history) < config.confirm_count:
        return history, OccupancyView(level, None, "unconfirmed")
    if config.policy != "control":
        return history, OccupancyView(level, None, "policy_display")
    return history, OccupancyView(level, "occupied" if sample.occupied else "empty", None)


def operator_view(level: str) -> OccupancyView:
    """K106: the level the operator chose is the presence at once, with no confirmation."""
    return OccupancyView(level, "empty" if level == "low" else "occupied", None)
