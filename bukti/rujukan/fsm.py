"""The control state machine (SRS 8.6, K29-K31). A pure function: no clock, no database."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

FsmState = Literal[
    "monitoring",
    "comfort",
    "cooling_required",
    "reduce_cooling",
    "failsafe",
    "hold_empty",
    "hold_occupied",
]
# What the occupancy says once it is confirmed (K89); None is "not known"
Presence = Literal["empty", "occupied"]


@dataclass(frozen=True)
class FsmConfig:
    t_lower: float
    t_upper: float
    hysteresis: float
    cooldown_min: float
    min_duration_s: int
    setpoint_step: int
    setpoint_min: int
    setpoint_max: int
    # The setpoints every AC has recorded (K39), within min and max; empty means any whole number
    # from min to max.
    setpoints: tuple[int, ...] = ()
    # K107, expo only: an empty room switches a running AC off instead of leaving it as K89 does
    empty_off: bool = False


@dataclass(frozen=True)
class AcView:
    """What the backend believes the AC is doing; `None` is "not known"."""

    power: bool | None
    setpoint: int | None


@dataclass(frozen=True)
class Inputs:
    now: datetime
    trep: float | None
    data_valid: bool  # at least one fresh, valid physical point
    broker_connected: bool
    ac: AcView
    last_command_at: datetime | None
    presence: Presence | None = None
    # K109, expo only: the safety rules say the box is not safe; the FSM stays in failsafe
    unsafe: bool = False


@dataclass(frozen=True)
class Pending:
    """A state the room is heading for, and since when the condition for it has held."""

    target: FsmState
    since: datetime


@dataclass(frozen=True)
class Memory:
    state: FsmState = "monitoring"
    pending: Pending | None = None


@dataclass(frozen=True)
class Command:
    """The state every AC is to be put in; `setpoint` is None when they are to be off."""

    power: bool
    setpoint: int | None = None


@dataclass(frozen=True)
class Decision:
    memory: Memory
    command: Command | None
    # A command is wanted but the cooldown has not passed; it comes out in a later cycle.
    deferred: bool


def options(config: FsmConfig) -> tuple[int, ...]:
    return config.setpoints or tuple(range(config.setpoint_min, config.setpoint_max + 1))


def start_setpoint(config: FsmConfig) -> int:
    """Where to set an AC whose setpoint is unknown: the middle of the comfort zone, as near as
    the setpoints the ACs have recorded allow."""
    middle = round((config.t_lower + config.t_upper) / 2)
    return min(options(config), key=lambda option: (abs(option - middle), option))


def cooldown_remaining_s(
    last_command_at: datetime | None, now: datetime, cooldown_min: float
) -> int:
    if last_command_at is None:
        return 0
    remaining = cooldown_min * 60 - (now - last_command_at).total_seconds()
    return max(0, round(remaining))


def wanted_command(state: FsmState, ac: AcView, config: FsmConfig) -> Command | None:
    choices = options(config)
    if state == "cooling_required":
        if ac.power is not True:
            remembered = ac.setpoint if ac.setpoint in choices else None
            return Command(True, remembered or start_setpoint(config))
        if ac.setpoint is None:
            return Command(True, start_setpoint(config))
        # a step past the lowest setpoint stops there; already there, there is nothing to do
        lower = [o for o in choices if o <= ac.setpoint - config.setpoint_step]
        target = max(lower) if lower else min(choices)
        return Command(True, target) if target < ac.setpoint else None
    if state == "reduce_cooling":
        if ac.power is False:
            return None
        if ac.power is True and ac.setpoint is not None:
            higher = [o for o in choices if o >= ac.setpoint + config.setpoint_step]
            target = min(higher) if higher else max(choices)
            if target > ac.setpoint:
                return Command(True, target)
        return Command(False)
    if state == "hold_occupied":
        # people are there, so the AC is not switched off; the setpoint may still go up
        if ac.power is True and ac.setpoint is not None:
            higher = [o for o in choices if o >= ac.setpoint + config.setpoint_step]
            target = min(higher) if higher else max(choices)
            if target > ac.setpoint:
                return Command(True, target)
    return None


def next_state(memory: Memory, trep: float, now: datetime, config: FsmConfig) -> Memory:
    """Thresholds, hysteresis and the minimum duration (K29)."""
    h = config.hysteresis
    # a held state keeps the condition it holds back, so the hysteresis is the same
    if memory.state in ("cooling_required", "hold_empty"):
        return Memory("comfort") if trep < config.t_upper - h else Memory("cooling_required")
    if memory.state in ("reduce_cooling", "hold_occupied"):
        return Memory("comfort") if trep > config.t_lower + h else Memory("reduce_cooling")

    wanted: FsmState | None = None
    if trep > config.t_upper + h:
        wanted = "cooling_required"
    elif trep < config.t_lower - h:
        wanted = "reduce_cooling"
    if wanted is None:
        return Memory("comfort")
    pending = memory.pending if memory.pending and memory.pending.target == wanted else None
    pending = pending or Pending(wanted, now)
    if (now - pending.since).total_seconds() >= config.min_duration_s:
        return Memory(wanted)
    return Memory("comfort", pending)


def hold(memory: Memory, presence: Presence | None) -> Memory:
    """K89: no cooling is started in an empty room, and no cooling is stopped with people in it."""
    if presence == "empty" and memory.state == "cooling_required":
        return Memory("hold_empty")
    if presence == "occupied" and memory.state == "reduce_cooling":
        return Memory("hold_occupied")
    return memory


def step(memory: Memory, inputs: Inputs, config: FsmConfig) -> Decision:
    """One control cycle: the new state and, if one is due, the command to send."""
    if inputs.unsafe or not (inputs.data_valid and inputs.broker_connected) or inputs.trep is None:
        return Decision(Memory("failsafe"), None, False)
    if memory.state == "failsafe":
        return Decision(Memory("monitoring"), None, False)
    if memory.state == "monitoring":
        return Decision(Memory("comfort"), None, False)

    new = hold(next_state(memory, inputs.trep, inputs.now, config), inputs.presence)
    command = wanted_command(new.state, inputs.ac, config)
    if config.empty_off and inputs.presence == "empty" and inputs.ac.power is True:
        command = Command(False)
    if command is None:
        return Decision(new, None, False)
    if cooldown_remaining_s(inputs.last_command_at, inputs.now, config.cooldown_min) > 0:
        return Decision(new, None, True)
    return Decision(new, command, False)
