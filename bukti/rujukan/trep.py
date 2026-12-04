"""Representative temperature and RH of the room (Pers. 4.30) and the comfort status (Pers. 4.3)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PointReading:
    """A point that may count towards Trep: a valid, fresh physical reading or a fresh estimate."""

    point_id: str
    kind: Literal["physical", "virtual"]
    temp: float | None
    rh: float | None


@dataclass(frozen=True)
class Representative:
    trep: float | None
    rhrep: float | None
    n_physical: int
    n_virtual: int


def representative(points: Sequence[PointReading]) -> Representative:
    """Plain mean over the points that have a value; temperature and RH are averaged separately."""
    temps = [p for p in points if p.temp is not None]
    rhs = [p.rh for p in points if p.rh is not None]
    return Representative(
        trep=sum(p.temp for p in temps if p.temp is not None) / len(temps) if temps else None,
        rhrep=sum(rhs) / len(rhs) if rhs else None,
        n_physical=sum(1 for p in temps if p.kind == "physical"),
        n_virtual=sum(1 for p in temps if p.kind == "virtual"),
    )


def in_comfort(
    trep: float | None,
    rhrep: float | None,
    t_lower: float,
    t_upper: float,
    rh_lower: float,
    rh_upper: float,
) -> bool | None:
    """Pers. 4.3: temperature and RH both inside their zones; `None` when either is unknown."""
    if trep is None or rhrep is None:
        return None
    return t_lower <= trep <= t_upper and rh_lower <= rhrep <= rh_upper
