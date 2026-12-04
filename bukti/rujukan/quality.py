"""Stores the A-03 temperature estimates and measures them against the physical sensors (K83).

The estimates are of points whose sensors are all installed, so every estimate has a reading of the
same point and time to be compared with. That comparison is the evidence K65 asks for.
"""

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.a03.window import split_point
from app.db.models import SensorReading, VirtualEstimate

if TYPE_CHECKING:
    from app.a03.live import A03Latest

logger = logging.getLogger("bems.a03")

MODEL_VERSION = "a03-temperature"


async def store_estimates(
    session_factory: async_sessionmaker[AsyncSession], latest: "A03Latest", room_id: str
) -> int:
    """Writes the estimates of the newest window under the point of each channel; returns how many
    rows were new. A channel with no reading yet has no known point and is left out."""
    answer = latest.temperature
    if answer is None or answer.window_end_epoch is None or not answer.estimates:
        return 0
    at = datetime.fromtimestamp(answer.window_end_epoch, UTC)
    stored = 0
    async with session_factory() as session:
        for model_point, value in answer.estimates.items():
            node, channel = split_point(model_point)
            point = await session.scalar(
                select(SensorReading.point_id)
                .where(
                    SensorReading.src_node == node,
                    SensorReading.channel == channel,
                    SensorReading.point_id.is_not(None),
                )
                .order_by(SensorReading.timestamp.desc())
                .limit(1)
            )
            if point is None:
                logger.info("event=a03_estimate_skipped point=%s reason=no_point", model_point)
                continue
            known = await session.scalar(
                select(VirtualEstimate.id)
                .where(
                    VirtualEstimate.timestamp == at,
                    VirtualEstimate.point_id == point,
                    VirtualEstimate.model_version == MODEL_VERSION,
                )
                .limit(1)
            )
            if known is not None:
                continue
            session.add(
                VirtualEstimate(
                    timestamp=at,
                    room_id=room_id,
                    point_id=point,
                    temp_c=value,
                    rh_pct=None,
                    model_version=MODEL_VERSION,
                )
            )
            stored += 1
        await session.commit()
    return stored


async def temperature_mae(
    session: AsyncSession, start: datetime, end: datetime
) -> tuple[float | None, int]:
    """Mean |estimate - t_raw| over the estimates that have a valid reading of the same point at
    the same time, and how many such pairs there are; `None` and 0 without any."""
    row = (
        await session.execute(
            select(
                func.avg(func.abs(VirtualEstimate.temp_c - SensorReading.t_raw)),
                func.count(),
            )
            .select_from(VirtualEstimate)
            .join(
                SensorReading,
                and_(
                    SensorReading.point_id == VirtualEstimate.point_id,
                    SensorReading.timestamp == VirtualEstimate.timestamp,
                ),
            )
            .where(
                VirtualEstimate.model_version == MODEL_VERSION,
                VirtualEstimate.timestamp >= start,
                VirtualEstimate.timestamp < end,
                VirtualEstimate.temp_c.is_not(None),
                SensorReading.valid.is_(True),
                SensorReading.t_raw.is_not(None),
            )
        )
    ).one()
    pairs = int(row[1])
    return (None, 0) if pairs == 0 else (float(row[0]), pairs)
