"""Keeps the newest A-03 answers for the status (K79)."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.a03.predict import (
    INTERVAL_S,
    TRAINING_HEAT_S,
    A03Models,
    OccupancyAnswer,
    TemperatureAnswer,
)
from app.a03.quality import store_estimates
from app.a03.window import build_records
from app.config import Settings
from app.db.models import ControlSettings

logger = logging.getLogger("bems.a03")


@dataclass
class A03Latest:
    occupancy: OccupancyAnswer | None = None
    temperature: TemperatureAnswer | None = None
    updated_at: datetime | None = None


class A03Sources(Protocol):
    """The part of `LiveSources` the refresh loop reads and writes."""

    session_factory: async_sessionmaker[AsyncSession]
    settings: Settings
    a03: A03Models | None
    a03_latest: A03Latest


async def min_heat_s(session_factory: async_sessionmaker[AsyncSession]) -> float:
    """The occupancy heater threshold from the settings (K85), read each round so a change applies
    without a restart; the training domain when the settings row is missing."""
    async with session_factory() as session:
        cfg = await session.get(ControlSettings, 1)
    return TRAINING_HEAT_S if cfg is None else cfg.occ_min_heat_h * 3600


async def refresh(
    session_factory: async_sessionmaker[AsyncSession], models: A03Models, now: datetime
) -> A03Latest:
    records = await build_records(session_factory, now, models.input_points())
    threshold_s = await min_heat_s(session_factory)
    # XGBoost and pandas are synchronous; a thread keeps the event loop free for MQTT and the API
    occupancy, temperature = await asyncio.to_thread(
        lambda: (models.occupancy(records, threshold_s), models.temperature(records))
    )
    return A03Latest(occupancy, temperature, now)


async def run_a03(sources: A03Sources) -> None:
    """Refreshes the answers once per node interval; a failed round keeps the previous answers."""
    while True:
        models = sources.a03
        if models is not None:
            try:
                sources.a03_latest = await refresh(
                    sources.session_factory, models, datetime.now(UTC)
                )
                await store_estimates(
                    sources.session_factory, sources.a03_latest, sources.settings.room_id
                )
            except Exception:  # outermost layer of a long-running task: log and try the next round
                logger.exception("event=a03_refresh_failed")
        await asyncio.sleep(INTERVAL_S)
