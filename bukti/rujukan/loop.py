"""The control cycle (docs/backend-arsitektur.md section 6): every `control_cycle_s` it reads the
newest fresh values, estimates the virtual points, works out Trep, runs the FSM, stores the room
state and, in auto mode, sends the command the FSM asks for.

Invariants.

1. The FSM decides once for the room; every AC is asked for the same state (K36).
2. Nothing is sent unless the mode is auto, the data is live and fresh (K45), and automatic
   control is not blocked (K39, K52). The mode goes to manual only through `switch_to_manual`,
   which records it in `settings_history`.
3. One cycle that fails or hangs is logged and given up; the next one runs. This supervisor may
   catch broadly because it logs and never exits silently.
4. A command the FSM wants but the cooldown holds back is deferred to a later cycle, not dropped.

Failure paths: a cycle cancelled by the timeout, a restart (the FSM starts again from
monitoring), data that goes stale, a broker that drops.
"""

import asyncio
import logging
from dataclasses import replace
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from xgboost.core import XGBoostError

from app.api.routes.settings import snapshot_of
from app.api.status import LiveSources, channel_temps
from app.commands.plan import (
    Plan,
    Target,
    active_acs,
    auto_block_reason,
    setpoint_limits,
    too_many_problems,
    usable_setpoints,
)
from app.commands.service import AllBusy, BrokerDown, NoAc, Unsupported
from app.control.fsm import (
    AcView,
    Command,
    FsmConfig,
    Inputs,
    Memory,
    cooldown_remaining_s,
    step,
)
from app.control.occupancy import OccupancyConfig, OccupancyView, Sample, operator_view, read
from app.control.trep import PointReading, in_comfort, representative
from app.db.models import (
    AcCommand,
    AcState,
    AcUnit,
    ControlSettings,
    ExpoSettings,
    RoomState,
    SettingsHistory,
    TestSession,
    VirtualEstimate,
)
from app.expo.keepalive import keepalive_due
from app.expo.reasons import Facts, fsm_reason
from app.expo.safety import SafetyConfig, SafetyMemory, SafetyReading, evaluate
from app.expo.service import COMMAND_MODES
from app.expo.settings import EXPO_AC, level_of
from app.expo.settings import cycle_s as expo_cycle_s
from app.ingest.channels import AcInfo
from app.ingest.handler import IngestContext
from app.softsensor.live import estimate_virtual

logger = logging.getLogger("bems.control")


def physical_readings(
    ctx: IngestContext, now: datetime, display_only: frozenset[str] = frozenset()
) -> list[PointReading]:
    """Latest reading of each temperature node that is valid and not stale, without the points that
    are only shown (K103)."""
    default_s = ctx.settings.default_node_interval_s
    readings: list[PointReading] = []
    for node_id, info in sorted(ctx.nodes.items()):
        if info.kind != "th" or info.point_id is None or info.point_id in display_only:
            continue
        state = ctx.store.th.get(node_id)
        latest = state.latest if state else None
        if latest is None or not latest.valid:
            continue
        if ctx.store.clock(node_id).status(now, default_s) != "online":
            continue
        readings.append(PointReading(info.point_id, "physical", latest.t_corr, latest.rh))
    return readings


def fsm_config(
    cfg: ControlSettings, setpoints: tuple[int, ...] = (), limits: tuple[int, int] | None = None
) -> FsmConfig:
    low, high = limits or (cfg.setpoint_min, cfg.setpoint_max)
    return FsmConfig(
        t_lower=cfg.t_lower,
        t_upper=cfg.t_upper,
        hysteresis=cfg.hysteresis,
        cooldown_min=cfg.cooldown_min,
        min_duration_s=cfg.min_duration_s,
        setpoint_step=cfg.setpoint_step,
        setpoint_min=low,
        setpoint_max=high,
        setpoints=setpoints,
    )


def fsm_plan(command: Command, acs: list[AcInfo]) -> Plan:
    """The FSM decides once for the room; every AC is asked for the same state (K36)."""
    return {ac.id: Target(command.power, command.setpoint) for ac in acs}


class ControlLoop:
    def __init__(self, sources: LiveSources) -> None:
        if sources.ingest is None or sources.broker is None:
            raise ValueError("the control loop needs the MQTT ingest and the broker status")
        self.sources = sources
        self.ingest: IngestContext = sources.ingest
        self.memory = Memory()
        # the estimates that confirm the occupancy; lost with a restart (K89)
        self.occupancy_history: tuple[Sample, ...] = ()
        # K109; expo only, lost with a restart like the FSM memory
        self.safety = SafetyMemory()
        self.interval_s: float = sources.settings.control_cycle_s
        self.cycle_timeout_s: float = self.timeout_for(self.interval_s)

    @staticmethod
    def timeout_for(interval_s: float) -> float:
        # A cycle not finished by then is given up, so one stuck call cannot freeze control.
        return max(30.0, 3.0 * interval_s)

    async def refresh_interval(self) -> None:
        """K115: under the expo profile the cycle length is a setting the operator can change."""
        if not self.sources.settings.expo_enabled:
            return
        try:
            async with self.sources.session_factory() as session:
                cycle = await expo_cycle_s(session, self.sources.settings.control_cycle_s, True)
        except SQLAlchemyError:
            logger.exception("event=control_cycle_setting_not_read")
            return
        self.interval_s = cycle
        self.cycle_timeout_s = self.timeout_for(cycle)

    async def run(self) -> None:
        while True:
            await self.refresh_interval()
            try:
                await asyncio.wait_for(self.cycle(datetime.now(UTC)), self.cycle_timeout_s)
            except TimeoutError:
                logger.error("event=control_cycle_timeout limit_s=%s", self.cycle_timeout_s)
            except Exception:
                # A bug or a database outage in one cycle must not stop the control loop for good.
                logger.exception("event=control_cycle_failed")
            await asyncio.sleep(self.interval_s)

    async def store_estimates(
        self, estimates: dict[str, dict[str, float]], now: datetime, model_version: str
    ) -> None:
        async with self.sources.session_factory() as session:
            for point, values in estimates.items():
                session.add(
                    VirtualEstimate(
                        timestamp=now,
                        room_id=self.sources.settings.room_id,
                        point_id=point,
                        temp_c=values.get("t"),
                        rh_pct=values.get("rh"),
                        model_version=model_version,
                    )
                )
            await session.commit()

    async def estimate_points(self, now: datetime, model_version: str) -> list[PointReading]:
        """Virtual points for this cycle; also stored in virtual_estimates."""
        sensor = self.sources.softsensor
        if sensor is None:
            return []
        try:
            estimates = await estimate_virtual(self.sources.session_factory, sensor, now)
            if estimates:
                await self.store_estimates(estimates, now, model_version)
        except (ValueError, KeyError, SQLAlchemyError, XGBoostError):
            # K30: the physical points still decide, so a model or frame problem costs only the
            # virtual points of this cycle.
            logger.exception("event=virtual_estimate_failed")
            return []
        if not estimates:
            return []
        return [
            PointReading(point, "virtual", values.get("t"), values.get("rh"))
            for point, values in sorted(estimates.items())
        ]

    def read_occupancy(self, cfg: ControlSettings, now: datetime) -> OccupancyView:
        latest = self.sources.a03_latest.occupancy
        window_end = (
            datetime.fromtimestamp(latest.window_end_epoch, UTC)
            if latest is not None and latest.window_end_epoch is not None
            else None
        )
        config = OccupancyConfig(
            cfg.occupancy_policy,
            cfg.occ_confirm_count,
            cfg.occ_max_age_s,
            frozenset(cfg.occ_allowed_quality),
        )
        self.occupancy_history, view = read(self.occupancy_history, latest, window_end, now, config)
        return view

    async def cycle(self, now: datetime) -> None:
        sources = self.sources
        async with sources.session_factory() as session:
            cfg = await session.get(ControlSettings, 1)
            ac = await session.get(AcState, 1)
            if cfg is None or ac is None:
                raise RuntimeError(
                    "control_settings or ac_state has no row; run alembic upgrade head"
                )
            units = list(await session.scalars(select(AcUnit).where(AcUnit.active)))
            acs = await active_acs(session, self.ingest.resolver.acs())
            # a keepalive repeats a command, so it does not start a cooldown (K108)
            last_command_at = await session.scalar(
                select(func.max(AcCommand.published_at)).where(AcCommand.source != "keepalive")
            )
            expo_row = await session.get(ExpoSettings, 1) if sources.settings.expo_enabled else None
            session_id = await session.scalar(
                select(TestSession.id)
                .where(TestSession.ended_at.is_(None))
                .order_by(TestSession.started_at.desc())
                .limit(1)
            )

        if cfg.control_mode == "auto" and too_many_problems(
            sum(u.problem for u in units), len(acs)
        ):
            await self.switch_to_manual()
            cfg.control_mode = "manual"
        limits = setpoint_limits(cfg, sources.settings)
        setpoints = usable_setpoints(acs, *limits)

        physical = physical_readings(self.ingest, now, self.ingest.resolver.mapping().display_only)
        # K84, K100: the soft sensor never counts in Trep of the expo box
        virtual = (
            await self.estimate_points(now, sources.softsensor.manifest.version)
            if sources.softsensor and expo_row is None
            else []
        )
        have = {p.point_id for p in physical}
        counted = physical + (
            [v for v in virtual if v.point_id not in have] if cfg.use_virtual_in_trep else []
        )
        rep = representative(counted)
        comfortable = in_comfort(
            rep.trep, rep.rhrep, cfg.t_lower, cfg.t_upper, cfg.rh_lower, cfg.rh_upper
        )

        if expo_row is not None and cfg.occupancy_policy == "operator":
            occupancy = operator_view(expo_row.occupancy_level_operator)
        else:
            occupancy = self.read_occupancy(cfg, now)
        before_safety = self.safety
        t1_age_s: float | None = None
        if expo_row is not None:
            t1_age_s = channel_temps(sources, now)[1]
            self.safety = evaluate(
                self.safety,
                SafetyReading(
                    now,
                    t1_age_s,
                    sources.expo.xiao.estop if sources.expo else None,
                    level_of(ac.power, ac.setpoint) == "tinggi",
                    rep.trep,
                    cfg.t_upper,
                ),
                SafetyConfig(expo_row.expo_stale_s, expo_row.expo_high_max_min),
            )
        config = fsm_config(cfg, setpoints, limits)
        if expo_row is not None:
            config = replace(config, empty_off=expo_row.expo_empty_off)
        decision = step(
            self.memory,
            Inputs(
                now=now,
                trep=rep.trep,
                data_valid=rep.n_physical > 0,
                broker_connected=sources.broker is not None and sources.broker.connected,
                ac=AcView(ac.power, ac.setpoint),
                last_command_at=last_command_at,
                presence=occupancy.presence,
                unsafe=self.safety.cause is not None,
            ),
            config,
        )
        switching_off_empty = (
            expo_row is not None
            and expo_row.expo_empty_off
            and expo_row.expo_mode in COMMAND_MODES
            and cfg.control_mode == "auto"
            and occupancy.presence == "empty"
            and ac.power is True
        )
        reason = (
            fsm_reason(
                Facts(
                    state=decision.memory.state,
                    trep=rep.trep,
                    t_lower=cfg.t_lower,
                    t_upper=cfg.t_upper,
                    hysteresis=cfg.hysteresis,
                    presence=occupancy.presence,
                    switching_off_empty=switching_off_empty,
                    safety_cause=self.safety.cause,
                    t1_age_s=t1_age_s,
                    stale_s=expo_row.expo_stale_s,
                    high_max_min=expo_row.expo_high_max_min,
                    recovered=before_safety.cause is not None and self.safety.cause is None,
                    min_duration_s=config.min_duration_s,
                    cooldown_s=cooldown_remaining_s(last_command_at, now, config.cooldown_min)
                    if decision.deferred
                    else 0,
                )
            )
            if expo_row is not None
            else None
        )
        if decision.memory.state != self.memory.state:
            logger.info(
                "event=fsm_transition from=%s to=%s trep=%s occupancy_level=%s occupancy_used=%s "
                "occupancy_reason=%s",
                self.memory.state,
                decision.memory.state,
                rep.trep,
                occupancy.level,
                occupancy.presence is not None,
                occupancy.reason,
            )
        self.memory = decision.memory

        async with sources.session_factory() as session:
            session.add(
                RoomState(
                    timestamp=now,
                    room_id=sources.settings.room_id,
                    trep=rep.trep,
                    rhrep=rep.rhrep,
                    n_physical=rep.n_physical,
                    n_virtual=rep.n_virtual,
                    in_comfort=comfortable,
                    fsm_state=decision.memory.state,
                    control_mode=cfg.control_mode,
                    session_id=session_id,
                    occupancy_level=occupancy.level,
                    occupancy_used=occupancy.presence is not None,
                    occupancy_reason=occupancy.reason,
                    fsm_reason=reason,
                    safety_cause=self.safety.cause,
                )
            )
            await session.commit()

        may_publish = expo_row is None or expo_row.expo_mode in COMMAND_MODES
        if expo_row is not None and self.safety.cause is not None and may_publish:
            await self.switch_expo_off(ac.power, before_safety.cause is None, now)
        if (
            expo_row is not None
            and may_publish
            and self.safety.cause is None
            and decision.command is None
            and not decision.deferred
        ):
            await self.resend_if_due(ac, expo_row.expo_resend_min, now)
        if decision.command is None or cfg.control_mode != "auto" or not may_publish:
            return
        if sources.commands is None:
            logger.warning("event=command_skipped reason=no_command_service")
            return
        blocked = auto_block_reason(acs, setpoints, sources.settings.off_handled_acs)
        if blocked is not None:
            logger.warning("event=command_skipped reason=auto_blocked detail=%s", blocked)
            return
        try:
            await sources.commands.send(
                fsm_plan(decision.command, acs), "fsm", decision.memory.state, now
            )
        except BrokerDown:
            logger.warning("event=command_skipped reason=broker_down")
        except NoAc:
            logger.warning("event=command_skipped reason=no_ac")
        except AllBusy:
            logger.info("event=command_skipped reason=all_acs_verifying")
        except Unsupported:
            logger.warning("event=command_skipped reason=state_not_recorded")

    async def resend_if_due(self, ac: AcState, resend_min: float, now: datetime) -> None:
        """K108: the last ON command again, with a new id, before the unit cuts the cooling."""
        if ac.setpoint is None or ac.power is not True or self.sources.commands is None:
            return
        async with self.sources.session_factory() as session:
            last_on_frame_at = await session.scalar(
                select(func.max(AcCommand.published_at)).where(AcCommand.power.is_(True))
            )
        if not keepalive_due(now, ac.power, last_on_frame_at, resend_min):
            return
        try:
            await self.sources.commands.send(
                {EXPO_AC: Target(True, ac.setpoint)}, "keepalive", None, now
            )
        except (BrokerDown, NoAc, AllBusy, Unsupported) as error:
            logger.warning("event=keepalive_skipped reason=%s", type(error).__name__)

    async def switch_expo_off(self, ac_power: bool | None, entering: bool, now: datetime) -> None:
        """K109: in failsafe AC4 and the heater are switched off, again each cycle while they are
        believed to be on. An AC4 whose state is not known gets one OFF, when failsafe begins."""
        expo = self.sources.expo
        if expo is None:
            return
        if ac_power is True or (ac_power is None and entering):
            await expo.ac4_off(now)
        heater = expo.xiao.heater
        if expo.heater_requested or (heater is not None and heater.on):
            await expo.heater_off(now)

    async def switch_to_manual(self) -> None:
        """K40: too many ACs cannot be trusted, so the operator takes over."""
        async with self.sources.session_factory() as session:
            row = await session.get(ControlSettings, 1)
            if row is None or row.control_mode == "manual":
                return
            row.control_mode = "manual"
            session.add(SettingsHistory(changed_by=None, snapshot=snapshot_of(row)))
            await session.commit()
        logger.warning("event=auto_off reason=acs_not_confirming")
