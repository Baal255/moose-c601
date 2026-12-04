"""Sends AC commands to the nodes and follows their acks (docs/mqtt-contract.md sections 4.5, 5).

One decision of the FSM or the operator is a combined command: a row in `ac_commands` and, for
each AC it is sent to, a row in `ac_command_acs`. The command is published to every AC at once
with QoS 1. The nodes answer with acks; one that does not come within `ack_timeout_s` is a
command that did not arrive. The state of each AC changes only on those acks (K36 to K38, K51).

Invariants. Each one is held by the code here and by a test.

1. An AC has at most one open row in `ac_command_acs` (`final = false`). The partial unique index
   `uq_ac_command_acs_open_ac_id` enforces it for every process; the per-AC lock keeps the
   senders of this process from racing for it.
2. Every open row is closed by someone: a final ack, `watch` at the end of the verify window,
   `close_stale` before the next command to that AC, `recover` after a restart, or `abandon` when
   `send` fails or is cancelled (rows that never went out are closed at once; rows that did stay
   open and are watched).
3. `no_ack` is final. An ack that arrives after it is only logged (K58).
4. What is believed about an AC changes only on an ack, never on the assumption that a command
   worked (K51). The one exception is the bypassed `off` of K86: once it is published the AC is
   believed off, and whatever the node answers is only kept.
5. `problem` is set only by `not_confirmed` or `failed` and cleared by any successful ack or by
   the operator switching back to auto (K61).
6. A decision is sent again at most once (K73). The resend is a command of its own (`send`, source
   `resend`), so invariants 1 to 5 hold for it; it is made only after the failed row is final, so
   the AC never has two open rows, and its own failure starts no further resend.

Failure paths these must survive: the task is cancelled, the backend restarts, a second process
sends, a row left behind by an older version.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal

import aiomqtt
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.commands.panasonic import KEY_ON_SETPOINT, Ruling, decide, waiting_for_ack
from app.commands.plan import Plan, Target
from app.commands.status import (
    FAILED_STATES,
    AcOutcome,
    Failure,
    describe_command,
    explain,
    is_final,
    unit_status,
)
from app.config import Settings
from app.db.models import (
    AcCommand,
    AcCommandAck,
    AcEvent,
    AcState,
    AcStateHistory,
    AcUnit,
    PanasonicPower,
    RoomState,
)
from app.ingest.channels import (
    POWER_KEY_SETPOINT,
    POWER_KEY_STATE,
    AcInfo,
    ChannelResolver,
)
from app.mqtt.client import BrokerStatus
from app.mqtt.console import log_to_hardware
from app.mqtt.payloads import AckPayload, CommandPayload
from app.mqtt.topics import command_topic

logger = logging.getLogger("bems.commands")

PublishResult = Literal["sent", "timeout", "failed"]

PUBLISH_TIMEOUT_S = (
    5.0  # a QoS 1 write that never gets its acknowledgement must not hang the caller
)
# The final acks after which a command is sent once more: the node says the AC did not change or the
# IR was not sent. Not a refusal (too_soon, busy), not silence (no_ack), not a send that went out
# (sent_unverified, sent_unverifiable).
RESEND_ON = {"not_confirmed", "failed"}
FOLLOW_UP_TICK_S = 5.0  # how often the setpoint waiting behind a power key is looked at
UNCONFIRMED_LIMIT = 2  # K40: two `not_confirmed` in a row make an AC a problem
# Acks that leave an AC in the state that was asked for (K51): proven, or sent with no way to tell
TAKES_EFFECT = {"confirmed", "sent_unverifiable", "sent_unverified"}
# Acks that count against an AC; any of the ones above clears the count, so an AC without a grille
# sensor (K54), which never gets `confirmed`, can still recover
FAILURES = {"not_confirmed", "failed"}


class BrokerDown(Exception):
    """The broker is not connected, so the command was not sent."""


class NoAc(Exception):
    """No node has announced an AC yet (no `meta`), so there is nothing to command."""


class AllBusy(Exception):
    """Every AC asked is still verifying an earlier command."""


class Unsupported(Exception):
    """None of the ACs asked has the state recorded, so there was nothing to send."""


class NotTracked(Exception):
    """The AC is not one whose power the backend keeps as an assumption (K101)."""


class PowerPending(Exception):
    """The power key of the AC has not been answered yet, so it cannot be synced."""


@dataclass(frozen=True)
class Reserved:
    """The rows of a command: what goes to the nodes (the AC and the state to publish), and
    whether a row was settled at once by a ruling about a Panasonic AC."""

    to_send: list[tuple[AcInfo, Target]]
    ruled: bool


@dataclass(frozen=True)
class Retry:
    """What a failed row asked for, kept to send it once more."""

    command_id: str
    group_id: str
    ac_id: str
    target: Target


def state_name(target: Target) -> str:
    return f"COOL_{target.setpoint}" if target.power else "OFF"


def effective_state(row: AcCommandAck) -> str | None:
    """The ack state as the rest of the system reads it: a bypassed `off` that was published is
    a success whatever the node said (K86)."""
    if row.final and row.bypass_done:
        return "sent_unverified"
    return row.ack_state


def describe(plan: Plan, before: AcState | None, only: Sequence[str]) -> str:
    """What the command does, for the log."""
    targets = set(plan.values())
    prefix = f"{', '.join(only)}: " if only else ""
    if len(targets) != 1:
        return f"{prefix}Perintah per AC"
    target = next(iter(targets))
    if not target.power:
        return f"{prefix}AC dimatikan"
    if before is None or before.power is not True:
        return f"{prefix}AC dinyalakan pada {target.setpoint} °C"
    was = "belum diketahui" if before.setpoint is None else str(before.setpoint)
    return f"{prefix}Setpoint {was} → {target.setpoint} °C"


@dataclass
class CommandService:
    session_factory: async_sessionmaker[AsyncSession]
    settings: Settings
    broker: BrokerStatus
    resolver: ChannelResolver
    publish_timeout_s: float = PUBLISH_TIMEOUT_S
    _tasks: set[asyncio.Task[None]] = field(default_factory=set)
    _done: dict[str, asyncio.Event] = field(default_factory=dict)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)  # one sender per AC at a time
    _second: str = ""
    _sequence: int = 0
    # Told of each command that failed, once (K91); the web socket of the dashboard
    notify: Callable[[Failure], Awaitable[None]] | None = None

    @property
    def close_after_s(self) -> float:
        return self.settings.ack_timeout_s

    def is_bypassed(self, ac_id: str, target: Target) -> bool:
        return not target.power and ac_id in self.settings.power_bypass_acs

    def next_command_id(self, now: datetime) -> str:
        """`c-YYYYMMDD-HHMMSS-NN`: unique within a second; the id of one AC adds `-AC1`."""
        second = now.strftime("%Y%m%d-%H%M%S")
        self._sequence = self._sequence + 1 if second == self._second else 1
        self._second = second
        return f"c-{second}-{self._sequence:02d}"

    async def verifying(self, session: AsyncSession, now: datetime) -> set[str]:
        """ACs that have not given a final ack to a command sent within the verify window."""
        since = now - timedelta(seconds=self.close_after_s)
        # Counted from when the command was made, not when it was sent: a row that is still
        # being published must already keep the AC busy for the next sender.
        rows = await session.scalars(
            select(AcCommandAck.ac_id)
            .join(AcCommand, AcCommand.command_id == AcCommandAck.group_id)
            .where(AcCommandAck.final.is_(False), AcCommand.created_at >= since)
        )
        return set(rows)

    async def close_stale(self, ac_ids: Sequence[str], now: datetime) -> None:
        """A command that waited past the window for an AC without anyone closing it is silent."""
        since = now - timedelta(seconds=self.close_after_s)
        async with self.session_factory() as session:
            groups = set(
                await session.scalars(
                    select(AcCommandAck.group_id)
                    .join(AcCommand, AcCommand.command_id == AcCommandAck.group_id)
                    .where(
                        AcCommandAck.ac_id.in_(ac_ids),
                        AcCommandAck.final.is_(False),
                        AcCommand.created_at < since,
                    )
                )
            )
        for group_id in groups:
            logger.warning("event=command_closed_stale id=%s", group_id)
            await self.close_out(group_id)

    async def reserve(
        self,
        group_id: str,
        plan: Plan,
        acs: Mapping[str, AcInfo],
        source: str,
        fsm_state: str | None,
        now: datetime,
        only: Sequence[str],
        resend_of: str | None,
    ) -> Reserved:
        """Check that the ACs are free and write the rows of the command as one step.

        The locks serialise the senders of this process, in the order of the AC ids so that two
        of them cannot wait for each other; the partial unique index on open rows is what holds
        when another process got in between, and then the check is made once more.
        """
        await self.close_stale(sorted(acs), now)
        async with AsyncExitStack() as stack:
            for ac_id in sorted(acs):
                await stack.enter_async_context(self._locks.setdefault(ac_id, asyncio.Lock()))
            try:
                return await self.insert_command(
                    group_id, plan, acs, source, fsm_state, now, only, resend_of
                )
            except IntegrityError:
                logger.info("event=command_reserve_retry id=%s", group_id)
            try:
                return await self.insert_command(
                    group_id, plan, acs, source, fsm_state, now, only, resend_of
                )
            except IntegrityError as error:
                # another process keeps an open row for one of the ACs: for the caller they are busy
                logger.warning("event=command_reserve_conflict id=%s", group_id)
                raise AllBusy from error

    async def insert_command(
        self,
        group_id: str,
        plan: Plan,
        acs: Mapping[str, AcInfo],
        source: str,
        fsm_state: str | None,
        now: datetime,
        only: Sequence[str],
        resend_of: str | None,
    ) -> Reserved:
        async with self.session_factory() as session:
            busy = await self.verifying(session, now)
            if set(acs) <= busy:
                raise AllBusy
            rulings = await self.panasonic_rulings(session, group_id, plan, acs, busy, source, now)
            before = await session.get(AcState, 1)
            ordered = sorted(plan.values(), key=lambda t: (t.power, t.setpoint or 0))
            first = ordered[0]
            session.add(
                AcCommand(
                    command_id=group_id,
                    created_at=now,
                    source=source,
                    fsm_state=fsm_state,
                    power=first.power,
                    setpoint=first.setpoint,
                    summary=("Kirim ulang " if resend_of else "") + describe(plan, before, only),
                    resend_of=resend_of,
                    status="pending",
                )
            )
            await session.flush()
            reserved = self.add_rows(session, group_id, acs, plan, busy, rulings)
            await session.commit()
        return reserved

    async def send(
        self,
        plan: Plan,
        source: str,
        fsm_state: str | None,
        now: datetime,
        *,
        only: Sequence[str] = (),
        resend_of: str | None = None,
    ) -> str:
        """Publish the plan (AC id -> state) and return the id of the combined command.

        Raises BrokerDown when the broker is not connected or nothing could be published, NoAc
        when no AC is known, and AllBusy when every AC in the plan is still verifying.
        """
        client = self.broker.client
        if client is None or not self.broker.connected:
            raise BrokerDown
        acs = {ac.id: ac for ac in self.resolver.acs() if ac.id in plan}
        if not acs:
            raise NoAc
        group_id = self.next_command_id(now)
        reserved = await self.reserve(group_id, plan, acs, source, fsm_state, now, only, resend_of)
        to_send = reserved.to_send
        if not to_send:
            await self.refresh(group_id)
            if reserved.ruled:
                return group_id
            raise Unsupported
        self._done[group_id] = asyncio.Event()
        try:
            results = await asyncio.gather(
                *(self.publish_one(client, group_id, ac, wire, now) for ac, wire in to_send),
                return_exceptions=True,
            )
            failure = next((r for r in results if isinstance(r, BaseException)), None)
            if failure is not None:
                raise failure
            if "sent" not in results:
                if "timeout" in results:
                    # the message may have reached a node that is running it (K67): the rows
                    # stay open until the window ends, so an ack that comes is not thrown away
                    self.follow(group_id)
                else:
                    await self.close_out(group_id)
                    self._done.pop(group_id, None)
                raise BrokerDown
            async with self.session_factory() as session:
                command = await session.get(AcCommand, group_id)
                if command is not None:
                    command.published_at = now
                await session.commit()
            await self.refresh(group_id)
        except BrokerDown:
            raise
        except asyncio.CancelledError:
            await asyncio.shield(self.abandon(group_id, "send_cancelled"))
            raise
        except Exception:
            logger.exception("event=command_send_failed id=%s", group_id)
            await asyncio.shield(self.abandon(group_id, "send_failed"))
            raise
        self.follow(group_id)
        return group_id

    async def abandon(self, group_id: str, reason: str) -> None:
        """`send` stopped before it handed the command to `watch`. A row that never went out is
        closed with the reason; one that did go out stays open and is watched, because its ack
        can still come and `no_ack` is final (K58)."""
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(AcCommandAck).where(
                    AcCommandAck.group_id == group_id, AcCommandAck.final.is_(False)
                )
            )
            went_out = False
            for row in rows:
                if row.sent_at is None:
                    row.ack_state, row.final, row.error = "no_ack", True, reason
                else:
                    went_out = True
            await session.commit()
        await self.refresh(group_id)
        if went_out:
            self.follow(group_id)
        else:
            self._done.pop(group_id, None)

    def follow(self, group_id: str, timeout_s: float | None = None) -> None:
        """Watch the command until its last ack, or until the window ends."""
        self._done.setdefault(group_id, asyncio.Event())
        task = asyncio.create_task(self.watch(group_id, timeout_s))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def add_rows(
        self,
        session: AsyncSession,
        group_id: str,
        acs: Mapping[str, AcInfo],
        plan: Plan,
        busy: set[str],
        rulings: Mapping[str, Ruling],
    ) -> Reserved:
        """A row for each AC in the plan; those that cannot be sent to are final at once."""
        to_send: list[tuple[AcInfo, Target]] = []
        ruled = False
        for ac_id, ac in acs.items():
            ruling = rulings.get(ac_id)
            skipped = ac_id in busy
            bypassed = self.is_bypassed(ac_id, plan[ac_id])
            unsupported = (
                ruling is None and not bypassed and state_name(plan[ac_id]) not in ac.states
            )
            row = AcCommandAck(
                command_id=f"{group_id}-{ac_id}",
                group_id=group_id,
                ac_id=ac_id,
                node=ac.node,
                verifiable=ac.verifiable,
                target_power=plan[ac_id].power,
                target_setpoint=plan[ac_id].setpoint,
                bypassed=bypassed,
                toggle=ruling is not None and ruling.action == "power",
            )
            if skipped:
                row.ack_state, row.final = "skipped", True
            elif ruling is not None and ruling.action == "none":
                row.ack_state, row.final, ruled = "skipped", True, True
            elif ruling is not None and ruling.action == "reject":
                row.ack_state, row.reason, row.final = "rejected", ruling.reason, True
                ruled = True
            elif unsupported:
                row.ack_state, row.reason, row.final = "rejected", "unsupported_state", True
            else:
                to_send.append((ac, self.wire_target(plan[ac_id], ruling)))
            session.add(row)
        return Reserved(to_send, ruled)

    @staticmethod
    def wire_target(target: Target, ruling: Ruling | None) -> Target:
        """The state published: the power key for a flip, the ruled setpoint for a Panasonic AC."""
        if ruling is None:
            return target
        if ruling.action == "power":
            return Target(True, POWER_KEY_SETPOINT)
        return Target(True, ruling.setpoint)

    async def publish_one(
        self, client: aiomqtt.Client, group_id: str, ac: AcInfo, target: Target, now: datetime
    ) -> PublishResult:
        command_id = f"{group_id}-{ac.id}"
        body = CommandPayload(
            id=command_id,
            ts=now,
            power="on" if target.power else "off",
            mode="cool" if target.power else None,
            setpoint_c=target.setpoint if target.power else None,
            # K87: firmware v1.0.4 has no grille sensor, so nothing is asked to be seen
            expect="none",
        )
        topic = command_topic(self.settings.room_id, ac.id)
        payload = body.model_dump_json(exclude_none=True).encode()
        try:
            await asyncio.wait_for(client.publish(topic, payload, qos=1), self.publish_timeout_s)
        except TimeoutError:
            logger.warning("event=command_publish_timeout id=%s", command_id)
            await self.mark_unsure(command_id, now)
            return "timeout"
        except aiomqtt.MqttError:
            logger.warning("event=command_publish_failed id=%s reason=publish_failed", command_id)
            await self.fail_row(command_id, "publish_failed")
            return "failed"
        async with self.session_factory() as session:
            row = await session.get(AcCommandAck, command_id)
            if row is not None:
                # an ack can win the race to this write; the row is final then, but it did go out
                row.sent_at = now
                if row.bypassed and not row.final:
                    await self.assume_off(session, row, now)
            await session.commit()
        log_to_hardware(self.settings, topic, payload)
        logger.info("event=command_published id=%s topic=%s", command_id, topic)
        return "sent"

    async def assume_off(self, session: AsyncSession, row: AcCommandAck, now: datetime) -> None:
        """K86: the AC is believed off once the bypassed `off` is out. The count of unconfirmed
        commands (K40) is left as it is."""
        await session.get(AcState, 1, with_for_update=True)
        unit = await session.get(AcUnit, row.ac_id)
        if unit is None:
            unit = AcUnit(ac_id=row.ac_id, node=row.node, unconfirmed_streak=0)
            session.add(unit)
        unit.power, unit.known, unit.updated_at, unit.on_since = False, True, now, None
        await session.flush()
        await self.sync_unit(session, row.group_id, now)

    async def mark_unsure(self, command_id: str, now: datetime) -> None:
        """A publish that got no acknowledgement in time: say so, and keep the row open."""
        async with self.session_factory() as session:
            row = await session.get(AcCommandAck, command_id)
            if row is not None and not row.final:
                row.sent_at, row.error = now, "publish_timeout"
            await session.commit()

    async def fail_row(self, command_id: str, reason: str) -> None:
        async with self.session_factory() as session:
            row = await session.get(AcCommandAck, command_id)
            if row is not None:
                row.ack_state, row.final, row.error = "no_ack", True, reason
            await session.commit()

    async def on_ack(self, ack: AckPayload, received_at: datetime) -> None:
        """An ack from a node: record it, move the AC's state, and settle the command if done."""
        async with self.session_factory() as session:
            row = await session.get(AcCommandAck, ack.id, with_for_update=True)
            if row is None or row.ac_id != ack.ac:
                logger.info("event=ack_unknown id=%s ac=%s state=%s", ack.id, ack.ac, ack.state)
                return
            if row.final:
                event = "ack_after_no_ack" if row.ack_state == "no_ack" else "ack_after_final"
                logger.info("event=%s id=%s state=%s", event, ack.id, ack.state)
                if row.toggle and row.ack_state == "no_ack" and ack.state in TAKES_EFFECT:
                    # K101: an answer that came late still tells what the key did, until the
                    # operator has synced the AC
                    await self.settle_toggle(session, row, received_at, ack.state)
                    await session.commit()
                return
            row.ack_state = ack.state
            row.reason = ack.reason
            row.acked_at = ack.ts or received_at
            row.ac_state, row.d_t, row.t_ms = ack.ac_state, ack.dT, ack.t_ms
            row.final = is_final(ack.state)
            if row.final and not row.bypassed and not row.toggle:
                await self.apply_to_ac(session, row, received_at)
            failed = (
                Retry(
                    row.command_id,
                    row.group_id,
                    row.ac_id,
                    Target(row.target_power, row.target_setpoint),
                )
                if row.final
                and not row.bypassed
                and not row.toggle
                and row.ack_state in RESEND_ON
                and self.settings.command_resend_enabled
                else None
            )
            await session.commit()
        logger.info(
            "event=ack id=%s ac=%s state=%s reason=%s", ack.id, ack.ac, ack.state, ack.reason
        )
        await self.refresh(row.group_id)
        if failed is not None:
            self.plan_resend(failed)

    def plan_resend(self, failed: "Retry") -> None:
        """Send a command that failed once more, after the gap the node asks between commands. It
        is a command of its own (`send`), so every rule of the invariants holds for it, and a
        resend that fails is not sent again."""
        task = asyncio.create_task(self.resend(failed))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def resend(self, failed: "Retry") -> None:
        await asyncio.sleep(self.settings.command_min_gap_s)
        try:
            reason = await self.reason_not_to_resend(failed)
            if reason is None:
                await self.send(
                    {failed.ac_id: failed.target},
                    "resend",
                    await self.original_fsm_state(failed),
                    datetime.now(UTC),
                    only=[failed.ac_id],
                    resend_of=failed.command_id,
                )
        except (AllBusy, BrokerDown, NoAc, Unsupported) as error:
            reason = type(error).__name__
        if reason is not None:
            logger.info("event=resend_skipped id=%s reason=%s", failed.command_id, reason)

    async def original_fsm_state(self, failed: "Retry") -> str | None:
        async with self.session_factory() as session:
            group = await session.get(AcCommand, failed.group_id)
        return None if group is None else group.fsm_state

    async def reason_not_to_resend(self, failed: "Retry") -> str | None:
        """Why the command is not worth sending again, or None: it was itself a resend, a newer
        command has been given to that AC since, or the FSM no longer asks for it."""
        async with self.session_factory() as session:
            group = await session.get(AcCommand, failed.group_id)
            if group is None or group.source == "resend":
                return "is_a_resend"
            newer = await session.scalar(
                select(func.count())
                .select_from(AcCommandAck)
                .join(AcCommand, AcCommand.command_id == AcCommandAck.group_id)
                .where(
                    AcCommandAck.ac_id == failed.ac_id,
                    AcCommand.created_at > group.created_at,
                )
            )
            if newer:
                return "superseded"
            if group.source == "fsm":
                now_state = await session.scalar(
                    select(RoomState.fsm_state).order_by(RoomState.timestamp.desc()).limit(1)
                )
                if now_state is not None and now_state != group.fsm_state:
                    return "fsm_state_changed"
        return None

    async def apply_to_ac(self, session: AsyncSession, row: AcCommandAck, now: datetime) -> None:
        """K40 and K51: how a final ack changes what we believe about the AC."""
        state = row.ack_state
        if state not in TAKES_EFFECT and state not in FAILURES:
            return  # a refusal or a silent node says nothing about the state of the AC
        # Several acks can arrive together; one at a time moves the state of the room's AC.
        await session.get(AcState, 1, with_for_update=True)
        unit = await session.get(AcUnit, row.ac_id)
        if unit is None:
            unit = AcUnit(ac_id=row.ac_id, node=row.node, known=False, unconfirmed_streak=0)
            session.add(unit)
        assumption = (
            await session.get(PanasonicPower, row.ac_id)
            if row.ac_id in self.settings.tracked_acs
            else None
        )
        if assumption is not None and state in TAKES_EFFECT:
            # a setpoint says nothing about the power of a unit that takes only a key
            if assumption.assumed != "on":
                return
            assumption.setpoint = row.target_setpoint
        if state in TAKES_EFFECT:
            was_on = unit.power is True
            unit.power = row.target_power
            unit.setpoint = row.target_setpoint if row.target_power else unit.setpoint
            unit.known, unit.updated_at = True, now
            unit.on_since = (
                (unit.on_since if was_on and unit.on_since else now) if unit.power else None
            )
        elif state == "not_confirmed":
            unit.power, unit.setpoint, unit.known, unit.updated_at = None, None, False, now
            unit.on_since = None
        had_problem = unit.problem is True
        if state in TAKES_EFFECT:
            unit.unconfirmed_streak, unit.problem = 0, False
        else:
            unit.unconfirmed_streak += 1
            unit.problem = unit.unconfirmed_streak >= UNCONFIRMED_LIMIT
        if unit.problem and not had_problem:
            detail = {"ack_state": state, "streak": unit.unconfirmed_streak}
            self.log_problem(session, "problem_set", row, now, detail)
        elif had_problem and not unit.problem:
            self.log_problem(session, "problem_cleared", row, now, {"ack_state": state})
        await session.flush()
        if state != "failed":  # the IR was not sent, so what the AC is doing has not changed
            await self.sync_unit(session, row.group_id, now)

    def log_problem(
        self,
        session: AsyncSession,
        kind: str,
        row: AcCommandAck,
        at: datetime,
        detail: dict[str, object],
    ) -> None:
        event = AcEvent(at=at, ac_id=row.ac_id, kind=kind, command_id=row.command_id, detail=detail)
        session.add(event)

    async def sync_unit(self, session: AsyncSession, command_id: str | None, now: datetime) -> None:
        """`ac_state` is the state of the room's one logical AC: on if any known AC is on."""
        units = list(await session.scalars(select(AcUnit).where(AcUnit.active)))
        known = [u for u in units if u.power is not None]
        power: bool | None = None if not known else any(u.power for u in known)
        running = [u.setpoint for u in known if u.power and u.setpoint is not None]
        setpoint = min(running) if running else None
        ac = await session.get(AcState, 1)
        if ac is None:
            raise RuntimeError("ac_state has no row; run alembic upgrade head")
        if (ac.power, ac.setpoint) == (power, setpoint):
            return
        ac.on_since = (ac.on_since or now) if power else None
        ac.power, ac.setpoint, ac.known, ac.updated_at = power, setpoint, power is not None, now
        session.add(
            AcStateHistory(timestamp=now, power=power, setpoint=setpoint, command_id=command_id)
        )

    async def refresh(self, group_id: str) -> None:
        """Recompute the status of a combined command from its rows; settle it when done."""
        async with self.session_factory() as session:
            group = await session.get(AcCommand, group_id, with_for_update=True)
            if group is None:
                return
            rows = list(
                await session.scalars(select(AcCommandAck).where(AcCommandAck.group_id == group_id))
            )
            now = datetime.now(UTC)
            for r in rows:
                if r.toggle and r.final:
                    await self.settle_toggle(session, r, now)
            status = unit_status([AcOutcome(effective_state(r), r.verifiable) for r in rows])
            group.status = status
            finished = all(r.final for r in rows)
            if finished and group.settled_at is None:
                group.settled_at = now
            failed = self.take_failures(rows, group.created_at)
            await session.commit()
        for failure in failed:
            logger.warning(
                "event=command_failed id=%s ac=%s state=%s reason=%s",
                failure.id,
                failure.ac,
                failure.state,
                failure.reason,
            )
            if self.notify is not None:
                await self.notify(failure)
        event = self._done.get(group_id)
        if finished and event is not None:
            event.set()
        if finished:
            logger.info("event=command_settled id=%s status=%s", group_id, status)

    def take_failures(self, rows: Sequence[AcCommandAck], created_at: datetime) -> list[Failure]:
        """The rows that became final since the last look, marked as announced; the failed ones
        among them (K91). A bypassed `off` that went out is not a failure (K86)."""
        found: list[Failure] = []
        for row in rows:
            if not row.final or row.notified:
                continue
            row.notified = True
            if row.ack_state not in FAILED_STATES or row.bypass_done:
                continue
            reason = row.reason or row.error
            found.append(
                Failure(
                    id=row.command_id,
                    at=row.acked_at or row.sent_at or created_at,
                    ac=row.ac_id,
                    command=describe_command(row.target_power, row.target_setpoint),
                    state=row.ack_state or "no_ack",
                    reason=reason,
                    message=explain(row.ack_state, reason, self.settings.ack_timeout_s) or "",
                )
            )
        return found

    async def recover(self, now: datetime) -> None:
        """After a restart the watchers are gone: close what has waited past the window as
        `no_ack`, and watch the younger commands for the time they have left."""
        async with self.session_factory() as session:
            open_groups = await session.execute(
                select(AcCommand.command_id, AcCommand.created_at)
                .where(
                    AcCommand.command_id.in_(
                        select(AcCommandAck.group_id).where(AcCommandAck.final.is_(False))
                    )
                )
                .order_by(AcCommand.created_at)
            )
            pending = list(open_groups)
        for group_id, created_at in pending:
            left = self.close_after_s - (now - created_at).total_seconds()
            if left <= 0:
                logger.warning("event=command_closed_after_restart id=%s", group_id)
                await self.close_out(group_id)
                continue
            self.follow(group_id, left)
            logger.info("event=command_watched_after_restart id=%s left_s=%.0f", group_id, left)

    async def watch(self, group_id: str, timeout_s: float | None = None) -> None:
        """Wait for the last ack, or give up at the end of the verify window plus the margin."""
        event = self._done[group_id]
        try:
            await asyncio.wait_for(
                event.wait(), self.close_after_s if timeout_s is None else timeout_s
            )
        except TimeoutError:
            logger.warning("event=command_unsettled id=%s", group_id)
            await self.close_out(group_id)
        finally:
            self._done.pop(group_id, None)

    async def close_out(self, group_id: str) -> None:
        """No more acks are expected: every AC still without a final one is silent."""
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(AcCommandAck).where(
                    AcCommandAck.group_id == group_id, AcCommandAck.final.is_(False)
                )
            )
            for row in rows:
                row.ack_state, row.final = "no_ack", True
            await session.commit()
        await self.refresh(group_id)

    async def panasonic_row(self, session: AsyncSession, ac_id: str) -> PanasonicPower:
        row = await session.get(PanasonicPower, ac_id, with_for_update=True)
        if row is None:
            row = PanasonicPower(ac_id=ac_id, assumed="unknown")
            session.add(row)
            await session.flush()
        return row

    async def panasonic_rulings(
        self,
        session: AsyncSession,
        group_id: str,
        plan: Plan,
        acs: Mapping[str, AcInfo],
        busy: set[str],
        source: str,
        now: datetime,
    ) -> dict[str, Ruling]:
        """What each tracked AC gets for the plan (K101), and the assumption moved to match: a
        power key waits for its ack, a setpoint is remembered as sent."""
        rulings: dict[str, Ruling] = {}
        for ac_id in sorted(plan):
            if ac_id not in self.settings.tracked_acs or ac_id in busy or ac_id not in acs:
                continue
            row = await self.panasonic_row(session, ac_id)
            target = plan[ac_id]
            ruling = decide(
                row,
                target.power,
                target.setpoint,
                now,
                gap_s=self.settings.panasonic_cmd_gap_s,
                min_off_s=self.settings.panasonic_min_off_s,
            )
            if ruling.action == "power":
                needed: str | None = POWER_KEY_STATE
            elif ruling.action == "setpoint":
                needed = f"COOL_{ruling.setpoint}"
            else:
                needed = None
            if needed is not None and needed not in acs[ac_id].states:
                ruling = Ruling("reject", "unsupported_state")
            if ruling.action == "power":
                row.pending_id = f"{group_id}-{ac_id}"
                row.pending_to = "on" if target.power else "off"
                row.want_setpoint = ruling.setpoint
                row.last_sent_at = now
                row.lock_reason = None
            elif ruling.action == "setpoint":
                row.last_sent_at, row.want_setpoint = now, None
            elif ruling.reason not in ("gap", "power_pending"):
                row.want_setpoint = None
            rulings[ac_id] = ruling
            logger.info(
                "event=panasonic_decision ac=%s source=%s assumed=%s want_power=%s "
                "want_setpoint=%s action=%s reason=%s",
                ac_id,
                source,
                row.assumed,
                target.power,
                target.setpoint,
                ruling.action,
                ruling.reason,
            )
            if ruling.action != "none":
                detail = {
                    "source": source,
                    "assumed": row.assumed,
                    "want_power": target.power,
                    "want_setpoint": target.setpoint,
                    "action": ruling.action,
                    "reason": ruling.reason,
                }
                session.add(
                    AcEvent(
                        at=now,
                        ac_id=ac_id,
                        kind="power_decision",
                        command_id=f"{group_id}-{ac_id}",
                        detail=detail,
                    )
                )
        return rulings

    async def settle_toggle(
        self, session: AsyncSession, row: AcCommandAck, now: datetime, state: str | None = None
    ) -> None:
        """K101: what a power key that is final does to the assumption. Sent: the unit flipped.
        Refused by the node: nothing changed. Silent or failed: the assumption is lost and the AC
        waits for a `sync`. `state` is given for an ack that came after `no_ack`."""
        power = await session.get(PanasonicPower, row.ac_id, with_for_update=True)
        if power is None or power.pending_id != row.command_id:
            return
        state = state or row.ack_state
        late = state in TAKES_EFFECT and power.lock_reason == "ack_timeout"
        if power.lock_reason is not None and not late:
            return
        if state in TAKES_EFFECT:
            on = power.pending_to == "on"
            power.assumed = "on" if on else "off"
            power.setpoint = KEY_ON_SETPOINT if on else None
            power.since, power.source, power.lock_reason, power.pending_id = now, "ack", None, None
            if not on:
                power.off_at, power.want_setpoint = now, None
            await self.set_unit(session, row.ac_id, row.node, on, power.setpoint, now, row.group_id)
        elif state in ("rejected", "busy"):
            power.pending_id, power.pending_to, power.want_setpoint = None, None, None
        else:
            lock = {"no_ack": "ack_timeout", "duplicate": "duplicate"}.get(state or "", "failed")
            power.assumed, power.lock_reason, power.want_setpoint = "unknown", lock, None
            power.setpoint, power.since, power.source = None, now, "ack"
            await self.set_unit(session, row.ac_id, row.node, None, None, now, row.group_id)
        logger.info(
            "event=panasonic_key_settled ac=%s id=%s ack=%s assumed=%s lock=%s",
            row.ac_id,
            row.command_id,
            state,
            power.assumed,
            power.lock_reason,
        )

    async def set_unit(
        self,
        session: AsyncSession,
        ac_id: str,
        node: str,
        on: bool | None,
        setpoint: int | None,
        now: datetime,
        command_id: str | None,
    ) -> None:
        """Bring the belief about the AC (`ac_units`, `ac_state`) to the assumption."""
        await session.get(AcState, 1, with_for_update=True)
        unit = await session.get(AcUnit, ac_id)
        if unit is None:
            unit = AcUnit(ac_id=ac_id, node=node, unconfirmed_streak=0)
            session.add(unit)
        was_on = unit.power is True
        unit.power, unit.setpoint, unit.known, unit.updated_at = on, setpoint, on is not None, now
        unit.on_since = (unit.on_since if was_on and unit.on_since else now) if on else None
        await session.flush()
        await self.sync_unit(session, command_id, now)

    async def start_panasonic(self, now: datetime) -> None:
        """After a restart a key that was waiting for its ack, or an assumption older than the
        limit, can no longer be trusted (specification section 4.6)."""
        limit = timedelta(hours=self.settings.panasonic_state_max_age_h)
        async with self.session_factory() as session:
            rows = await session.scalars(select(PanasonicPower).with_for_update())
            for row in rows:
                if row.assumed == "unknown":
                    row.want_setpoint = None
                    continue
                if row.pending_id is not None:
                    reason = "restart"
                elif row.since is None or now - row.since > limit:
                    reason = "stale"
                else:
                    row.want_setpoint = None
                    continue
                row.assumed, row.lock_reason, row.want_setpoint = "unknown", reason, None
                row.setpoint = None
                unit = await session.get(AcUnit, row.ac_id)
                if unit is not None:
                    unit.power, unit.setpoint, unit.known = None, None, False
                logger.info("event=panasonic_unknown ac=%s reason=%s", row.ac_id, reason)
            await session.flush()
            await self.sync_unit(session, None, now)
            await session.commit()

    async def sync_power(
        self, ac_id: str, power: bool, setpoint: int | None, by: int | None, now: datetime
    ) -> None:
        """The operator says what the unit is doing; the one way to open the lock (K101)."""
        if ac_id not in self.settings.tracked_acs:
            raise NotTracked
        node = next((ac.node for ac in self.resolver.acs() if ac.id == ac_id), "")
        async with self.session_factory() as session:
            row = await self.panasonic_row(session, ac_id)
            if waiting_for_ack(row):
                raise PowerPending
            row.assumed = "on" if power else "off"
            row.setpoint = setpoint if power else None
            row.since, row.source, row.lock_reason = now, "sync", None
            row.pending_id, row.pending_to, row.want_setpoint = None, None, None
            detail = {"by": by, "power": power, "setpoint": row.setpoint}
            session.add(AcEvent(at=now, ac_id=ac_id, kind="power_sync", detail=detail))
            await self.set_unit(session, ac_id, node, power, row.setpoint, now, None)
            await session.commit()
        logger.info(
            "event=panasonic_sync ac=%s power=%s setpoint=%s by=%s", ac_id, power, setpoint, by
        )

    async def follow_up(self, now: datetime) -> None:
        """Send the setpoint that waits for a unit the power key has switched on."""
        due = now - timedelta(seconds=self.settings.panasonic_cmd_gap_s)
        async with self.session_factory() as session:
            rows = list(
                await session.execute(
                    select(PanasonicPower.ac_id, PanasonicPower.want_setpoint).where(
                        PanasonicPower.assumed == "on",
                        PanasonicPower.want_setpoint.is_not(None),
                        PanasonicPower.pending_id.is_(None),
                        PanasonicPower.last_sent_at <= due,
                    )
                )
            )
        for ac_id, want in rows:
            if want is None:
                continue
            try:
                await self.send({ac_id: Target(True, want)}, "panasonic", None, now, only=[ac_id])
            except (AllBusy, BrokerDown, NoAc, Unsupported) as error:
                logger.info(
                    "event=panasonic_follow_up_skipped ac=%s reason=%s", ac_id, type(error).__name__
                )

    async def run_follow_up(self) -> None:
        while True:
            await asyncio.sleep(FOLLOW_UP_TICK_S)
            try:
                await self.follow_up(datetime.now(UTC))
            except Exception:
                logger.exception("event=panasonic_follow_up_failed")

    async def unit_states(self) -> dict[str, AcUnit]:
        async with self.session_factory() as session:
            return {u.ac_id: u for u in await session.scalars(select(AcUnit))}

    async def idle(self) -> None:
        """Wait for the commands still being followed (for tests and shutdown)."""
        while self._tasks:
            await asyncio.gather(*self._tasks)
