from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    ColumnElement,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    and_,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

# Time-series tables and their time column. The migration turns these into
# hypertables when TimescaleDB is installed. The time column is part of the
# primary key because Timescale requires it in every unique index.
HYPERTABLES: dict[str, str] = {
    "raw_messages": "received_at",
    "sensor_readings": "timestamp",
    "gas_readings": "timestamp",
    "weather_readings": "observed_at",
    "virtual_estimates": "timestamp",
    "occupancy_estimates": "timestamp",
    "room_state": "timestamp",
    "ac_state_history": "timestamp",
}

Timestamp = DateTime(timezone=True)


def _row_id() -> Mapped[int]:
    return mapped_column(BigInteger, Identity(), primary_key=True)


class RawMessage(Base):
    __tablename__ = "raw_messages"

    id: Mapped[int] = _row_id()
    received_at: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    topic: Mapped[str] = mapped_column(String(200))
    payload: Mapped[Any] = mapped_column(JSONB)
    parse_ok: Mapped[bool] = mapped_column(Boolean)
    error: Mapped[str | None] = mapped_column(Text)


class Node(Base):
    __tablename__ = "nodes"
    __table_args__ = (
        CheckConstraint("kind in ('th', 'gas', 'ir')", name="kind"),
        CheckConstraint("point_id in ('P1', 'P2', 'P3', 'P4')", name="point_id"),
    )

    node_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    kind: Mapped[str] = mapped_column(String(3))
    point_id: Mapped[str | None] = mapped_column(String(2))
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    note: Mapped[str | None] = mapped_column(Text)


class SensorReading(Base):
    __tablename__ = "sensor_readings"
    __table_args__ = (
        CheckConstraint("ts_source in ('node', 'server')", name="ts_source"),
        Index("ix_sensor_readings_node_id_timestamp", "node_id", "timestamp"),
    )

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    stored_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    ts_source: Mapped[str] = mapped_column(String(6))
    room_id: Mapped[str] = mapped_column(String(20))
    # The logical sensor of the point; null while the channel is not in the channel map.
    node_id: Mapped[str | None] = mapped_column(ForeignKey("nodes.node_id"))
    point_id: Mapped[str | None] = mapped_column(String(2))
    t_raw: Mapped[float | None] = mapped_column(Float)
    t_corr: Mapped[float | None] = mapped_column(Float)
    rh: Mapped[float | None] = mapped_column(Float)
    valid: Mapped[bool] = mapped_column(Boolean)
    invalid_reason: Mapped[str | None] = mapped_column(String(40))
    firmware_status: Mapped[str | None] = mapped_column(String(40))
    # Contract v2: where the reading came from. Null on rows stored under contract v1.1.
    src_node: Mapped[str | None] = mapped_column(String(20))
    channel: Mapped[int | None] = mapped_column(Integer)
    boot: Mapped[int | None] = mapped_column(Integer)
    seq: Mapped[int | None] = mapped_column(Integer)
    epoch: Mapped[int | None] = mapped_column(Integer)
    t_src: Mapped[str | None] = mapped_column(String(5))
    delay_s: Mapped[int | None] = mapped_column(Integer)
    tx: Mapped[str | None] = mapped_column(String(6))
    q: Mapped[int | None] = mapped_column(Integer)
    rf: Mapped[int | None] = mapped_column(Integer)
    cfg: Mapped[str | None] = mapped_column(String(32))


class GasReading(Base):
    __tablename__ = "gas_readings"
    __table_args__ = (Index("ix_gas_readings_node_id_timestamp", "node_id", "timestamp"),)

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    stored_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    room_id: Mapped[str] = mapped_column(String(20))
    node_id: Mapped[str | None] = mapped_column(ForeignKey("nodes.node_id"))
    point_id: Mapped[str | None] = mapped_column(String(2))
    raw_adc: Mapped[int | None] = mapped_column(Integer)
    rs: Mapped[float | None] = mapped_column(Float)
    rs_ro: Mapped[float | None] = mapped_column(Float)
    gas_ppm: Mapped[float | None] = mapped_column(Float)
    valid: Mapped[bool] = mapped_column(Boolean)
    firmware_status: Mapped[str | None] = mapped_column(String(40))
    # Contract v2: the voltage at the ADC pin (mV, after the divider) and its spread.
    src_node: Mapped[str | None] = mapped_column(String(20))
    channel: Mapped[int | None] = mapped_column(Integer)
    mv: Mapped[float | None] = mapped_column(Float)
    sd: Mapped[float | None] = mapped_column(Float)
    heat_s: Mapped[int | None] = mapped_column(Integer)
    vc_mv: Mapped[float | None] = mapped_column(Float)
    invalid_reason: Mapped[str | None] = mapped_column(String(40))
    ts_source: Mapped[str | None] = mapped_column(String(6))
    boot: Mapped[int | None] = mapped_column(Integer)
    seq: Mapped[int | None] = mapped_column(Integer)
    epoch: Mapped[int | None] = mapped_column(Integer)
    t_src: Mapped[str | None] = mapped_column(String(5))
    delay_s: Mapped[int | None] = mapped_column(Integer)
    tx: Mapped[str | None] = mapped_column(String(6))
    q: Mapped[int | None] = mapped_column(Integer)
    rf: Mapped[int | None] = mapped_column(Integer)
    cfg: Mapped[str | None] = mapped_column(String(32))


class NodeRecord(Base):
    """One `data` record per (node, epoch, boot, seq): the key that drops duplicates. `epoch`
    counts the E-SYS-BOOTID-RESET events of the node, after which boot and seq start over."""

    __tablename__ = "node_records"
    # unnamed: the naming convention gives uq_node_records_node_epoch_boot_seq, the name the handler
    # and migration 0002 use
    __table_args__ = (UniqueConstraint("node", "epoch", "boot", "seq"),)

    id: Mapped[int] = _row_id()
    node: Mapped[str] = mapped_column(String(20))
    epoch: Mapped[int] = mapped_column(Integer)
    boot: Mapped[int] = mapped_column(Integer)
    seq: Mapped[int] = mapped_column(Integer)
    received_at: Mapped[datetime] = mapped_column(Timestamp)
    ts: Mapped[datetime | None] = mapped_column(Timestamp)
    t_src: Mapped[str] = mapped_column(String(5))
    tx: Mapped[str] = mapped_column(String(6))
    delay_s: Mapped[int | None] = mapped_column(Integer)
    rf: Mapped[int] = mapped_column(Integer)
    cfg: Mapped[str] = mapped_column(String(32))


class NodeMeta(Base):
    """The `meta` of a node for each configuration hash; it says what each channel measures."""

    __tablename__ = "node_meta"
    __table_args__ = (UniqueConstraint("node", "cfg"),)  # uq_node_meta_node_cfg

    id: Mapped[int] = _row_id()
    node: Mapped[str] = mapped_column(String(20))
    cfg: Mapped[str] = mapped_column(String(32))
    first_seen: Mapped[datetime] = mapped_column(Timestamp)
    last_seen: Mapped[datetime] = mapped_column(Timestamp)
    body: Mapped[Any] = mapped_column(JSONB)


class NodeEvent(Base):
    __tablename__ = "node_events"

    id: Mapped[int] = _row_id()
    received_at: Mapped[datetime] = mapped_column(Timestamp, index=True)
    node: Mapped[str] = mapped_column(String(20), index=True)
    boot: Mapped[int | None] = mapped_column(Integer)
    up_ms: Mapped[int | None] = mapped_column(BigInteger)
    ts: Mapped[datetime | None] = mapped_column(Timestamp)
    t_src: Mapped[str | None] = mapped_column(String(5))
    lvl: Mapped[str] = mapped_column(String(10))
    code: Mapped[str] = mapped_column(String(60))
    state: Mapped[str | None] = mapped_column(String(10))
    detail: Mapped[str] = mapped_column(Text, default="")


class SensorCalibration(Base):
    __tablename__ = "sensor_calibration"
    __table_args__ = (
        CheckConstraint(
            "node_id is not null or (src_node is not null and channel is not null)", name="key"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    # Contract v2 calibrates a physical channel: (src_node, channel). Rows made under v1.1 are
    # keyed by the logical sensor instead.
    node_id: Mapped[str | None] = mapped_column(ForeignKey("nodes.node_id"))
    src_node: Mapped[str | None] = mapped_column(String(20))
    channel: Mapped[int | None] = mapped_column(Integer)
    bias_c: Mapped[float | None] = mapped_column(Float)
    ro: Mapped[float | None] = mapped_column(Float)
    valid_from: Mapped[datetime] = mapped_column(Timestamp)
    note: Mapped[str | None] = mapped_column(Text)


class WeatherReading(Base):
    __tablename__ = "weather_readings"

    id: Mapped[int] = _row_id()
    observed_at: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    fetched_at: Mapped[datetime] = mapped_column(Timestamp)
    provider: Mapped[str] = mapped_column(String(40))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    temp_c: Mapped[float | None] = mapped_column(Float)
    rh_pct: Mapped[float | None] = mapped_column(Float)


class VirtualEstimate(Base):
    __tablename__ = "virtual_estimates"

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    room_id: Mapped[str] = mapped_column(String(20))
    point_id: Mapped[str] = mapped_column(String(2))
    temp_c: Mapped[float | None] = mapped_column(Float)
    rh_pct: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(60))


class OccupancyEstimate(Base):
    __tablename__ = "occupancy_estimates"

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    room_id: Mapped[str] = mapped_column(String(20))
    level: Mapped[str | None] = mapped_column(String(20))
    gas_ppm: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(String(60))
    available: Mapped[bool] = mapped_column(Boolean)


class TestSession(Base):
    __tablename__ = "test_sessions"
    __test__ = False  # not a pytest class
    __table_args__ = (
        CheckConstraint(
            "kind in ('campaign_A', 'campaign_B', 'campaign_C', 'campaign_D', "
            "'baseline_B1', 'baseline_B2', 'baseline_B3', 'system')",
            name="kind",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))
    started_at: Mapped[datetime] = mapped_column(Timestamp)
    ended_at: Mapped[datetime | None] = mapped_column(Timestamp)
    note: Mapped[str | None] = mapped_column(Text)
    # Commands the built-in thermostat made during a baseline_B2 session, counted by hand (K42)
    thermostat_commands: Mapped[int | None] = mapped_column(Integer)


class RoomState(Base):
    __tablename__ = "room_state"

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    room_id: Mapped[str] = mapped_column(String(20))
    trep: Mapped[float | None] = mapped_column(Float)
    rhrep: Mapped[float | None] = mapped_column(Float)
    n_physical: Mapped[int] = mapped_column(Integer)
    n_virtual: Mapped[int] = mapped_column(Integer)
    in_comfort: Mapped[bool | None] = mapped_column(Boolean)
    fsm_state: Mapped[str] = mapped_column(String(30))
    control_mode: Mapped[str] = mapped_column(String(10))
    session_id: Mapped[int | None] = mapped_column(ForeignKey("test_sessions.id"))
    # K89: what the occupancy said this cycle, whether the FSM used it, and why not
    occupancy_level: Mapped[str | None] = mapped_column(String(20))
    occupancy_used: Mapped[bool | None] = mapped_column(Boolean)
    occupancy_reason: Mapped[str | None] = mapped_column(String(30))
    # K109: a sentence for the state of this cycle, and why the expo box is in failsafe
    fsm_reason: Mapped[str | None] = mapped_column(Text)
    safety_cause: Mapped[str | None] = mapped_column(String(16))


class AcCommand(Base):
    """One decision (the FSM's or the operator's) sent to every AC: the combined command."""

    __tablename__ = "ac_commands"
    __table_args__ = (
        CheckConstraint(
            "source in ('fsm', 'manual', 'baseline', 'resend', 'panasonic', 'expo', 'keepalive')",
            name="source",
        ),
        CheckConstraint(
            "status in ('pending', 'confirmed', 'partial', 'failed', 'unverified')", name="status"
        ),
        Index("ix_ac_commands_created_at", "created_at"),
    )

    command_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(Timestamp)
    published_at: Mapped[datetime | None] = mapped_column(Timestamp)
    source: Mapped[str] = mapped_column(String(10))
    fsm_state: Mapped[str | None] = mapped_column(String(30))
    power: Mapped[bool] = mapped_column(Boolean)
    setpoint: Mapped[int | None] = mapped_column(Integer)
    summary: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(12))
    settled_at: Mapped[datetime | None] = mapped_column(Timestamp)
    error: Mapped[str | None] = mapped_column(Text)
    # For a resend: the id of the row of the AC (in ac_command_acs) that it sends again
    resend_of: Mapped[str | None] = mapped_column(String(32))


class AcCommandAck(Base):
    """What one AC did with a combined command, from its acks (contract v2 section 4.5)."""

    __tablename__ = "ac_command_acs"
    __table_args__ = (
        Index("ix_ac_command_acs_ac_id_sent_at", "ac_id", "sent_at"),
        # An AC has at most one command that still waits for its acks
        Index(
            "uq_ac_command_acs_open_ac_id", "ac_id", unique=True, postgresql_where=text("not final")
        ),
    )

    command_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # the MQTT id
    group_id: Mapped[str] = mapped_column(ForeignKey("ac_commands.command_id"), index=True)
    ac_id: Mapped[str] = mapped_column(String(20))
    node: Mapped[str] = mapped_column(String(20))
    verifiable: Mapped[bool] = mapped_column(Boolean)
    target_power: Mapped[bool] = mapped_column(Boolean)
    target_setpoint: Mapped[int | None] = mapped_column(Integer)
    # K86: the outcome is taken as a success whatever the node answers; the ack is kept as it came
    bypassed: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # K101: the command sent was the power key (COOL_35) of a Panasonic AC; the target is
    # what the operator or the FSM asked for (target_power, target_setpoint)
    toggle: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # K91: a failure is announced once, when the row becomes final
    notified: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    sent_at: Mapped[datetime | None] = mapped_column(Timestamp)
    ack_state: Mapped[str | None] = mapped_column(String(20))
    reason: Mapped[str | None] = mapped_column(String(60))
    acked_at: Mapped[datetime | None] = mapped_column(Timestamp)
    final: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    ac_state: Mapped[str | None] = mapped_column(String(10))
    d_t: Mapped[float | None] = mapped_column(Float)
    t_ms: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)

    @hybrid_property
    def bypass_done(self) -> bool:
        """A bypassed `off` that reached the broker (K86). One that timed out at the broker
        (`error` set) is not counted: the AC may not have got it, and it was not assumed off."""
        return self.bypassed and self.sent_at is not None and self.error is None

    @bypass_done.inplace.expression
    @classmethod
    def _bypass_done_expression(cls) -> ColumnElement[bool]:
        return and_(cls.bypassed, cls.sent_at.is_not(None), cls.error.is_(None))


class AcUnit(Base):
    """The state the backend believes one AC is in."""

    __tablename__ = "ac_units"

    ac_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    node: Mapped[str] = mapped_column(String(20))
    power: Mapped[bool | None] = mapped_column(Boolean)
    setpoint: Mapped[int | None] = mapped_column(Integer)
    known: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    updated_at: Mapped[datetime | None] = mapped_column(Timestamp)
    on_since: Mapped[datetime | None] = mapped_column(Timestamp)
    unconfirmed_streak: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    problem: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # An AC the system no longer has (AC6, K88) keeps its row and history but is left out
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")


class PanasonicPower(Base):
    """Whether a Panasonic AC is on, as far as the backend assumes (K101). The unit takes only a
    power key, so this is what the keys sent so far and the operator's `sync` add up to."""

    __tablename__ = "panasonic_power"

    ac_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    assumed: Mapped[str] = mapped_column(String(8), default="unknown", server_default="unknown")
    setpoint: Mapped[int | None] = mapped_column(Integer)
    since: Mapped[datetime | None] = mapped_column(Timestamp)
    source: Mapped[str | None] = mapped_column(String(12))
    lock_reason: Mapped[str | None] = mapped_column(String(24))
    # The id (MQTT) of the power key that has not been answered, and what it should leave
    pending_id: Mapped[str | None] = mapped_column(String(32))
    pending_to: Mapped[str | None] = mapped_column(String(3))
    # The setpoint to send once the unit is on, after the gap (a power key switches it on at 25)
    want_setpoint: Mapped[int | None] = mapped_column(Integer)
    last_sent_at: Mapped[datetime | None] = mapped_column(Timestamp)
    off_at: Mapped[datetime | None] = mapped_column(Timestamp)


class AcState(Base):
    """Single row (id = 1): last AC state the backend knows about."""

    __tablename__ = "ac_state"
    __table_args__ = (CheckConstraint("id = 1", name="single_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    power: Mapped[bool | None] = mapped_column(Boolean)
    setpoint: Mapped[int | None] = mapped_column(Integer)
    known: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    updated_at: Mapped[datetime | None] = mapped_column(Timestamp)
    on_since: Mapped[datetime | None] = mapped_column(Timestamp)


class AcStateHistory(Base):
    __tablename__ = "ac_state_history"

    id: Mapped[int] = _row_id()
    timestamp: Mapped[datetime] = mapped_column(Timestamp, primary_key=True, index=True)
    power: Mapped[bool | None] = mapped_column(Boolean)
    setpoint: Mapped[int | None] = mapped_column(Integer)
    command_id: Mapped[str | None] = mapped_column(String(32))


class AcEvent(Base):
    """What happened to the problem flag of an AC (K61, K69). Written only; nothing reads it yet."""

    __tablename__ = "ac_events"
    __table_args__ = (
        CheckConstraint(
            "kind in ('problem_set', 'problem_cleared', 'problems_reset', "
            "'power_decision', 'power_sync', 'expo_mode', 'expo_heater', 'expo_estop')",
            name="kind",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    at: Mapped[datetime] = mapped_column(Timestamp, index=True)
    # null for `problems_reset`, which resets every AC at once and lists them in `detail`
    ac_id: Mapped[str | None] = mapped_column(String(20))
    kind: Mapped[str] = mapped_column(String(20))
    command_id: Mapped[str | None] = mapped_column(String(32))
    detail: Mapped[Any | None] = mapped_column(JSONB)


class ControlSettings(Base):
    """Single row (id = 1): values the operator can change while the system runs."""

    __tablename__ = "control_settings"
    __table_args__ = (
        CheckConstraint("id = 1", name="single_row"),
        CheckConstraint("control_mode in ('auto', 'manual')", name="control_mode"),
        CheckConstraint("t_lower < t_upper", name="t_range"),
        CheckConstraint("rh_lower < rh_upper", name="rh_range"),
        CheckConstraint("hysteresis > 0", name="hysteresis"),
        CheckConstraint("setpoint_min <= setpoint_max", name="setpoint_range"),
        CheckConstraint("occ_min_heat_h >= 0", name="occ_min_heat_h"),
        CheckConstraint(
            "occupancy_policy in ('display', 'control', 'operator')", name="occupancy_policy"
        ),
        CheckConstraint("occ_confirm_count >= 1", name="occ_confirm_count"),
        CheckConstraint("occ_max_age_s > 0", name="occ_max_age_s"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    t_lower: Mapped[float] = mapped_column(Float)
    t_upper: Mapped[float] = mapped_column(Float)
    rh_lower: Mapped[float] = mapped_column(Float)
    rh_upper: Mapped[float] = mapped_column(Float)
    hysteresis: Mapped[float] = mapped_column(Float)
    cooldown_min: Mapped[float] = mapped_column(Float)
    min_duration_s: Mapped[int] = mapped_column(Integer)
    setpoint_step: Mapped[int] = mapped_column(Integer)
    setpoint_min: Mapped[int] = mapped_column(Integer)
    setpoint_max: Mapped[int] = mapped_column(Integer)
    use_virtual_in_trep: Mapped[bool] = mapped_column(Boolean)
    control_mode: Mapped[str] = mapped_column(String(10))
    ac_rated_power_w: Mapped[float | None] = mapped_column(Float)
    tariff_idr_per_kwh: Mapped[float] = mapped_column(Float)
    weather_lat: Mapped[float] = mapped_column(Float)
    weather_lon: Mapped[float] = mapped_column(Float)
    occ_min_heat_h: Mapped[float] = mapped_column(Float, server_default="48")
    # K89: whether the occupancy holds back the FSM, how many estimates confirm it, how old the
    # newest may be, and the qualities of estimate that count
    occupancy_policy: Mapped[str] = mapped_column(String(10), server_default="control")
    occ_confirm_count: Mapped[int] = mapped_column(Integer, server_default="3")
    occ_max_age_s: Mapped[int] = mapped_column(Integer, server_default="600")
    occ_allowed_quality: Mapped[Any] = mapped_column(
        JSONB, server_default=text("""'["ok", "degraded"]'::jsonb""")
    )


class SettingsHistory(Base):
    __tablename__ = "settings_history"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    changed_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    changed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    snapshot: Mapped[Any] = mapped_column(JSONB)


class CampaignNote(Base):
    __tablename__ = "campaign_notes"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(Timestamp, index=True)
    people_count: Mapped[int | None] = mapped_column(Integer)
    ac_power: Mapped[bool | None] = mapped_column(Boolean)
    ac_setpoint: Mapped[int | None] = mapped_column(Integer)
    door_open: Mapped[bool | None] = mapped_column(Boolean)
    note: Mapped[str | None] = mapped_column(Text)
    source_file: Mapped[str | None] = mapped_column(String(200))


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    id_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    csrf_token: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(Timestamp)
    last_seen_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())


class ExpoSettings(Base):
    """Single row (id = 1): what only the expo box needs (K115). The FSM values (band, hysteresis,
    cooldown, setpoint ladder, occupancy policy) stay in `control_settings`."""

    __tablename__ = "expo_settings"
    __table_args__ = (
        CheckConstraint("id = 1", name="single_row"),
        CheckConstraint(
            "expo_mode in ('off', 'live', 'simulation', 'presentation')", name="expo_mode"
        ),
        CheckConstraint(
            "occupancy_level_operator in ('low', 'medium', 'high')", name="occupancy_level"
        ),
        CheckConstraint("expo_resend_min > 0 and expo_resend_min < 30", name="expo_resend_min"),
        CheckConstraint("expo_stale_s >= 30", name="expo_stale_s"),
        CheckConstraint("expo_high_max_min between 1 and 60", name="expo_high_max_min"),
        CheckConstraint("expo_power_low_w > 0", name="expo_power_low_w"),
        CheckConstraint("expo_power_high_w > 0", name="expo_power_high_w"),
        CheckConstraint("expo_power_low_w <= expo_power_high_w", name="expo_power_order"),
        CheckConstraint("heater_phase_min between 1 and 120", name="heater_phase_min"),
        CheckConstraint("control_cycle_s between 10 and 300", name="control_cycle_s"),
        CheckConstraint("char_length(reference_name) between 1 and 40", name="reference_name"),
        CheckConstraint("profile in ('sensitive', 'normal', 'custom')", name="profile"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    expo_mode: Mapped[str] = mapped_column(String(12), server_default="off")
    occupancy_level_operator: Mapped[str] = mapped_column(String(6), server_default="medium")
    expo_empty_off: Mapped[bool] = mapped_column(Boolean, server_default="true")
    expo_resend_min: Mapped[float] = mapped_column(Float, server_default="10")
    expo_stale_s: Mapped[int] = mapped_column(Integer, server_default="35")
    expo_high_max_min: Mapped[int] = mapped_column(Integer, server_default="15")
    # null until measured in test H08; the energy is not computed while either is null
    expo_power_low_w: Mapped[float | None] = mapped_column(Float)
    expo_power_high_w: Mapped[float | None] = mapped_column(Float)
    heater_phase_min: Mapped[int | None] = mapped_column(Integer)
    control_cycle_s: Mapped[int] = mapped_column(Integer, server_default="10")
    reference_name: Mapped[str] = mapped_column(String(40), server_default="TINGGI terus")
    profile: Mapped[str] = mapped_column(String(10), server_default="sensitive")
    # false until the first start with EXPO_ENABLED wrote the expo values into control_settings
    initialized: Mapped[bool] = mapped_column(Boolean, server_default="false")


class ExpoMessage(Base):
    """What the XIAO unit reported on `expo/*` (the minimum log of the software handbook)."""

    __tablename__ = "expo_messages"

    id: Mapped[int] = _row_id()
    received_at: Mapped[datetime] = mapped_column(Timestamp, index=True)
    topic: Mapped[str] = mapped_column(String(40))
    payload: Mapped[Any] = mapped_column(JSONB)
