"""The status of a command sent to several ACs (K37), the Spek 6 count (K41) and the way a failed
command is told to the operator (K91)."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

UnitStatus = Literal["pending", "confirmed", "partial", "failed", "unverified"]

# Sent, and nothing in the node's answer proves the AC changed (or could have been checked)
UNPROVEN = {"sent_unverified", "sent_unverifiable"}
# Not part of the command: not run again, or the AC was not asked
LEFT_OUT = {"skipped", "duplicate"}
BREAKDOWN_KEYS = (
    "confirmed",
    "unverifiable",
    "not_confirmed",
    "failed",
    "too_soon",
    "rejected",
    "busy",
    "unverified",
    "no_ack",
    "skipped",
    "bypassed",
)


@dataclass(frozen=True)
class AcOutcome:
    state: str | None  # the AckState so far; None before the first ack
    verifiable: bool  # the AC has a grille sensor to prove the change


def is_final(state: str | None) -> bool:
    """`sent` means the node is still verifying; None means it has not answered at all."""
    return state is not None and state != "sent"


def unit_status(outcomes: Sequence[AcOutcome]) -> UnitStatus:
    """Only the ACs that can be verified decide `confirmed`, `partial` or `failed`."""
    counted = [o for o in outcomes if o.state not in LEFT_OUT]
    if any(not is_final(o.state) for o in counted):
        return "pending"
    proven = [o for o in counted if o.verifiable and o.state not in UNPROVEN]
    if not proven:
        return "unverified"
    confirmed = sum(o.state == "confirmed" for o in proven)
    if confirmed == len(proven):
        return "confirmed"
    return "partial" if confirmed else "failed"


def ir_breakdown(
    rows: Iterable[tuple[str | None, str | None]],
) -> tuple[float | None, int, dict[str, int]]:
    """Spek 6 (K74) from (ack state, reason) rows, in percent: (confirmed + sent_unverified +
    sent_unverifiable) over those plus not_confirmed and failed, that denominator, and every
    outcome counted apart. The names follow KONTRAK_MQTT_v2.pdf 4.5: `sent_unverified` is sent
    without verification (expect none, or no grille), `sent_unverifiable` is sent to an AC that
    was already in the state asked for. All three say the IR went out, not that the AC answered.
    A row given as ("bypassed", None) (K86) is counted apart and left out of both sides."""
    counts: Counter[str] = Counter()
    for state, reason in rows:
        if state == "rejected" and reason == "too_soon":
            counts["too_soon"] += 1
        elif state == "sent_unverified":
            counts["unverified"] += 1
        elif state == "sent_unverifiable":
            counts["unverifiable"] += 1
        elif state is not None and state in BREAKDOWN_KEYS:
            counts[state] += 1
    breakdown = {key: counts[key] for key in BREAKDOWN_KEYS}
    sent = breakdown["confirmed"] + breakdown["unverified"] + breakdown["unverifiable"]
    total = sent + breakdown["not_confirmed"] + breakdown["failed"]
    pct = round(100 * sent / total, 1) if total else None
    return pct, total, breakdown


# An ack after which the command to one AC is counted as failed (K91); `busy` too, the node did not
# run it. `skipped` is not (the AC was not asked), nor are `sent_unverified` and the like.
FAILED_STATES = {"rejected", "failed", "duplicate", "busy", "no_ack"}

# The reasons of KONTRAK 1B.1, 1B.3 and 1A.5, in words; the last four are the backend's own.
REASON_TEXT = {
    "bad_id": "Format perintah salah",
    "bad_format": "Format perintah salah",
    "time_invalid": "Jam node belum valid (sekitar 5 menit setelah node menyala)",
    "stale": "Selisih waktu perintah dengan jam node lebih dari 30 s; cek NTP komputer BEMS",
    "too_soon": "Perintah ke AC yang sama kurang dari 60 s",
    "busy": "AC sedang diverifikasi",
    "unsupported_state": "Suhu atau perintah di luar kemampuan AC",
    "aim_unset": "Servo pengarah IR belum siap",
    "no_servo_power": "Servo pengarah IR belum siap",
    "code_load": "File IR tidak terbaca; laporkan ke tim hardware",
    "ir_tx": "Pemancar IR gagal; laporkan ke tim hardware",
    "publish_failed": "Perintah tidak sampai ke broker MQTT",
    "publish_timeout": "Broker MQTT tidak menjawab; perintah mungkin tidak sampai",
    "send_failed": "Perintah gagal disiapkan di backend",
    "send_cancelled": "Pengiriman perintah dibatalkan",
    "needs_sync": "Status nyala atau mati AC ini belum disinkronkan; lihat unitnya, lalu Sinkron",
    "gap": "Jeda antar perintah ke AC Panasonic ini belum lewat; coba lagi sebentar lagi",
    "min_off": "AC Panasonic ini baru dimatikan; tunggu sebelum menyalakannya lagi",
    "power_pending": "Tombol power AC ini masih menunggu jawaban dari node",
}


@dataclass(frozen=True)
class Failure:
    """A command to one AC that did not work, as the operator is told (K91)."""

    id: str
    at: datetime
    ac: str
    command: str
    state: str
    reason: str | None
    message: str


def explain(state: str | None, reason: str | None, ack_timeout_s: float) -> str | None:
    """Why a command failed, in Indonesian; `None` for an outcome that is not a failure. A reason
    that is not in the table is shown as it came."""
    if state not in FAILED_STATES:
        return None
    if state == "duplicate":
        return "ID pernah dipakai, perintah tidak dijalankan ulang"
    if state == "busy":
        return REASON_TEXT["busy"]
    if reason in REASON_TEXT:
        return REASON_TEXT[reason]
    if state == "no_ack" and not reason:
        return f"Tidak ada jawaban dari node dalam {ack_timeout_s:g} s; node mungkin putus"
    return reason or state


def describe_command(power: bool, setpoint: int | None) -> str:
    return f"Nyalakan {setpoint} °C" if power else "Matikan"
