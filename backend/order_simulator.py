"""Order lifecycle: PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED.

An order's status is a function of the time since it was placed. A background task writes
it down as it changes, and reads call `advance` first, so a status is never stale and
orders continue correctly after a restart.
"""

import asyncio
import contextlib
import json
import logging
from datetime import datetime, timedelta

import aiosqlite

from backend import config
from backend.database import connect, iso, transaction, utcnow

log = logging.getLogger("twiggy.simulator")

# (status, seconds spent in the previous status)
STEPS = (("ACCEPTED", 15), ("PREPARING", 30), ("OUT_FOR_DELIVERY", 60), ("DELIVERED", 45))
CANCELLABLE = ("PLACED", "ACCEPTED")
_ACTIVE = "status NOT IN ('DELIVERED', 'CANCELLED')"


def expected_timeline(created_at: datetime, now: datetime) -> list[dict[str, str]]:
    """Every status reached by `now`, with the moment it was reached."""
    timeline = [{"status": "PLACED", "at": iso(created_at)}]
    reached = created_at
    for status, seconds in STEPS:
        reached += timedelta(seconds=seconds / config.SIMULATOR_SPEED)
        if reached > now:
            break
        timeline.append({"status": status, "at": iso(reached)})
    return timeline


async def advance(db: aiosqlite.Connection, user_id: str | None = None) -> None:
    """Bring active orders (optionally one user's) up to date."""
    query, args = f"SELECT id, status, created_at FROM orders WHERE {_ACTIVE}", ()
    if user_id:
        query, args = query + " AND user_id = ?", (user_id,)
    for row in await (await db.execute(query, args)).fetchall():
        timeline = expected_timeline(datetime.fromisoformat(row["created_at"]), utcnow())
        latest = timeline[-1]
        if latest["status"] != row["status"]:
            # Matching on the old status keeps a concurrent cancellation from being undone.
            await db.execute(
                "UPDATE orders SET status = ?, timeline = ?, updated_at = ? "
                "WHERE id = ? AND status = ?",
                (latest["status"], json.dumps(timeline), latest["at"], row["id"], row["status"]),
            )


async def run_simulator(stop: asyncio.Event, interval: float = 2.0) -> None:
    """Background task: advance every active order until `stop` is set."""
    while not stop.is_set():
        try:
            async with connect() as db:
                pending = await (
                    await db.execute(f"SELECT 1 FROM orders WHERE {_ACTIVE} LIMIT 1")
                ).fetchone()
            if pending:
                async with transaction() as db:
                    await advance(db)
        except Exception:  # keep ticking: one failed pass must not freeze every order
            log.exception("Order simulator pass failed")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), interval)
