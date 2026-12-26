"""Group orders: a host shares a link, friends add dishes, and only the host can order.

Each dish is checked against the profile of the friend who picked it. `services._load_cart`
merges friends' dishes into the host's cart, so preview, confirmation and ordering apply the
same rules as for one person, and a friend's late change invalidates an earlier preview.
"""

import secrets
import uuid
from datetime import timedelta

import aiosqlite

from backend import config
from backend.auth import create_eval_user
from backend.database import connect, iso, transaction, utcnow
from backend.models import Group, GroupInvite, GroupItem, GuestJoin, ProfileFields, User
from backend.order_simulator import advance
from backend.services import ServiceError, _dish_row, _load_cart, check_addable, display_name, end_group


async def _find(db: aiosqlite.Connection, code: str) -> aiosqlite.Row:
    row = await (await db.execute(
        """SELECT g.*, r.name AS restaurant_name, h.name AS host_name, h.city AS host_city
           FROM group_orders g JOIN restaurants r ON r.id = g.restaurant_id
           JOIN users h ON h.id = g.host_id WHERE g.code = ?""", (code,),
    )).fetchone()
    if not row:
        raise ServiceError("GROUP_NOT_FOUND", "This group order link is not valid", 404)
    return row


def _status(row: aiosqlite.Row) -> str:
    expired = row["status"] == "open" and row["expires_at"] <= iso(utcnow())
    return "closed" if expired else row["status"]


def _invite(row: aiosqlite.Row) -> dict:
    return {
        "code": row["code"], "host_name": display_name(row["host_name"]), "status": _status(row),
        "restaurant_id": row["restaurant_id"], "restaurant_name": row["restaurant_name"],
    }


async def _view(db: aiosqlite.Connection, code: str, user: User) -> Group:
    """The group as one member sees it. Never includes the host's address or email."""
    row = await _find(db, code)
    invite = _invite(row)
    # Host dishes live in cart_items until the order exists, then in the order itself.
    lines = await (await db.execute(
        """SELECT c.*, d.name, d.price, m.name AS member_name FROM (
               SELECT dish_id, quantity, member_id, created_at FROM group_items WHERE code = ?1
               UNION ALL
               SELECT dish_id, quantity, user_id, created_at FROM cart_items
               WHERE user_id = ?2 AND ?3 = 'open'
           ) c JOIN dishes d ON d.id = c.dish_id JOIN users m ON m.id = c.member_id
           ORDER BY c.member_id = ?2 DESC, c.created_at""",
        (code, row["host_id"], invite["status"]),
    )).fetchall()
    items = [
        GroupItem(
            dish_id=i["dish_id"], name=i["name"], quantity=i["quantity"],
            subtotal=round(i["price"] * i["quantity"], 2),
            added_by=display_name(i["member_name"]), mine=i["member_id"] == user.id,
        )
        for i in lines
    ]
    total = round(sum(i.subtotal for i in items), 2)
    order_status = None
    if row["order_id"]:
        await advance(db, row["host_id"])
        order = await (await db.execute(
            "SELECT status, total FROM orders WHERE id = ?", (row["order_id"],)
        )).fetchone()
        order_status, total = order["status"], order["total"]
    return Group(
        **invite, is_host=row["host_id"] == user.id, items=items, total=total,
        order_status=order_status,
    )


async def start(user: User) -> Group:
    """Open a group for the restaurant in the user's cart, or return the one already open."""
    async with transaction() as db:
        now = utcnow()
        await db.execute(
            """UPDATE group_orders SET status = 'closed'
               WHERE host_id = ? AND status = 'open' AND expires_at <= ?""", (user.id, iso(now)),
        )
        cart, _ = await _load_cart(db, user)
        if not cart.items:
            raise ServiceError(
                "EMPTY_CART", "Add a dish first, so your friends know which restaurant it is"
            )
        code = secrets.token_urlsafe(9)
        await db.execute(
            """INSERT INTO group_orders (code, host_id, restaurant_id, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
            (code, user.id, cart.restaurant_id, iso(now),
             iso(now + timedelta(hours=config.GROUP_TTL_HOURS))),
        )
        # A host who changed restaurant before any friend joined takes the group along.
        await db.execute(
            "UPDATE group_orders SET restaurant_id = ? WHERE host_id = ? AND status = 'open'",
            (cart.restaurant_id, user.id),
        )
        return await _hosted(db, user)


async def _hosted(db: aiosqlite.Connection, user: User) -> Group | None:
    row = await (await db.execute(
        "SELECT code FROM group_orders WHERE host_id = ? AND status = 'open' AND expires_at > ?",
        (user.id, iso(utcnow())),
    )).fetchone()
    return await _view(db, row["code"], user) if row else None


async def hosted(user: User) -> Group | None:
    async with connect() as db:
        return await _hosted(db, user)


async def close(user: User) -> None:
    """Stop accepting dishes and take friends' dishes out of the host's cart."""
    async with connect() as db:
        await end_group(db, user.id)


async def invite(code: str) -> GroupInvite:
    async with connect() as db:
        return GroupInvite(**_invite(await _find(db, code)))


async def view(user: User, code: str) -> Group:
    async with connect() as db:
        return await _view(db, code, user)


async def join_as_guest(code: str, guest: GuestJoin) -> User:
    """Create an account for a friend who has none, in the host's city."""
    async with connect() as db:
        row = await _find(db, code)
    _require_open(row)
    return await create_eval_user(ProfileFields(
        name=guest.name, diet=guest.diet, allergens=guest.allergens, city=row["host_city"]
    ))


def _require_open(row: aiosqlite.Row) -> None:
    if _status(row) != "open":
        raise ServiceError("GROUP_CLOSED", "This group order is closed")


async def set_item(user: User, code: str, dish_id: str, quantity: int) -> Group:
    """Set how many of a dish this friend wants. Zero removes it."""
    async with transaction() as db:
        row = await _find(db, code)
        _require_open(row)
        if row["host_id"] == user.id:
            raise ServiceError("HOST_USES_CART", "You are the host: use your own cart")
        if quantity == 0:
            await db.execute(
                "DELETE FROM group_items WHERE code = ? AND member_id = ? AND dish_id = ?",
                (code, user.id, dish_id),
            )
            return await _view(db, code, user)
        dish = await _dish_row(db, dish_id)
        check_addable(dish, user)
        host = await (await db.execute(
            """SELECT restaurant_id FROM cart_items WHERE user_id = ?1
               UNION SELECT d.restaurant_id FROM group_items i JOIN dishes d ON d.id = i.dish_id
               WHERE i.code = ?2""", (row["host_id"], code),
        )).fetchone()
        if dish["restaurant_id"] != (host or row)["restaurant_id"]:
            raise ServiceError("DIFFERENT_RESTAURANT", "Pick a dish from the group's restaurant")
        members = await (await db.execute(
            "SELECT DISTINCT member_id FROM group_items WHERE code = ?", (code,)
        )).fetchall()
        if len(members) >= config.MAX_GROUP_MEMBERS and user.id not in {m[0] for m in members}:
            raise ServiceError("GROUP_FULL", f"A group can have {config.MAX_GROUP_MEMBERS} friends")
        await db.execute(
            """INSERT INTO group_items (id, code, member_id, dish_id, quantity, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(code, member_id, dish_id) DO UPDATE SET quantity = excluded.quantity""",
            (str(uuid.uuid4()), code, user.id, dish_id, quantity, iso(utcnow())),
        )
        return await _view(db, code, user)
