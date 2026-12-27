"""Commerce logic shared by the REST API and the MCP server.

Every function takes the authenticated user and only ever touches that user's rows, and
every rule about what may be ordered lives here, so no caller can skip one.
"""

import json
import math
import re
import uuid
from collections import Counter
from datetime import timedelta

import aiosqlite

from backend import config
from backend.database import connect, iso, transaction, utcnow
from backend.guardrails import (
    budget_flags, check_allergens, check_diet_compatibility, read_hindi,
)
from backend.models import (
    Cart, CartItem, Dish, DishSearch, Menu, Order, OrderPreview, PastOrder, PastOrders,
    Restaurant, RestaurantList, User,
)
from backend.order_simulator import CANCELLABLE, advance


class ServiceError(Exception):
    """A request the rules refuse. `code` is stable; `message` is for people."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


# --- Helpers ----------------------------------------------------------------------------


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(a))


def _distance(row: aiosqlite.Row, user: User) -> float:
    return haversine_km(row["lat"], row["lng"], user.address_lat, user.address_lng)


def eta_minutes(prep_minutes: float, distance_km: float) -> int:
    """Prep time plus travel at the assumed delivery speed, rounded up."""
    return math.ceil(prep_minutes + distance_km / config.DELIVERY_SPEED_KMPH * 60)


def blocked_reason(row: aiosqlite.Row, user: User) -> str | None:
    """Why this user must not be given this dish, or None."""
    ok, reason = check_diet_compatibility(row["veg_type"], bool(row["jain_friendly"]), user.diet)
    if ok:
        ok, reason = check_allergens(json.loads(row["allergens"]), user.allergens)
    return None if ok else reason


_DISH_SELECT = """
    SELECT d.*, r.name AS restaurant_name, r.cuisine, r.city, r.lat, r.lng, r.is_open
    FROM dishes d JOIN restaurants r ON r.id = d.restaurant_id
"""


def _to_dish(row: aiosqlite.Row, user: User) -> Dish:
    reason = blocked_reason(row, user)
    return Dish(
        **{key: row[key] for key in (
            "id", "name", "restaurant_id", "restaurant_name", "cuisine", "city", "veg_type",
            "jain_friendly", "spice_level", "price", "prep_minutes", "rating",
        )},
        allergens=json.loads(row["allergens"]),
        eta_minutes=eta_minutes(row["prep_minutes"], _distance(row, user)),
        compatible=reason is None,
        blocked_reason=reason,
    )


async def _dish_row(db: aiosqlite.Connection, dish_id: str) -> aiosqlite.Row:
    row = await (await db.execute(_DISH_SELECT + " WHERE d.id = ?", (dish_id,))).fetchone()
    if not row:
        raise ServiceError("DISH_NOT_FOUND", f"No dish with id {dish_id}", 404)
    return row


async def dish_names() -> list[str]:
    """Distinct lower-case dish names, without portion suffixes like "(Large)"."""
    async with connect() as db:
        rows = await (await db.execute("SELECT DISTINCT name FROM dishes")).fetchall()
    return sorted({re.sub(r" \((Combo|Large|Regular|Special)\)$", "", r["name"]).lower() for r in rows})


async def names_food(message: str) -> bool:
    """True when a message names a cuisine or a whole dish, so there is something to search."""
    text = message.lower()
    words = {_stem(w) for w in re.findall(r"[a-z]+", text)}
    if words & (_CUISINE_WORDS.keys() | {"biryani"}) or re.search(r"\b(south|north) indian\b", text):
        return True
    return any(name in text for name in await dish_names())


async def get_dish(user: User, dish_id: str) -> Dish:
    async with connect() as db:
        return _to_dish(await _dish_row(db, dish_id), user)


async def _find_restaurant(db: aiosqlite.Connection, id_or_name: str) -> aiosqlite.Row:
    """Look a restaurant up by id, or by exact name since models often pass the name."""
    row = await (await db.execute(
        "SELECT * FROM restaurants WHERE id = ?1 OR name = ?1 COLLATE NOCASE", (id_or_name,)
    )).fetchone()
    if not row:
        raise ServiceError("RESTAURANT_NOT_FOUND", f"No restaurant called {id_or_name}", 404)
    return row


# --- Discovery --------------------------------------------------------------------------


async def search_restaurants(
    user: User, *, city: str | None = None, cuisine: str | None = None, veg_only: bool = False,
    min_rating: float | None = None, max_price_band: int | None = None, is_open: bool = True,
    q: str | None = None, max_eta_minutes: int | None = None, limit: int = 120,
) -> RestaurantList:
    """Find restaurants. `veg_only` keeps those serving at least one vegetarian dish."""
    where, args = ["1 = 1"], []
    for clause, value in (
        ("r.city = ? COLLATE NOCASE", city),
        ("r.rating >= ?", min_rating),
        ("r.price_band <= ?", max_price_band),
        ("instr(lower(r.cuisine), lower(?)) > 0", cuisine),
        ("instr(lower(r.name), lower(?)) > 0", q),
    ):
        if value is not None:
            where.append(clause)
            args.append(value)
    if veg_only:
        where.append("EXISTS (SELECT 1 FROM dishes v WHERE v.restaurant_id = r.id AND v.veg_type = 'veg')")
    async with connect() as db:
        rows = await (await db.execute(
            f"""SELECT r.*, (SELECT AVG(prep_minutes) FROM dishes WHERE restaurant_id = r.id) AS prep
                FROM restaurants r WHERE {' AND '.join(where)} ORDER BY r.rating DESC, r.id""",
            args,
        )).fetchall()
    matches = [
        Restaurant(
            **{k: r[k] for k in (
                "id", "name", "city", "cuisine", "description", "rating", "open_hours",
                "is_open", "price_band",
            )},
            distance_km=round(_distance(r, user), 1),
            eta_minutes=eta_minutes(r["prep"] or 0, _distance(r, user)),
        )
        for r in rows if bool(r["is_open"]) == is_open
    ]
    if max_eta_minutes is not None:
        matches = [m for m in matches if m.eta_minutes <= max_eta_minutes]
    closed = [f"{r['name']} ({r['id']})" for r in rows if not r["is_open"]] if q and is_open else []
    return RestaurantList(
        city=city, count=len(matches), restaurants=matches[:limit], closed_matches=closed[:5]
    )


async def get_menu(
    user: User, restaurant_id: str, *, veg_only: bool = False, max_price: float | None = None,
    max_spice: int | None = None, allergen_free: list[str] | None = None,
    jain_only: bool = False, hide_incompatible: bool = False,
) -> Menu:
    """List a restaurant's dishes. `hide_incompatible` drops what the user cannot have."""
    async with connect() as db:
        restaurant = await _find_restaurant(db, restaurant_id)
        restaurant_id = restaurant["id"]
        rows = await (
            await db.execute(_DISH_SELECT + " WHERE r.id = ? ORDER BY d.id", (restaurant_id,))
        ).fetchall()
    dishes = [_to_dish(row, user) for row in rows]
    hidden = sum(not d.compatible for d in dishes) if hide_incompatible else 0
    avoid = set(allergen_free or [])
    kept = [
        d for d in dishes
        if (d.compatible or not hide_incompatible)
        and (not veg_only or d.veg_type == "veg")
        and (not jain_only or d.jain_friendly)
        and (max_price is None or d.price <= max_price)
        and (max_spice is None or d.spice_level <= max_spice)
        and not avoid & set(d.allergens)
    ]
    return Menu(
        restaurant_id=restaurant_id, restaurant_name=restaurant["name"],
        is_open=bool(restaurant["is_open"]), count=len(kept), dishes=kept, hidden_for_safety=hidden,
    )


# Words that say nothing about which dish is wanted.
_FILLER = set(
    "a an the some any and or with without for of in on to me my i am please get want order food "
    "meal lunch dinner breakfast snack light nice good something dish dishes item veg vegetarian "
    "vegetarians jain spicy mild cheap free under from less more milder spice cheaper different "
    "other else instead".split()
)
_CUISINE_WORDS = {
    "dessert": "Desserts", "sweet": "Desserts", "chinese": "Chinese", "seafood": "Seafood",
    "healthy": "Healthy", "chaat": "Street Food",
}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _query_words(q: str | None) -> list[str]:
    words = [_stem(w) for w in re.findall(r"[a-z]+", (q or "").lower())]
    useful = [w for w in words if w not in _FILLER]
    # "veg" is part of real dish names (Veg Hakka Noodles), so keep it beside other words.
    return (["veg"] if "veg" in words and useful else []) + useful


async def search_dishes(
    user: User, *, q: str | None = None, city: str | None = None, cuisine: str | None = None,
    restaurant_id: str | None = None, veg_only: bool = False, jain_only: bool = False,
    allergen_free: list[str] | None = None, max_price: float | None = None,
    min_spice: int | None = None, max_spice: int | None = None,
    max_eta_minutes: int | None = None, sort_by: str = "rating", limit: int = 6,
) -> DishSearch:
    """Search orderable dishes across open restaurants.

    Dishes that conflict with the user's profile never appear. When nothing matches, the
    note says which limit was responsible and `alternatives` holds safe nearby options.
    """
    city = city or user.city
    async with connect() as db:
        if q and not restaurant_id:  # "masala dosa from Dosa Cafe 21" names a place too
            for row in await (await db.execute("SELECT id, name FROM restaurants")).fetchall():
                name = re.compile(rf"(\b(from|at|in)\s+)?\b{re.escape(row['name'])}\b", re.I)
                if name.search(q):
                    restaurant_id, q = row["id"], name.sub("", q)
                    break
        place = await _find_restaurant(db, restaurant_id) if restaurant_id else None
    if place and not place["is_open"]:
        raise ServiceError(
            "RESTAURANT_CLOSED", f"{place['name']} is closed and cannot take orders right now"
        )
    q = read_hindi(q) if q else q
    words = _query_words(q)
    unreadable = bool(q and not words and re.search(r"[\u0900-\u097F]", q))
    if not cuisine:
        named = [w for w in words if w in _CUISINE_WORDS]
        if named:
            cuisine = _CUISINE_WORDS[named[0]]
            words = [w for w in words if w not in named]

    where, args = ["r.is_open = 1", "r.city = ? COLLATE NOCASE"], [city]
    if place:
        where, args, city = ["r.id = ?"], [place["id"]], place["city"]
    async with connect() as db:
        rows = await (
            await db.execute(f"{_DISH_SELECT} WHERE {' AND '.join(where)}", args)
        ).fetchall()
    everything = [_to_dish(row, user) for row in rows]

    # 1. What did they ask for?
    # Restaurant names are left out: "Biryani Corner 118" sells healthy bowls. The last word is
    # the kind of dish, so it breaks ties: for "paneer biryani", a biryani beats a paneer curry.
    def score(dish: Dish) -> tuple[int, bool]:
        text = f"{dish.name} {dish.cuisine}".lower()
        return sum(w in text for w in words), bool(words) and words[-1] in text

    pool = [d for d in everything if not cuisine or cuisine.lower() in d.cuisine.lower()]
    if words and not any(score(d)[0] == len(words) for d in pool):
        pool = everything  # the caller may have guessed the wrong cuisine for a real dish
    best = max((score(d) for d in pool), default=(0, False))
    wanted = [d for d in pool if score(d) == best] if best[0] or not (words or unreadable) else []
    match = "none" if not wanted else "exact" if best[0] == len(words) else "partial"

    # 2. What may they have? Record what each limit removed, to explain an empty result.
    avoid = set(allergen_free or [])
    limits = [
        ("diet or allergies", lambda d: d.compatible and not avoid & set(d.allergens)),
        ("veg only", lambda d: not veg_only or d.veg_type == "veg"),
        ("Jain only", lambda d: not jain_only or d.jain_friendly),
        ("price", lambda d: max_price is None or d.price <= max_price),
        ("spice level", lambda d: (min_spice or 0) <= d.spice_level <= (max_spice or 5)),
        ("delivery time", lambda d: max_eta_minutes is None or d.eta_minutes <= max_eta_minutes),
    ]
    order = {
        "price": lambda d: (d.price, -d.rating),
        "eta": lambda d: (d.eta_minutes, -d.rating),
        "spice": lambda d: (-d.spice_level, -d.rating),
    }.get(sort_by, lambda d: (-d.rating, d.price))

    found, removed = wanted, Counter()
    for label, keep in limits:
        passed = [d for d in found if keep(d)]
        removed[label] = len(found) - len(passed)
        found = passed

    note, alternatives = None, []
    where_text = f"at {place['name']}" if place else f"in {city}"
    if found and match == "partial":
        note = f"No exact match for '{q}' {where_text}. These are the closest dishes, not the same one."
    elif not found:
        if not wanted:
            note = f"Nothing called '{q or cuisine}' is available {where_text}."
        else:
            conflicts = set(user.allergens) | avoid
            causes = sorted({a for d in wanted for a in d.allergens} & conflicts)
            if causes:
                removed[f"allergies ({', '.join(causes)}) or diet"] = removed.pop("diet or allergies")
            reasons = ", ".join(f"{n} by {label}" for label, n in removed.items() if n)
            note = f"{len(wanted)} dishes matched the request but all were ruled out: {reasons}."
        match = "none"
        safe = [d for d in everything if all(keep(d) for _, keep in limits)]
        same_cuisine = [d for d in safe if d.cuisine in {w.cuisine for w in wanted}]
        alternatives = _varied(sorted(same_cuisine or safe, key=order), 4)
        if cuisine and alternatives and all(cuisine.lower() not in d.cuisine.lower() for d in alternatives):
            note += f" The alternatives are other kinds of food, not {cuisine}: say so."
        cheapest = min(
            (d for d in wanted if all(keep(d) for label, keep in limits if label != "price")),
            key=lambda d: d.price, default=None,
        )
        if cheapest:
            note += f" Cheapest that fits everything except price: {cheapest.name} at ₹{cheapest.price:.0f}."
    return DishSearch(
        city=city, match=match, total_matches=len(found), note=note,
        dishes=_varied(sorted(found, key=order), limit), alternatives=alternatives,
    )


def _varied(dishes: list[Dish], limit: int) -> list[Dish]:
    """Take the best `limit`, showing each dish once per restaurant before any repeats."""
    seen: set[tuple[str, str]] = set()
    first, repeats = [], []
    for dish in dishes:
        key = (dish.restaurant_id, re.sub(r" \((Combo|Large|Regular|Special)\)$", "", dish.name))
        (repeats if key in seen else first).append(dish)
        seen.add(key)
    return (first + repeats)[:limit]


# --- Cart -------------------------------------------------------------------------------


def display_name(name: str | None) -> str:
    """A name typed by someone else, cut down so that it cannot carry a message or markup."""
    cleaned = re.sub(r"[^\w .'-]", "", name or "").strip()[:24]
    return "A friend" if cleaned in ("", "Eval user") else cleaned


def _row_blocked_reason(row: aiosqlite.Row, user: User) -> str | None:
    """Check a cart line against the profile of the person who will eat it."""
    if row["member_id"]:
        user = user.model_copy(update={
            "diet": row["member_diet"], "allergens": json.loads(row["member_allergens"])
        })
    return blocked_reason(row, user)


async def _load_cart(db: aiosqlite.Connection, user: User) -> tuple[Cart, list[aiosqlite.Row]]:
    """The user's own dishes, plus those friends added to the group order they are hosting."""
    rows = await (await db.execute(
        """SELECT c.*, d.*, r.name AS restaurant_name, r.city, r.lat, r.lng, r.is_open,
                  m.name AS member_name, m.diet AS member_diet, m.allergens AS member_allergens
           FROM (
               SELECT id AS item_id, dish_id, quantity, created_at AS added_at, NULL AS member_id
               FROM cart_items WHERE user_id = ?1
               UNION ALL
               SELECT i.id, i.dish_id, i.quantity, i.created_at, i.member_id
               FROM group_items i JOIN group_orders g ON g.code = i.code
               WHERE g.host_id = ?1 AND g.status = 'open' AND g.expires_at > ?2
           ) c JOIN dishes d ON d.id = c.dish_id
           JOIN restaurants r ON r.id = d.restaurant_id
           LEFT JOIN users m ON m.id = c.member_id
           ORDER BY c.member_id IS NOT NULL, c.added_at, c.item_id""",
        (user.id, iso(utcnow())),
    )).fetchall()
    items, warnings = [], []
    for row in rows:
        items.append(CartItem(
            item_id=row["item_id"], dish_id=row["id"], name=row["name"], veg_type=row["veg_type"],
            allergens=json.loads(row["allergens"]), price=row["price"], quantity=row["quantity"],
            subtotal=round(row["price"] * row["quantity"], 2),
            added_by=display_name(row["member_name"]) if row["member_id"] else None,
        ))
        # Only possible when the profile changed after the dish was added.
        if reason := _row_blocked_reason(row, user):
            warnings.append(f"{row['name']}: {reason}")
    if rows and not rows[0]["is_open"]:
        warnings.append(f"{rows[0]['restaurant_name']} is closed and cannot take orders")
    cart = Cart(
        restaurant_id=rows[0]["restaurant_id"] if rows else None,
        restaurant_name=rows[0]["restaurant_name"] if rows else None,
        items=items, total=round(sum(i.subtotal for i in items), 2), warnings=warnings,
    )
    return cart, rows


async def view_cart(user: User) -> Cart:
    async with connect() as db:
        return (await _load_cart(db, user))[0]


async def add_to_cart(user: User, dish_id: str, quantity: int = 1) -> Cart:
    """Add a dish after checking diet, allergens, opening status and restaurant."""
    if not 1 <= quantity <= config.MAX_QUANTITY:
        raise ServiceError("INVALID_QUANTITY", f"Quantity must be 1 to {config.MAX_QUANTITY}")
    async with transaction() as db:
        await _add(db, user, dish_id, quantity)
        return (await _load_cart(db, user))[0]


def check_addable(dish: aiosqlite.Row, user: User) -> None:
    """Refuse a dish that breaks this user's diet or allergens, or whose restaurant is closed."""
    ok, reason = check_diet_compatibility(dish["veg_type"], bool(dish["jain_friendly"]), user.diet)
    if not ok:
        raise ServiceError("DIET_CONFLICT", f"Cannot add {dish['name']}. {reason}")
    ok, reason = check_allergens(json.loads(dish["allergens"]), user.allergens)
    if not ok:
        raise ServiceError("ALLERGEN_CONFLICT", f"Cannot add {dish['name']}. {reason}")
    if not dish["is_open"]:
        raise ServiceError(
            "RESTAURANT_CLOSED", f"{dish['restaurant_name']} is closed and cannot take orders"
        )


async def _add(db: aiosqlite.Connection, user: User, dish_id: str, quantity: int) -> None:
    dish = await _dish_row(db, dish_id)
    check_addable(dish, user)
    cart, _ = await _load_cart(db, user)
    if cart.items and cart.restaurant_id != dish["restaurant_id"]:
        raise ServiceError(
            "DIFFERENT_RESTAURANT",
            f"The cart has items from {cart.restaurant_name}. An order comes from one "
            f"restaurant: clear the cart first to order from {dish['restaurant_name']}",
        )
    current = next((i.quantity for i in cart.items if i.dish_id == dish_id and not i.added_by), 0)
    if current + quantity > config.MAX_QUANTITY:
        raise ServiceError("INVALID_QUANTITY", f"At most {config.MAX_QUANTITY} of one dish per order")
    await db.execute(
        """INSERT INTO cart_items (id, user_id, dish_id, restaurant_id, quantity, created_at)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(user_id, dish_id) DO UPDATE SET quantity = quantity + excluded.quantity""",
        (str(uuid.uuid4()), user.id, dish_id, dish["restaurant_id"], quantity, iso(utcnow())),
    )


async def swap_item(user: User, dish_id: str, new_dish_id: str) -> Cart:
    """Replace a dish, keeping its quantity. If the new dish is refused, nothing changes."""
    if dish_id == new_dish_id:
        raise ServiceError("SAME_DISH", "That is the dish already in the cart. Pick another one")
    async with transaction() as db:
        row = await (await db.execute(
            "SELECT id, quantity FROM cart_items WHERE user_id = ? AND dish_id = ?",
            (user.id, dish_id),
        )).fetchone()
        if not row:
            raise ServiceError("ITEM_NOT_FOUND", f"{dish_id} is not in the cart", 404)
        await db.execute("DELETE FROM cart_items WHERE id = ?", (row["id"],))
        await _add(db, user, new_dish_id, row["quantity"])
        return (await _load_cart(db, user))[0]


async def set_quantity(
    user: User, quantity: int, *, item_id: str | None = None, dish_id: str | None = None
) -> Cart:
    """Set the quantity of a cart line, found by item id or dish id. Zero removes it."""
    if not 0 <= quantity <= config.MAX_QUANTITY:
        raise ServiceError("INVALID_QUANTITY", f"Quantity must be 0 to {config.MAX_QUANTITY}")
    column, key = ("id", item_id) if item_id else ("dish_id", dish_id)
    async with transaction() as db:
        if quantity:
            cursor = await db.execute(
                f"UPDATE cart_items SET quantity = ? WHERE {column} = ? AND user_id = ?",
                (quantity, key, user.id),
            )
        else:
            cursor = await db.execute(
                f"DELETE FROM cart_items WHERE {column} = ? AND user_id = ?", (key, user.id)
            )
        if not cursor.rowcount and (item_id or not quantity):
            # Not the user's own dish. A host may also change or remove what a friend added.
            mine = f"{column} = ? AND code IN (SELECT code FROM group_orders WHERE host_id = ? AND status = 'open')"
            cursor = await (
                db.execute(f"UPDATE group_items SET quantity = ? WHERE {mine}", (quantity, key, user.id))
                if quantity else db.execute(f"DELETE FROM group_items WHERE {mine}", (key, user.id))
            )
        if not cursor.rowcount:
            raise ServiceError("ITEM_NOT_FOUND", f"{key} is not in the cart", 404)
        return (await _load_cart(db, user))[0]


async def end_group(db: aiosqlite.Connection, host_id: str, order_id: str | None = None) -> None:
    """Close the host's open group. Friends' dishes stay on record but leave the cart."""
    await db.execute(
        "UPDATE group_orders SET status = ?, order_id = ? WHERE host_id = ? AND status = 'open'",
        ("ordered" if order_id else "closed", order_id, host_id),
    )


async def clear_cart(user: User) -> Cart:
    """Empty the cart. That includes friends' dishes, so it also ends a group order."""
    async with transaction() as db:
        await db.execute("DELETE FROM cart_items WHERE user_id = ?", (user.id,))
        await end_group(db, user.id)
        return (await _load_cart(db, user))[0]


# --- Preview and order ------------------------------------------------------------------


def _check_orderable(cart: Cart, rows: list[aiosqlite.Row], user: User) -> None:
    """Re-check every rule: profile or restaurant may have changed since items were added."""
    if not cart.items:
        raise ServiceError("EMPTY_CART", "The cart is empty")
    if not rows[0]["is_open"]:
        raise ServiceError(
            "RESTAURANT_CLOSED", f"{cart.restaurant_name} is closed and cannot take orders"
        )
    for row in rows:
        if reason := _row_blocked_reason(row, user):
            raise ServiceError("UNSAFE_ITEM", f"Remove {row['name']} first. {reason}")


def _snapshot(cart: Cart) -> str:
    """Canonical form of what the user is agreeing to: dishes, quantities and prices."""
    return json.dumps(sorted([i.dish_id, i.quantity, i.price] for i in cart.items))


def _cart_eta(rows: list[aiosqlite.Row], user: User) -> int:
    return eta_minutes(max(r["prep_minutes"] for r in rows), _distance(rows[0], user))


async def preview_order(user: User) -> OrderPreview:
    """Price the cart and issue the confirmation_id that place_order requires."""
    async with transaction() as db:
        cart, rows = await _load_cart(db, user)
        _check_orderable(cart, rows, user)
        now = utcnow()
        confirmation_id = f"conf_{uuid.uuid4().hex}"
        expires_at = iso(now + timedelta(minutes=config.CONFIRMATION_TTL_MINUTES))
        await db.execute(
            """INSERT INTO confirmations (id, user_id, cart_snapshot, total, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (confirmation_id, user.id, _snapshot(cart), cart.total, iso(now), expires_at),
        )
    flags = budget_flags(cart.total, user.default_budget)
    warnings = []
    if flags["above_budget_warning"]:
        warnings.append(
            f"The total of ₹{cart.total:,.0f} is above ₹{config.HIGH_VALUE_LIMIT:,}. "
            "Ask the user to confirm this amount."
        )
    if flags["above_default_budget"]:
        warnings.append(f"The total is above the user's usual budget of ₹{user.default_budget:,.0f}.")
    if rows[0]["city"] != user.city:
        warnings.append(f"This restaurant is in {rows[0]['city']}, but the user is in {user.city}.")
    return OrderPreview(
        confirmation_id=confirmation_id, restaurant_id=cart.restaurant_id,
        restaurant_name=cart.restaurant_name, items=cart.items, total=cart.total,
        delivery_address=user.address or f"{user.city} (city centre)",
        estimated_delivery=_cart_eta(rows, user), warnings=warnings, expires_at=expires_at, **flags,
    )


async def pending_confirmation(user: User) -> dict | None:
    """The newest unused, unexpired confirmation that still matches the cart."""
    async with connect() as db:
        cart, _ = await _load_cart(db, user)
        row = await (await db.execute(
            """SELECT id, total FROM confirmations
               WHERE user_id = ? AND used = 0 AND expires_at > ? AND cart_snapshot = ?
               ORDER BY created_at DESC LIMIT 1""",
            (user.id, iso(utcnow()), _snapshot(cart)),
        )).fetchone()
    return dict(row) if row and cart.items else None


async def place_order(
    user: User, confirmation_id: str, confirm_high_value: bool = False
) -> Order:
    """Turn a confirmed preview into an order, exactly once.

    Above ₹2,000 the first attempt is refused, so the caller has to go back to the user. The
    refusal does not use up the confirmation.
    """
    async with transaction() as db:
        confirmation = await (await db.execute(
            "SELECT * FROM confirmations WHERE id = ? AND user_id = ?", (confirmation_id, user.id)
        )).fetchone()
        if not confirmation:
            raise ServiceError(
                "INVALID_CONFIRMATION", "Unknown confirmation_id. Call preview_order first"
            )
        if confirmation["used"]:
            raise ServiceError("CONFIRMATION_USED", "This confirmation was already used")
        now = utcnow()
        if confirmation["expires_at"] <= iso(now):
            raise ServiceError("CONFIRMATION_EXPIRED", "This confirmation has expired. Preview again")
        cart, rows = await _load_cart(db, user)
        _check_orderable(cart, rows, user)
        if _snapshot(cart) != confirmation["cart_snapshot"]:
            raise ServiceError("CART_CHANGED", "The cart changed after the preview. Preview again")
        if cart.total > config.HIGH_VALUE_LIMIT and not confirm_high_value:
            raise ServiceError(
                "HIGH_VALUE_CONFIRMATION_REQUIRED",
                f"The total of ₹{cart.total:,.0f} is above ₹{config.HIGH_VALUE_LIMIT:,}. Ask the "
                "user again. Only if they agree to this amount, repeat with confirm_high_value=true",
            )

        order_id = f"ord_{uuid.uuid4().hex[:12]}"
        placed_at = iso(now)
        await db.execute("UPDATE confirmations SET used = 1 WHERE id = ?", (confirmation_id,))
        await db.execute(
            """INSERT INTO orders (id, user_id, confirmation_id, restaurant_id, items, total,
                                   timeline, eta_minutes, delivery_address, delivery_lat,
                                   delivery_lng, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                order_id, user.id, confirmation_id, cart.restaurant_id,
                json.dumps([i.model_dump() for i in cart.items]), cart.total,
                json.dumps([{"status": "PLACED", "at": placed_at}]), _cart_eta(rows, user),
                user.address, user.address_lat, user.address_lng, placed_at, placed_at,
            ),
        )
        await db.executemany(
            """INSERT INTO order_history (id, user_id, order_id, dish_id, dish_name,
                                          restaurant_id, restaurant_name, quantity, ordered_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (str(uuid.uuid4()), user.id, order_id, i.dish_id, i.name, cart.restaurant_id,
                 cart.restaurant_name, i.quantity, placed_at)
                for i in cart.items if not i.added_by  # a friend's taste is not this user's
            ],
        )
        await db.execute("DELETE FROM cart_items WHERE user_id = ?", (user.id,))
        await end_group(db, user.id, order_id)
        return await _get_order(db, user, order_id)


_ORDER_SELECT = """
    SELECT o.*, r.name AS restaurant_name
    FROM orders o JOIN restaurants r ON r.id = o.restaurant_id WHERE o.user_id = ?
"""


def _to_order(row: aiosqlite.Row) -> Order:
    data = {key: row[key] for key in Order.model_fields}
    return Order(**{
        **data, "items": json.loads(row["items"]), "timeline": json.loads(row["timeline"])
    })


async def _get_order(db: aiosqlite.Connection, user: User, order_id: str) -> Order:
    row = await (await db.execute(_ORDER_SELECT + " AND o.id = ?", (user.id, order_id))).fetchone()
    if not row:
        raise ServiceError("ORDER_NOT_FOUND", f"No order with id {order_id}", 404)
    return _to_order(row)


async def get_order(user: User, order_id: str) -> Order:
    async with connect() as db:
        await advance(db, user.id)
        return await _get_order(db, user, order_id)


async def list_orders(user: User, limit: int = 50) -> list[Order]:
    async with connect() as db:
        await advance(db, user.id)
        rows = await (await db.execute(
            _ORDER_SELECT + " ORDER BY o.created_at DESC LIMIT ?", (user.id, limit)
        )).fetchall()
    return [_to_order(row) for row in rows]


async def cancel_order(user: User, order_id: str) -> Order:
    """Cancel an order that the kitchen has not started."""
    async with transaction() as db:
        await advance(db, user.id)
        order = await _get_order(db, user, order_id)
        if order.status not in CANCELLABLE:
            raise ServiceError(
                "NOT_CANCELLABLE", f"The order is {order.status} and can no longer be cancelled"
            )
        now = iso(utcnow())
        timeline = [e.model_dump() for e in order.timeline] + [{"status": "CANCELLED", "at": now}]
        await db.execute(
            "UPDATE orders SET status = 'CANCELLED', timeline = ?, updated_at = ? WHERE id = ?",
            (json.dumps(timeline), now, order_id),
        )
        return await _get_order(db, user, order_id)


async def past_orders(user: User, limit: int = 5) -> PastOrders:
    """Preference memory: recent orders, and the dish ordered most often."""
    async with connect() as db:
        rows = await (await db.execute(
            "SELECT * FROM order_history WHERE user_id = ? ORDER BY ordered_at DESC, rowid",
            (user.id,),
        )).fetchall()
    orders: dict[str, PastOrder] = {}
    counts: Counter[str] = Counter()
    for row in rows:
        counts[f"{row['dish_name']} from {row['restaurant_name']}"] += 1
        order = orders.setdefault(row["order_id"], PastOrder(
            order_id=row["order_id"], restaurant_id=row["restaurant_id"],
            restaurant_name=row["restaurant_name"], items=[], dish_ids=[],
            ordered_at=row["ordered_at"],
        ))
        order.items.append(f"{row['quantity']} × {row['dish_name']}")
        order.dish_ids.append(row["dish_id"])
    top = counts.most_common(1)
    return PastOrders(
        orders=list(orders.values())[:limit], usual=top[0][0] if top and top[0][1] > 1 else None
    )


# --- Chat state -------------------------------------------------------------------------


async def remember_dishes(user: User, dishes: list[dict]) -> None:
    """Store the dishes just shown in chat, for follow-ups like "the second one"."""
    async with connect() as db:
        await db.execute(
            """INSERT INTO chat_state VALUES (?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET
               recent_dishes = excluded.recent_dishes, updated_at = excluded.updated_at""",
            (user.id, json.dumps(dishes), iso(utcnow())),
        )


async def recall_dishes(user: User) -> list[dict]:
    async with connect() as db:
        row = await (await db.execute(
            "SELECT recent_dishes FROM chat_state WHERE user_id = ?", (user.id,)
        )).fetchone()
    return json.loads(row["recent_dishes"]) if row else []
