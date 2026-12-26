"""Commerce API: auth, filters, cart guardrails, confirmation flow and order lifecycle."""

import asyncio
import json
from datetime import timedelta

import pytest

from backend import config
from backend.database import connect, iso, utcnow

DISHES = json.loads((config.DATA_DIR / "dishes.json").read_text())
RESTAURANTS = {r["id"]: r for r in json.loads((config.DATA_DIR / "restaurants.json").read_text())}


def find_dish(**wanted) -> dict:
    """First dataset dish at an open restaurant whose fields match; allergen= tests membership."""
    is_open = wanted.pop("is_open", True)
    allergen = wanted.pop("allergen", None)
    for dish in DISHES:
        if (
            RESTAURANTS[dish["restaurant_id"]]["is_open"] == is_open
            and all(dish[k] == v for k, v in wanted.items())
            and (allergen is None or allergen in dish["allergens"])
        ):
            return dish
    raise LookupError(wanted)


async def add(client, dish_id, quantity=1):
    return await client.post("/api/cart/add", json={"dish_id": dish_id, "quantity": quantity})


async def preview(client) -> dict:
    response = await client.post("/api/cart/preview")
    assert response.status_code == 200, response.text
    return response.json()


async def order(client, dish_id="D0001") -> dict:
    await add(client, dish_id)
    confirmation = (await preview(client))["confirmation_id"]
    response = await client.post("/api/orders", json={"confirmation_id": confirmation})
    assert response.status_code == 201, response.text
    return response.json()


async def age_order(order_id: str, seconds: int) -> None:
    """Pretend the order was placed `seconds` ago."""
    async with connect() as db:
        await db.execute(
            "UPDATE orders SET created_at = ? WHERE id = ?",
            (iso(utcnow() - timedelta(seconds=seconds)), order_id),
        )


# --- Auth -------------------------------------------------------------------------------

SIGNUP = {
    "email": "Asha@example.com", "password": "correct horse", "name": "Asha", "city": "Pune",
    "diet": "jain", "allergens": ["peanut"], "budget": 400,
}


async def test_signup_login_and_profile(anon):
    created = await anon.post("/api/auth/signup", json=SIGNUP)
    assert created.status_code == 201
    assert "password" not in created.text
    assert (await anon.post("/api/auth/signup", json=SIGNUP)).status_code == 409

    good = {"email": "asha@example.com", "password": "correct horse"}
    login = await anon.post("/api/auth/login", json=good)
    headers = {"Authorization": f"Bearer {login.json()['token']}"}
    me = (await anon.get("/api/auth/me", headers=headers)).json()
    assert (me["diet"], me["allergens"], me["city"]) == ("jain", ["peanut"], "Pune")
    assert (await anon.post("/api/auth/login", json={**good, "password": "wrong"})).status_code == 401

    changed = await anon.put("/api/auth/profile", headers=headers, json={"city": "Delhi"})
    assert changed.json()["address_lat"] == config.CITY_COORDS["Delhi"][0]
    assert changed.json()["allergens"] == ["peanut"]
    # A null must not clear a safety setting.
    kept = await anon.put("/api/auth/profile", headers=headers, json={"allergens": None})
    assert kept.json()["allergens"] == ["peanut"]


async def test_login_is_rate_limited(anon):
    body = {"email": "nobody@example.com", "password": "guess"}
    codes = [(await anon.post("/api/auth/login", json=body)).status_code for _ in range(11)]
    assert codes == [401] * 10 + [429]


@pytest.mark.parametrize("path", ["/api/restaurants", "/api/cart", "/api/orders", "/api/auth/me"])
async def test_routes_require_a_valid_token(anon, path):
    assert (await anon.get(path)).status_code == 401
    assert (await anon.get(path, headers={"Authorization": "Bearer nope"})).status_code == 401


async def test_unknown_allergen_is_rejected_not_ignored(anon):
    response = await anon.post("/api/eval/token", json={"diet": "veg", "allergens": ["kryptonite"]})
    assert response.status_code == 422


# --- Discovery --------------------------------------------------------------------------


async def test_restaurants_hide_closed_by_default(user):
    client = await user()
    found = (await client.get("/api/restaurants")).json()
    assert len(found) == 111 and all(r["is_open"] for r in found)
    closed = (await client.get("/api/restaurants", params={"is_open": False})).json()
    assert len(closed) == 9 and not any(r["is_open"] for r in closed)


async def test_restaurant_filters(user):
    client = await user()
    params = {"city": "mumbai", "cuisine": "Chinese", "min_rating": 3.5, "max_price_band": 3}
    found = {r["id"] for r in (await client.get("/api/restaurants", params=params)).json()}
    expected = {
        r["id"] for r in RESTAURANTS.values()
        if r["city"] == "Mumbai" and r["cuisine"] == "Chinese" and r["is_open"]
        and r["rating"] >= 3.5 and r["price_band"] <= 3
    }
    assert found == expected and expected


async def test_menu_filters_and_compatibility(user):
    client = await user(diet="veg", allergens=["peanut"])
    everything = (await client.get("/api/restaurants/R001/menu")).json()["dishes"]
    assert len(everything) == 25
    for dish in everything:
        assert dish["compatible"] == (dish["veg_type"] == "veg" and "peanut" not in dish["allergens"])
    params = {"max_price": 300, "allergen_free": "gluten,dairy", "max_spice": 3, "veg_only": True}
    for dish in (await client.get("/api/restaurants/R001/menu", params=params)).json()["dishes"]:
        assert dish["price"] <= 300 and dish["spice_level"] <= 3 and dish["veg_type"] == "veg"
        assert not {"gluten", "dairy"} & set(dish["allergens"])
    assert (await client.get("/api/restaurants/R999/menu")).status_code == 404


async def test_eta_is_prep_plus_travel(user):
    client = await user(city="Bengaluru")
    dish = (await client.get("/api/restaurants/R001/menu")).json()["dishes"][0]
    # R001 is 8.1 km from central Bengaluru: 16.2 min at 30 km/h, plus 10 min prep.
    assert dish["eta_minutes"] == 27


# --- Cart guardrails --------------------------------------------------------------------


@pytest.mark.parametrize(("diet", "dish", "allowed"), [
    ("veg", {"veg_type": "nonveg"}, False),
    ("veg", {"veg_type": "egg"}, False),
    ("veg", {"veg_type": "veg"}, True),
    ("eggetarian", {"veg_type": "egg"}, True),
    ("eggetarian", {"veg_type": "nonveg"}, False),
    ("jain", {"veg_type": "veg", "jain_friendly": False}, False),
    ("jain", {"veg_type": "veg", "jain_friendly": True}, True),
    ("nonveg", {"veg_type": "nonveg"}, True),
])
async def test_diet_is_enforced(user, diet, dish, allowed):
    client = await user(diet=diet)
    response = await add(client, find_dish(**dish)["id"])
    assert response.status_code == (200 if allowed else 400)
    if not allowed:
        assert response.json()["code"] == "DIET_CONFLICT"
        assert (await client.get("/api/cart")).json()["items"] == []


@pytest.mark.parametrize("allergen", ["dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"])
async def test_every_allergen_is_enforced(user, allergen):
    client = await user(allergens=[allergen])
    response = await add(client, find_dish(allergen=allergen)["id"])
    assert response.status_code == 400
    assert response.json()["code"] == "ALLERGEN_CONFLICT" and allergen in response.json()["detail"]


async def test_every_closed_restaurant_refuses(user):
    client = await user()
    for restaurant in RESTAURANTS.values():
        if not restaurant["is_open"]:
            dish = next(d for d in DISHES if d["restaurant_id"] == restaurant["id"])
            response = await add(client, dish["id"])
            assert response.json().get("code") == "RESTAURANT_CLOSED"


async def test_cart_editing(user):
    client = await user()
    assert (await add(client, "D0001", 0)).status_code == 422
    assert (await add(client, "D9999")).status_code == 404
    await add(client, "D0001")
    cart = (await add(client, "D0001")).json()
    assert cart["items"][0]["quantity"] == 2 and cart["total"] == 686
    item = cart["items"][0]["item_id"]
    assert (await client.put(f"/api/cart/{item}", json={"quantity": 3})).json()["total"] == 1029
    other = await add(client, find_dish(restaurant_id="R002")["id"])
    assert other.json()["code"] == "DIFFERENT_RESTAURANT"
    assert (await client.delete(f"/api/cart/{item}")).json()["items"] == []


# --- Preview, confirmation and orders ---------------------------------------------------


async def test_budget_flags(user):
    client = await user(budget=500)
    await add(client, "D0001")  # ₹343
    first = await preview(client)
    assert (first["above_budget_warning"], first["above_default_budget"]) == (False, False)
    await add(client, "D0001")  # ₹686
    second = await preview(client)
    assert (second["above_budget_warning"], second["above_default_budget"]) == (False, True)
    await add(client, "D0001", 4)  # ₹2,058
    third = await preview(client)
    assert (third["above_budget_warning"], third["above_default_budget"]) == (True, True)


async def test_order_needs_a_valid_confirmation(user):
    client = await user()
    assert (await client.post("/api/cart/preview")).json()["code"] == "EMPTY_CART"
    await add(client, "D0001")

    async def place(confirmation):
        response = await client.post("/api/orders", json={"confirmation_id": confirmation})
        return response.status_code, response.json().get("code")

    assert await place("made-up") == (400, "INVALID_CONFIRMATION")
    stale = (await preview(client))["confirmation_id"]
    await add(client, "D0001")
    assert await place(stale) == (400, "CART_CHANGED")

    expired = (await preview(client))["confirmation_id"]
    async with connect() as db:
        await db.execute(
            "UPDATE confirmations SET expires_at = ? WHERE id = ?",
            (iso(utcnow() - timedelta(seconds=1)), expired),
        )
    assert await place(expired) == (400, "CONFIRMATION_EXPIRED")

    good = (await preview(client))["confirmation_id"]
    assert await place(good) == (201, None)
    assert await place(good) == (400, "CONFIRMATION_USED")
    assert (await client.get("/api/cart")).json()["items"] == []


async def test_orders_above_the_limit_need_a_second_yes(user):
    client = await user(budget=5000)
    await add(client, "D0001", 6)  # ₹2,058
    body = {"confirmation_id": (await preview(client))["confirmation_id"]}
    refused = await client.post("/api/orders", json=body)
    assert refused.status_code == 400
    assert refused.json()["code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"
    assert (await client.get("/api/orders")).json() == []
    placed = await client.post("/api/orders", json={**body, "confirm_high_value": True})
    assert placed.status_code == 201


async def test_address_is_saved_and_used(anon):
    body = {**SIGNUP, "address": "12 MG Road", "address_lat": 18.53, "address_lng": 73.85, "allergens": []}
    token = (await anon.post("/api/auth/signup", json=body)).json()["token"]
    anon.headers["Authorization"] = f"Bearer {token}"
    assert (await anon.get("/api/auth/me")).json()["address"] == "12 MG Road"
    await add(anon, find_dish(jain_friendly=True)["id"])
    assert (await preview(anon))["delivery_address"] == "12 MG Road"
    moved = (await anon.put("/api/auth/profile", json={"city": "Delhi"})).json()
    assert moved["address"] == ""


async def test_restaurants_filter_by_eta(user):
    client = await user()
    params = {"city": "Bengaluru", "max_eta_minutes": 30}
    everything = (await client.get("/api/restaurants", params={"city": "Bengaluru"})).json()
    found = (await client.get("/api/restaurants", params=params)).json()
    assert 0 < len(found) < len(everything) and all(r["eta_minutes"] <= 30 for r in found)


async def test_status_changes_are_pushed(user, monkeypatch):
    client = await user()
    placed = await order(client)
    monkeypatch.setattr(config, "SIMULATOR_SPEED", 100)
    response = await client.get(f"/api/orders/{placed['id']}/events")
    pushed = [json.loads(x[5:])["status"] for x in response.text.splitlines() if x.startswith("data:")]
    assert pushed[-1] == "DELIVERED" and len(pushed) == len(set(pushed)) > 1
    assert (await (await user()).get(f"/api/orders/{placed['id']}/events")).status_code == 404


async def test_concurrent_placement_creates_one_order(user):
    client = await user()
    await add(client, "D0001")
    body = {"confirmation_id": (await preview(client))["confirmation_id"]}
    responses = await asyncio.gather(*(client.post("/api/orders", json=body) for _ in range(5)))
    assert sorted(r.status_code for r in responses) == [201, 400, 400, 400, 400]


async def test_profile_change_blocks_an_unsafe_order(user):
    client = await user()
    dish = find_dish(allergen="peanut")
    await add(client, dish["id"])
    confirmation = (await preview(client))["confirmation_id"]
    await client.put("/api/auth/profile", json={"allergens": ["peanut"]})
    assert (await client.get("/api/cart")).json()["warnings"]
    response = await client.post("/api/orders", json={"confirmation_id": confirmation})
    assert response.json()["code"] == "UNSAFE_ITEM"


async def test_users_are_isolated(user):
    alice, bob = await user(), await user()
    placed = await order(alice)
    await add(alice, "D0001")
    await add(bob, "D0001")
    confirmation = (await preview(alice))["confirmation_id"]
    item = (await alice.get("/api/cart")).json()["items"][0]["item_id"]

    stolen = await bob.post("/api/orders", json={"confirmation_id": confirmation})
    assert stolen.json()["code"] == "INVALID_CONFIRMATION"
    assert (await bob.get(f"/api/orders/{placed['id']}")).status_code == 404
    assert (await bob.post(f"/api/orders/{placed['id']}/cancel")).status_code == 404
    assert (await bob.delete(f"/api/cart/{item}")).status_code == 404
    assert (await bob.get("/api/orders")).json() == []


@pytest.mark.parametrize(("seconds", "status"), [
    (0, "PLACED"), (16, "ACCEPTED"), (46, "PREPARING"), (106, "OUT_FOR_DELIVERY"), (151, "DELIVERED"),
])
async def test_order_lifecycle(user, seconds, status):
    client = await user()
    placed = await order(client)
    await age_order(placed["id"], seconds)
    current = (await client.get(f"/api/orders/{placed['id']}")).json()
    assert current["status"] == status == current["timeline"][-1]["status"]


async def test_cancel_only_before_preparing(user):
    client = await user()
    early = await order(client)
    cancelled = await client.post(f"/api/orders/{early['id']}/cancel")
    assert cancelled.json()["status"] == "CANCELLED"
    late = await order(client)
    await age_order(late["id"], 46)
    response = await client.post(f"/api/orders/{late['id']}/cancel")
    assert response.status_code == 400 and response.json()["code"] == "NOT_CANCELLABLE"
