"""Restaurants, menus, cart and orders. Every route requires a bearer token."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from backend import services
from backend.auth import CurrentUser
from backend.guardrails import normalize_allergens
from backend.models import (
    Cart, CartAdd, CartUpdate, Menu, Order, OrderPreview, PlaceOrderRequest, Restaurant, parse_city,
)

router = APIRouter(prefix="/api", tags=["commerce"])


@router.get("/restaurants")
async def list_restaurants(
    user: CurrentUser,
    city: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    min_rating: float | None = None,
    max_price_band: Annotated[int | None, Query(ge=1, le=4)] = None,
    is_open: bool = True,
    q: str | None = None,
    max_eta_minutes: Annotated[int | None, Query(gt=0)] = None,
) -> list[Restaurant]:
    result = await services.search_restaurants(
        user, city=parse_city(city), cuisine=cuisine, veg_only=veg_only, min_rating=min_rating,
        max_price_band=max_price_band, is_open=is_open, q=q,
        max_eta_minutes=max_eta_minutes,
    )
    return result.restaurants


@router.get("/restaurants/{restaurant_id}/menu")
async def menu(
    restaurant_id: str,
    user: CurrentUser,
    veg_only: bool = False,
    max_price: float | None = None,
    max_spice: Annotated[int | None, Query(ge=1, le=5)] = None,
    allergen_free: Annotated[str, Query(description="Comma-separated allergens to exclude")] = "",
    jain_only: bool = False,
) -> Menu:
    """All dishes. `compatible` says whether this user may order each one."""
    try:
        avoid = normalize_allergens(a for a in allergen_free.split(",") if a.strip())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return await services.get_menu(
        user, restaurant_id, veg_only=veg_only, max_price=max_price, max_spice=max_spice,
        allergen_free=avoid, jain_only=jain_only,
    )


@router.get("/cart")
async def view_cart(user: CurrentUser) -> Cart:
    return await services.view_cart(user)


@router.post("/cart/add")
async def add_to_cart(body: CartAdd, user: CurrentUser) -> Cart:
    return await services.add_to_cart(user, body.dish_id, body.quantity)


@router.post("/cart/preview")
async def preview(user: CurrentUser) -> OrderPreview:
    return await services.preview_order(user)


@router.put("/cart/{item_id}")
async def update_item(item_id: str, body: CartUpdate, user: CurrentUser) -> Cart:
    return await services.set_quantity(user, body.quantity, item_id=item_id)


@router.delete("/cart/{item_id}")
async def remove_item(item_id: str, user: CurrentUser) -> Cart:
    return await services.set_quantity(user, 0, item_id=item_id)


@router.delete("/cart")
async def clear_cart(user: CurrentUser) -> Cart:
    return await services.clear_cart(user)


@router.post("/orders", status_code=201)
async def place_order(body: PlaceOrderRequest, user: CurrentUser) -> Order:
    return await services.place_order(user, body.confirmation_id, body.confirm_high_value)


@router.get("/orders")
async def list_orders(user: CurrentUser) -> list[Order]:
    return await services.list_orders(user)


@router.get("/orders/{order_id}")
async def get_order(order_id: str, user: CurrentUser) -> Order:
    return await services.get_order(user, order_id)


@router.get("/orders/{order_id}/events")
async def order_events(order_id: str, user: CurrentUser) -> EventSourceResponse:
    """Push the order each time its status changes, until it is delivered or cancelled."""
    order = await services.get_order(user, order_id)  # a missing order is a 404, not a stream

    async def events() -> AsyncIterator[dict[str, str]]:
        current = order
        yield {"data": current.model_dump_json()}
        while current.status not in ("DELIVERED", "CANCELLED"):
            await asyncio.sleep(1)
            latest = await services.get_order(user, order_id)
            if latest.status != current.status:
                yield {"data": latest.model_dump_json()}
            current = latest

    return EventSourceResponse(events(), headers={"X-Accel-Buffering": "no"})


@router.post("/orders/{order_id}/cancel")
async def cancel_order(order_id: str, user: CurrentUser) -> Order:
    return await services.cancel_order(user, order_id)
