"""Group orders. Everything but the invite and joining as a guest requires a bearer token."""

from fastapi import APIRouter, Request

from backend import groups
from backend.auth import CurrentUser, create_token
from backend.models import AuthResponse, Group, GroupInvite, GroupItemUpdate, GuestJoin
from backend.ratelimit import check_rate

router = APIRouter(prefix="/api/groups", tags=["group orders"])


@router.post("", status_code=201)
async def start(user: CurrentUser) -> Group:
    """Share the cart's restaurant with friends. Returns the open group if there is one."""
    return await groups.start(user)


@router.get("")
async def hosted(user: CurrentUser) -> Group | None:
    """The group this user is hosting, if any."""
    return await groups.hosted(user)


@router.delete("", status_code=204)
async def close(user: CurrentUser) -> None:
    await groups.close(user)


@router.get("/{code}/invite")
async def invite(code: str) -> GroupInvite:
    return await groups.invite(code)


@router.post("/{code}/guest", status_code=201)
async def join_as_guest(code: str, body: GuestJoin, request: Request) -> AuthResponse:
    """Join without signing up. The code is unguessable, and joining is rate limited."""
    check_rate(f"guest:{request.client.host if request.client else code}", limit=30)
    user = await groups.join_as_guest(code, body)
    return AuthResponse(token=create_token(user.id), user=user)


@router.get("/{code}")
async def view(code: str, user: CurrentUser) -> Group:
    return await groups.view(user, code)


@router.put("/{code}/items")
async def set_item(code: str, body: GroupItemUpdate, user: CurrentUser) -> Group:
    return await groups.set_item(user, code, body.dish_id, body.quantity)
