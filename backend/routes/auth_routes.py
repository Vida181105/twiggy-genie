"""Signup, login and profile."""

from fastapi import APIRouter, HTTPException

from backend import auth
from backend.models import AuthResponse, LoginRequest, ProfileUpdate, SignupRequest, User
from backend.ratelimit import check_rate

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/signup", status_code=201)
async def signup(body: SignupRequest) -> AuthResponse:
    user = await auth.create_user(body.email, body.password, body)
    return AuthResponse(token=auth.create_token(user.id), user=user)


@router.post("/login")
async def login(body: LoginRequest) -> AuthResponse:
    check_rate(f"login:{body.email.strip().lower()}", limit=10)
    user = await auth.authenticate(body.email, body.password)
    if not user:
        raise HTTPException(401, "Wrong email or password")
    return AuthResponse(token=auth.create_token(user.id), user=user)


@router.get("/me")
async def me(user: auth.CurrentUser) -> User:
    return user


@router.put("/profile")
async def update_profile(body: ProfileUpdate, user: auth.CurrentUser) -> User:
    return await auth.update_profile(user, body)
