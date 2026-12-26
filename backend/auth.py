"""Accounts, password hashing and JWT bearer tokens."""

import asyncio
import json
import secrets
import sqlite3
import uuid
from datetime import timedelta
from typing import Annotated

import bcrypt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from backend import config
from backend.database import connect, iso, utcnow
from backend.models import ProfileFields, ProfileUpdate, User

_bearer = HTTPBearer(auto_error=False)
# Compared against when an email is unknown, so timing does not reveal who has an account.
_DUMMY_HASH = bcrypt.hashpw(b"unused", bcrypt.gensalt()).decode()


async def _hash(password: str, rounds: int = 12) -> str:
    salt = bcrypt.gensalt(rounds)
    return (await asyncio.to_thread(bcrypt.hashpw, password.encode(), salt)).decode()


async def _verify(password: str, hashed: str) -> bool:
    raw = password.encode()
    if len(raw) > 72:
        return False
    return await asyncio.to_thread(bcrypt.checkpw, raw, hashed.encode())


def create_token(user_id: str) -> str:
    """Issue a signed token that identifies the user."""
    now = utcnow()
    claims = {"sub": user_id, "iat": now, "exp": now + timedelta(hours=config.JWT_TTL_HOURS)}
    return jwt.encode(claims, config.JWT_SECRET, algorithm=config.JWT_ALGORITHM)


def _to_user(row: sqlite3.Row) -> User:
    data = {key: row[key] for key in User.model_fields}
    return User(**{**data, "allergens": json.loads(row["allergens"])})


async def get_user(user_id: str) -> User | None:
    async with connect() as db:
        row = await (await db.execute("SELECT * FROM users WHERE id = ?", (user_id,))).fetchone()
    return _to_user(row) if row else None


async def user_from_token(token: str) -> User | None:
    """Resolve a bearer token to a user, or None if it is invalid, expired or orphaned."""
    try:
        claims = jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])
    except JWTError:
        return None
    return await get_user(claims.get("sub", ""))


async def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """FastAPI dependency: the authenticated user, or 401."""
    user = await user_from_token(credentials.credentials) if credentials else None
    if not user:
        raise HTTPException(
            401, "Missing, invalid or expired token", headers={"WWW-Authenticate": "Bearer"}
        )
    return user


CurrentUser = Annotated[User, Depends(current_user)]


async def create_user(
    email: str, password: str, profile: ProfileFields, hash_rounds: int = 12
) -> User:
    """Create an account. Raises 409 when the email is taken."""
    if len(password.encode()) > 72:
        raise HTTPException(422, "Password is too long (72 bytes at most)")
    lat, lng = config.CITY_COORDS[profile.city]
    user_id = str(uuid.uuid4())
    hashed = await _hash(password, hash_rounds)
    try:
        async with connect() as db:
            await db.execute(
                """INSERT INTO users (id, email, password_hash, name, city, diet, allergens,
                                      default_budget, address, address_lat, address_lng,
                                      created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id, email.strip().lower(), hashed, profile.name, profile.city,
                    profile.diet, json.dumps(profile.allergens), profile.budget,
                    (profile.address or "").strip(),
                    lat if profile.address_lat is None else profile.address_lat,
                    lng if profile.address_lng is None else profile.address_lng,
                    iso(utcnow()),
                ),
            )
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "An account with this email already exists") from error
    user = await get_user(user_id)
    assert user is not None
    return user


async def create_eval_user(profile: ProfileFields) -> User:
    """Create a throwaway user for the evaluation token endpoint.

    The password is 192 random bits that nobody is told, so slow hashing would protect nothing.
    On a small shared CPU it made this endpoint take seconds.
    """
    email = f"eval_{uuid.uuid4().hex}@test.com"
    return await create_user(email, secrets.token_urlsafe(24), profile, hash_rounds=4)


async def authenticate(email: str, password: str) -> User | None:
    """Check credentials, taking the same time whether or not the email exists."""
    async with connect() as db:
        cursor = await db.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
        row = await cursor.fetchone()
    valid = await _verify(password, row["password_hash"] if row else _DUMMY_HASH)
    return _to_user(row) if row and valid else None


async def update_profile(user: User, changes: ProfileUpdate) -> User:
    """Apply the fields that were sent. Moving city resets an address not sent with it."""
    fields = changes.model_dump(exclude_unset=True, exclude_none=True)
    if "budget" in fields:
        fields["default_budget"] = fields.pop("budget")
    if "allergens" in fields:
        fields["allergens"] = json.dumps(fields["allergens"])
    if "city" in fields and fields["city"] != user.city:
        lat, lng = config.CITY_COORDS[fields["city"]]
        fields.setdefault("address", "")
        fields.setdefault("address_lat", lat)
        fields.setdefault("address_lng", lng)
    if fields:
        # Column names come from the ProfileUpdate model, never from the request.
        assignments = ", ".join(f"{column} = ?" for column in fields)
        async with connect() as db:
            await db.execute(
                f"UPDATE users SET {assignments} WHERE id = ?", (*fields.values(), user.id)
            )
    updated = await get_user(user.id)
    assert updated is not None
    return updated
