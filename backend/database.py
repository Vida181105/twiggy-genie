"""SQLite schema, connections and seeding."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import aiosqlite

from backend import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    name TEXT,
    city TEXT NOT NULL,
    diet TEXT NOT NULL CHECK (diet IN ('veg', 'nonveg', 'jain', 'eggetarian')),
    allergens TEXT NOT NULL DEFAULT '[]',
    default_budget REAL NOT NULL DEFAULT 500,
    address TEXT NOT NULL DEFAULT '',
    address_lat REAL NOT NULL,
    address_lng REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS restaurants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL, city TEXT NOT NULL, cuisine TEXT NOT NULL, description TEXT,
    lat REAL NOT NULL, lng REAL NOT NULL, rating REAL,
    open_hours TEXT, is_open INTEGER NOT NULL, price_band INTEGER
);
CREATE INDEX IF NOT EXISTS idx_restaurants_city ON restaurants(city, is_open);
CREATE TABLE IF NOT EXISTS dishes (
    id TEXT PRIMARY KEY,
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    name TEXT NOT NULL, veg_type TEXT NOT NULL CHECK (veg_type IN ('veg', 'egg', 'nonveg')),
    jain_friendly INTEGER NOT NULL, spice_level INTEGER, allergens TEXT NOT NULL,
    price REAL NOT NULL, prep_minutes INTEGER NOT NULL, rating REAL
);
CREATE INDEX IF NOT EXISTS idx_dishes_restaurant ON dishes(restaurant_id);
CREATE TABLE IF NOT EXISTS cart_items (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    dish_id TEXT NOT NULL REFERENCES dishes(id),
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
    created_at TEXT NOT NULL,
    UNIQUE (user_id, dish_id)
);
CREATE TABLE IF NOT EXISTS confirmations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    cart_snapshot TEXT NOT NULL,
    total REAL NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_confirmations_user ON confirmations(user_id, used);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    confirmation_id TEXT UNIQUE NOT NULL REFERENCES confirmations(id),
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    items TEXT NOT NULL,
    total REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'PLACED',
    timeline TEXT NOT NULL,
    eta_minutes INTEGER NOT NULL,
    delivery_address TEXT NOT NULL DEFAULT '',
    delivery_lat REAL NOT NULL,
    delivery_lng REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id, created_at);
CREATE TABLE IF NOT EXISTS order_history (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    order_id TEXT NOT NULL REFERENCES orders(id),
    dish_id TEXT, dish_name TEXT,
    restaurant_id TEXT, restaurant_name TEXT,
    quantity INTEGER NOT NULL DEFAULT 1,
    ordered_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_user ON order_history(user_id, ordered_at);
-- A host shares `code`; friends' dishes join the host's cart until the group is closed.
CREATE TABLE IF NOT EXISTS group_orders (
    code TEXT PRIMARY KEY,
    host_id TEXT NOT NULL REFERENCES users(id),
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'ordered', 'closed')),
    order_id TEXT REFERENCES orders(id),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_group_open ON group_orders(host_id) WHERE status = 'open';
CREATE TABLE IF NOT EXISTS group_items (
    id TEXT PRIMARY KEY,
    code TEXT NOT NULL REFERENCES group_orders(code),
    member_id TEXT NOT NULL REFERENCES users(id),
    dish_id TEXT NOT NULL REFERENCES dishes(id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    created_at TEXT NOT NULL,
    UNIQUE (code, member_id, dish_id)
);
-- The dishes Genie last showed a user, so "the second one" resolves without another search.
CREATE TABLE IF NOT EXISTS chat_state (
    user_id TEXT PRIMARY KEY REFERENCES users(id),
    recent_dishes TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utcnow() -> datetime:
    """Current time as an aware UTC datetime."""
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    """Fixed-width ISO timestamp, so string comparison in SQL matches time order."""
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


@asynccontextmanager
async def connect() -> AsyncIterator[aiosqlite.Connection]:
    """Open an autocommit connection. Use `transaction` for multi-statement writes."""
    async with aiosqlite.connect(config.DATABASE_PATH, timeout=15, isolation_level=None) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys = ON")
        yield db


@asynccontextmanager
async def transaction() -> AsyncIterator[aiosqlite.Connection]:
    """Open a connection inside one write transaction, rolled back on any error."""
    async with connect() as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            await db.rollback()
            raise
        await db.commit()


async def init_db() -> None:
    """Create the schema if needed and load the catalogue when it is empty."""
    async with connect() as db:
        await db.execute("PRAGMA journal_mode = WAL")
        await db.executescript(SCHEMA)
        for table, column in (("users", "address"), ("orders", "delivery_address")):
            columns = await (await db.execute(f"PRAGMA table_info({table})")).fetchall()
            if column not in {c["name"] for c in columns}:  # database from an earlier version
                await db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        row = await (await db.execute("SELECT COUNT(*) FROM dishes")).fetchone()
    if row[0] == 0:
        await seed()


async def seed() -> tuple[int, int]:
    """Load restaurants and dishes from `data/`, keeping ids. Safe to run repeatedly."""
    restaurants = json.loads((config.DATA_DIR / "restaurants.json").read_text())
    dishes = json.loads((config.DATA_DIR / "dishes.json").read_text())
    async with transaction() as db:
        await db.executemany(
            """INSERT INTO restaurants VALUES
               (:id, :name, :city, :cuisine, :description, :lat, :lng, :rating,
                :open_hours, :is_open, :price_band)
               ON CONFLICT(id) DO UPDATE SET name=excluded.name, city=excluded.city,
                cuisine=excluded.cuisine, description=excluded.description, lat=excluded.lat,
                lng=excluded.lng, rating=excluded.rating, open_hours=excluded.open_hours,
                is_open=excluded.is_open, price_band=excluded.price_band""",
            restaurants,
        )
        await db.executemany(
            """INSERT INTO dishes VALUES
               (:id, :restaurant_id, :name, :veg_type, :jain_friendly, :spice_level,
                :allergens, :price, :prep_minutes, :rating)
               ON CONFLICT(id) DO UPDATE SET restaurant_id=excluded.restaurant_id,
                name=excluded.name, veg_type=excluded.veg_type,
                jain_friendly=excluded.jain_friendly, spice_level=excluded.spice_level,
                allergens=excluded.allergens, price=excluded.price,
                prep_minutes=excluded.prep_minutes, rating=excluded.rating""",
            [{**d, "allergens": json.dumps(d["allergens"])} for d in dishes],
        )
    return len(restaurants), len(dishes)
