"""Create the database and load the dataset: `python seed.py`."""

import asyncio

from backend.database import init_db, seed


async def main() -> None:
    await init_db()
    restaurants, dishes = await seed()
    print(f"Seeded {restaurants} restaurants and {dishes} dishes")


if __name__ == "__main__":
    asyncio.run(main())
