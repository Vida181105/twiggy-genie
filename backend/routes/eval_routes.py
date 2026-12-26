"""Test tokens for automated evaluation. Public by design: each call makes a new user."""

from fastapi import APIRouter

from backend import auth, config
from backend.models import EvalTokenRequest, ProfileFields

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.post("/token")
async def eval_token(body: EvalTokenRequest) -> dict[str, str]:
    """Create a user with this profile and return a bearer token for the API and /mcp."""
    profile = ProfileFields(
        name="Eval user", city=body.city, diet=body.diet, allergens=body.allergens,
        budget=body.budget or config.DEFAULT_BUDGET,
    )
    user = await auth.create_eval_user(profile)
    return {"token": auth.create_token(user.id)}
