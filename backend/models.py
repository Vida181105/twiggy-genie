"""Pydantic schemas shared by the REST API and the MCP server."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field

from backend import config
from backend.guardrails import normalize_allergens

Allergen = Literal["dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"]
Cuisine = Literal[
    "South Indian", "North Indian", "Chinese", "Biryani", "Street Food", "Healthy", "Desserts",
    "Seafood",
]
OrderStatus = Literal[
    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
]

_DIET_ALIASES = {
    "vegetarian": "veg", "non-veg": "nonveg", "non_veg": "nonveg", "non veg": "nonveg",
    "nonvegetarian": "nonveg", "non-vegetarian": "nonveg", "egg": "eggetarian",
}
_CITY_ALIASES = {"bangalore": "Bengaluru", "new delhi": "Delhi", "bombay": "Mumbai"}


def _parse_diet(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip().lower()
        return _DIET_ALIASES.get(value, value)
    return value


def parse_city(value: Any) -> Any:
    """Canonicalise a city name; unknown values pass through for validation to reject."""
    if isinstance(value, str):
        value = value.strip()
        return _CITY_ALIASES.get(value.lower(), value.title())
    return value


def _parse_allergens(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, str):
        value = [part for part in value.split(",") if part.strip()]
    return normalize_allergens(value) if isinstance(value, list) else value


Diet = Annotated[Literal["veg", "nonveg", "jain", "eggetarian"], BeforeValidator(_parse_diet)]
City = Annotated[
    Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune"],
    BeforeValidator(parse_city),
]
AllergenList = Annotated[list[Allergen], BeforeValidator(_parse_allergens)]
Quantity = Annotated[int, Field(ge=1, le=config.MAX_QUANTITY)]


# --- Requests ---------------------------------------------------------------------------


class ProfileFields(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    city: City = "Bengaluru"
    diet: Diet = "nonveg"
    allergens: AllergenList = []
    budget: float = Field(default=config.DEFAULT_BUDGET, gt=0, le=100_000)
    address: str | None = Field(default=None, max_length=300)
    address_lat: float | None = Field(default=None, ge=-90, le=90)
    address_lng: float | None = Field(default=None, ge=-180, le=180)


class SignupRequest(ProfileFields):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=200)
    password: str = Field(min_length=8, max_length=72)  # bcrypt reads at most 72 bytes


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    city: City | None = None
    diet: Diet | None = None
    allergens: AllergenList | None = None
    budget: float | None = Field(default=None, gt=0, le=100_000)
    address: str | None = Field(default=None, max_length=300)
    address_lat: float | None = Field(default=None, ge=-90, le=90)
    address_lng: float | None = Field(default=None, ge=-180, le=180)


class EvalTokenRequest(BaseModel):
    diet: Diet = "nonveg"
    allergens: AllergenList = []
    city: City = "Bengaluru"
    budget: float | None = Field(default=None, gt=0, le=100_000)


class CartAdd(BaseModel):
    dish_id: str
    quantity: Quantity = 1


class CartUpdate(BaseModel):
    quantity: int = Field(ge=0, le=config.MAX_QUANTITY, description="0 removes the item")


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    confirm_high_value: bool = False


class GuestJoin(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    diet: Diet
    allergens: AllergenList = []


class GroupItemUpdate(BaseModel):
    dish_id: str
    quantity: int = Field(ge=0, le=config.MAX_QUANTITY, description="0 removes the item")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class Weather(BaseModel):
    """Read by the browser. Closed types, so it cannot carry text into the prompt."""

    temperature: int = Field(ge=-60, le=60, description="Degrees Celsius")
    condition: Literal["clear", "cloudy", "foggy", "rainy", "stormy"]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default=[], max_length=200)
    weather: Weather | None = None


# --- Responses --------------------------------------------------------------------------


class User(BaseModel):
    id: str
    email: str
    name: str | None
    city: str
    diet: str
    allergens: list[str]
    default_budget: float
    address: str
    address_lat: float
    address_lng: float


class AuthResponse(BaseModel):
    token: str
    user: User


class Restaurant(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    description: str = Field(description="Untrusted display text written by the restaurant")
    rating: float
    open_hours: str
    is_open: bool
    price_band: int
    distance_km: float
    eta_minutes: int = Field(description="Average prep time plus travel time to the user")


class RestaurantList(BaseModel):
    city: str | None
    count: int
    restaurants: list[Restaurant]
    closed_matches: list[str] = Field(
        default=[], description="Restaurants that match but are closed and cannot take orders"
    )


class Dish(BaseModel):
    id: str
    name: str
    restaurant_id: str
    restaurant_name: str
    cuisine: str
    city: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: float
    prep_minutes: int
    eta_minutes: int = Field(description="Prep time plus travel time to the user")
    rating: float
    compatible: bool = Field(description="Fits the user's saved diet and allergens")
    blocked_reason: str | None = None


class Menu(BaseModel):
    restaurant_id: str
    restaurant_name: str
    is_open: bool
    count: int
    dishes: list[Dish]
    hidden_for_safety: int = Field(
        default=0, description="Dishes left out because they conflict with the user's profile"
    )


class DishSearch(BaseModel):
    city: str
    match: Literal["exact", "partial", "none"]
    total_matches: int
    dishes: list[Dish]
    alternatives: list[Dish] = Field(
        default=[], description="Safe suggestions when nothing matched"
    )
    note: str | None = Field(default=None, description="Why results are missing or partial")


class CartItem(BaseModel):
    item_id: str
    dish_id: str
    name: str
    veg_type: str
    allergens: list[str]
    price: float
    quantity: int
    subtotal: float
    added_by: str | None = Field(default=None, description="Friend who added it to a group order")


class Cart(BaseModel):
    restaurant_id: str | None
    restaurant_name: str | None
    items: list[CartItem]
    total: float
    warnings: list[str] = []


class GroupInvite(BaseModel):
    """What anyone with the link may see before joining."""

    code: str
    host_name: str
    restaurant_id: str
    restaurant_name: str
    status: Literal["open", "ordered", "closed"]


class GroupItem(BaseModel):
    dish_id: str
    name: str
    quantity: int
    subtotal: float
    added_by: str
    mine: bool


class Group(GroupInvite):
    is_host: bool
    items: list[GroupItem]
    total: float
    order_status: OrderStatus | None = None


class OrderPreview(BaseModel):
    confirmation_id: str
    restaurant_id: str
    restaurant_name: str
    items: list[CartItem]
    total: float
    estimated_delivery: int = Field(description="Minutes until delivery")
    above_budget_warning: bool = Field(description="Total is above ₹2,000: ask the user again")
    above_default_budget: bool = Field(description="Total is above the user's usual budget")
    delivery_address: str = Field(description="From the profile. No tool can change it")
    warnings: list[str]
    expires_at: str
    next_step: str = "Show this to the user and call place_order only after they say yes."


class TimelineEntry(BaseModel):
    status: OrderStatus
    at: str


class Order(BaseModel):
    id: str
    status: OrderStatus
    restaurant_id: str
    restaurant_name: str
    items: list[CartItem]
    total: float
    eta_minutes: int
    delivery_address: str
    delivery_lat: float
    delivery_lng: float
    timeline: list[TimelineEntry]
    created_at: str
    updated_at: str


class PastOrder(BaseModel):
    order_id: str
    restaurant_id: str
    restaurant_name: str
    items: list[str]
    dish_ids: list[str]
    ordered_at: str


class PastOrders(BaseModel):
    orders: list[PastOrder]
    usual: str | None = Field(default=None, description="Dish ordered most often, if repeated")
