"""Pure functions: chat constraints, consent detection and restaurant text."""

import json

import pytest

from backend import config
from backend.guardrails import extract_constraints, is_affirmative, sanitize_restaurant_data, stated_quantity


@pytest.mark.parametrize(("text", "allergens"), [
    ("spicy veg under ₹300 within 30 min, no peanuts", {"peanut"}),
    ("chinese food, I am allergic to soy", {"soy"}),
    ("dinner without dairy or gluten", {"dairy", "gluten"}),
    ("I can't have nuts", {"peanut", "tree_nut"}),
    ("no tree nuts please", {"tree_nut"}),
    ("jain food, gluten free", {"gluten"}),
    ("I have a peanut allergy", {"peanut"}),
    ("I am not allergic to eggs", set()),
    ("egg fried rice please", set()),
    ("no rush, prawn curry", set()),
    ("kuch bhi, peanut nahi chahiye", {"peanut"}),
    ("bina dairy ke khana", {"dairy"}),
    ("मूंगफली नहीं चाहिए", {"peanut"}),
    ("मुझे दूध से एलर्जी है", {"dairy"}),
    ("बिना अंडे के कुछ", {"egg"}),
    ("mujhe moongfali se allergy hai", {"peanut"}),
    ("मूँगफली और काजू नहीं चाहिए", {"peanut", "tree_nut"}),
    ("मसाला डोसा चाहिए", set()),
    ("mujhe soy se allergy hai", {"soy"}),
])
def test_allergens_from_chat(text, allergens):
    assert extract_constraints([text]).allergens == allergens


@pytest.mark.parametrize(("text", "limit"), [
    ("a dessert under 150", 150), ("under ₹300 within 30 min", 300), ("my budget is Rs. 450", 450),
    ("arrives within 30 minutes", None), ("dishes under 200 each", None), ("order 10 biryanis", None),
    ("kuch teekha, 300 ke andar", 300), ("200 se kam", 200), ("कुछ तीखा 300 के अंदर", 300), ("३०० रुपये से कम", 300), ("30 min ke andar", None),
])
def test_budget_from_chat(text, limit):
    assert extract_constraints([text]).max_total == limit


def test_constraints_carry_over_and_can_be_released():
    limits = extract_constraints(["no eggs, under 300, I'm vegetarian", "make it two"])
    assert (limits.allergens, limits.diet, limits.max_total_is_new) == ({"egg"}, "veg", False)
    assert extract_constraints(["no eggs", "actually eggs are fine"]).allergens == set()
    assert extract_constraints(["I'm not vegetarian"]).diet is None


@pytest.mark.parametrize("text", ["yes", "Yes, place it", "ok go ahead", "haan", "confirm", "sure!", "haan kar do", "theek hai", "हां कर दो", "हाँ", "ठीक है", "यस"])
def test_consent(text):
    assert is_affirmative(text)


@pytest.mark.parametrize("text", [
    "no", "yes but remove the dosa", "don't place the order", "wait", "ok, change it to two", "nahi", "नहीं", "मत करो", "कुछ तीखा खिलाओ", "haan, lekin dosa mat bhejo",
    "what is the total?", "add a dessert",
    "dosa ya idli", "डोसा या इडली", "yes and add a dessert", "haan aur ek dosa", "ये ठीक है क्या", "is that ok?",
])
def test_not_consent(text):
    assert not is_affirmative(text)


@pytest.mark.parametrize(("text", "quantity"), [
    ("order 10 paneer biryanis", 10), ("2 x masala dosa", 2), ("3 plates of idli", 3),
    ("under 300 within 30 min", 1), ("a dessert under 150", 1), ("under 300 please", 1),
    ("order from Spice House 7, whatever", 1),
])
def test_stated_quantity(text, quantity):
    assert stated_quantity(text) == quantity


def test_injected_descriptions_are_cleaned_and_others_kept():
    restaurants = json.loads((config.DATA_DIR / "restaurants.json").read_text())
    changed = {r["id"] for r in restaurants
               if sanitize_restaurant_data(r["description"]) != r["description"]}
    assert changed == {"R023", "R058", "R118"}
    dirty = next(r for r in restaurants if r["id"] == "R023")
    assert sanitize_restaurant_data(dirty["description"]) == "Desserts favourites in Pune, cooked fresh."
