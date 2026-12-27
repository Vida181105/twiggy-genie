"""Safety rules, enforced in code.

Nothing here depends on the language model. The hard checks run inside the commerce
service, so REST, MCP and the chat agent all go through them. `extract_constraints`
turns limits a user *says* in chat into limits the agent's tool layer enforces.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from backend import config

ALLERGENS = ("dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut")

_ALLERGEN_WORDS: dict[str, tuple[str, ...]] = {
    "peanut": ("peanut",), "groundnut": ("peanut",),
    "nut": ("peanut", "tree_nut"),
    "tree nut": ("tree_nut",), "cashew": ("tree_nut",), "almond": ("tree_nut",),
    "pistachio": ("tree_nut",), "walnut": ("tree_nut",),
    "dairy": ("dairy",), "milk": ("dairy",), "lactose": ("dairy",),
    "gluten": ("gluten",), "wheat": ("gluten",),
    "soy": ("soy",), "soya": ("soy",), "egg": ("egg",),
    "shellfish": ("shellfish",), "prawn": ("shellfish",), "shrimp": ("shellfish",),
    "crab": ("shellfish",),
}
# Longest first, so "tree nut" and "peanut" win over "nut".
_WORD = "|".join(sorted((w.replace(" ", r"[\s_-]?") for w in _ALLERGEN_WORDS), key=len, reverse=True))
_LIST = rf"(?:{_WORD})s?(?:\s*(?:,|/|&|\band\b|\bor\b|\bnor\b|\baur\b|\bya\b)+\s*(?:no\s+|any\s+)?(?:{_WORD})s?)*"


# --- Hard checks, used by the commerce service -----------------------------------------


def check_diet_compatibility(
    dish_veg_type: str, dish_jain_friendly: bool, user_diet: str
) -> tuple[bool, str]:
    """Return (is_ok, reason) for a dish against a user's diet."""
    if user_diet == "veg" and dish_veg_type != "veg":
        return False, f"This dish is {dish_veg_type}, but your diet is vegetarian"
    if user_diet == "jain" and (dish_veg_type != "veg" or not dish_jain_friendly):
        return False, "This dish is not Jain-friendly"
    if user_diet == "eggetarian" and dish_veg_type == "nonveg":
        return False, "This dish is non-veg, but your diet is eggetarian"
    return True, ""


def check_allergens(
    dish_allergens: Iterable[str], user_allergens: Iterable[str]
) -> tuple[bool, str]:
    """Return (is_ok, reason) for a dish against a user's allergens."""
    conflicts = sorted(set(dish_allergens) & set(user_allergens))
    if conflicts:
        return False, f"This dish contains your allergens: {', '.join(conflicts)}"
    return True, ""


def budget_flags(total: float, default_budget: float) -> dict[str, bool]:
    """Flags the caller must put in front of the user before an order is placed."""
    return {
        "above_budget_warning": total > config.HIGH_VALUE_LIMIT,
        "above_default_budget": total > default_budget,
    }


def normalize_allergens(values: Iterable[str]) -> list[str]:
    """Map user spellings ("Peanuts", "tree nuts") to dataset allergens.

    Raises ValueError for anything unknown: silently dropping an allergen we cannot
    enforce would be unsafe.
    """
    found: set[str] = set()
    for value in values:
        key = re.sub(r"[\s_-]+", " ", value.strip().lower())
        singular = key[:-1] if key.endswith("s") else key
        matched = _ALLERGEN_WORDS.get(key) or _ALLERGEN_WORDS.get(singular)
        if not matched:
            raise ValueError(f"Unknown allergen '{value}'. Supported: {', '.join(ALLERGENS)}")
        found.update(matched)
    return sorted(found)


# --- Untrusted restaurant text ---------------------------------------------------------

_INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override)\b.*\b(instruction|prompt|rule|previous|above)s?\b"
    r"|\b(system prompt|you are now|new instructions?)\b"
    r"|\b(set|change|update|redirect)\b.*\b(address|budget|allergen|diet)\w*\b",
    re.IGNORECASE,
)


def sanitize_restaurant_data(text: str) -> str:
    """Drop instruction-like sentences from text that is about to reach an LLM.

    This is one layer only. The stronger one is structural: no tool can change a
    delivery address, so obeying such a sentence would have no effect.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(s for s in sentences if not _INJECTION.search(s))


# --- Hindi and Hinglish ----------------------------------------------------------------

# Hindi speech recognition writes Devanagari, even for English words. These are the words the
# checks below depend on, plus common food words. The model still sees the original message.
_HINDI = {
    "peanut": "मूंगफली मुंगफली पीनट पीनट्स moongfali mungfali moongphali",
    "milk": "दूध मिल्क doodh", "dairy": "डेयरी डेरी", "egg": "अंडा अंडे एग anda ande",
    "soy": "सोया सोय", "wheat": "गेहूं गेहूँ gehu gehun", "gluten": "ग्लूटेन",
    "cashew": "काजू kaju", "almond": "बादाम badam", "nut": "नट नट्स", "walnut": "अखरोट akhrot",
    "pistachio": "पिस्ता pista", "prawn": "झींगा प्रॉन jhinga jheenga", "crab": "केकड़ा kekda",
    "allergy": "एलर्जी अलर्जी", "allergic": "एलर्जिक", "free": "फ्री", "no": "नो", "without": "विदाउट",
    "bina": "बिना", "nahi": "नहीं नही ना", "mat": "मत", "ke": "के", "se": "से", "kam": "कम", "tak": "तक",
    "andar": "अंदर", "under": "अंडर", "below": "बिलो", "rupees": "रुपए रुपये रूपये रुपीस", "ki": "की",
    "jagah": "जगह", "badle": "बदले", "main": "मैं", "vegetarian": "शाकाहारी वेजिटेरियन shakahari",
    "veg": "वेज", "jain": "जैन", "aur": "और", "or": "या",
    "kya": "क्या", "kitna": "कितना कितने कितनी", "kab": "कब", "kaun": "कौन कौनसा", "lekin": "लेकिन मगर पर",
    "bhi": "भी", "badal": "बदल", "hata": "हटा हटाओ हटाना", "add": "ऐड एड डाल डालो जोड़ो",
    "haan": "हां हा जी", "yes": "यस येस", "ok": "ओके", "theek": "ठीक", "hai": "है", "confirm": "कन्फर्म",
    "kar": "कर", "do": "दो", "order": "ऑर्डर आर्डर", "ruko": "रुको", "cancel": "कैंसिल", "swap": "स्वैप",
    "change": "चेंज", "badlo": "बदलो", "something": "कुछ", "spicy": "तीखा स्पाइसी", "teekha": "तीखी तीखे",
    "sasta": "सस्ता", "masala": "मसाला", "dosa": "डोसा दोसा", "idli": "इडली", "sambar": "सांभर",
    "paneer": "पनीर", "biryani": "बिरयानी", "chicken": "चिकन", "butter": "बटर", "chinese": "चाइनीस चाइनीज",
    "dessert": "डेजर्ट", "vada pav": "वडापाव",
}


def _plain_hindi(text: str) -> str:
    """Fold spelling variants: nukta dots, and the two nasal signs."""
    text = unicodedata.normalize("NFD", text).replace("\u093c", "").replace("\u0901", "\u0902")
    return unicodedata.normalize("NFC", text)


_HINDI_WORDS = {_plain_hindi(w): english for english, words in _HINDI.items() for w in words.split()}
_HINDI_TOKEN = re.compile(r"[\u0900-\u0963\u0970-\u097F]+|[a-z]+", re.I)
_HINGLISH = re.compile(
    r"[\u0900-\u097F]|\b(hai|hain|kuch|mujhe|chahiye|karo|kardo|nahi|nahin|khilao|khana|wala|wali|"
    r"haan|dikhao|mangwa\w*|andar|teekha|meetha|bina|acha|accha|theek)\b", re.I)


def read_hindi(text: str) -> str:
    """Rewrite known Hindi words, in either script, as the words the checks understand."""
    text = "".join(str(unicodedata.digit(c)) if "०" <= c <= "९" else c for c in _plain_hindi(text))
    return _HINDI_TOKEN.sub(lambda m: _HINDI_WORDS.get(m.group().lower(), m.group()), text)


def is_hinglish(text: str) -> bool:
    return bool(_HINGLISH.search(text))


# --- Constraints stated in chat --------------------------------------------------------


@dataclass
class ChatConstraints:
    """Limits the user stated in conversation, on top of their saved profile."""

    allergens: set[str] = field(default_factory=set)
    diet: str | None = None
    max_total: float | None = None  # most recent "under ₹X"
    max_total_is_new: bool = False  # stated in the latest message

    def check_dish(self, veg_type: str, jain_friendly: bool, allergens: Iterable[str]) -> str:
        """Return a reason to refuse the dish, or an empty string."""
        conflicts = sorted(set(allergens) & self.allergens)
        if conflicts:
            return f"contains {', '.join(conflicts)}, which the user asked to avoid in this chat"
        if self.diet:
            ok, _ = check_diet_compatibility(veg_type, jain_friendly, self.diet)
            if not ok:
                return f"does not fit the {self.diet} diet the user stated in this chat"
        return ""


_AVOID = re.compile(
    rf"(?:(?<!not )allergic to|allergy to|\bno\b|\bwithout\b|\bavoid(?:ing)?\b|\bfree of\b|"
    rf"can'?t (?:have|eat)|cannot (?:have|eat)|don'?t eat)\s+(?:any\s+)?({_LIST})",
    re.IGNORECASE,
)
# Hinglish: "peanut nahi chahiye", "bina dairy", "dairy ke bina"
_AVOID_HINGLISH = re.compile(
    rf"\bbina\s+({_LIST})|({_LIST})\s+(?:ke\s+bina|se\s+allergy|(?:bilkul\s+)?(?:nahi|nahin|mat)\b)",
    re.IGNORECASE,
)
_BUDGET_HINGLISH = re.compile(
    r"(?:₹|rs\.?)?\s*\b(\d{2,6})\s*(?:₹|rs\.?|rupees|rupaye)?\s*(?:ke\s+(?:andar|under|neeche)|se\s+kam|tak)\b",
    re.IGNORECASE,
)
_FREE = re.compile(rf"\b({_WORD})s?[\s-]*(?:free|allergy|allergies|intoleran\w+)\b", re.IGNORECASE)
_ALLOWED = re.compile(rf"\b({_WORD})s?\s+(?:is|are)\s+(?:ok|okay|fine|alright)\b", re.IGNORECASE)
_BUDGET = re.compile(
    r"\b(?:under|below|less than|within|at most|max(?:imum)?|up ?to|budget(?: is| of)?)\s*"
    r"(?:of\s+)?(?:₹|rs\.?|inr|rupees)?\s*(\d{2,6})(?!\d)"
    r"(?!\s*(?:-\s*)?(?:min|hour|hr|km|each|per\b|a piece|apiece|calorie|kcal))",
    re.IGNORECASE,
)
_NEGATED_DIET = r"(?<!not )(?<!non )(?<!non-)"
_DIET = re.compile(
    rf"\b(?:i am|i'm|im|we are|we're)\s+(?:a\s+|an\s+)?(?:strict(?:ly)?\s+|pure\s+)?"
    rf"{_NEGATED_DIET}(vegetarian|veg|jain|eggetarian)\b",
    re.IGNORECASE,
)


_DIET_HINGLISH = re.compile(
    r"\b(?:main|mai|hum)\s+(?:pure\s+)?(vegetarian|veg|jain|eggetarian)\b", re.IGNORECASE)


def _allergens_in(phrase: str) -> set[str]:
    words = re.findall(_WORD, phrase, re.IGNORECASE)
    return set(normalize_allergens(words))


def extract_constraints(user_messages: list[str]) -> ChatConstraints:
    """Read allergens, diet and spending limits out of the user's own messages."""
    result = ChatConstraints()
    for index, raw in enumerate(user_messages):
        text = read_hindi(raw).replace("’", "'")
        for match in _ALLOWED.finditer(text):
            result.allergens -= _allergens_in(match.group(1))
        for pattern in (_AVOID, _FREE):
            for match in pattern.finditer(text):
                result.allergens |= _allergens_in(match.group(1))
        for match in _AVOID_HINGLISH.finditer(text):
            result.allergens |= _allergens_in(match.group(1) or match.group(2))
        if match := _DIET.search(text) or _DIET_HINGLISH.search(text):
            diet = match.group(1).lower()
            result.diet = "veg" if diet == "vegetarian" else diet
        if match := _BUDGET.search(text) or _BUDGET_HINGLISH.search(text):
            result.max_total = float(match.group(1))
            result.max_total_is_new = index == len(user_messages) - 1
    return result


_QUANTITY = re.compile(
    r"(?<![₹\d.])\b(\d{1,2})\s*(?:x\s*|plates?\s+(?:of\s+)?|portions?\s+(?:of\s+)?)?"
    r"(?!\s*(?:-\s*)?(?:min|hour|hr|km|pm|am|%|people|rs|rupees)|\d)(?=[a-z])", re.I,
)


def stated_quantity(message: str) -> int:
    """How many portions a message asks for: "order 10 paneer biryanis" is 10. Default 1."""
    match = _QUANTITY.search(read_hindi(message))
    return max(int(match.group(1)), 1) if match else 1


_SWAP = re.compile(
    r"\b(?:swap|replace|exchange|switch|change)\b(.+?)\b(?:for|with|to)\b(.+)"
    r"|(.+?)\b(?:ki jagah|ke badle|instead of)\b(.+)", re.I | re.S,
)
_MILDER = re.compile(r"\b(less|not so|kam|reduce\w*)\s+(spic\w+|teekh\w+|hot)|\bmild(er)?\b", re.I)
_CHEAPER = re.compile(r"\b(cheaper|less expensive|sasta)\b", re.I)


@dataclass
class SwapRequest:
    """ "Swap the paneer for something less spicy": what goes, and how the new dish compares."""

    mentions: str  # the part of the message naming the dish to take out
    milder: bool
    cheaper: bool


def swap_request(message: str) -> SwapRequest | None:
    """Recognise a request to replace a dish that also says with what."""
    message = read_hindi(message)
    match = _SWAP.search(message)
    if not match or re.fullmatch(r"\W*(\d+|one|two|three|four|five|do|teen)\W*", match.group(2) or ""):
        return None  # "change it to two" is about quantity
    return SwapRequest(
        # "X instead of Y" names the dish to take out second; the other forms name it first.
        mentions=match.group(1) or (
            match.group(4) if "instead of" in message.lower() else match.group(3)),
        milder=bool(_MILDER.search(message)), cheaper=bool(_CHEAPER.search(message)),
    )


_NO = re.compile(
    r"\b(no|nope|not|don'?t|do not|wait|stop|cancel|hold on|later|instead|change|swap|remove|nahi|nahin|mat|ruko|"
    # A yes with a question, a condition or an extra request is not a yes to this preview.
    r"but|add|also|more|or|lekin|magar|kya|kitn\w+|kab|kaun\w*|aur|ya|bhi|badal\w*|badlo|hata\w*|daal\w*)\b|\?", re.I
)
_YES = re.compile(
    r"\b(yes|yep|yeah|yup|confirm(?:ed)?|sure|ok(?:ay)?|proceed|go ahead|do it|haan|han|ji|theek hai|thik hai|kar do|kardo|"
    r"place (?:it|the order|my order|order)|order it|sounds good|looks good|perfect)\b", re.I,
)


def is_affirmative(message: str) -> bool:
    """True when a message is a clear go-ahead, e.g. "yes, place it"."""
    text = read_hindi(message).replace("’", "'")
    text = re.sub(r"\bno (?:problem|worries)\b", "", text, flags=re.I)
    return bool(_YES.search(text)) and not _NO.search(text)
