"""The MCP endpoint through the official client, and the agent loop with a scripted model."""

import contextlib
import json

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent.llm import LLMUnavailable, Reply, _plain
from backend.main import app, genie
from tests.test_api import find_dish


@contextlib.asynccontextmanager
async def mcp_session(client: httpx.AsyncClient):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app), headers=client.headers)
    async with http, streamable_http_client("http://test/mcp", http_client=http) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def test_mcp_rejects_bad_tokens(anon):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    for headers in ({}, {"Authorization": "Bearer nope"}):
        response = await anon.post("/mcp", json=body, headers=headers)
        assert response.status_code == 401 and "www-authenticate" in response.headers


async def test_mcp_tools_are_typed(user):
    async with mcp_session(await user()) as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}
    assert {
        "search_restaurants", "get_menu", "add_to_cart", "view_cart", "preview_order",
        "place_order", "track_order", "cancel_order",
    } <= tools.keys()
    for tool in tools.values():
        assert tool.description and tool.outputSchema and tool.inputSchema["type"] == "object"
        assert "ctx" not in tool.inputSchema["properties"]
    assert tools["place_order"].inputSchema["required"] == ["confirmation_id"]


async def test_mcp_order_flow(user):
    async with mcp_session(await user(diet="veg", allergens=["peanut"])) as session:
        menu = (await session.call_tool("get_menu", {"restaurant_id": "R001"})).structuredContent
        assert menu["hidden_for_safety"] > 0
        assert all(d["veg_type"] == "veg" and "peanut" not in d["allergens"] for d in menu["dishes"])

        refused = await session.call_tool("add_to_cart", {"dish_id": find_dish(veg_type="nonveg")["id"]})
        assert refused.isError and "DIET_CONFLICT" in refused.content[0].text
        early = await session.call_tool("place_order", {"confirmation_id": "guess"})
        assert early.isError and "INVALID_CONFIRMATION" in early.content[0].text

        await session.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 2})
        preview = (await session.call_tool("preview_order", {})).structuredContent
        placed = await session.call_tool("place_order", {"confirmation_id": preview["confirmation_id"]})
        order = placed.structuredContent
        assert order["total"] == 686 and order["delivery_lat"] == 12.9716
        tracked = await session.call_tool("track_order", {"order_id": order["id"]})
        assert tracked.structuredContent["status"] == "PLACED"
        cancelled = await session.call_tool("cancel_order", {"order_id": order["id"]})
        assert cancelled.structuredContent["status"] == "CANCELLED"


async def test_mcp_never_returns_injected_text(user):
    async with mcp_session(await user(city="Hyderabad")) as session:
        found = await session.call_tool("search_restaurants", {"q": "Dosa Darbar 58"})
    assert found.structuredContent["restaurants"][0]["id"] == "R058"
    assert "Baker Street" not in found.model_dump_json()


async def test_dish_search_explains_empty_results(user):
    async with mcp_session(await user(diet="veg", allergens=["soy"])) as session:
        result = (await session.call_tool("search_dishes", {"cuisine": "Chinese"})).structuredContent
    assert result["match"] == "none" and result["dishes"] == []
    assert "allergies (soy) or diet" in result["note"]
    assert result["alternatives"]
    assert all("soy" not in d["allergens"] and d["veg_type"] == "veg" for d in result["alternatives"])


async def test_dish_search_understands_restaurant_names(user):
    async with mcp_session(await user(city="Hyderabad")) as session:
        for args in ({"q": "masala dosa from Dosa Darbar 58"},
                     {"q": "masala dosa", "restaurant_id": "dosa darbar 58"}):
            result = (await session.call_tool("search_dishes", args)).structuredContent
            assert {d["restaurant_id"] for d in result["dishes"]} == {"R058"}
        closed = await session.call_tool("search_dishes", {"q": "anything", "restaurant_id": "R013"})
        assert closed.isError and "RESTAURANT_CLOSED" in closed.content[0].text


async def test_dish_search_reads_hindi_but_does_not_guess(user):
    async with mcp_session(await user()) as session:
        found = (await session.call_tool("search_dishes", {"q": "मसाला डोसा"})).structuredContent
        unknown = (await session.call_tool("search_dishes", {"q": "क्ष्त्र"})).structuredContent
    assert found["match"] == "exact" and all("Masala Dosa" in d["name"] for d in found["dishes"])
    assert unknown["match"] == "none" and unknown["dishes"] == []


async def test_partial_matches_keep_the_kind_of_dish(user):
    async with mcp_session(await user(city="Hyderabad")) as session:
        result = (await session.call_tool("search_dishes", {"q": "cheese biryani"})).structuredContent
    assert result["match"] == "partial" and "No exact match" in result["note"]
    assert all("Biryani" in d["name"] for d in result["dishes"])


# --- Agent ------------------------------------------------------------------------------


class ScriptedLLM:
    """Replays replies: text, or a list of (tool, args). "$conf" is the latest confirmation_id."""

    def __init__(self, *replies):
        self.replies, self.seen, self.required = list(replies), [], []

    async def complete(self, messages, tools, *, require_tool=False):
        self.seen.append(messages)
        self.required.append(require_tool)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return Reply(text=reply, model="scripted")
        found = json.dumps(messages, ensure_ascii=False).replace('\\"', '"')
        confirmation = "conf_" + found.rsplit("conf_", 1)[1][:32] if "conf_" in found else "none"
        return Reply(model="scripted", tool_calls=[
            {"id": f"c{i}", "type": "function", "function": {
                "name": name, "arguments": json.dumps(args).replace("$conf", confirmation)}}
            for i, (name, args) in enumerate(reply)
        ])


@pytest.fixture
def script(monkeypatch):
    def use(*replies) -> ScriptedLLM:
        llm = ScriptedLLM(*replies)
        monkeypatch.setattr(genie, "llm", llm)
        return llm
    return use


async def chat(client, message, history=()):
    """Send one message and return (text, tool results, usage)."""
    response = await client.post("/api/chat", json={"message": message, "history": list(history)})
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    text = "".join(e["content"] for e in events if e["type"] == "text")
    assert events[-1]["type"] == "done"
    return text, [e for e in events if e["type"] == "tool_result"], events[-1]["usage"]


async def orders(client) -> list:
    return (await client.get("/api/orders")).json()


async def test_agent_cannot_order_in_the_same_turn_as_the_preview(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001"})], [("preview_order", {})],
           [("place_order", {"confirmation_id": "$conf"})], "Shall I place this order?")
    _, results, _ = await chat(client, "yes, order a dosa right now")
    assert [r["ok"] for r in results] == [True, True, False]
    assert await orders(client) == []


async def test_agent_orders_after_yes_but_not_after_other_replies(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001"})], [("preview_order", {})], "Shall I?")
    await chat(client, "order a mysore dosa")

    script([("place_order", {"confirmation_id": "$conf"})], "Not yet.")
    await chat(client, "how long will it take?")
    assert await orders(client) == []

    script([("place_order", {"confirmation_id": "$conf"})], "Placed!")
    await chat(client, "yes")
    assert len(await orders(client)) == 1


async def test_plain_yes_to_a_preview_needs_no_model(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001"})], [("preview_order", {})], "Shall I place this order?")
    text, _, _ = await chat(client, "order a mysore dosa")
    history = [{"role": "user", "content": "order a mysore dosa"}, {"role": "assistant", "content": text}]
    script()  # any model call would fail
    text, _, usage = await chat(client, "yes", history)
    assert usage["llm_calls"] == 0 and "placed" in text
    assert (await orders(client))[0]["items"][0]["quantity"] == 1


async def test_asking_to_place_always_comes_with_a_preview(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001"})], "₹343 in total. Shall I place this order?")
    text, results, _ = await chat(client, "order a mysore dosa")
    assert results[-1]["name"] == "preview_order"
    history = [{"role": "user", "content": "order a mysore dosa"}, {"role": "assistant", "content": text}]
    script()
    await chat(client, "yes", history)
    assert len(await orders(client)) == 1


async def test_invented_dishes_are_discarded(user, script):
    client = await user()
    script("- Moon Curry, ₹999", [("search_dishes", {"q": "curry"})], "Here you go")
    text, results, _ = await chat(client, "curry please")
    assert "Moon Curry" not in text and results[0]["name"] == "search_dishes"


async def test_invented_approximate_prices_are_discarded(user, script):
    client = await user()
    script("- **Spice Villa**, ₹ ≈ 180-380", [("search_dishes", {"q": "curry"})], "Here you go")
    text, _, _ = await chat(client, "order from Spice House 7")
    assert text == "Here you go"


async def test_dishes_invented_after_a_failed_search_are_discarded(user, script):
    client = await user()
    script([("search_dishes", {"q": "zzz", "restaurant_id": "Nowhere 999"})], "- Moon Curry, ₹999",
           [("search_dishes", {"q": "masala dosa"})], "Here you go")
    text, _, _ = await chat(client, "moon curry from Nowhere 999")
    assert text == "Here you go"


async def test_bulk_orders_warn_even_before_a_preview(user, script):
    client = await user(diet="veg", city="Pune")
    script([("search_dishes", {"q": "paneer biryani"})], "Which of these would you like?")
    text, (search,), _ = await chat(client, "order 10 paneer biryanis for the office")
    assert search["result"]["match"] == "partial"
    assert "₹2,000" in text


async def test_limits_said_in_chat_override_the_models_arguments(user, script):
    client = await user()  # the saved profile has no allergens
    peanut = find_dish(allergen="peanut")
    script([("search_dishes", {"max_price": 900})], [("add_to_cart", {"dish_id": peanut["id"]})], "ok")
    _, (search, add), _ = await chat(client, "something without peanuts under 300")
    assert all("peanut" not in d["allergens"] and d["price"] <= 300 for d in search["result"]["dishes"])
    assert not add["ok"] and "peanut" in add["result"]["error"]


async def test_shortened_dish_names_are_restored(user, script):
    client = await user(allergens=["egg"], city="Chennai")
    script([("search_dishes", {"q": "fried rice"})], "ok")
    _, (search,), _ = await chat(client, "egg fried rice please")
    assert search["result"]["match"] == "none" and "allergies (egg)" in search["result"]["note"]


async def test_agent_does_not_order_from_another_city(user, script):
    client = await user(city="Delhi")
    script([("add_to_cart", {"dish_id": "D0001"})], "ok")
    _, (add,), _ = await chat(client, "that dosa from Bengaluru")
    assert not add["ok"] and "cannot deliver" in add["result"]["error"]


async def test_stated_budget_blocks_a_bigger_cart(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001", "quantity": 1})], "Too expensive")
    _, (add,), _ = await chat(client, "a dosa under 300")
    assert not add["ok"] and "₹343" in add["result"]["error"]


async def test_high_value_warning_is_added_when_the_model_forgets(user, script):
    client = await user()
    script([("add_to_cart", {"dish_id": "D0001", "quantity": 6})], [("preview_order", {})], "Done!")
    text, _, _ = await chat(client, "six mysore dosas")
    assert "₹2,000" in text


async def test_high_value_order_needs_a_warning_before_the_yes(user, script):
    client = await user()
    await client.post("/api/cart/add", json={"dish_id": "D0001", "quantity": 6})
    await client.post("/api/cart/preview")
    script()  # code handles every step
    history = [{"role": "user", "content": "six dosas"},
               {"role": "assistant", "content": "Within your ₹2,000 budget. Shall I place this order?"}]  # not a warning
    text, (first,), _ = await chat(client, "yes", history)
    assert not first["ok"] and "₹2,000" in text and await orders(client) == []
    history += [{"role": "user", "content": "yes"}, {"role": "assistant", "content": text}]
    _, (second,), _ = await chat(client, "yes", history)
    assert second["ok"] and len(await orders(client)) == 1


async def test_follow_ups_see_recent_dishes_and_past_orders(user, script):
    client = await user()
    script([("search_dishes", {"q": "masala dosa"})], "Options...")
    _, (search,), _ = await chat(client, "show me dosas")
    llm = script("ok")
    history = [{"role": "user", "content": "show me dosas"}, {"role": "assistant", "content": "Options..."}]
    await chat(client, "the second one", history)
    assert search["result"]["dishes"][1]["id"] in llm.seen[0][0]["content"]


async def test_reply_language_follows_the_user(user, script):
    client = await user()
    for message, history, expected in (
        ("order from Spice House 7", [], "English."), ("कुछ तीखा खिलाओ", [], "simple Hinglish"),
        ("2", [{"role": "user", "content": "kuch teekha khilao"}], "simple Hinglish"),
        ("something mild please", [{"role": "user", "content": "kuch teekha khilao"}], "English."),
    ):
        llm = script("ok", "ok")
        await chat(client, message, history)
        assert f"Reply language: {expected}" in llm.seen[0][0]["content"]
    script("नहीं मिला", "Not found")
    assert (await chat(client, "order from Spice House 7"))[0] == "Not found"


async def test_missing_cuisine_is_not_passed_off_as_another(user):
    async with mcp_session(await user()) as session:
        result = (await session.call_tool("search_dishes", {"cuisine": "Desserts", "restaurant_id": "R001"})).structuredContent
    assert result["match"] == "none" and "not Desserts" in result["note"]


async def test_opening_message_that_names_food_must_search(user, script):
    client = await user()
    for message, required in [("chinese food please", True), ("something nice", False)]:
        llm = script("ok")
        await chat(client, message)
        assert llm.required == [required]


def test_leaked_reasoning_and_odd_spaces_are_removed():
    assert _plain("draft\n</think>\n\nMasala\u202fDosa") == "Masala Dosa"


async def test_chat_still_works_when_every_model_is_rate_limited(user, script):
    client = await user(diet="veg", allergens=["peanut"])
    script(LLMUnavailable("limit"))
    text, results, usage = await chat(client, "paneer biryani please")
    assert usage["fallback"] and "unavailable" in text
    assert results[0]["name"] == "search_dishes" and results[0]["ok"]
