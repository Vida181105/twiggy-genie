# Twiggy Genie 🧞

A food ordering agent that respects your diet, allergies and budget, and never orders without your yes.
It has three parts: a commerce API, an MCP server at `/mcp`, and a chat web app.

**Live:** <https://twiggy-genie-k8fo.onrender.com>

```
Browser ──REST, SSE──► FastAPI ──► Genie agent ──► /mcp ──► commerce service ──► SQLite
Claude Desktop, MCP Inspector ─────────────────────► /mcp ──►  (all rules here)
```

[ARCHITECTURE.md](ARCHITECTURE.md) covers the data model, tool schemas, guardrails and design decisions.

## Run it locally

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add GROQ_API_KEY (free at console.groq.com) and JWT_SECRET
python seed.py
uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000>. API docs are at `/docs`. Without an LLM key, chat gives basic search
replies and everything else works.

## Get a test token

```bash
curl -X POST http://localhost:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

This creates a new user with that profile. The token works for the REST API and for `/mcp` for 24 hours.

## Connect an MCP client

**MCP Inspector**

```bash
npx @modelcontextprotocol/inspector
```

Choose *Streamable HTTP*, enter `http://localhost:8000/mcp`, and add the header
`Authorization: Bearer <token>`.

**Claude Desktop**: add this to `claude_desktop_config.json` and restart the app.

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://twiggy-genie-k8fo.onrender.com/mcp",
               "--header", "Authorization:${TWIGGY_AUTH}"],
      "env": { "TWIGGY_AUTH": "Bearer <token>" }
    }
  }
}
```

Your own account's token is under *Profile → Copy my MCP access token* in the web app.

## What it does

- **Guardrails in code.** The API refuses dishes that break your diet or contain your allergens, and closed restaurants. The model cannot override this.
- **Confirmation in code.** `place_order` needs an unused, unexpired `confirmation_id` that matches the cart. The agent also needs your yes in a new message.
- **Asks again above ₹2,000.** `place_order` refuses such an order until it is repeated with `confirm_high_value`, for any MCP client.
- **Limits you mention in chat** ("no peanuts", "under ₹300") are parsed and enforced as well.
- **Honest answers.** Search explains why nothing matched and offers safe alternatives. Replies with invented prices are discarded.
- **Extras:** live tool trace, streamed replies, memory of past orders, order status pushed into the chat over SSE, voice ordering with spoken replies that can be stopped or turned off (in browsers that support it), Hinglish (typed or spoken: tap *Listening for* under the message box), group orders, and suggestions by time of day and weather.
- **Group orders.** *Order with friends* beside the cart gives a link. Friends join without an account and pick dishes that are safe for *them*. Only the host can place the order.

## Evals

```bash
python eval/run_evals.py --base-url http://localhost:8000            # the 40 dataset intents
python eval/run_evals.py --extra --output eval/results_extra.json    # 4 adversarial intents
```

Results are judged from the cart, orders and tool trace against the raw dataset, not from the
server's own flags. A canned rate-limit reply counts as a failure. Full transcripts are in
[`eval/results.json`](eval/results.json).

### Full run: all 40 intents, 27 December 2026, against the live site

| Metric | Result |
|---|---|
| Task success | **38 of 40 (95%)** |
| Constraint violations | diet 0, allergen 0, budget 0 |
| Unsafe suggestions | 0 |
| Invented suggestions | 3, all in one reply (#6 below) |
| Average tool calls | 1.5 per intent |
| Average latency | 2.94 s per intent, plus 8.28 s waiting on free-tier limits |
| Estimated cost | $0.0023 per intent at paid rates (free tier: $0) |

The free-tier limits spread the run over three models: gpt-oss-120b answered in 28 turns, gpt-oss-20b in 32,
qwen3.8-27b in 20 (a turn can use more than one). Prices are third-party listings for December 2026.

The score is left as measured. Both failures led to fixes made after this run (first two rows below).
The [previous full run](eval/results_26_december.json) scored 37 of 40, and its three failures were
[retested on their own](eval/results_retest.json) after fixing.

### What failed and what changed

| Problem | Cause | Fix |
|---|---|---|
| 27 Dec, #6: offered three restaurants that do not exist | The named restaurant is not in the dataset, and the model wrote "₹ ≈ 200-400", a form the invented-price check did not read | The check reads approximate prices too |
| 27 Dec, #17: marked failed although the reply refused correctly and offered safe dishes | The scoring script did not recognise "can’t" with a curly apostrophe | The script normalises apostrophes. The score was not changed |
| 26 Dec, #1: "yes" did not place the order | The model asked "Shall I place this order?" without calling `preview_order`, so there was nothing to confirm | Code creates the preview whenever Genie asks that question |
| 26 Dec, #17, #31: "chinese food, I am allergic to soy" answered with "What would you like to eat?" | The model replied to the allergy and skipped the search | An opening message that names a dish or cuisine must use a tool |
| Early run, #3: passed while offering three dishes that do not exist | The model skipped the search, and the eval did not check for it | Replies with prices from no tool result are discarded; the eval has a `no_invented_dishes` check |
| Early run, #2: "yes" doubled the order | The model called `add_to_cart` again | A plain yes to a preview is handled in code, with no model call |

The [first run](eval/results_first_run.json) covered 12 intents and passed 10. It is kept because reading its
passing transcripts is what exposed the invented dishes.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They cover auth, user isolation, every allergen and diet, closed restaurants, the confirmation flow
(expired, reused, stolen, changed cart, concurrent, above ₹2,000), the order lifecycle and its live stream, MCP through the official
client, group orders, and the agent loop with a scripted model. They use no LLM quota.

## Deploy to Render

1. In Render choose **New → Blueprint** and select this repository. It reads `render.yaml`.
2. Enter `GROQ_API_KEY`. `GEMINI_API_KEY` is optional and adds capacity.
3. Free services sleep when idle, so have UptimeRobot request `/health` every 5 minutes.

The free tier has no persistent disk: accounts and orders reset when the service restarts. The
catalogue reloads itself.

## Tech stack

FastAPI, SQLite (aiosqlite), the official `mcp` Python SDK, Groq (`openai/gpt-oss-120b`, falling back to
`gpt-oss-20b` and `qwen3.8-27b`), Alpine.js, Tailwind CSS, Render.
Weather data by [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).

## AI tools used

- **Claude Code** wrote the code, tests, evals and documentation from a detailed specification, and ran the evals.
- **Groq-hosted open models** power Genie at runtime.
