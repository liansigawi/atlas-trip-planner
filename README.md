# Atlas — an autonomous trip-planning agent

Atlas turns a sentence like *"5 days in Rome, a couple, mid-range, we love food"* into a
costed, day-by-day itinerary with real map links — then keeps talking, so *"make day 2
lighter"* edits the plan you already have instead of starting over.

**Live:** the Vercel URL in the submission · **UI:** the site root · **API:** `/api/*`

---

## What it does

A traveller describes a trip in their own words. The agent works out what is still missing,
asks for it in one message, reads the trip back for confirmation, then researches and writes
an itinerary: times, durations, per-person costs, a map link for every place, and a short
list of things worth knowing before going.

Once a plan exists, the conversation continues. *"Swap the Tuesday afternoon for something
indoors"* rebuilds that day only. *"No lunch before 13:00"* applies to every day of the trip
and leaves alone whatever already complies. *"What does day 3 cost?"* answers from the plan
without touching it.

Two ideas shape the whole design:

**Only pay for the work the turn actually needs.** A single intake call reads the entire
dialogue and decides which of six paths the turn takes. A clarifying question costs one LLM
call; a full plan costs around eight. Nothing plans until the traveller has confirmed what is
being planned.

**Never present a guess as a fact.** Anything checkable is checked in code rather than left
to a model's judgement — arithmetic, budgets, opening hours on the day's actual date, travel
times, whether a map result really is the place the plan names. Anything that cannot be
verified is either labelled or left out. The agent will say hours are unconfirmed rather
than assert opening times it never looked up.

---

## How it works

One **Conversational Intake** call classifies every turn and routes it:

| Branch | When | Cost |
|---|---|---|
| **A · clarify** | required details missing | 1 call |
| **B · confirm** | complete but unconfirmed | 1 call |
| **C · plan** | confirmed — full pipeline | ~8 calls |
| **D · answer** | a question about the plan | 2 calls |
| **E · revise** | edit an existing plan | 2 calls |
| **F · resume** | "continue" — clear defects the critic left open | 1-4 calls |

Required: destination, days, group, budget. Everything else — interests, dates, arrival and
departure points, walking tolerance, dietary needs — is captured when mentioned and never
demanded. Each place or experience the traveller asks for is listed at intake, shown back in
the confirmation, and passed to the planner and the critic in the traveller's own words.

On the planning branch:

**ReAct Planner** — a Thought → Action → Observation loop over the travel tools. It looks
things up only where the answer changes the plan, bounded by both a step count and a clock.

**Dates and times** (`agent/dates.py`) — when the traveller gives dates, every day gets its
calendar date, so weekly closing days and holiday or seasonal hours are judged against the
actual day. "2:00 p.m." is read as 14:00, and sunset comes from the destination's own time
zone. A morning arrival gets a luggage drop rather than an early check-in. The last day is
laid out backward from the flight in code: at the airport 3 hours before an international
departure, never less than 2 h 30 min. A flight home of unstated type is planned as
international, and the confirmation says so.

**Place checks** — after the draft, every main stop the planner did not look up is looked up
on the map around its day's town. A map result counts only when it is the place that was
asked for, in that town (`agent/places.py`): Geoapify answers every query with something,
and a closed market once came back as a pub in New Zealand. A stop no lookup confirms is
checked against web sources and what the map lists at its address, with one retry under its
local name. One that a reliable source says has closed or changed use is removed — the
critic reads the sources, and code checks its quote against them before anything is taken
out. The rest are marked unconfirmed.

**Deterministic audit** (`agent/audit.py`) — no model, no network. Checks the draft for
every requested day appearing exactly once, overlapping items, days ending after midnight,
activities scheduled outside opening hours the run actually retrieved, a first day starting
before the traveller arrives, a last day that misses the departure, and anything the
traveller asked for that nothing is scheduled for. These are reports, and the critic
decides. Only what has one right answer is settled in code before the critic sees the plan:
a stop on a day it is closed moves to a day it is open where the known hours allow, the last
day is fitted to the flight, and a stop repeated on a second day is replaced in its own slot. One place under two
names, such as Basilica Square and Szent István Square, counts as a repeat; a restaurant
stays on both days only if the traveller asked to return.

Costs are checked the same way but reported separately, because they are judgements rather
than arithmetic. Live local prices are fetched once per run and given to the planner, and a
meal costed at nothing with no note explaining it is the shape of a planner that ignored
them — but it is also the shape of a breakfast the hotel includes, so the critic is asked
rather than told. An earlier version imposed per-person price floors here; it overwrote
costs that had been researched correctly, and was removed.

**Reflection Layer** — a critic model that receives those computed defects as established
fact and adds its own judgement: is this day too packed, does it match the stated interests,
what should the traveller know before going. Handing it the arithmetic means it spends its
attention on the things only judgement can settle.

**Rendering** — the itinerary the traveller sees is rendered in code from the saved plan, so
what is shown is exactly what is stored: a gap is never presented as free time, and a day an
edit did not touch reads word for word as before. Every URL is built in code from place
names and the day's own town, so no link can be invented. Travel tips are saved with the
plan and survive edits; only tips about changed activities are checked again. A model used
to write this text; `ITINERARY_RENDERER=llm` brings it back, for comparison only.

If the critic finds defects it cannot resolve, the plan is still delivered — with the
unresolved issues stated at the top. A flawed itinerary you can see the flaws in is more
useful than none. Those issues are recorded on the plan itself rather than only announced,
so "continue" on the next turn re-enters the fix cycle instead of describing the plan back.
What code can settle, such as a repeated stop, is settled first; when nothing else is
outstanding, the plan is not rewritten. Stops a fix adds get the same map and opening-hours
checks as the first run.

On the editing branch, the **Plan Editor** patches the stored plan rather than replanning,
so days the edit does not touch survive untouched. An edit that applies to the whole trip —
*"lunch no earlier than 13:00"*, *"Christmas markets after sunset"* — also returns timing
rules (earliest time, latest time, after sunset) that code checks on every day. Activities
that already comply stay where they are, and two cutoffs in one edit each stay with their
own activity. Anything that still breaks a rule is named, and "continue" fixes it.

### Tools

| Tool | Data |
|---|---|
| `weather_tool` | Real — Open-Meteo, no key |
| `maps_tool` | Real — Geoapify: address, coordinates, OpenStreetMap opening hours |
| `search_tool`, `reviews_tool` | Real — Tavily: summarised web text with sources |
| `flight_search_tool`, `booking_tool` | Fictive, labelled as such |
| `booking_confirm_tool`, `flight_book_tool` | Tier 2 — gated, never fire autonomously |

Code also calls Geoapify outside the planner's tools: its Route Matrix for walking times
between a day's stops, and its Places search for what the map lists at the address of a stop
no lookup confirmed.

Where a lookup returns nothing, the agent says so. `maps_tool` returns `open_hours: null`
when OpenStreetMap has no hours recorded, and that is treated as *unknown*, never as closed.
Hours with date ranges are read as such, so a winter closure is caught. `reviews_tool`
returns quoted text with source links and no star rating, because a manufactured number
reads as verified in a way a quotation does not.

Anything that cannot be sourced is deliberately vague rather than confidently wrong: meals
name a neighbourhood ("dinner in Monti — Roman trattorias, options around Via dei Serpenti")
rather than a specific restaurant that may have closed since the model last heard of it.

---

## API

`GET /api/team_info` · `GET /api/agent_info` · `GET /api/model_architecture` (PNG) ·
`POST /api/execute`

### `POST /api/execute`

```json
{ "prompt": "5 days in Rome, a couple, mid-range, we love culture and food" }
```

```json
{ "status": "ok", "error": null, "response": "…markdown itinerary…", "steps": [ … ] }
```

`steps` lists every LLM call in order, each with the module name — matching the architecture
diagram — plus its prompt and response.

**The backend is stateless, so the conversation lives in `prompt`.** Send the running
transcript as `User:` / `Agent:` lines. To confirm a trip, include the turn where the agent
asked, then the reply:

```json
{ "prompt": "User: 5 days in Rome, a couple, mid-range, we love food\nAgent: **Here's your trip so far** … Does this look right? Reply yes…\nUser: yes" }
```

Editing or asking about an existing plan works the same way — but the plan itself is large,
so it is passed by reference instead:

```json
{
  "prompt": "User: 5 days in Rome…\nAgent: [delivered an itinerary]\nUser: make day 2 lighter",
  "conversation_id": "8f14e45f-ceea-467a-9f8b-2c1d3e4a5b6c"
}
```

`conversation_id` retrieves the stored profile and plan so a revision patches the existing
itinerary rather than replanning the trip. It is a v4 UUID the client mints and keeps, and
knowing it is what grants access to that conversation — there is no second identifier,
because a login is exactly what the brief rules out. It is optional: a request carrying only
`prompt` works, it simply plans afresh each time.

Errors return the same envelope with `"status": "error"`, a human-readable `error`, and the
steps completed before the failure.

`GET /api/agent_info` carries worked examples recorded from real runs — prompt, full
response, and the step trace for each.

---

## Running locally

Python 3.12. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows: copy .env.example .env
```

Then fill in `.env`:

- **`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`** (required) — any OpenAI-compatible
  chat-completions endpoint. For Azure OpenAI the base URL is
  `https://<resource>.openai.azure.com/openai/v1`, with no `api-version` and no
  `/deployments/` path, and `LLM_MODEL` is the deployment name. Set `LLM_REASONING` to
  `true` or `false` when that name does not say whether it is a reasoning model (gpt-5*,
  o-series). The older `LLMOD_*` names are still read.
- **`GEOAPIFY_API_KEY`, `TAVILY_API_KEY`** (optional) — without them each tool returns
  sample data labelled fictive, and the itinerary says so.
- **`SUPABASE_URL`, `SUPABASE_SERVICE_KEY`** (optional) — needed to edit an itinerary on a
  later message; without them every follow-up plans the trip afresh. Run `db/schema.sql`
  once in the Supabase SQL Editor. The newer `sb_secret_…` keys and the legacy
  `service_role` key both work. The key bypasses row-level security, so keep it server-side.

```bash
python scripts/dev_server.py           # the page and /api/* on http://127.0.0.1:3000
pytest                                 # runs without any keys
```

`scripts/dev_server.py` serves `index.html` and runs the `api/*.py` handlers unmodified, as
Vercel does, but without Vercel's 300-second cap. On Windows, also run `pip install tzdata`:
Python has no time-zone database there without it, and rules such as "after sunset" go
unchecked. The browser suite needs Playwright (`pip install playwright`, then
`playwright install chromium`); without it, those 16 tests are skipped.

---

## Built with

Python 3.12 on Vercel serverless · any OpenAI-compatible chat endpoint (LLMod.ai, Azure
OpenAI) · Supabase for conversation state · Open-Meteo, Geoapify and Tavily for live data ·
a plain HTML/JS front end with no build step.

`agent/` holds the pipeline: `agent.py` (routing and modules), `audit.py` (deterministic
checks), `places.py` (does a map result match the place asked for), `dates.py` (trip dates,
clock times, sunset), `schemas.py` (validation and coercion), `tools.py`, `llm.py`,
`store.py`, `usage.py`. `api/` holds the four endpoints, and `scripts/dev_server.py` runs
them locally. `tests/` holds 523 tests, including a browser suite for the UI and fixtures
recorded from real runs.

### Notes on the constraints

Vercel caps a serverless request at 300 seconds, and it enforces that by killing the
process — which no error path here can catch, so the only defence is finishing early. Work
stops at 230s and no model call may begin after 250s, leaving the rest for the cold start,
both database round trips and the response. The arithmetic behind those two numbers is
written out beside them in `agent/agent.py` and pinned by a test. If time runs short the
agent degrades to a deterministic renderer rather than failing.

Every run counts its LLM calls and stops at a hard per-run ceiling, which is what prevents a
runaway loop. Tokens are counted from what the provider reports and broken down per module.
Prompts carry a compacted profile rather than the raw conversation, and the plan is passed by
reference on revision turns, so the context stays small.

Tier-2 tools — anything that would spend money — are gated in code and cannot be triggered by
the model, whatever a prompt asks for. Outbound HTTP is restricted to an allow-list of hosts.

