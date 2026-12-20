"""Agent orchestrator with multi-turn Conversational Intake and a plan revision path.

One intake call reads the conversation and routes to one of five branches:
  A) required info still missing  -> ask ONE clarifying question, stop.        1 call
  B) complete but unconfirmed     -> show the typed profile, ask to confirm.   1 call
  C) confirmed, no plan yet       -> ReAct Planner (<-> Reflection) -> render. ~8 calls
  D) plan exists, user asks a
     question about it            -> Itinerary Q&A, no re-planning.            2 calls
  E) plan exists, user wants a
     change                       -> Plan Editor -> render.                    2 calls

Branches D and E are the point of the revision path. "Make day 2 lighter" used to re-run
the whole planner; it now patches the stored plan, which is roughly a 3x reduction on the
most common follow-up. A change to any REQUIRED profile field is deliberately NOT an edit
— it re-enters the confirm/plan flow, because a new destination means a new trip.

State lives in Supabase, keyed by conversation_id, so the itinerary never has to be
replayed through the prompt to be revisable. Without Supabase configured the agent still
works exactly as before: the caller simply passes no prior state and every turn plans
fresh. Persistence is an enhancement, never a dependency.

The itinerary the traveller sees is rendered in code from the saved plan, so what is shown
is exactly what is stored: names, times, durations, costs, notes and map links come from
the plan, and a day an edit did not touch renders word for word as it did before. The
plan's open issues are shown with it on every turn that displays it. A model used to write
this text from the plan; it reworded untouched days on every turn and filled gaps the plan
did not have. ITINERARY_RENDERER=llm brings it back, for comparison only.

After the planner's draft, code checks two things it cannot be trusted to have done. Every
requested day must appear exactly once; a plan still missing one is labelled partial. And
every main stop the planner did not look up is looked up on the map around its day's town.
A stop no lookup confirms is marked as unconfirmed; one a reliable web source says has
closed or changed use is removed — the reviewer reads the sources, and code checks its
quote against them before anything is taken out.

Every LLM call is logged as a step {module, prompt, response} with module names matching
the architecture diagram (Conversational Intake, ReAct Planner, Plan Editor, Reflection
Layer, Itinerary Q&A, and Output Formatter when ITINERARY_RENDERER=llm). Steps contain ONLY
real LLM calls — the deterministic validation layer in schemas.py and the code renderer are
not model calls and are not traced as one.
"""
import datetime
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, wait

from .llm import (chat, is_timeout, parse_json, set_wall as llm_set_wall,
                  wall_exceeded, ConfigError)
from .tools import (run_tool, route_matrix, ToolError, TOOL_CATALOG, geocode_place,
                    places_at, venue_status_sources)
from . import audit, dates, places, schemas, obs, usage
from .usage import CallLimitExceeded

# The planner is bounded by both a step count and a clock, whichever binds first.
# Research past ~8 steps mostly re-checks known facts, while a run that spends its whole
# budget researching delivers an unfinished itinerary.
# Research turns before a forced finalize. Back to 5: eight lookups spent the whole budget
# on research, leaving the finalize, review and fix to run against a wall that was nearly
# gone. Beyond about five the planner mostly re-checks things it already knows.
MAX_PLANNER_STEPS = int(os.environ.get("MAX_PLANNER_STEPS", "6"))
# Tool turns allowed when correcting a draft. Small on purpose: the plan and the defects are
# already in the prompt, so a fix looks up a fact at most.
MAX_FIX_STEPS = int(os.environ.get("MAX_FIX_STEPS", "3"))
# Ceiling on network time across one planner run. Tools make real HTTP calls, which share
# the run's budget with the model calls. Past this, tools are refused with a note telling
# the planner to work from what it has, rather than running the clock out.
MAX_TOOL_SECONDS = int(os.environ.get("MAX_TOOL_SECONDS", "35"))

# Consecutive failed lookups before the planner is told to stop researching. Each retry
# costs a full LLM turn, so a tool that will not answer can eat a run on its own.
MAX_TOOL_FAILURES = int(os.environ.get("MAX_TOOL_FAILURES", "2"))

# Two passes: the critic reviews, the planner fixes what it found, and the fixed draft is
# checked again. One pass meant defects were reported to the traveller but never repaired.
MAX_REFLECT_CYCLES = int(os.environ.get("MAX_REFLECT_CYCLES", "2"))
MAX_OBS_CHARS = 1200      # trim tool observations fed back to the model to keep context small

# Time held back from the research loop for the forced finalize that writes the itinerary.
# Only one model call has to fit inside it, so it is sized to a slow turn rather than to the
# whole tail of the run; the reflection cycles after it have their own deadline checks.
# 100, not 60. The reserve has to cover the FORCED FINALIZE, and that call is the one that
# turns the whole run into an itinerary. At 60 it started with ~80s of wall left, and a
# reasoning model writing a costed multi-day plan does not reliably finish in that — the
# call timed out and the run aborted to a salvaged skeleton with every lookup already paid
# for. Sized against llm._TIMEOUT_S (110) so the finalize gets close to a full call.
#
# This only bites runs that are ALREADY slow: a planner that finishes researching early
# still uses every step it wants. Nothing is capped, the clock just stops research sooner
# when research is what is running the clock out.
PLAN_WRITE_RESERVE_SECONDS = int(os.environ.get("PLAN_WRITE_RESERVE_SECONDS", "100"))

# When less than this is left, say so in the observation. The reserve above still stops
# research on its own, but being cut off mid-research and choosing to stop are different
# plans: the first hands the forced finalize a half-finished picture, the second lets the
# planner spend its last turn writing the itinerary it already has the facts for. Costs
# about twenty tokens, and only on the runs that are actually short of time.
RESEARCH_LOW_WATER_SECONDS = int(os.environ.get("RESEARCH_LOW_WATER_SECONDS", "140"))

# Wall-clock budget for one turn. Vercel terminates the function at vercel.json's
# maxDuration (300s) — a termination no code here can catch, because the interpreter is
# killed rather than raised in, so the traveller gets a 504 instead of the degraded reply
# every other failure path produces. Finishing early is the only defence.
#
# MAX_RUN_SECONDS is the work budget: no new stage begins after it. HARD_WALL_SECONDS is
# the absolute stop for LLM calls, and llm.set_wall() truncates each call to the time left.
# The two are separate because a stage checks the deadline before it starts and the call it
# then makes can run for up to llm._TIMEOUT_S; the wall is what actually bounds that.
#
MAX_RUN_SECONDS = int(os.environ.get("MAX_RUN_SECONDS", "230"))
HARD_WALL_SECONDS = int(os.environ.get("HARD_WALL_SECONDS", "250"))

# "code" (default): the itinerary text is rendered from the saved plan. "llm": the Output
# Formatter model writes it, as it used to — kept for comparison, not recommended: it
# rewords days nobody changed and can show items the plan does not contain.
ITINERARY_RENDERER = (os.environ.get("ITINERARY_RENDERER") or "code").strip().lower()


def _trace(steps, module, prompt, response):
    """Append one step in the required schema: {module, prompt, response}."""
    steps.append({"module": module, "prompt": prompt, "response": response})


def _expired(deadline, reserve=0):
    """Hard time gate: once this is True, no further LLM call may start.

    Checked immediately before every call in the pipeline, so a run degrades to whatever
    it has already built rather than being killed mid-flight by the platform.

    `reserve` brings the gate forward by that many seconds, for a caller that must keep
    time back for work it still has to do after it stops.
    """
    return deadline is not None and time.monotonic() >= deadline - reserve


def _in_region(city_coords, result):
    """True unless the result has coordinates that put it far from the destination.

    Unknown coordinates pass: this rejects places we can prove are elsewhere, and refusing
    everything we cannot check would empty the salvage list on the runs that need it most.
    """
    if not city_coords:
        return True
    try:
        lat, lon = float(result["lat"]), float(result["lon"])
    except (KeyError, TypeError, ValueError):
        return True
    return audit.km_between(float(city_coords["lat"]), float(city_coords["lon"]),
                            lat, lon) <= MAX_VENUE_KM


def _abort_plan(prof, steps, run_id, reason="the run deadline was reached", venues=None):
    """Return a valid plan without spending an LLM call, for when time has run out.

    Where the run already found real places, they are laid out across the days rather than
    thrown away: a page of "Explore <city> (self-guided)" discards everything the turn
    learned and helps nobody. Only when nothing was found does it fall back to the skeleton.
    """
    plan = audit.salvage_plan(prof, venues) or schemas.minimal_plan(prof)
    plan["timed_out"] = True
    _trace(steps, "ReAct Planner", {"thought": reason, "action": "abort"},
           {"draft_plan": plan})
    obs.log("planned", run_id=run_id, forced=True, timed_out=True,
            degraded=True, reason=reason, cost_eur=plan.get("total_cost_eur"))
    return plan


def _chat_json(messages, temperature, max_tokens, repairs=1, salvage=None):
    """One JSON LLM turn with a bounded repair loop. Returns a parsed value or None.

    If the model returns non-JSON, ask once more for a JSON-only reply before giving up.
    The repair is not logged as a separate step, so the trace stays at one step per
    logical turn, and the retry count is small so a misbehaving model can't run up cost.
    `salvage(raw)` first gets what it can from a reply cut off at `max_tokens`: asked again,
    the model writes the same reply and is cut off at the same place.
    """
    raw = chat(messages, json_mode=True, temperature=temperature, max_tokens=max_tokens)
    obj = parse_json(raw)
    if obj is None and salvage is not None:
        obj = salvage(raw)
        if obj is not None:
            return obj
    attempts = 0
    while obj is None and attempts < repairs and not wall_exceeded():
        # A repair is a second call, and one begun past the wall still gets the minimum
        # per-call timeout — so retrying there buys a chance of valid JSON at the cost of
        # overshooting the budget the platform kills the function for exceeding. The
        # caller already degrades on a None, which is the cheaper failure.
        attempts += 1
        repair_msgs = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": "Your previous reply was not valid JSON. "
                                        "Reply with ONLY one JSON object — no prose, no code fences."},
        ]
        raw = chat(repair_msgs, json_mode=True, temperature=0.0, max_tokens=max_tokens)
        obj = parse_json(raw)
    return obj


# ---------- Module: Conversational Intake ----------
INTENTS = ("revise", "replace", "question")


def _profile(conversation, has_plan=False):
    """One LLM call over the conversation. Extracts the typed profile, flags which required
    fields are still missing, detects confirmation, and — only when an itinerary already
    exists — classifies what the user wants done with it. Returns a decision dict; the
    branching happens in _run_turn().

    The intent block is appended only when it can matter, so an ordinary intake turn keeps
    the smallest prompt it can (project brief: minimize prompt/context size).
    """
    usage.set_module("Conversational Intake")
    sys = (
        "You are the Conversational Intake for a trip planner. You receive the FULL conversation "
        "so far as a transcript ('User:' lines are the traveller; 'Agent:' lines are your own "
        "earlier replies). Extract a typed trip profile from everything the user has said.\n"
        'Return ONLY JSON: {"profile":{...}, "confirmed":bool, "question":string' +
        (', "intent":string}' if has_plan else "}") + ".\n"
        "profile keys: days (int), destination (string), "
        "style (string: what the traveller ENJOYS — food, culture, nature, art, nightlife "
        "— NOT their pace or tempo), group (string), "
        'budget ("low"|"mid-range"|"luxury"), budget_amount_eur (int: a stated amount converted '
        'to EUR, 0 if none), budget_basis ("total"|"per person"), '
        'and optionally when (string: travel dates or '
        "season), "
        "start_point (string: where the trip physically begins — a named hotel, station or "
        "address, if the user gave one), end_point (string: where it must end — often an "
        "airport or station), start_time (string: date and clock time the trip begins), "
        "end_time (string: date and clock time it must end), "
        'end_flight ("international"|"domestic": the flight home\'s type, only when the '
        "traveller says it or it is certain, e.g. flying home to another country; else "
        "omit), lodging (string: the hotel name "
        "if named), details (string[]: any other concrete thing the traveller stated that no "
        "other field captures — a rental car, someone joining midway, no early mornings, an "
        "occasion being celebrated, a fixed appointment), dietary (string[]), "
        'walking ("light"|"moderate"|"high"|"unlimited" walking tolerance), '
        "accessibility (bool), priorities (string[]: EVERY place or experience the traveller "
        "asks for, one entry each, in their own words), avoid (string[]).\n"
        "RULES:\n"
        "- For any REQUIRED field the user has NOT stated or clearly implied "
        "(days, destination, group, budget), set it to null. NEVER invent required fields.\n"
        "- Record group EXACTLY as the traveller phrased it (\"2 friends\" stays \"2 friends\"). "
        "Never add the traveller to the count, never restate it as a headcount, never append "
        "a parenthetical total. If the phrasing is ambiguous, leave it ambiguous.\n"
        "- An AMOUNT is a budget. \"2000 euro\", \"$1500\", \"about 800\" all count: set "
        "budget_amount_eur to the number (converting to EUR if needed), set budget_basis to "
        '"total" if it covers the whole party or "per person" if it is each, and ALSO pick the '
        "closest tier for budget. Never re-ask for a tier when an amount was given.\n"
        "- If the traveller describes how much walking they want (\"a lot of walking\", \"we "
        "walk everywhere\", \"easy days\", \"minimal walking\"), that is the walking field: map "
        'it to "light", "moderate", "high" or "unlimited". Do not drop it and do not confuse '
        "it with style.\n"
        "- style is OPTIONAL. Never ask for it and never treat its absence as incomplete: a "
        "profile with days, destination, group and budget IS complete. Capture style only if "
        "the user mentions interests.\n"
        '- If the user names interests anywhere ("love food and culture"), that IS style. '
        "Set style from them and never ask about pace.\n"
        "- style is only the gist. Whatever they say they want to see, do, visit, eat or spend "
        "time on ALSO goes in priorities, each as they put it: \"we'd love to see the northern "
        "lights, soak in hot springs and eat well\" gives style=\"nature, food\" AND "
        "priorities=[\"see the northern lights\", \"soak in hot springs\", \"eat well\"]. "
        "Never reduce such a request to a style word alone, and do not repeat it in details.\n"
        "- Do not ask about optional fields; only capture them if the user mentions them. But DO "
        "capture every concrete detail the user gives. \"from 17/8 15:00 in Prague Bank Hotel to "
        "20/8 18:30 flight from Prague\" means start_time=\"17/8 15:00\", start_point=\"Prague Bank "
        "Hotel\", lodging=\"Prague Bank Hotel\", end_time=\"20/8 18:30\", end_point=\"Václav Havel "
        "Airport Prague\". Never discard a stated place or time.\n"
        "- start_point and end_point must be PLACES you could search on a map — an airport, "
        "station, hotel or address. \"18:30 flight from Prague\" means the airport, so write "
        "\"Václav Havel Airport Prague\", not \"Prague (flight)\" or \"flight from Prague\".\n"
        "- Anything concrete the traveller states that no typed field fits goes into details "
        "as its own short string, kept across turns. Nothing they took the trouble to tell you "
        "should be dropped merely because the schema has no column for it.\n"
        "- confirmed = true ONLY IF an earlier 'Agent:' turn already summarised the trip "
        "and asked the user to confirm, AND the user's LATEST message clearly agrees to proceed "
        "(e.g. 'yes', 'yep', 'looks good', 'correct', 'go ahead'). A summary that notes some "
        "optional detail is unset still counts as asking to confirm. Otherwise false.\n"
        "- question: if any required field is null, ask ONE friendly message that requests ALL the "
        'missing required fields together (not one at a time). If nothing is missing, set it to "". '
        "Format it to be read at a glance, not as one dense paragraph: a short lead-in line, then "
        "each thing you need on its own line starting with '- '. Put any examples in brackets on "
        "that same line. Never run two questions together in one sentence."
    )
    if has_plan:
        sys += (
            "\nAn itinerary has ALREADY been delivered in this conversation. Classify the user's "
            "LATEST message as intent:\n"
            '- "question": they are asking about the existing itinerary and want nothing changed '
            "(e.g. 'what does day 3 cost?', 'how far is that from the hotel?').\n"
            '- "revise": they want a change to the existing itinerary — a specific day, activity, '
            "pace, or spend (e.g. 'make day 2 lighter', 'swap the museum for a market').\n"
            '- "replace": they want a DIFFERENT trip — another destination, a different number of '
            "days, a different group or budget tier. Any change to a required field is a replace.\n"
            "A question is a question about the itinerary, never a statement about the trip. "
            "Asking 'which day is busiest?' or 'how much is day 3?' adds NOTHING to the "
            "profile — not to details, priorities, when or style — and changes no field. "
            "Carry every field through from what the traveller actually said earlier, in the "
            "same words: re-stating a value you already extracted in different wording reads "
            "downstream as a change of plan and discards the itinerary."
        )
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": conversation}]
    obj = schemas.as_obj(_chat_json(msgs, temperature=0.2, max_tokens=700))
    profile = _departure_assumption(_days_from_dates(schemas.as_obj(obj.get("profile"))))
    q = obj.get("question")
    intent = schemas._as_str(obj.get("intent")).strip().lower()
    missing = schemas.missing_required(profile)
    confirmed = bool(obj.get("confirmed"))
    # Deterministic backstop. The model can return confirmed=false after a plain "yes" if it
    # judges the profile incomplete over an unset optional field, leaving the traveller
    # re-confirming with no way forward. An unambiguous yes, after we asked and with nothing
    # required missing, is a confirmation whatever the model says.
    if not confirmed and not missing and _asked_to_confirm(conversation) \
            and _is_affirmative(_latest_user_message(conversation)):
        confirmed = True
    return {
        "profile": profile,
        "missing": missing,
        "confirmed": confirmed,
        "question": q if isinstance(q, str) else "",
        # Unrecognised or absent intent falls back to "revise": editing the existing plan is
        # the cheap, reversible option, where guessing "replace" would silently discard it.
        "intent": intent if intent in INTENTS else "revise",
    }


def _days_from_dates(profile):
    """The profile with `days` counted from the stated dates, when they pin the trip down.

    Observed: "we land December 17 and fly home December 23" was recorded as 6 days — the
    model subtracted the dates — so the itinerary had six days for a seven-day trip, and the
    day-count check, comparing against that 6, passed it. When both ends are dated, the
    calendar decides, arrival and departure days included, and the confirmation card says
    so. A traveller who gave dates but no number of days is not asked for one.
    """
    n = dates.span_days(profile)
    if not n or not schemas.DAYS_MIN <= n <= schemas.DAYS_MAX \
            or schemas._as_int(profile.get("days"), 0) == n:
        return profile
    first, last = dates.trip_span(profile)
    note = (f"{dates.short(first)} to {dates.short(last)} is {n} days, counting the arrival "
            "and departure days.")
    earlier = [a for a in schemas._as_list(profile.get("assumptions")) if a != note]
    return {**profile, "days": n, "assumptions": earlier + [note]}


_ASSUMED_FLIGHT = "Your flight home is taken to be international"


def _departure_assumption(profile):
    """The profile with an assumption note when the flight home's type was not given.

    Such a flight is planned as international — reach the airport 3 hours before departure,
    never less than 2 h 30 min (audit.departure_rule) — and the confirmation card says so,
    so the traveller can say it is domestic. The note is recomputed every turn: once they
    say which it is, it goes.
    """
    if profile.get("end_flight"):
        profile = {**profile, "end_flight": schemas._as_flight(profile["end_flight"])}
    earlier = [a for a in schemas._as_list(profile.get("assumptions"))
               if not str(a).startswith(_ASSUMED_FLIGHT)]
    target, minimum, _, assumed = audit.departure_rule(profile)
    if not assumed:
        return {**profile, "assumptions": earlier} if "assumptions" in profile else profile
    departs = audit._clock_in(profile.get("end_time"))
    when = (f"by {audit._hhmm(departs - target)}, {audit.span_text(target)} before the "
            f"{audit._hhmm(departs)} departure" if departs is not None
            else f"{audit.span_text(target)} before departure")
    note = (f"{_ASSUMED_FLIGHT}, so the plan reaches {profile.get('end_point')} {when} "
            f"(never less than {audit.span_text(minimum)}). Tell me if it is domestic.")
    return {**profile, "assumptions": earlier + [note]}


# Short, unambiguous agreements only. Anything longer or hedged ("yes but make it cheaper")
# is left to the model, which can tell agreement from an agreement-plus-edit.
_AFFIRMATIVES = {
    "y", "yes", "yes.", "yes!", "yep", "yup", "yeah", "ya", "sure", "ok", "okay", "k",
    "correct", "confirm", "confirmed", "looks good", "sounds good", "looks right",
    "go ahead", "go", "proceed", "start", "start planning", "plan it", "do it",
    "perfect", "great", "exactly", "that's right", "thats right", "לך על זה", "כן",
}


def _latest_user_message(conversation):
    """The text of the last 'User:' line in the transcript, or ''."""
    for line in reversed((conversation or "").splitlines()):
        if line.startswith("User:"):
            return line[len("User:"):].strip()
    return ""


_DELIVERED = "Agent: [delivered an itinerary"
_MAX_REQUEST_CHARS = 2000


def _traveller_words(conversation):
    """What the traveller wrote about the trip being planned, as they wrote it.

    Their messages since the last itinerary (an earlier one may be another trip), every line
    of each — a message's second paragraph carries no "User:" of its own, and that is where
    the Christmas markets were. Bare agreements and "continue" say nothing about the trip.
    """
    text = (conversation or "").split(_DELIVERED)[-1]
    said = []
    for speaker, words in re.findall(r"^(User|Agent):[ \t]*(.*?)(?=^(?:User|Agent):|\Z)", text,
                                     flags=re.MULTILINE | re.DOTALL):
        words = words.strip()
        if speaker == "User" and words and not _is_affirmative(words) \
                and words.lower().strip(".!?, ") not in _RESUME | _RECHECK:
            said.append(words)
    return "\n".join(said)[:_MAX_REQUEST_CHARS]


def _with_words(prof, conversation):
    """`prof` with everything the traveller wrote in `conversation` as its request, for the
    checks only (it is not saved): an edit asking to have lunch at the Great Market Hall
    again is a return they asked for (_asked_to_return)."""
    said = [prof.get("request") or ""]
    for speaker, words in re.findall(r"^(User|Agent):[ \t]*(.*?)(?=^(?:User|Agent):|\Z)",
                                     conversation or "", flags=re.MULTILINE | re.DOTALL):
        words = words.strip()
        if speaker == "User" and words and not _is_affirmative(words) \
                and words.lower().strip(".!?, ") not in _RESUME | _RECHECK \
                and words not in said[0]:
            said.append(words)
    return {**prof, "request": "\n".join(x for x in said if x)[:2 * _MAX_REQUEST_CHARS]}


def _is_affirmative(text):
    t = (text or "").strip().lower().strip(".!, ")
    return t in _AFFIRMATIVES


def _awaiting_confirmation(conversation):
    """True when the LAST thing the agent said was the confirmation question.

    `_asked_to_confirm` scans the whole transcript, so once a trip has ever been confirmed it
    stays true forever. This is the narrower question — is the traveller answering that
    prompt right now — and it is what decides whether intake still owns the turn.

    Matched against the last Agent block rather than the last line, because the confirmation
    is a multi-line card and the question sits at the bottom of it.
    """
    text = conversation or ""
    i = text.rfind("Agent:")
    if i < 0:
        return False
    block = text[i:]
    end = block.find("\nUser:")
    if end >= 0:
        block = block[:end]
    return CONFIRM_MARKER.lower() in block.lower()


def _asked_to_confirm(conversation):
    """True if we already showed a trip summary and asked the user to confirm it."""
    return CONFIRM_MARKER.lower() in (conversation or "").lower()


# Short, unambiguous "carry on" phrasings, split by what the traveller is asking for.
# `_RESUME` means keep working on the trip we have; `_RECHECK` means look at it again and
# deal with what is outstanding. Neither names a destination, a length, a group or a
# budget, which is what makes them safe to route deterministically: a message with no trip
# information in it cannot be a request for a different trip.
_RESUME = {
    "continue", "continue please", "please continue", "continue planning", "carry on",
    "carry on then", "carry on please", "keep going", "keep planning", "go on", "resume",
    "pick up where you left off", "finish it", "finish the plan", "המשך", "תמשיך",
}
_RECHECK = {
    "validate", "validate it", "validate the plan", "check it", "check it again",
    "check the plan", "recheck", "re-check", "verify", "verify it", "fix it", "fix them",
    "fix the issues", "fix the problems", "בדוק", "תתקן",
}


NOTHING_OUTSTANDING = ("**Nothing is outstanding — here is your itinerary, unchanged.** Tell me "
                       "what you would like different, if anything.")


def _resume_phrase(conversation):
    """Classify the latest message as "resume", "recheck", or "" for anything else.

    Exact match on short phrase sets, the same discipline `_is_affirmative` follows:
    "continue" is unambiguous, while "continue but drop the museum" carries an instruction
    and belongs to the model. Falls back to the whole text so a caller passing a bare
    message rather than a transcript is handled too; a real transcript can never equal one
    of these phrases, so the fallback cannot misfire.
    """
    text = (_latest_user_message(conversation) or conversation or "")
    text = text.strip().lower().strip(".!?, ")
    if text in _RESUME or _misspelt(text, "continue"):
        return "resume"
    return "recheck" if text in _RECHECK else ""


def _misspelt(word, target):
    """One word within two typing slips of `target` ("contniue", "continur", "coninue"): a
    misspelt "continue" carries no instruction, and sent to intake it reached the editor,
    which re-applied the previous request to one day."""
    if not word.isalpha() or len(word) < len(target) - 2 or word == target:
        return False
    a, b = word, target
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(rows[-1][j] + 1, row[j - 1] + 1,
                         rows[-1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], rows[-2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1] <= 2


# Fields whose change means a genuinely different trip. `style` is deliberately excluded:
# it is free text that the model rephrases every turn ("cultural and food-focused" ->
# "cultural/food-focused"), which can read as a new destination and force a spurious
# re-confirmation plus a full re-plan — 9 calls where 3 would do. A real change of interests
# still reaches the Plan Editor as an ordinary revision.
TRIP_IDENTITY_FIELDS = ("destination", "days", "budget", "group")


def _required_changed(before, after):
    """The fields that define the *identity of the trip* and differ between two profiles.

    A deterministic backstop to the model's intent call. The product rule is that changing
    where, how long, for whom, or at what budget means a new trip rather than an edit, so a
    non-empty result forces the confirm/plan flow even if intake classified the turn as a
    revision.

    Returns the field names rather than a bare True. Intake re-extracts the whole profile
    from the transcript on every turn, so a difference here can be a real change of plan or
    the model rephrasing itself; naming the field is the difference between a trace that
    shows why a turn was re-confirmed and one that only shows that it was.
    """
    changed = []
    for f in TRIP_IDENTITY_FIELDS:
        b, a = before.get(f), after.get(f)
        if isinstance(b, str) and isinstance(a, str):
            if b.strip().lower() != a.strip().lower():
                changed.append(f)
        elif b != a:
            changed.append(f)
    return changed


def _fallback_question(missing):
    """Deterministic clarifying question if the model did not supply one.

    Laid out one item per line for the same reason the prompt asks the model to: several
    questions run together in a single paragraph are easy to half-answer.
    """
    labels = {"destination": "Where would you like to go?",
              "days": "How many days? (e.g. 4)",
              "budget": "What budget? (low, mid-range, luxury — or an amount, e.g. €2000 total)",
              "group": "Who's travelling? (solo, couple, family, friends)",
              "style": "What do you enjoy? (food, culture, nature, art, nightlife)"}
    parts = [labels.get(m, m) for m in missing]
    if len(parts) == 1:
        return parts[0]
    return "A couple of things and I can start planning:\n\n" + "\n".join(f"- {p}" for p in parts)


_DATE_NUMBERS = re.compile(r"\d+")


def _trip_window(prof):
    """The exact start/end times as one string, or "" when neither was given."""
    return " → ".join(t for t in (prof.get("start_time"), prof.get("end_time")) if t)


def _same_dates(when, window):
    """True when `when` adds nothing the trip window does not already show.

    Compares the numbers in each: "17/8 - 20/8" and "17/8 15:00 → 20/8 18:30" share every
    number in the vaguer one, so it is a duplicate. "August" has no numbers at all and is
    genuinely extra information, so it is kept.
    """
    when = (when or "").strip()
    if not when or not window:
        return False
    a, b = set(_DATE_NUMBERS.findall(when)), set(_DATE_NUMBERS.findall(window))
    return bool(a) and a.issubset(b)


CONFIRM_MARKER = "Does this look right?"


def _confirmation_message(prof):
    """Branch B reply: show the trip as a readable card and ask the user to confirm.

    This used to print the raw profile JSON in a fenced code block. It was precise and
    unreadable — braces, quotes and snake_case keys for something a traveller is being asked
    to check at a glance. The profile is still typed JSON everywhere else; only this one
    user-facing rendering is humanised.

    The summary lists only what the user actually gave. An earlier version added an
    "Interests: not specified" row, which read as a defect in the summary and made the model
    judge the profile incomplete — so a plain "yes" never registered as a confirmation. The
    invitation to add interests now sits after the question, where it is an offer rather than
    a missing field.
    """
    labels = (("destination", "Destination"), ("days", "Days"), ("group", "Travellers"),
              ("budget", "Budget"), ("style", "Interests"), ("when", "Dates"),
              ("walking", "Walking"), ("dietary", "Dietary"),
              ("priorities", "You asked for"), ("avoid", "Avoid"))

    def fmt(v):
        if isinstance(v, (list, tuple)):
            return ", ".join(str(x) for x in v if x)
        return str(v)

    rows = []
    for key, label in labels:
        value = prof.get(key)
        if not value:
            continue
        if key == "walking" and value == "moderate":
            continue          # the default; showing it implies the traveller chose it
        if key == "when" and _same_dates(value, _trip_window(prof)):
            continue          # the exact window below says this and more
        if key == "budget" and prof.get("budget_amount_eur"):
            basis = "total" if prof.get("budget_basis") == "total" else "per person"
            value = f"{value} (~€{prof['budget_amount_eur']:,} {basis})"
        rows.append(f"- **{label}:** {fmt(value)}")
    if prof.get("accessibility"):
        rows.append("- **Accessibility:** step-free / reduced mobility")

    # The trip anchors are folded into compact rows rather than getting one each: they matter
    # to the planner, but five separate rows doubled the length of a card meant to be glanced
    # at. Nothing the traveller supplied is hidden, though — if they said it, they see it.
    window = _trip_window(prof)
    if window:
        # Kept alongside `when` when they say different things ("August" plus exact times).
        # When they are the same dates twice, the Dates row above is the one dropped — it is
        # the vaguer copy, and losing the stated arrival hour is the worse outcome.
        rows.append(f"- **Trip window:** {window}")
    start = prof.get("start_point") or prof.get("lodging")
    if start:
        rows.append(f"- **Start point:** {start}")
    if prof.get("end_point"):
        flight = prof.get("end_flight")
        rows.append(f"- **End point:** {prof['end_point']}"
                    + (f" — {flight} flight" if flight else ""))
    # Only when it adds something: as the start point it is already on the card above.
    lodging = prof.get("lodging")
    if lodging and lodging != start:
        rows.append(f"- **Staying at:** {lodging}")
    if prof.get("details"):
        rows.append(f"- **Also noted:** {'; '.join(prof['details'])}")

    note = ""
    if prof.get("assumptions"):
        # Each a sentence of its own: joined with "; " two of them read "days.; Your flight".
        note = "\n\n_Assumptions I made: " + " ".join(
            a if a.rstrip().endswith((".", "!", "?")) else f"{a.rstrip()}."
            for a in prof["assumptions"]) + "_"

    nudge = ""
    if not prof.get("style"):
        nudge = ("\n\nIf you tell me what you enjoy — food, culture, nature, art, nightlife — "
                 "I'll tailor it to that. Otherwise I'll aim for a good mix.")
    return ("**Here's your trip so far**\n\n" + "\n".join(rows) + note +
            f"\n\n{CONFIRM_MARKER} Reply **yes** to start planning — or tell me what to change."
            + nudge)


# ---------- Module: ReAct Planner ----------
# Travel times are corrected once, AFTER the draft exists, rather than during the ReAct
# loop. Two reasons: the loop's tool budget is for research the planner asked for, and a
# whole day routes in a single Route Matrix call once the stops are known — during planning
# they are not. Bounded by its own clock and failure-silent: an itinerary with estimated
# walking times is fine, an itinerary that never arrives is not.
ROUTE_FIX_SECONDS = int(os.environ.get("ROUTE_FIX_SECONDS", "20"))


def _venue_points(items, coords_seen):
    """(index, (lat, lon)) for items whose venue we already have coordinates for."""
    out = []
    for i, it in enumerate(items):
        name = (it.get("venue") or "").strip()
        if name and name in coords_seen:
            out.append((i, coords_seen[name]))
    return out


def _apply_travel_times(plan, prof, coords_seen, run_id=None):
    """Replace guessed transfer durations with measured ones, and shift the day to match.

    Only touches legs (`is_leg`-shaped items with a venue_from) whose BOTH ends have known
    coordinates, so nothing is invented. Returns (plan, changed_count).
    """
    if not coords_seen:
        return plan, 0
    started = time.monotonic()
    mode = "drive" if "car" in " ".join(prof.get("details") or []).lower() else "walk"
    changed, days = 0, []

    for day in plan.get("days", []):
        items = list(day.get("items", []))
        points = _venue_points(items, coords_seen)
        if len(points) < 2 or time.monotonic() - started > ROUTE_FIX_SECONDS:
            days.append(day)
            continue
        try:
            legs = route_matrix([p for _, p in points], mode=mode)
        except ToolError:
            legs = None
        except Exception:                       # never let this break delivery
            legs = None
        if not legs:
            days.append(day)
            continue

        # legs[k] is the time from points[k] to points[k+1]; attribute it to a transfer item
        # sitting between them, if the planner made one.
        for k, minutes in enumerate(legs):
            start_i, end_i = points[k][0], points[k + 1][0]
            for idx in range(start_i + 1, end_i + 1):
                it = items[idx]
                # Only an actual journey. Having a venue_from is not enough: the planner
                # sets it on ordinary stops too, and overwriting those replaced a 120-minute
                # Colosseum visit with a 1-minute walking time.
                if not (it.get("venue_from") and _is_transfer(it.get("name"))):
                    continue
                # A measured time far larger than planned means the route was computed in the
                # wrong mode — walking across a city returns hours for a metro ride. Trust
                # the planner rather than replace an hour's transit with a four-hour walk.
                planned = max(1, int(it.get("duration_min") or 0))
                if minutes > planned * 2 and minutes > 60:
                    break
                if abs(planned - minutes) >= 5:
                    items[idx] = {**it, "duration_min": minutes,
                                  "note": _with_travel_note(it.get("note"), minutes, mode)}
                    changed += 1
                break
        days.append({**day, "items": _resequence(items)})

    if changed:
        obs.log("travel_times_applied", run_id=run_id, legs=changed)
    return {**plan, "days": days}, changed


def _with_travel_note(note, minutes, mode):
    """Say the time is measured, without naming the tool that measured it."""
    label = f"About {minutes} min on foot." if mode == "walk" else f"About {minutes} min by car."
    return f"{note.rstrip('.')}. {label}" if note else label


def _resequence(items):
    """Push later start times forward when a corrected duration overruns the next start.

    Only ever moves times forward, and only parseable ones. A day that admits it now runs
    later is more useful than one claiming the next stop starts before the transfer ends.
    """
    out, carry = [], 0
    starts = [audit._minutes(it.get("time")) for it in items]
    for i, it in enumerate(items):
        start = starts[i]
        out.append(it if start is None or carry == 0
                   else {**it, "time": audit._hhmm(start + carry)})
        if start is None:
            continue
        end = start + carry + max(0, int(it.get("duration_min") or 0))
        nxt = starts[i + 1] if i + 1 < len(items) else None
        if nxt is not None and end > nxt + carry:
            carry = end - nxt
    return out


# Defects the audit produces have a recognisable shape. Only those can be re-verified after
# a fix; the critic's own judgements ("day 2 feels rushed") cannot be re-checked in code, so
# they are kept as written.
_COMPUTED_DEFECT = re.compile(r"^(Day \d+[:.]|The last day |Only \d+ min )")


def _is_computed_defect(text):
    return bool(_COMPUTED_DEFECT.match((text or "").strip()))


def _computed_defects(plan, prof, hours_seen=None):
    """Every defect code can prove: timing, the days asked for, hours a lookup returned, a
    stop — or a specific place to eat — on more than one day, and an activity starting when
    the traveller asked it not to that its day has room to change."""
    return (audit.check_schedule(plan, prof) + audit.check_days(plan, prof)
            + audit.check_opening_hours(plan, hours_seen, prof) + _duplicate_stops(plan, prof)
            + _meal_repeat_defects(plan, prof) + _rule_findings(plan, prof, hours_seen)[0])


# ---------- Timing the traveller asked for ----------
def _plan_sunsets(plan):
    """{day: minutes} of the sunsets saved with a plan's timing rules."""
    out = {}
    for day, clock in (schemas.as_obj(plan).get("sunset") or {}).items():
        minutes = audit._minutes(clock)
        if minutes is not None and str(day).isdigit():
            out[int(day)] = minutes
    return out


def _rule_findings(plan, prof, hours=None):
    """(open, impossible) lines for the plan's timing rules (audit.time_rule_findings), judged
    against the hours given or, without them, those saved with the plan."""
    rules = schemas.as_obj(plan).get("time_rules")
    if not rules:
        return [], []
    return audit.time_rule_findings(plan, rules, _plan_sunsets(plan),
                                    hours or plan.get("opening_hours"), prof)


def _trip_sunsets(prof):
    """{day: minutes} of the sunset at the destination on each day of the trip; {} when the
    dates, the place or its timezone are unknown."""
    on = dates.day_dates(prof)
    hit = _safe_geocode(prof.get("destination") or "") if on else None
    if not hit or not hit.get("timezone"):
        return {}
    out = {}
    for n, date in on.items():
        minutes = dates.sunset(date, hit.get("lat"), hit.get("lon"), hit["timezone"])
        if minutes is not None:
            out[n] = minutes
    return out


def _sunset_line(prof, sunsets):
    """"Sunset: day 1 (Fri 17 Dec) 15:54; ...", or ''."""
    on = dates.day_dates(prof)
    return "; ".join(f"day {n} ({dates.short(on[n])}) {audit._hhmm(m)}" if n in on
                     else f"day {n} {audit._hhmm(m)}" for n, m in sorted((sunsets or {}).items()))


def _rule_key(rule):
    return frozenset(audit._rule_words(rule.get("what"))), tuple(rule.get("days") or ())


def _merge_rules(old, new):
    """The timing rules in force after an edit: a new rule replaces an earlier one about the
    same thing, and one with no limit lifts it."""
    out = {_rule_key(r): r for r in old or []}
    for rule in new or []:
        out.pop(_rule_key(rule), None)
        if rule.get("not_before") or rule.get("not_after"):
            out[_rule_key(rule)] = rule
    return list(out.values())


def _with_rules(plan, rules, sunsets):
    """`plan` carrying these timing rules, and the sunsets when a rule names sunset."""
    out = {k: v for k, v in plan.items() if k not in ("time_rules", "sunset")}
    if rules:
        out["time_rules"] = rules
        if sunsets and any(audit.SUNSET in (r.get("not_before"), r.get("not_after"))
                           for r in rules):
            out["sunset"] = {str(n): audit._hhmm(m) for n, m in sorted(sunsets.items())}
    return out


def _item_key(item):
    return _plain(item.get("name")), _plain(item.get("venue"))


def _by_start(items):
    """Items in order of their start; None when one has no time to order by."""
    starts = [audit._minutes(i.get("time")) for i in items]
    if None in starts:
        return None
    return [i for _, _, i in sorted(zip(starts, range(len(items)), items),
                                    key=lambda x: (x[0], x[1]))]


_MEAL_WORDS = ("breakfast", "brunch", "lunch", "dinner", "supper", "coffee", "cafe")
# Time with nothing booked. Whole words: audit.is_flexible also takes "rest" in "restaurant".
_FREE_TIME = re.compile(r"\b(?:free\s+(?:time|morning|afternoon|evening)|at leisure|"
                        r"leisure time|downtime|rest|buffer|flexible|unstructured|optional)\b",
                        re.IGNORECASE)


def _is_free_time(item):
    return bool(_FREE_TIME.search(item.get("name") or ""))


def _meal_word(name):
    words = places.tokens(name)
    return next((w for w in _MEAL_WORDS if w in words), None)


def _pair_items(old, new):
    """{id(new item): the old item it is}, one to one: the same label and venue first, then
    the only one left at the same venue doing the same thing ("Lunch at a local bistro" and
    "Late lunch at a local bistro"), as an editor may reword what it moves."""
    left, pairs = list(old), {}
    for item in new:
        same = next((o for o in left if _item_key(o) == _item_key(item)), None)
        if same is not None:
            pairs[id(item)] = same
            left.remove(same)
    for item in new:
        if id(item) in pairs:
            continue
        venue, meal = _plain(item.get("venue")), _meal_word(item.get("name"))
        close = [o for o in left if venue and _plain(o.get("venue")) == venue
                 and _meal_word(o.get("name")) == meal and _is_free_time(o) == _is_free_time(item)]
        if len(close) == 1:
            pairs[id(item)] = close[0]
            left.remove(close[0])
    return pairs


def _free_slot(item, items):
    """Whether `item` at its time overlaps none of `items`."""
    start = audit._minutes(item.get("time"))
    if start is None:
        return False
    end = start + audit._duration_of(item)
    spans = [(audit._minutes(i.get("time")), audit._duration_of(i)) for i in items]
    return all(s + d <= start or s >= end for s, d in spans if s is not None)


def _same_activities(before, after):
    """For a change about timing only, `after` with each day keeping the activities it had:
    their times, and how the editor reworded them, are the edit's.

    Live, asked for lunch no earlier than 13:00 and the markets after sunset, the editor
    copied day 4's Basilica market onto day 2's evening; told it was then a repeat, it put a
    market it named itself on day 4 and dropped day 4's lunch and café. So a stop or meal
    put on a day that did not have it is taken off again, and one taken off a day goes back
    at its old time — the check after (_revise) then finds what still clashes. Free time may
    come and go: it is what a moved activity leaves, or fills. So may a leg between two stops.
    """
    old_days = {d.get("day"): d for d in before.get("days", [])}
    days = []
    for day in after.get("days", []):
        old = old_days.get(day.get("day"))
        if not old:
            days.append(day)
            continue
        pairs = _pair_items(old.get("items", []), day.get("items", []))
        items = [i for i in day.get("items", []) if id(i) in pairs or _is_free_time(i)
                 or audit.is_transfer(i.get("name"))]
        kept = [id(o) for o in pairs.values()]
        left = [o for o in old.get("items", []) if id(o) not in kept]
        items += [o for o in left if not _is_free_time(o)]
        # Free time the edit dropped comes back where nothing else now is.
        items += [o for o in left if _is_free_time(o) and _free_slot(o, items)]
        days.append(dict(day, items=_by_start(items) or items))
    return {**after, "days": days,
            "total_cost_eur": sum(int(i.get("cost_eur") or 0) for d in days
                                  for i in d.get("items", []))}


def _hard_defects(plan, prof, hours=None):
    """The defects free time cannot fix: every computed one but a gap."""
    return {d for d in _computed_defects(plan, prof, hours) if " unaccounted between " not in d}


def _rule_target(item, n, rules, sunsets):
    """The nearest start an item's OWN timing rules allow: its time when it keeps them, else
    the limit of each it breaks — 13:00 for a lunch at 12:00 asked to be no earlier. Another
    rule's limit never counts: live, lunches went to 16:30 and 18:30, the markets' cutoff."""
    start = audit._minutes(item.get("time"))
    target = start
    for rule in rules or []:
        broken = audit.breaks_rule(item, n, rule, (sunsets or {}).get(n))
        if broken is None:
            continue
        after, before = broken
        # On the quarter hour, as an itinerary is written: the market goes to 16:00, not to
        # the sunset's 15:54.
        if after is not None and start < after:
            target = max(target, -(-after // 15) * 15)
        if before is not None and start > before:
            target = min(target, before // 15 * 15)
    return target


_MIN_FREE_PART = 30      # minutes; a shorter scrap of cut-up free time is dropped


# Minutes an activity may be pushed back to make room for another: two markets after 16:30
# on one day put dinner from 19:00 to 20:30; live, an editor moved dinner from 17:30 to 22:00.
_MAX_PUSH = 90


def _placed(items, out_item, item, start, push=True, fixed=None, holds=None):
    """`items` without `out_item` and with `item` at `start`: free time it falls in is cut
    around it and, with `push`, the activities after it are pushed back only as far as they
    now overlap — 90 minutes at most. None when a journey would have to move (it meets a flight
    or a check-in), or something would be pushed further: live, dinner went to 22:00. Nor
    is anything `fixed(item)` says must stay. Starting at the same time as `item`, it goes
    first and is pushed — unless `holds(it)`: the slot is its own, and `item` comes after."""
    item = dict(item, time=audit._hhmm(start))
    end = start + audit._duration_of(item)
    rest = []
    for i in items:
        if i is out_item:
            continue
        s, d = audit._minutes(i.get("time")), audit._duration_of(i)
        if s is not None and _is_free_time(i) and s < end and start < s + d:
            if start - s >= _MIN_FREE_PART:
                rest.append(dict(i, duration_min=start - s))
            if s + d - end >= _MIN_FREE_PART:
                rest.append(dict(i, time=audit._hhmm(end), duration_min=s + d - end))
            continue
        rest.append(i)
    first = [i for i in rest if holds is not None and holds(i)]
    ordered = _by_start(first + [item] + [i for i in rest if not any(i is f for f in first)])
    if ordered is None:
        return None
    out, reach, after = [], 0, False
    for i in ordered:
        s, d = audit._minutes(i.get("time")), audit._duration_of(i)
        after = after or i is item
        if after and i is not item and s < reach:
            if audit.is_transfer(i.get("name")) or not (push or _is_free_time(i)) \
                    or (fixed is not None and fixed(i)):
                return None
            if _is_free_time(i):
                if s + d - reach < _MIN_FREE_PART:
                    continue
                i, d = dict(i, time=audit._hhmm(reach), duration_min=s + d - reach), s + d - reach
            elif reach - s > _MAX_PUSH:
                return None
            else:
                i = dict(i, time=audit._hhmm(reach))
            s = reach
        out.append(i)
        reach = max(reach, s + d)
    return out


def _make_way(day, now, orig, pairs, n, rules, sunsets, attempt):
    """Put `orig`, which met the request, back at its time by moving out of the way what the
    edit moved there, each to the earliest time after it that its own rules allow and the
    day has room for. Whether it did.

    Live, the market at Basilica Square was at 16:30 already; the editor gave its slot to the
    Vörösmarty market, moved from 11:00, and pushed it to 21:00. The Basilica market goes back
    to 16:30, and the Vörösmarty one to the first time after that it fits (18:00, dinner
    pushed to 19:30). Only what the edit was asked to move is moved out of the way, and only
    if that costs it less than `orig` gains."""
    start = audit._minutes(orig.get("time"))
    end = start + audit._duration_of(orig)
    blockers = [i for i in day["items"] if i is not now and not _is_free_time(i)
                and id(i) in pairs and not audit.meets_rules(pairs[id(i)], n, rules, sunsets)
                and audit._minutes(i.get("time")) is not None
                and audit._minutes(i.get("time")) < end
                and start < audit._minutes(i.get("time")) + audit._duration_of(i)]
    if not blockers:
        return False
    items = _placed([i for i in day["items"] if not any(i is b for b in blockers)], now, orig,
                    start, push=False)
    def kept(i):                       # what was put back stays where it was put
        return _item_key(i) == _item_key(orig) and audit._minutes(i.get("time")) == start
    # What moves out must end up nearer its own earliest time than `orig` is from its old one:
    # a café pushed 30 minutes by a lunch moved to 13:00 does not send that lunch to 15:00.
    away = abs(audit._minutes(now.get("time")) - start)
    for blocker in blockers:
        if items is None:
            return False
        first = _rule_target(pairs[id(blocker)], n, rules, sunsets)
        items = next((t for t in (_placed(items, None, blocker, at, fixed=kept)
                                  for at in range(first, first + away, 15)) if t is not None
                      and _overlap_free(t)), None)
    return items is not None and attempt(day, items)


def _clear_at(items, item, start):
    """Whether `item`, placed at `start` among `items`, overlaps none of the others."""
    placed = next((i for i in items if _item_key(i) == _item_key(item)
                   and audit._minutes(i.get("time")) == start), None)
    return placed is not None and _free_slot(placed, [i for i in items if i is not placed])


def _overlap_free(items):
    """Whether no two timed items overlap."""
    spans = sorted((audit._minutes(i.get("time")), audit._duration_of(i)) for i in items
                   if audit._minutes(i.get("time")) is not None)
    return all(spans[k][0] + spans[k][1] <= spans[k + 1][0] for k in range(len(spans) - 1))


def _keep_in_place(before, after, prof, hours=None):
    """`after` with every activity as near as its own rules allow to where it was before the
    edit, where nothing else the edit did is in the way.

      * One that met the request goes back to its time. Live, asked for lunch no earlier than
        13:00, the editor moved day 2's lunch from 13:30 to 14:00, and its coffee with it.
      * One that did not goes to the nearest time its own rule allows, or within the hour
        after. Live, asked for markets after 16:30 and lunch not before 13:00, the editor put
        day 1's lunch at 16:30 and day 6's at 18:30, by the markets' cutoff.
      * One still breaking its rule may swap places with another activity of its day: a
        market at 10:30 with the museum at 16:30.
    A move is kept only if it adds no defect code can find — an overlap, a closed door, a
    broken rule — but a gap is no reason not to: free time fills it (_fill_gaps). Free time
    is cut around what is put back, and what follows is pushed back only as far as it must.
    A day that met the request and still has its activities goes back whole: live, a rewrite
    put day 3's bath at 18:30 and dinner at 20:30, and neither could go back alone.
    """
    rules, sunsets = after.get("time_rules") or [], _plan_sunsets(after)
    old_days = {d.get("day"): d for d in before.get("days", [])}
    plan = {**after, "days": [dict(d, items=list(d.get("items", [])))
                              for d in after.get("days", [])]}
    found = _hard_defects(plan, prof, hours)

    def attempt(day, items):
        """Give `day` these items if that adds no defect; whether it did."""
        nonlocal found
        if items is None:
            return False
        kept, day["items"] = day["items"], items
        defects = _hard_defects(plan, prof, hours)
        if defects <= found:
            found = defects
            return True
        day["items"] = kept
        return False

    for day in plan["days"]:
        old = old_days.get(day.get("day"))
        n = day.get("day")
        if not old or (old.get("items") == day["items"]
                       and all(audit.meets_rules(i, n, rules, sunsets) for i in day["items"])):
            continue
        old_items = old.get("items", [])
        pairs = _pair_items(old_items, day["items"])
        paired = {id(o) for o in pairs.values()}
        same = all(id(i) in pairs for i in day["items"] if not _is_free_time(i)) \
            and all(id(o) in paired for o in old_items if not _is_free_time(o))
        if old_items != day["items"] and same \
                and all(audit.meets_rules(i, n, rules, sunsets) for i in old_items) \
                and attempt(day, list(old_items)):
            continue
        for _ in range(3):              # one putting back can make room for another
            moved = False
            for orig in sorted(old_items, key=lambda i: audit._minutes(i.get("time")) or 0):
                pairs = _pair_items(old_items, day["items"])
                now = next((i for i in day["items"] if pairs.get(id(i)) is orig), None)
                if now is None or now not in day["items"] or _is_free_time(orig) \
                        or audit._minutes(orig.get("time")) is None:
                    continue
                fits = audit.meets_rules(orig, n, rules, sunsets)
                target = _rule_target(orig, n, rules, sunsets)
                at = audit._minutes(now.get("time"))
                # Live, markets put at 16:30 ran into a café from 16:00 to 17:00 and were left
                # there as "near enough"; one in an overlap is placed again, there or later.
                clash = not _free_slot(now, [i for i in day["items"] if i is not now])
                if fits:
                    if now == orig:
                        continue
                    tries = [target]
                elif at is not None and not clash and audit.meets_rules(now, n, rules, sunsets) \
                        and target <= at <= target + 60:
                    continue                    # the edit put it near enough already
                else:
                    tries = [t for t in range(target, target + 61, 15) if t != at or clash]
                # Put back where it was, only free time gives way: pushing others back
                # would just move them from where they were instead. Moved on, it pushes
                # back what it runs into, but takes no start from what already met it.
                def holds(i, old_items=old_items, n=n):
                    o = _pair_items(old_items, [i]).get(id(i))
                    return o is not None and o.get("time") == i.get("time") \
                        and audit.meets_rules(o, n, rules, sunsets)
                for t in tries:
                    trial = _placed(day["items"], now, orig, t, push=not fits, holds=holds)
                    if trial is None or not _clear_at(trial, orig, t):
                        continue        # still in an overlap: no better than before
                    if attempt(day, trial):
                        moved = True
                        break
                else:
                    if fits and _make_way(day, now, orig, pairs, n, rules, sunsets, attempt):
                        moved = True
            if not moved:
                break
        # Still breaking its rule: swap with an activity of the day whose slot keeps it.
        for item in list(day["items"]):
            if item not in day["items"] or audit.meets_rules(item, n, rules, sunsets):
                continue
            for other in list(day["items"]):
                if other is item or _is_free_time(other) or audit.is_meal(other.get("name")) \
                        or audit.is_transfer(other.get("name")):
                    continue
                a, b = dict(item, time=other["time"]), dict(other, time=item["time"])
                if not audit.meets_rules(a, n, rules, sunsets):
                    continue
                trial = _by_start([a if i is item else b if i is other else i
                                   for i in day["items"]])
                if attempt(day, trial):
                    break
    plan["total_cost_eur"] = sum(int(i.get("cost_eur") or 0)
                                 for d in plan["days"] for i in d.get("items", []))
    return plan


def _fill_gaps(before, plan, prof):
    """`plan` with each gap the edit opened (over 90 minutes with nothing in it) given over to
    free time; a gap the plan already had is left as it was.

    Every block of free time made, stretched or moved here goes through the overlap check the
    schedule audit makes, and is left out if it fails it. Live, one was put at 10:00 over a
    10:00-10:15 luggage drop the audit then read as a night's stay, taking no time."""
    had = {d for d in audit.check_schedule(before, prof) if " unaccounted between " in d}
    days = []
    for day in plan.get("days", []):
        items = list(day.get("items", []))
        timed = _by_start(items)
        if timed is None:
            days.append(day)
            continue
        out = []
        for k, i in enumerate(timed):
            i = out.pop() if out and out[-1].get("_was") is i else i
            nxt = timed[k + 1] if k + 1 < len(timed) else None
            if nxt is None:
                out.append(i)
                continue
            end = audit._minutes(i.get("time")) + audit._duration_of(i)
            gap = audit._minutes(nxt.get("time")) - end
            line = (f"Day {day.get('day')}: {gap} min unaccounted between '{i.get('name')}' and "
                    f"'{nxt.get('name')}' — fill it or say it is free time.")
            if gap <= audit._MAX_GAP_MIN or line in had:
                out.append(i)
            elif _is_free_time(i):                       # free time runs on into it
                out.append(dict(i, duration_min=audit._duration_of(i) + gap, _was=i,
                                _made=True))
            elif _is_free_time(nxt):                     # or starts earlier
                # The day's last free time moves up whole: live, an editor moved it to 21:00,
                # and stretched back to the market it would have run five hours, to 23:00.
                last = k + 2 >= len(timed)
                out.append(i)
                out.append({**nxt, "time": audit._hhmm(end), "_was": nxt, "_made": True,
                            "duration_min": audit._duration_of(nxt) + (0 if last else gap)})
            else:
                out += [i, {"time": audit._hhmm(end), "name": "Free time",
                            "venue": _day_town(day, prof), "venue_from": "",
                            "duration_min": gap, "cost_eur": 0, "_made": True,
                            "note": "Unplanned time to rest, wander or linger over a coffee."}]
        checked = []
        for i in out:
            if i.get("_made") and not _free_slot(i, [o for o in out if o is not i]):
                if i.get("_was") is not None:
                    checked.append(i["_was"])            # as it was before it was changed
                continue
            checked.append(i)
        days.append(dict(day, items=[{k: v for k, v in i.items() if k not in ("_was", "_made")}
                                     for i in checked]))
    return {**plan, "days": days}


def _trim_free_time(plan):
    """`plan` with free time cut around any activity it overlaps, and a scrap under 30
    minutes left out. Live, free time made before the overlap check could see it sat at
    10:00 on top of a 10:00-10:15 luggage drop, and a later edit, which only reports what it
    makes, left it there."""
    days = []
    for day in plan.get("days", []):
        items = list(day.get("items", []))
        busy = [(audit._minutes(i.get("time")), audit._duration_of(i)) for i in items
                if not _is_free_time(i) and audit._minutes(i.get("time")) is not None]
        out = []
        for item in items:
            start = audit._minutes(item.get("time"))
            if not _is_free_time(item) or start is None:
                out.append(item)
                continue
            parts = [(start, start + audit._duration_of(item))]
            for busy_start, busy_minutes in busy:
                busy_end, kept = busy_start + busy_minutes, []
                for a, b in parts:
                    if b <= busy_start or a >= busy_end:
                        kept.append((a, b))                  # clear of it
                        continue
                    if busy_start - a >= _MIN_FREE_PART:
                        kept.append((a, busy_start))         # the part before it
                    if b - busy_end >= _MIN_FREE_PART:
                        kept.append((busy_end, b))           # and the part after
                parts = kept
            out += [dict(item, time=audit._hhmm(a), duration_min=b - a) for a, b in sorted(parts)]
        days.append(dict(day, items=_by_start(out) or out))
    return {**plan, "days": days}


def _settle_timing(before, edited, prof, hours=None):
    """An edit about timing only, held to it: each day keeps its activities
    (_same_activities), each as near where it was as its own rules allow (_keep_in_place),
    and a gap that leaves is free time (_fill_gaps)."""
    return _fill_gaps(before, _keep_in_place(before, _same_activities(before, edited), prof,
                                             hours), prof)


def _no_worse_days(before, after, prof, hours=None):
    """`after`, with any day it gives a defect `before` did not have as it was in `before`.
    Live, a second editor pass asked to fix six days added overlaps to two of them; trading
    an activity at the wrong time for two that overlap is no fix either."""
    def of_day(plan, n):
        return {d for d in _hard_defects(plan, prof, hours) if re.match(rf"Day {n}\b", d)}
    old = {d.get("day"): d for d in before.get("days", [])}
    days = [old[d.get("day")] if d.get("day") in old and d != old[d.get("day")]
            and not of_day(after, d.get("day")) <= of_day(before, d.get("day")) else d
            for d in after.get("days", [])]
    out = {**after, "days": days}
    out["total_cost_eur"] = sum(int(i.get("cost_eur") or 0) for d in days
                                for i in d.get("items", []))
    return out


def _changed_days(before, after):
    """The numbers of the days `after` has differently from `before`."""
    old = {d.get("day"): d for d in before.get("days", [])}
    return [d.get("day") for d in after.get("days", []) if old.get(d.get("day")) != d]


def _missing_requests(plan, prof):
    """What the traveller asked for that no day has (audit.check_requests). Kept apart from
    _computed_defects: an edit may take such a stop out because they said so."""
    return audit.check_requests(plan, prof.get("priorities"),
                                places.town_words(prof.get("destination")))


def _plan_hours(plan, hours_seen):
    """The looked-up opening hours of the stops in `plan`, keyed by each item's venue."""
    lookup = {k.strip().lower(): v for k, v in (hours_seen or {}).items() if v}
    out = {}
    for day in plan.get("days", []):
        for it in day.get("items", []):
            venue = (it.get("venue") or "").strip()
            spec = lookup.get(venue.lower())
            if spec and venue not in out:
                out[venue] = spec
    return out


def _hours_for_fix(plan, prof, hours_seen):
    """The opening hours already found for the plan's stops, as the fix pass is given them:
    each stop's hours and, when the dates are known, its hours on each day of the trip.

    Observed: told "House of Terror is closed on Mondays (Tu-Su 10:00-18:00)", the fix wrote
    "rescheduled from Monday" in the note and left the visit on Monday; in another run it
    swapped one museum closed on Mondays for another. With the hours by trip day in front of
    it, finding a day the stop is open, or an alternative, is reading rather than weekday
    arithmetic it does unreliably.
    """
    on = dates.day_dates(prof)
    out = []
    for venue, spec in _plan_hours(plan, hours_seen).items():
        entry = {"venue": venue, "hours": spec}
        by_day = {}
        for n, date in sorted(on.items()):
            spans = audit.hours_on(spec, date.weekday(), date)
            if spans is None:          # beyond simple reading: the raw hours only
                by_day = {}
                break
            by_day[str(n)] = (", ".join(f"{audit._hhmm(o)}-{audit._hhmm(c)}" for o, c in spans)
                              or "closed")
        if by_day:
            entry["by_trip_day"] = by_day
        out.append(entry)
    return out


def _fit_departure(plan, prof, notes=None):
    """The plan with its last day laid out back from the departure (audit.fit_departure),
    and a note for the traveller saying so, added once to `notes`."""
    plan, arrival = audit.fit_departure(plan, prof)
    if arrival is not None and notes is not None:
        note = _departure_note(plan, prof)
        if note:
            notes[:] = [n for n in notes if not _LEAVE_NOTE.match(n)] + [note]
    return plan


_LEAVE_NOTE = re.compile(r"^Day \d+: leave for .+ to arrive by \d{2}:\d{2}")


def _departure_transfer(plan, prof):
    """(last day, its closing transfer to the end point, arrival in minutes), or None."""
    last = audit._last_day(plan.get("days") or [])
    departs = audit._clock_in(prof.get("end_time"))
    if not last or departs is None:
        return None
    timed = [i for i in last.get("items", []) if audit._minutes(i.get("time")) is not None]
    if not timed:
        return None
    transfer, end_point = timed[-1], prof.get("end_point") or ""
    venue = transfer.get("venue") or ""
    if not (audit.is_transfer(transfer.get("name")) or audit.is_airport(venue)
            or (end_point and venue.strip().lower() == end_point.strip().lower())):
        return None
    return last, transfer, audit._minutes(transfer["time"]) + audit._duration_of(transfer)


def _arrival_words(prof, arrival):
    """"Arrive by 11:00, 3 h before the 14:00 international flight"."""
    departs = audit._clock_in(prof.get("end_time"))
    _, _, kind, _ = audit.departure_rule(prof)
    what = f"{kind} flight" if kind else "departure"
    return (f"Arrive by {audit._hhmm(arrival)}, {audit.span_text(departs - arrival)} before "
            f"the {audit._hhmm(departs)} {what}")


def _departure_note(plan, prof):
    """The "leave for ... to arrive by ..." note, worked out from the schedule as it is."""
    found = _departure_transfer(plan, prof)
    if not found:
        return ""
    last, transfer, arrival = found
    words = _arrival_words(prof, arrival)
    return (f"Day {last['day']}: leave for {prof.get('end_point') or 'your departure'} at "
            f"{transfer['time']} (about {transfer.get('duration_min')} min) to "
            f"{words[0].lower()}{words[1:]}.")


# A clause of a transfer's note that says when it arrives or how early: the planner's own
# words, written before code laid the day out ("arrive 3 hours before flight").
_ARRIVAL_CLAIM = re.compile(
    r"\barriv\w*|\ballow(?:s|ing)?\b.*\b(?:hours?|hrs?|h|min(?:utes)?)\b"
    r"|\b(?:\d+(?:[.,]\d+)?|two|three|four)\s*(?:-\s*\d+\s*)?(?:hours?|hrs?|h)\s+"
    r"(?:before|ahead|early|prior)"
    r"|\bbefore\s+(?:the\s+|your\s+)?(?:international\s+|domestic\s+)?(?:flight|departure)",
    re.IGNORECASE)


def _with_arrival(note, words):
    """`note` without what it claimed about the arrival, and with `words` instead."""
    sentences = []
    for sentence in re.split(r"(?<=[.!;])\s+", note or ""):
        parts = [p.strip().rstrip(".;!") for p in re.split(r",\s+|;\s*", sentence)]
        kept = [p for p in parts if p and not _ARRIVAL_CLAIM.search(p)]
        if kept:
            sentences.append(", ".join(kept))
    return " ".join(f"{x}." for x in sentences + [words])


def _sync_departure(plan, prof, notes):
    """Say the arrival as the final schedule has it, in place: in the transfer's own note and
    in the "leave for" note. Live, the transfer left at 09:00, arriving 4 h 15 min early, and
    its note still said "arrive 3 hours before flight"."""
    found = _departure_transfer(plan, prof)
    if not found:
        return
    last, transfer, arrival = found
    if arrival > audit._clock_in(prof.get("end_time")):
        return                       # past the departure: the check reports it
    at = last["items"].index(transfer)
    last["items"][at] = {**transfer,
                         "note": _with_arrival(transfer.get("note"), _arrival_words(prof, arrival))}
    if any(_LEAVE_NOTE.match(n) for n in notes):
        notes[:] = [n for n in notes if not _LEAVE_NOTE.match(n)] + [_departure_note(plan, prof)]


def _day_trip_day(plan):
    """The day of the plan already spent on its optional day trip, or None: a day whose town
    is the trip's, or with a stop of the trip's or a place named after its town."""
    trip = plan.get("day_trip") or {}
    town = (trip.get("town") or "").split(",")[0]
    if not town:
        return None
    words = set(places.tokens(town))
    towns = places.town_words(town)
    for day in plan.get("days", []):
        if _plain((day.get("town") or "").split(",")[0]) == _plain(town):
            return day
        for item in day.get("items", []):
            venue = item.get("venue") or ""
            if venue and (words <= set(places.tokens(venue))
                          or any(places.same_place(venue, s, towns)
                                 for s in trip.get("stops") or [])):
                return day
    return None


def _absorb_day_trip(plan, prof):
    """Drop the optional day trip once a day of the plan goes there. In place, like
    _flag_partial; returns that day's number, or None.

    Observed: a fix replaced a museum's closing day with the Szentendre trip the plan had
    suggested, and the suggestion below the plan still offered Szentendre "instead of day 4".
    A repair, an edit or a "continue" can each schedule it, so every itinerary is checked on
    its way out (_deliver), and the plan branch and "continue" check before looking stops up.
    The day takes the trip's town, so its stops are looked up around Szentendre, not Budapest.
    """
    day = _day_trip_day(plan)
    if day is None:
        return None
    destination = _plain((prof.get("destination") or "").split(",")[0])
    if not day.get("town") or _plain(day["town"].split(",")[0]) == destination:
        day["town"] = plan["day_trip"]["town"]
    plan.pop("day_trip")
    return day.get("day")


def _same_stop(a, b, prof, town=""):
    return places.same_stop(a, b, places.town_words(prof.get("destination"), town))


def _base_or_journey(item):
    """A journey, or a place the traveller sleeps at or passes through — a hotel, a station,
    an airport. These come back day after day by nature: live, "Return to Budapest" at the
    couple's hotel was reported as repeating day 1's check-in."""
    name = item.get("name") or ""
    if _is_transfer(name) or _JOURNEY_WORDS.search(name):
        return True
    return any(places.kind_of(t) in ("lodging", "station")
               for t in places.tokens(item.get("venue") or ""))


def _title_of(venue, names):
    return next((t for n, t in (names or {}).items() if _plain(n) == _plain(venue)), "")


def _one_place(a, b, plan, prof, town=""):
    """Whether two stops of the plan are the same place: by their names, or because they were
    found to have one local title (_learn_names, _confirm_same_places)."""
    names = plan.get("local_names")
    return _same_stop(a, b, prof, town) or places.same_title(
        _title_of(a, names), _title_of(b, names), places.town_words(prof.get("destination"), town))


# Two stops of one kind this close on the map may be one place; further apart they are two.
# Closeness proves nothing by itself: the basilica under two names is 101 m apart there, and
# Matthias Church and Fisherman's Bastion 49 m.
_MAYBE_ONE_PLACE_KM = 0.15


def _km(a, b):
    return audit.km_between(*map(float, a), *map(float, b)) if a and b else None


def _learn_names(plan, names, prof, coords_seen=None):
    """The plan with local titles for its stops added. A title another stop already has is
    left out when the two cannot be one place, by their names or by the map."""
    known, coords = dict(plan.get("local_names") or {}), coords_seen or {}
    towns = places.town_words(prof.get("destination"))
    for venue, title in (names or {}).items():
        if all(other == venue or not places.same_title(t, title, towns)
               or _same_stop(venue, other, prof)
               or (places.may_be_one(venue, other, towns)
                   and (_km(coords.get(venue), coords.get(other)) or 0) <= _MAYBE_ONE_PLACE_KM)
               for other, t in known.items()):
            known[venue] = title
    return {**plan, "local_names": known} if known else plan


# The search's own summary of what it found, for the one question below. Asked "is X also
# called Y?" instead, it found reasons to say yes: the Hold Street Market "is also called
# Great Market Hall".
_TWO_PLACES = re.compile(
    r"\b(?:(?:two|are) (?:\w+ )?(?:different|distinct|separate)|not the same|(?:different|distinct|"
    r"separate) (?:places|squares|locations|buildings|museums|markets|churches))\b", re.IGNORECASE)
_SAME_PLACE = re.compile(
    r"\b(?:the same (?:place|square|building|market|location|landmark|monument|thing)|"
    r"(?:is|are|both) (?:\w+ )?the same|interchangeabl\w+)\b", re.IGNORECASE)
_MAX_PAIRS_ASKED = 4


def _first_sentence(answer):
    """Past "St." in a name: a first sentence has at least 40 characters. It may end inside
    quotes: 'is "Erzsébet tér." It lies next to ...'."""
    found = (re.match(r".{40,}?[.!?][\"”'’)]*(?=\s|$)", answer) or re.match(r".*", answer))
    return found.group(0)


# "The official local name of Basilica Square in Budapest is Szent István tér."
_NAMED = re.compile(r"\bis\s+(?:called\s+|known as\s+)?(?:the\s+)?[\"“„'‘]?(?P<name>[^\"”'’.,;(]+?)"
                    r"(?=\s+(?:in|or|as|which|and)\b|[\"”'’.,;(]|$)", re.IGNORECASE)


def _share_a_name(a, b, said, names, towns):
    """Whether what the web says one stop is officially called is what the other is called.
    `said` is the sentence found for each; `names` the local titles the reviewer gave."""
    def official(venue):
        m = _NAMED.search(said.get(venue) or "")
        return [n for n in (m and m.group("name"), _title_of(venue, names)) if n]

    return any(said.get(one) and places.names_stop(name, said[one], towns)
               and not places.names_stop(name, one, towns)      # only its English name again
               for one, other in ((a, b), (b, a)) for name in official(other))


def _confirm_same_places(plan, prof, coords_seen, asked, lookups=(), run_id=None):
    """{stop: local title} for stops found to be another one under a second name.

    Observed: "Basilica Square" on day 2 and "Szent István Square" on day 6 are one square.
    The reviewer cannot be taken at its word here — it knew the pair in 3 of 12 tries and
    made others up — so it only supplies local names. Code picks the pairs worth asking
    about: of one kind, on different days, not known to be apart on the map. The web decides.
    It is asked whether they are one place, and where it does not say so, what each is
    officially called: for the square the first answer went on about another in Esztergom,
    while "the official local name of Basilica Square is Szent István tér" came every time.
    Neither question took two places for one in 45 tries.
    """
    names, coords = dict(plan.get("local_names") or {}), dict(coords_seen or {})
    towns = places.town_words(prof.get("destination"))
    stops = {}                       # venue -> (its first day, town, what it was asked for)
    for day in plan.get("days", []):
        for i in day.get("items", []):
            town = _day_town(day, prof)
            if _is_main_stop(i, prof, town) and not _base_or_journey(i):
                stops.setdefault(i["venue"], (day.get("day"), town, _asked_for(i, prof)))
            for place in _food_places(i, prof, town):        # a place to eat, under two names
                stops.setdefault(place, (day.get("day"), town, frozenset({"a place to eat"})))
    pairs = [(a, b) for n, a in enumerate(stops) for b in list(stops)[n + 1:]
             if (a, b) not in asked and stops[a][0] != stops[b][0] and stops[a][1:] == stops[b][1:]
             and places.head_kind(a) and places.head_kind(a) == places.head_kind(b)
             and places.may_be_one(a, b, towns) and not _one_place(a, b, plan, prof)]
    if not pairs:
        return {}

    failed = {_plain(lk["query"]) for lk in lookups if lk["status"] != "match"}

    def locate(venue):
        for name in dict.fromkeys((venue if _plain(venue) not in failed else "",
                                   _title_of(venue, names))):
            place = _matched_place(run_tool("maps_tool", {"query": name, "near": stops[venue][1]})
                                   if name else None)
            if place and place.get("lat") is not None:
                return place["lat"], place["lon"]
        return None

    lost = [v for v in dict.fromkeys(v for p in pairs for v in p) if v not in coords]
    for venue, where in zip(lost, _in_parallel([lambda v=v: locate(v) for v in lost],
                                               PLACE_CHECK_SECONDS)):
        if where:
            coords[venue] = where
    apart = {p: _km(coords.get(p[0]), coords.get(p[1])) for p in pairs}
    pairs = sorted((p for p in pairs if apart[p] is None or apart[p] <= _MAYBE_ONE_PLACE_KM),
                   key=lambda p: (apart[p] is None, apart[p] or 0))[:_MAX_PAIRS_ASKED]
    asked.update(pairs)

    def search(questions):
        """The search's answer to each question, '' where there is none."""
        out = _in_parallel([lambda q=q: run_tool("search_tool", {"query": q})
                            for q in questions], PLACE_CHECK_SECONDS)
        return [schemas.clean_text(schemas.as_obj(r).get("answer")) for r in out]

    answers = dict(zip(pairs, search(f"Are {a} and {b} in {stops[a][1]} the same place, or two "
                                     "different places?" for a, b in pairs)))
    same = {p for p in pairs if _SAME_PLACE.search(answers[p])
            and not _TWO_PLACES.search(answers[p])}
    unsaid = list(dict.fromkeys(v for p in pairs if p not in same for v in p))
    said = dict(zip(unsaid, map(_first_sentence, search(
        f"What is the official local name of {v} in {stops[v][1]}?" for v in unsaid))))
    found, log = {}, {}
    for a, b in pairs:
        how = ("said to be one" if (a, b) in same
               else "share an official name" if _share_a_name(a, b, said, names, towns) else "")
        log[f"{a} / {b}"] = how or "two places"
        if how:
            found[a] = found[b] = found.get(a) or found.get(b) or _title_of(a, names) or a
    obs.log("same_places_checked", run_id=run_id, pairs=log, same=sorted(found))
    return found


def _stops_to_name(plan, prof):
    """The stops whose local titles the reviewer is asked for, and the specific places to
    eat: "Great Market Hall" and "Central Market Hall" are both Nagyvásárcsarnok."""
    out = []
    for d in plan.get("days", []):
        town = _day_town(d, prof)
        for i in d.get("items", []):
            if _is_main_stop(i, prof, town) and not _base_or_journey(i):
                out.append(i["venue"])
            out.extend(_food_places(i, prof, town))
    return list(dict.fromkeys(out))


def _asked_for(item, prof):
    """The requests an item is there to meet, food and drink aside."""
    towns = places.town_words(prof.get("destination"))
    return frozenset(r for r in prof.get("priorities") or []
                     if audit.serves_request(item, r, towns))


def _is_event(item):
    """Whether an item is a seasonal market or fair (audit.venue_hours_apply)."""
    return bool(audit._SEASONAL_EVENT.search(item.get("name") or ""))


def _same_site(a, b, plan, prof, town="", title_a=""):
    """Whether two venues hold one seasonal market: they are one place, or their local names
    differ only in the kind of place. Live, "Christmas Market at Basilica Square" (Szent
    István tér) on day 2 and "Christmas Market at St. Stephen's Basilica" (Szent
    István-bazilika) on day 4 were one market, on the square before the church."""
    if _one_place(a, b, plan, prof, town):
        return True
    names, towns = plan.get("local_names"), places.town_words(prof.get("destination"), town)
    words_a = places.describe(title_a or _title_of(a, names), towns)[0]
    words_b = places.describe(_title_of(b, names), towns)[0]
    return bool(words_a) and sorted(words_a) == sorted(words_b)


def _repeats(plan, prof):
    """[(day, item, (venue, day number))]: each main stop an earlier day already has, with
    that earlier stop. One entry per day and place. A seasonal market is held at a site: in
    one town, the market at a church and the one on its square are the same (_same_site)."""
    seen = []               # (venue, day, what they asked for, an event, town) of earlier days
    out = []
    for day in plan.get("days", []):
        town = _day_town(day, prof)
        where = _plain(town.split(",")[0])
        this_day = []
        for item in day.get("items", []):
            if not _is_main_stop(item, prof, town) or _base_or_journey(item):
                continue
            venue, asked, event = item["venue"], _asked_for(item, prof), _is_event(item)

            def same(v, e, t, venue=venue, event=event, town=town, where=where):
                # Only in one town: "Fő tér" is the main square of Óbuda and of Szentendre.
                return t == where and (_one_place(venue, v, plan, prof, town) or (
                    event and e and _same_site(venue, v, plan, prof, town)))
            # The Christmas market at the basilica is not a second visit to the basilica.
            earlier = next(((v, n) for v, n, a, e, t in seen if a == asked and same(v, e, t)),
                           None)
            if earlier is not None and not any(same(v, e, t) for v, _, _, e, t in this_day):
                out.append((day, item, earlier))
            this_day.append((venue, day.get("day"), asked, event, where))
        seen.extend(this_day)
    return out


def _duplicate_stops(plan, prof):
    """A defect for each day that repeats a main stop an earlier day already has.

    Observed: told the National Museum and House of Terror were closed on Monday, a repair
    copied both onto Tuesday as well — the museum was then on days 1, 4 and 5 — and only the
    reviewer, by chance, noticed. Meals, free time, journeys and areas are not stops (the
    same neighbourhood for dinner twice is fine), and a stop twice in one day is the
    schedule check's business. Each defect starts "Day N:", so it is re-checked after a fix.
    """
    return [f"Day {day.get('day')}: '{item.get('name')}' repeats {venue} from day {n}"
            + ("" if _same_stop(venue, item["venue"], prof) else " under another name")
            + " — keep it on one day and choose another stop here."
            for day, item, (venue, n) in _repeats(plan, prof)]


# ---------- A place to eat on two days ----------
# Words that describe a place to eat without naming one: "a mid-range Hungarian restaurant".
_GENERIC_FOOD_WORDS = frozenset({
    "hungarian", "local", "traditional", "typical", "cozy", "cosy", "nearby", "city", "mid",
    "range", "midrange", "international", "fusion", "vegan", "vegetarian", "small", "little",
    "popular", "famous", "classic", "budget", "cheap", "good", "nice", "best", "casual",
    "family", "friendly", "stall", "stalls", "food", "court", "street", "hotel", "lodging",
    "riverside", "rooftop", "views", "view", "quick", "light", "hearty", "authentic"})
# Kinds of place that are open spaces, not places to eat: lunch "at Vörösmarty Square".
_OPEN_PLACE_KINDS = frozenset({"square", "street", "park", "area", "river", "bridge", "island",
                               "hill", "church"})
_AT_PLACE = re.compile(r"\b(?:at|in)\s+(?:the\s+)?(.+?)\s*(?:\(|$)", re.IGNORECASE)
_HEDGED = re.compile(r"\bor\s+(?:similar|another|a\s+similar|nearby|elsewhere)\b", re.IGNORECASE)
_RETURN = re.compile(r"\b(?:again|twice|return(?:ing)?\s+to|go(?:ing)?\s+back|come\s+back|"
                     r"back\s+to|both\s+(?:days|times|visits)|second\s+(?:time|visit)|"
                     r"every\s+day|each\s+day|more\s+than\s+once)\b", re.IGNORECASE)


# Words that say a name is a place to eat or drink, as in "Gozsdu Courtyard" or "Ruszwurm
# Confectionery". Without one, two names are a district: "Belváros-Lipótváros".
_EATERY_WORDS = frozenset({
    "cafe", "coffee", "espresso", "restaurant", "bistro", "brasserie", "trattoria", "pizzeria",
    "bakery", "patisserie", "confectionery", "cukraszda", "kavehaz", "etterem", "vendeglo",
    "csarda", "kiosk", "pub", "bar", "grill", "deli", "diner", "eatery", "market", "hall",
    "csarnok", "piac", "court", "courtyard", "udvar", "kitchen", "tavern", "cellar", "winery"})


def _specific_food_place(name, prof, town=""):
    """Whether a place to eat is one place ("Great Market Hall", "Café Csiga", "Gozsdu
    Courtyard"), not a kind of place or a part of town ("a Hungarian restaurant", "Jewish
    Quarter", "Belváros-Lipótváros", "Vörösmarty Square")."""
    towns = places.town_words(prof.get("destination"), town)
    if not name or places.is_area(name, towns):
        return False
    words, kinds = places.describe(re.sub(r"(?i)\bstreet\s+food\b", "food", name), towns)
    eatery = bool(kinds & {"food", "market"}) or any(w in _EATERY_WORDS
                                                     for w in places.tokens(name))
    own = [w for w in words if w not in _GENERIC_FOOD_WORDS and w not in _EATERY_WORDS]
    return eatery and bool(own) and not kinds & _OPEN_PLACE_KINDS


def _food_places(item, prof, town=""):
    """The specific places a meal or café visit is at: its venue, and the place its label
    names ("Cozy café visit at Café Csiga", in "Jewish Quarter"). None for a label that leaves
    it open ("Café Csiga or similar")."""
    name = item.get("name") or ""
    if not audit.is_meal(name) or _HEDGED.search(name):
        return []
    out = [item["venue"]] if _specific_food_place(item.get("venue"), prof, town) else []
    m = _AT_PLACE.search(name)
    if m and _specific_food_place(m.group(1), prof, town) \
            and all(_plain(m.group(1)) != _plain(o) for o in out):
        out.append(m.group(1).strip())
    return out


def _asked_to_return(names, prof, town=""):
    """Whether the traveller asked to go back to one of these places: "lunch at the Great
    Market Hall twice", "back to New York Café on our last day"."""
    said = "\n".join([prof.get("request") or ""] + list(prof.get("details") or [])
                     + list(prof.get("priorities") or []))
    towns = places.town_words(prof.get("destination"), town)
    return bool(_RETURN.search(said)) and any(
        places.mentions(n, said, towns) or _plain(n) in _plain(said) for n in names)


def _repeated_meals(plan, prof):
    """[(day, item, (place, earlier day))]: each meal or café visit at a specific place an
    earlier day already goes to, in the same town — for a meal or a visit — unless the
    traveller asked to go back. Live: lunch at "Great Market Hall" on day 2, and on day 5
    "Lunch at Central Market Hall", the same hall. One place under two names is one place
    (_one_place), and so is the place a label names."""
    seen, out = [], []                # (place, day, town) of earlier days
    for day in plan.get("days", []):
        town = _day_town(day, prof)
        where = _plain(town.split(",")[0])
        here = []
        for item in day.get("items", []):
            mine = _food_places(item, prof, town)
            if mine:
                earlier = next(((p, n) for p, n, t in seen for q in mine
                                if t == where and _one_place(q, p, plan, prof, town)), None)
                if earlier and not _asked_to_return(mine + [earlier[0]], prof, town):
                    out.append((day, item, earlier))
                    continue
                here.extend((p, day.get("day"), where) for p in mine)
            elif item.get("venue") and _is_main_stop(item, prof, town) \
                    and not _base_or_journey(item):
                here.append((item["venue"], day.get("day"), where))
        seen.extend(here)
    return out


def _meal_repeat_defects(plan, prof):
    """A defect for each later meal or café visit at a place an earlier day already has."""
    return [f"Day {day.get('day')}: '{item.get('name')}' is at {place} again, after day {n} — "
            + ("choose another café here." if _meal_word(item.get("name")) in ("coffee", "cafe")
               else "choose another place to eat here.")
            for day, item, (place, n) in _repeated_meals(plan, prof)]


def _reject_repeated_meals(plan, prof, notes=None):
    """`plan` with each later meal or café visit at a place an earlier day already has moved
    to somewhere near the stop before it on its day ("Lunch near Széchenyi Thermal Bath"),
    at the same time; `notes` says so. Places to eat point at an area rather than a named
    restaurant anyway: one recalled from memory cannot be checked."""
    repeats = _repeated_meals(plan, prof)
    if not repeats:
        return plan
    days = [dict(d, items=list(d.get("items", []))) for d in plan.get("days", [])]
    for day, item, (place, n) in repeats:
        target = next(d for d in days if d.get("day") == day.get("day"))
        at = day["items"].index(item)
        nearby = ([i for i in reversed(target["items"][:at])]
                  + target["items"][at + 1:])
        stop = next((i for i in nearby if i.get("venue") and not audit.is_meal(i.get("name"))
                     and not _is_free_time(i) and not audit.is_transfer(i.get("name"))
                     and not places.is_area(i["venue"],
                                            places.town_words(prof.get("destination")))),
                    None)
        anchor = stop["venue"] if stop else _day_town(day, prof)
        word = {"coffee": "Coffee", "cafe": "Coffee"}.get(_meal_word(item.get("name")) or "",
                                                         (_meal_word(item.get("name"))
                                                          or "meal").capitalize())
        new = {**item, "name": f"{word} near {anchor}", "venue": anchor, "venue_from": "",
               "note": f"Somewhere near {anchor}: {place} is already on day {n}."}
        for mark in ("unconfirmed", "address_note"):
            new.pop(mark, None)
        target["items"][at] = new
        if notes is not None:
            note = (f"Day {day.get('day')}: {item.get('name')} would have been {place} again, "
                    f"as on day {n}; it is now {word.lower()} near {anchor}.")
            if note not in notes:
                notes.append(note)
    return {**plan, "days": days}


# ---------- A stop in place of a repeated one ----------
# Rounds of suggestions before a repeat is left, with its warning, as it was.
_REPEAT_ROUNDS = 2
# Not started with less than this left: the review and the write-up come first.
_REPEAT_RESERVE_SECONDS = 45


def _already_in_plan(venue, plan, prof, town="", skip=None, title="", event=False):
    """Where the itinerary already has `venue`, e.g. "day 3 (House of Terror Museum)", or ''.

    Every item of every day counts, `skip` (the one being replaced) aside: its venue, and any
    place its label or note names — "Visit Matthias Church and Fisherman's Bastion" is a
    visit to both. For a seasonal market (`event`), a market elsewhere in the town at the same
    site counts too (_same_site): live, the repeated market on Szent István tér was replaced
    by "Christmas Market at St. Stephen's Basilica", the same market.
    """
    towns, names = places.town_words(prof.get("destination"), town), plan.get("local_names")
    where = _plain(town.split(",")[0])
    for day in plan.get("days", []):
        for item in day.get("items", []):
            if item is skip:
                continue
            text = f"{item.get('name') or ''}. {item.get('note') or ''}"
            if item.get("venue") and (
                    _one_place(venue, item["venue"], plan, prof, town)
                    or (places.same_title(title, _title_of(item["venue"], names), towns)
                        and places.may_be_one(venue, item["venue"], towns))
                    or (event and _is_event(item)
                        and _plain(_day_town(day, prof).split(",")[0]) == where
                        and _same_site(venue, item["venue"], plan, prof, town, title))) \
                    or places.names_stop(venue, text, towns):
                return f"day {day.get('day')} ({item.get('venue') or item.get('name')})"
    return ""


def _suggest_replacements(plan, prof, repeats, refused, steps):
    """Ask the planner for other places for the repeated slots. {slot number: [raw items]}."""
    usage.set_module("ReAct Planner")
    sys = (
        "You are the ReAct Planner for a trip. Some stops repeat a place the itinerary "
        "already has on another day. For each slot, suggest 5 different real places to visit "
        "there instead, best first.\n"
        'Return ONLY JSON: {"slots":[{"slot":1,"options":[{"name":"Visit ...","venue":"...",'
        '"cost_eur":0,"note":"...","local_title":"..."}]}]}\n'
        "RULES\n"
        "- Never a place in `itinerary` on ANY day, under any name or language, nor one in "
        "`refused`.\n"
        "- venue: the exact searchable name of ONE real place in the slot's town, the same "
        "English name the label uses — a sight, museum, market, church, park or similar; no "
        "restaurant, neighbourhood or street.\n"
        "- local_title: the title of the venue's Wikipedia article in the local language; "
        "local names go here only.\n"
        "- When `not_scheduled_yet` lists something they asked for that could be done in the "
        "slot, make the first options that, labelled plainly as that, with the square, park or "
        "building it is held in as the venue.\n"
        "- It must be operating, normally open on that day at that time, close to that day's "
        "other stops, and suit what this traveller asked for.\n"
        "- cost_eur: plain number per person. note: 1-2 short sentences for the traveller on "
        "what to do there; never mention the place it replaces.\n"
    )
    on, towns = dates.day_dates(prof), places.town_words(prof.get("destination"))
    slots = [{"slot": n, "day": day.get("day"),
              "date": dates.long(on[day["day"]]) if day.get("day") in on else "",
              "town": _day_town(day, prof), "time": item.get("time"),
              "duration_min": item.get("duration_min"), "repeated": item.get("venue"),
              "that_day": [i.get("name") for i in day.get("items", []) if i is not item]}
             for n, (day, item, _) in enumerate(repeats, 1)]
    itinerary = {f"day {d.get('day')}": [i["venue"] for i in d.get("items", [])
                                         if i.get("venue")] for d in plan.get("days", [])}
    user = json.dumps({"traveller": schemas.compact_profile(prof),
                       "their_request": prof.get("request") or "",
                       "not_scheduled_yet": [r for r in prof.get("priorities") or []
                                             if audit.check_requests(plan, [r], towns)],
                       "slots": slots,
                       "itinerary": itinerary, "refused": refused}, ensure_ascii=False)
    turn = _chat_json([{"role": "system", "content": sys}, {"role": "user", "content": user}],
                      temperature=0.4, max_tokens=700 + 500 * len(slots))
    out = {}
    for raw in schemas._as_list(schemas.as_obj(turn).get("slots")):
        raw = schemas.as_obj(raw)
        out[schemas._as_int(raw.get("slot"), 0)] = schemas._as_list(raw.get("options"))
    _trace(steps, "ReAct Planner", {"action": "replace_repeated_stops", "slots": slots},
           {"suggestions": out})
    return out


# A source saying a place is shut, for good or for now. Days off ("closed on Mondays") are
# the opening hours' business.
_REPORTED_SHUT = re.compile(
    r"\b(?:(?:has been|have been|is|are|remains?|currently|now|temporarily|permanently)\s+"
    r"(?:\w+\s+)?closed\s+(?:since|for|until|due|to (?:visitors|the public))|"
    r"closed since \d{4}|(?:temporarily|permanently|currently|indefinitely) closed|"
    r"closed (?:for|due to) (?:\w+ )?(?:renovation|reconstruction|refurbishment|restoration)|"
    r"(?:is|currently|still) under (?:renovation|reconstruction))\b", re.IGNORECASE)


# The same in the search's own summary, whose first sentence gives the place's status; later
# ones speak of a hall, a holiday or a fountain.
_SAID_SHUT = re.compile(
    r"\b(?:(?:is|are|remains?|has been|have been) (?:\w+ ){0,2}closed\b(?!\s+(?:on|every|each|mon|tue|"
    r"wed|thu|fri|sat|sun|at|from|between|during|in the|today|tonight|for the (?:day|night)))|"
    r"closed (?:since|due|for(?! the (?:day|night)))|"
    r"no longer (?:open|operat\w+|exists?))", re.IGNORECASE)


def _reported_shut(venue, town):
    """What the web says when it says a place is shut, or ''.

    The search is asked outright. Looking for set phrases in whatever pages came back found
    the Museum of Applied Arts closed one hour and not the next, and took "Building A is
    under reconstruction" for the whole National Gallery; that is kept for when there is no
    answer.

    For a place about to be ADDED, so any such report is enough: there are other suggestions.
    Taking a stop out needs far more (_verified_closures). The map is no evidence either way:
    live, it confirmed the Museum of Applied Arts, with opening hours, years after it closed
    for renovation in 2017.
    """
    answer = schemas.clean_text(schemas.as_obj(run_tool("search_tool", {
        "query": f"Is {venue} in {town} open to visitors now, or is it closed?"})).get("answer"))
    if answer:
        first = _first_sentence(answer)
        return first if _SAID_SHUT.search(first) else ""
    towns = places.town_words(town)
    for source in venue_status_sources(venue, town) or []:
        content = source.get("content") or ""
        if places.mentions(venue, f"{source.get('title')} {content[:300]}", towns) \
                and _REPORTED_SHUT.search(content):
            return source.get("url") or "a web source"
    return ""


def _label_fits(name, venue, towns):
    """Whether an item's label is about its venue: "Visit the House of Hungarian Art Nouveau"
    came with the venue "Museum of Applied Arts", another museum."""
    words, _ = places.describe(venue, towns)
    have = places.tokens(name)
    return places.names_stop(venue, name, towns) or any(w in have for w in words)


def _held_at(venue, prof):
    """The place something they asked for is held in: "Vörösmarty Square" for "Vörösmarty
    Square Christmas Market". The event is seasonal and not on the map; the square is. The
    venue as given when it is not such an event, or names nothing else."""
    towns = places.town_words(prof.get("destination"))
    for request in prof.get("priorities") or []:
        for words in audit._request_parts(request, towns):
            rest = [w for w in venue.split()
                    if not any(audit._stem(t) in words for t in places.tokens(w))]
            named = {audit._stem(t) for t in places.tokens(venue)}
            if len(words) > 1 and words <= named and places.tokens(" ".join(rest)):
                return " ".join(rest).strip(" ,-–—")
    return venue


def _accepted_replacement(options, plan, prof, day, item, avoid, refused):
    """The first suggested place that holds up, as (new item, its map lookup, its local
    title), or None.

    Checked in code, in this order: it is a place to visit, and its label is about it; the
    full itinerary does not have it; it was not left out earlier as closed; the map confirms
    it in the day's town, under a name the itinerary does not have either; it is open for
    the whole slot, where its hours are known; and no web source reports it shut. One with
    known hours is preferred over one without. Every place turned down is added to `refused`
    with the reason, for the next round of suggestions.
    """
    town = _day_town(day, prof)
    start, length = audit._minutes(item.get("time")), int(item.get("duration_min") or 0)
    date = dates.day_dates(prof).get(day.get("day"))
    candidates, titles = [], {}
    for raw in options:
        one = schemas.validate_draft_plan({"days": [{"day": day.get("day"), "items": [raw]}]})
        if not one:
            continue
        new = one["days"][0]["items"][0]
        new["venue"] = venue = _held_at(new["venue"], prof)
        title = schemas.clean_text(schemas.as_obj(raw).get("local_title"))
        where = (_already_in_plan(venue, plan, prof, town, skip=item, title=title,
                                  event=_is_event(new)) if venue else "")
        if not _is_main_stop(new, prof, town) or _base_or_journey(new):
            refused[venue or new["name"]] = "not one place to visit"
        elif new["name"] and not _label_fits(new["name"], venue,
                                             places.town_words(prof.get("destination"), town)):
            refused[venue] = f"labelled as another place ({new['name']})"
        elif where:
            refused[venue] = f"already on {where}"
        elif _same_stop(venue, item.get("venue") or "", prof, town):
            refused[venue] = "the repeated stop itself"
        elif any(_same_stop(venue, a, prof, town) for a in avoid):
            refused[venue] = "closed"
        elif not any(_same_stop(venue, c["venue"], prof, town) for c in candidates):
            candidates.append(new)
            titles[venue] = title
    found = _in_parallel([lambda v=c["venue"]: run_tool("maps_tool", {"query": v, "near": town})
                          for c in candidates], PLACE_CHECK_SECONDS)
    known, unknown = [], []           # by whether the opening hours are known
    for new, hit in zip(candidates, found):
        venue, place = new["venue"], _matched_place(hit)
        if not place:
            refused[venue] = "not confirmed on the map"
            continue
        where = _already_in_plan(place["name"], plan, prof, town, skip=item,
                                 event=_is_event(new))
        if where:
            refused[venue] = f"already on {where}, under another name"
            continue
        spec = place.get("open_hours")
        spans = (audit.hours_on(spec, date.weekday(), date)
                 if spec and date is not None and start is not None else None)
        if spans is not None and not any(o <= start and start + length <= c for o, c in spans):
            refused[venue] = "not open in that slot"
            continue
        ready = ({**item, "name": new["name"] or f"Visit {venue}", "venue": venue,
                  "venue_from": "", "note": new["note"], "cost_eur": new["cost_eur"]},
                 {**hit, "query": venue, "near": town})
        for mark in ("unconfirmed", "address_note", "cost_missing"):
            ready[0].pop(mark, None)
        (unknown if spans is None else known).append(ready)
    for new, hit in known + unknown:
        shut = _reported_shut(new["venue"], town)
        if not shut:
            return new, hit, titles.get(new["venue"], "")
        refused[new["venue"]] = f"reported closed ({shut})"
    return None


def _settle_names(plan, verdict, prof, steps, lookups, hours_seen, coords_seen, asked, **kw):
    """After a review: learn the stops' local titles, check which stops are another under a
    second name, and replace those. Returns the plan; `verdict` is brought up to date with
    it. `asked` keeps the pairs already checked this turn."""
    before = _duplicate_stops(plan, prof)
    plan = _learn_names(plan, verdict.get("local_names"), prof, coords_seen)
    if not _expired(kw.get("deadline"), reserve=_REPEAT_RESERVE_SECONDS):
        one = _confirm_same_places(plan, prof, coords_seen, asked, lookups, kw.get("run_id"))
        if one:
            plan = {**plan, "local_names": {**(plan.get("local_names") or {}), **one}}
    if _duplicate_stops(plan, prof) == before:
        return plan
    plan = _replace_repeats(plan, prof, steps, lookups, hours_seen, coords_seen, **kw)
    left = _still_true(verdict["must_fix"], plan, prof)
    left += [d for d in _duplicate_stops(plan, prof) if d not in left]
    if left or verdict.get("answered"):
        verdict.update(must_fix=left, verdict="FAIL" if left else "PASS")
    return plan


def _put_in_place(day, item, new):
    """The day's items with `item` replaced, and journeys to or from it re-pointed. Items
    that do not change stay the same objects: another of them may be the next repeat."""
    old, out = _plain(item.get("venue")), []
    for i in day.get("items", []):
        if i is item:
            i = new
        elif _base_or_journey(i) and _plain(i.get("venue")) == old:
            i = {**i, "venue": new["venue"], "name": f"Travel to {new['venue']}"}
        elif i.get("venue_from") and _plain(i["venue_from"]) == old:
            i = {**i, "venue_from": new["venue"]}
        out.append(i)
    return out


def _replace_repeats(plan, prof, steps, lookups, hours_seen, coords_seen=None, avoid=(),
                     notes=None, run_id=None, deadline=None):
    """The plan with each repeated stop replaced by a place it does not have anywhere.

    Observed: "continue" on "Day 5 repeats Museum of Fine Arts from day 2" swapped in House
    of Terror, already on day 3, and the next "continue" the National Museum, already on day
    1 — in 6 of 8 tries a stop the plan had, always one from the list of opening hours the
    repair is given. Asking for a whole new plan and reporting the new repeat afterwards
    accepts it either way. Here only the slot is filled, and a suggestion goes in only after
    it is checked against the full itinerary, the map and its hours. When none holds up the
    stop stays as it was, and is still reported.
    """
    refused = {}
    for _ in range(_REPEAT_ROUNDS):
        repeats = _repeats(plan, prof)
        if not repeats or _expired(deadline, reserve=_REPEAT_RESERVE_SECONDS):
            break
        try:
            options = _suggest_replacements(plan, prof, repeats, refused, steps)
        except Exception as e:  # noqa: BLE001 — the repeat stays reported; the plan is sound
            obs.log("replace_repeats_failed", run_id=run_id, error=type(e).__name__)
            break
        replaced = {}
        for n, (day, item, earlier) in enumerate(repeats, 1):
            got = _accepted_replacement(options.get(n) or [], plan, prof, day, item, avoid,
                                        refused)
            if not got:
                continue
            new, hit, title = got
            # Put in at once, so the next slot is checked against it too.
            days = [{**d, "items": _put_in_place(d, item, new)}
                    if d.get("day") == day.get("day") else d for d in plan["days"]]
            plan = {**plan, "days": days, "total_cost_eur": sum(
                i.get("cost_eur", 0) for d in days for i in d["items"])}
            if title:
                plan = _learn_names(plan, {new["venue"]: title}, prof, coords_seen)
            lookups.append({"query": new["venue"], "near": hit["near"], "status": "match",
                            "name": hit["place"]["name"], "by": "check"})
            _remember_hours(hours_seen, hit, coords_seen)
            replaced[f"day {day.get('day')}: {item.get('venue')}"] = new["venue"]
            if notes is not None:
                alias = ("" if _same_stop(earlier[0], item["venue"], prof)
                         else f" as {earlier[0]}")
                notes.append(f"Day {day.get('day')}: {new['venue']} replaces "
                             f"{item.get('venue')}, which is already on day {earlier[1]}{alias}.")
        obs.log("repeats_replaced", run_id=run_id, replaced=replaced, refused=refused)
    return plan


_REPLACED_NOTE = re.compile(r"^Day (?P<day>\d+): (?P<venue>.+?) replaces .+, which is already "
                            r"on day \d+(?: as .+)?\.$")
_MOVED_NOTE = re.compile(r"^(?P<venue>.+?) is on day (?P<day>\d+) (?:only:|\()")


def _current_notes(notes, plan):
    """`notes` without those about a replaced or moved stop that a later rewrite took off
    that day: live, "Museum of Hungarian Agriculture replaces House of Terror" was shown over
    a day that had become a trip to Szentendre."""
    out = []
    for note in notes:
        m = _REPLACED_NOTE.match(note) or _MOVED_NOTE.match(note)
        if not m or any(_plain(i.get("venue")) == _plain(m.group("venue"))
                        for d in plan.get("days", []) if d.get("day") == int(m.group("day"))
                        for i in d.get("items", [])):
            out.append(note)
    return out


# Issues code can settle by looking at the plan: a repeat, an early hotel check-in.
_REPEAT_ISSUE = re.compile(r" repeats .+ from day \d+(?: under another name)? — keep it on one day")
_CHECKIN_ISSUE = re.compile(r"\bearly\s+check[\s-]?in\b", re.IGNORECASE)
_REQUEST_ISSUE = re.compile(r'^You asked for ".+", but nothing in the itinerary is scheduled')


def _still_true(issues, plan, prof):
    """`issues` without those about a repeat or an early check-in the plan does not have.

    A saved warning, or the review's own wording of one, outlives its cause otherwise: "free
    time before check-in" stayed flagged through two repairs.
    """
    repeats, early = _duplicate_stops(plan, prof), audit.check_checkin(plan, prof)
    requests = _missing_requests(plan, prof)
    return [i for i in issues
            if (i in repeats if _REPEAT_ISSUE.search(i or "") else True)
            and (i in requests if _REQUEST_ISSUE.search(i or "") else True)
            and (bool(early) if _CHECKIN_ISSUE.search(i or "") else True)]


def _move_closed_stops(plan, prof, hours_seen, notes=None):
    """Move each stop off a day it is closed, in code, where the hours allow. Returns the plan.

    Observed: told a museum was closed on Monday, the repair step fixed it in 4 of 8 live
    attempts; otherwise it swapped in another museum closed on Mondays, or copied stops onto
    other days. Which day a stop is open is arithmetic over hours already looked up, so:

      * a stop that is also on a day it is open loses its copy on the closed day;
      * otherwise it swaps time slots with a stop on another day in the same town, when each
        is open in the other's slot and each slot has room for the other's length — the
        other stop's hours must be known, since an unknown could be closed too.

    Anything else is left for the repair step and, failing that, shown as a warning. Only a
    day the hours say the place is closed all day is handled; a stop open that day but at
    other hours stays the repair step's.
    """
    on = dates.day_dates(prof)
    lookup = {k.strip().lower(): v for k, v in (hours_seen or {}).items() if v}
    if not on or not lookup:
        return plan
    days = [{**d, "items": [dict(i) for i in d.get("items", [])]} for d in plan.get("days", [])]

    def spans(item, day):
        spec = lookup.get((item.get("venue") or "").strip().lower())
        date = on.get(day.get("day"))
        if not audit.venue_hours_apply(item):
            return None                # a Christmas market is not open the church's hours
        return audit.hours_on(spec, date.weekday(), date) if spec and date else None

    def fits(item, day, start):
        """Open on `day` for the whole of `item`'s length from `start`; False if unknown."""
        hours = spans(item, day)
        end = start + int(item.get("duration_min") or 0)
        return bool(hours) and any(o <= start and end <= c for o, c in hours)

    def room(day, index):
        """Minutes from this item's start to the next timed item's (or 23:00)."""
        start = audit._minutes(day["items"][index].get("time"))
        later = [m for m in (audit._minutes(i.get("time")) for i in day["items"][index + 1:])
                 if m is not None and m >= start]
        return (min(later) if later else 23 * 60) - start

    def town_of(day):
        return _plain(_day_town(day, prof).split(",")[0])

    moved = []
    for day in days:
        town = _day_town(day, prof)
        for index, item in enumerate(list(day["items"])):
            if item not in day["items"] or not _is_main_stop(item, prof, town) \
                    or _base_or_journey(item) or spans(item, day) != []:
                continue
            venue, when = item["venue"], dates.short(on[day["day"]])
            # Already on a day it is open: this copy goes.
            kept = next((d for d in days if d is not day and any(
                _same_stop(venue, i.get("venue") or "", prof, town)
                and fits(i, d, audit._minutes(i.get("time")) or 0) for i in d["items"])), None)
            if kept is not None:
                day["items"].remove(item)
                moved.append(f"{venue} is on day {kept['day']} only: it is closed on day "
                             f"{day['day']} ({when}).")
                continue
            here = day["items"].index(item)
            start = audit._minutes(item.get("time"))
            if start is None:
                continue
            others = sorted((d for d in days if d is not day and town_of(d) == town_of(day)),
                            key=lambda d: abs((d.get("day") or 0) - (day.get("day") or 0)))
            for other in others:
                if any(_same_stop(venue, i.get("venue") or "", prof, town)
                       for i in other["items"]):
                    continue
                swap = next((k for k, cand in enumerate(other["items"])
                             if _is_main_stop(cand, prof, town) and not _base_or_journey(cand)
                             and audit._minutes(cand.get("time")) is not None
                             and not any(_same_stop(cand["venue"], i.get("venue") or "",
                                                    prof, town) for i in day["items"])
                             and fits(item, other, audit._minutes(cand.get("time")))
                             and fits(cand, day, start)
                             and int(item.get("duration_min") or 0) <= room(other, k)
                             and int(cand.get("duration_min") or 0) <= room(day, here)), None)
                if swap is None:
                    continue
                cand = other["items"][swap]
                other["items"][swap] = {**item, "time": cand["time"]}
                day["items"][here] = {**cand, "time": item["time"]}
                moved.append(f"{venue} is on day {other['day']} "
                             f"({dates.short(on[other['day']])}) rather than day {day['day']} "
                             f"({when}), when it is closed; {cand['venue']} took its place.")
                break
    if not moved:
        return plan
    if notes is not None:
        notes.extend(m for m in moved if m not in notes)
    return {**plan, "days": days}


def _saved_lookups(plan, prof):
    """The checks a saved plan's stops already had, as (lookups, evidence), so a "continue"
    looks up only the stops its fix adds.

    The plan keeps each stop's outcome as its mark: unmarked stops count as confirmed and
    marked ones as tried and not confirmed — and, with their sources already judged when the
    plan was made, they are not searched again. A seeded match carries no matched name, so
    it confirms only its own stop, never a new one with a similar name.
    """
    lookups, evidence = [], {}
    for day in plan.get("days", []):
        town = _day_town(day, prof)
        for item in day.get("items", []):
            if not _is_main_stop(item, prof, town):
                continue
            venue = item["venue"]
            failed = bool(item.get("unconfirmed"))
            lookups.append({"query": venue, "near": town, "name": "", "by": "saved",
                            "status": "no_match" if failed else "match"})
            if failed:
                evidence.setdefault(_plain(venue), {"venue": venue, "town": town,
                                                    "sources": []})
    return lookups, evidence


def _localise(tool, tool_input, prof):
    """Fill in the destination on a place lookup that did not name one.

    A bare "Colosseum" resolves to a hamlet in Australia. The planner knows the destination
    and usually omits it as obvious, so supplying it here turns a wrong answer into a right
    one without costing a turn to notice and retry.
    """
    if tool != "maps_tool" or not isinstance(tool_input, dict):
        return tool_input
    destination = (prof.get("destination") or "").strip()
    if not destination or tool_input.get("near"):
        return tool_input
    return {**tool_input, "near": destination}


def _matched_place(observation):
    """The place a maps_tool lookup confirmed, or None for anything short of a match."""
    if not isinstance(observation, dict) or observation.get("status") != "match":
        return None
    place = observation.get("place")
    return place if isinstance(place, dict) and place.get("name") else None


def _remember_hours(cache, observation, coords_cache=None):
    """Record what a confirmed maps_tool match returned, keyed by venue name.

    Only a match counts: hours from a result that is not the place asked for are some other
    place's hours. Only actual hours are kept in `cache`: a venue OpenStreetMap has not
    tagged is unknown, and storing None would make the checker treat unknown as checked.
    Coordinates are kept separately and are free — they came back with the same response, so
    the routing pass later can reuse them instead of geocoding again.

    Keyed by the matched name and by the name the planner asked for, since the plan may use
    either: "Hunyadi Square Market" is confirmed as "Hunyadi téri vásárcsarnok".
    """
    place = _matched_place(observation)
    if not place:
        return
    query = observation.get("query") or ""
    near = observation.get("near") or ""
    keys = dict.fromkeys(k for k in (place["name"], query, places.strip_town(query, [near]))
                         if k)
    for key in keys:
        if cache is not None and place.get("open_hours"):
            cache.setdefault(key, place["open_hours"])
        if coords_cache is not None and place.get("lat") is not None \
                and place.get("lon") is not None:
            coords_cache.setdefault(key, (place["lat"], place["lon"]))


# ---------- Places a lookup could not confirm ----------
def _is_main_stop(item, prof, town=""):
    """A place the traveller is sent to see. Meals, free time and journeys point at an area
    by design, as does a neighbourhood or the town itself ("Jewish Quarter", "Budapest city
    center", "Eger"); and the traveller's own lodging or start and end points are theirs to
    know."""
    venue, name = item.get("venue") or "", item.get("name")
    if not venue or audit.is_meal(name) or audit.is_flexible(name) or _is_transfer(name):
        return False
    if places.is_area(venue, places.town_words(prof.get("destination"), town)):
        return False
    own = {_plain(prof.get(k)) for k in ("lodging", "start_point", "end_point") if prof.get(k)}
    return _plain(venue) not in own


def _lookup_state(venue, lookups, destination=""):
    """"confirmed" if a map lookup confirmed this stop, "failed" if one was tried and none
    confirmed it, None if none was made for it.

    Confirmed by a match for the same name, or by a matched name that is the stop's in
    another language ("Hunyadi Square Market" / "Hunyadi téri vásárcsarnok"). Each lookup is
    judged against its own town, so a day-trip stop confirmed around Eger stays confirmed in
    a Budapest trip.
    """
    tried = False
    for lk in lookups or ():
        towns = places.town_words(lk.get("near"), destination)
        # A retry under a local name is made for a stop by name ("for"): "Lehel Csarnok"
        # answers for "Lehel Market" though the two share only one word.
        asked = places.same_place(venue, lk["query"], towns) or bool(
            lk.get("for") and places.same_place(venue, lk["for"], towns))
        if lk["status"] == "match":
            # Another lookup's place answers for this stop only if the stop has a word of
            # its own to match: live, the match for "Buda Castle" was confirming "Citadella",
            # whose only word just means a castle.
            distinctive = bool(places.describe(venue, towns)[0])
            if asked or (distinctive and lk.get("name")
                         and places.name_matches(venue, lk["name"], towns)):
                return "confirmed"
        elif asked:
            tried = True
    return "failed" if tried else None


def _day_town(day, prof, lookups=()):
    """Where a day is spent: the planner's `town` for it, else the town of a lookup the
    planner made for one of its stops away from the destination (a day trip it did not
    label), else the destination."""
    destination = prof.get("destination") or ""
    if day.get("town"):
        return day["town"]
    home = _plain(destination.split(",")[0])
    for item in day.get("items", []):
        for lk in lookups or ():
            near = lk.get("near") or ""
            if (near and _plain(near.split(",")[0]) != home and item.get("venue")
                    and places.same_place(item["venue"], lk["query"],
                                          places.town_words(near, destination))):
                return near
    return destination


def _mark_unconfirmed(plan, lookups, prof, evidence=None):
    """Flag each main stop a map lookup tried and could not confirm. Returns (plan, venues).

    Lookups come from the planner, which decides what to do with a no_match (retry under the
    local name, check the place with a web search, replace it, or keep it), and from the
    check after drafting, which looks up the stops the planner did not. This records the
    outcome, so a stop kept without a match reaches the traveller marked as unconfirmed
    rather than looking as checked as the rest.

    A stop can also be on the map while something else operates at its address — the
    building still carries the market's name, the map lists a museum inside. Without a
    source confirming it closed, the stop is kept, with a note saying what the map lists.
    """
    destination = prof.get("destination") or ""
    flagged, days = [], []
    for day in plan.get("days", []):
        town = _day_town(day, prof, lookups)
        items = []
        for item in day.get("items", []):
            item = {k: v for k, v in item.items() if k not in ("unconfirmed", "address_note")}
            venue = item.get("venue") or ""
            if lookups and _is_main_stop(item, prof, town):
                if _lookup_state(venue, lookups, destination) == "failed":
                    item["unconfirmed"] = True
                    flagged.append(venue)
                note = _address_note((evidence or {}).get(_plain(venue)))
                if note:
                    item["address_note"] = note
            items.append(item)
        days.append({**day, "items": items})
    return {**plan, "days": days}, flagged


def _address_note(ev):
    """The traveller's note when the map lists something else at a stop's address."""
    found = (ev or {}).get("address") or {}
    if found.get("operating") is not False or not found.get("others"):
        return ""
    return (f"The map now lists {_and_list(found['others'][:2])} at {found['label']} — check "
            "that this stop still operates before you go.")


def _and_list(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" and {names[-1]}"


# ---------- After the draft: stops the planner did not look up ----------
# The planner chooses what to look up, and a run that looks up nothing confirms nothing: one
# put "Hold Street Market" in day 3 straight from a web page. So once a draft exists, every
# main stop no lookup was made for is looked up here, in code, around its day's town. These
# run in parallel and cost no model call. Bounded by their own clock, like the routing pass.
PLACE_CHECK_SECONDS = int(os.environ.get("PLACE_CHECK_SECONDS", "12"))
_MAX_PLACE_CHECKS = 12
# Skipped when less than this is left: the review and a fix matter more than the check.
_PLACE_CHECK_RESERVE_SECONDS = 60


def _in_parallel(calls, timeout):
    """Run zero-argument callables concurrently. Results in order; None for any that failed
    or had not finished when `timeout` ran out."""
    if not calls:
        return []
    pool = ThreadPoolExecutor(max_workers=min(6, len(calls)))
    futures = [pool.submit(call) for call in calls]
    wait(futures, timeout=max(0.1, timeout))
    pool.shutdown(wait=False, cancel_futures=True)
    out = []
    for future in futures:
        try:
            out.append(future.result(timeout=0) if future.done() else None)
        except Exception:  # noqa: BLE001 — a failed lookup is "no result", never a lost turn
            out.append(None)
    return out


def _check_places(plan, prof, lookups, evidence, hours_seen=None, coords_seen=None,
                  run_id=None, deadline=None):
    """Look up the main stops nobody looked up, then find web sources on the ones no lookup
    confirmed. Fills `lookups` and `evidence` in place; changes nothing in the plan.

    The sources are for the reviewer, which says whether any of them states that a stop
    has closed or changed use (see _verified_closures). Each venue is searched once per run.
    """
    if _expired(deadline, reserve=_PLACE_CHECK_RESERVE_SECONDS):
        obs.log("place_check_skipped", run_id=run_id)
        return
    started = time.monotonic()
    destination = prof.get("destination") or ""

    def stops():
        for day in plan.get("days", []):
            town = _day_town(day, prof, lookups)
            for item in day.get("items", []):
                if _is_main_stop(item, prof, town):
                    yield item["venue"], town

    todo = {}
    for venue, town in stops():
        if _lookup_state(venue, lookups, destination) is None:
            todo.setdefault((_plain(venue), _plain(town)), (venue, town))
    jobs = list(todo.values())[:_MAX_PLACE_CHECKS]
    results = _in_parallel([lambda v=v, t=t: run_tool("maps_tool", {"query": v, "near": t})
                            for v, t in jobs], PLACE_CHECK_SECONDS)
    checked = []
    for (venue, town), out in zip(jobs, results):
        if out is None:
            out = {"status": "error", "error_type": "timeout"}
        if out.get("status") not in ("match", "no_match", "error") \
                or out.get("error_type") == "bad_input":
            continue
        checked.append({"query": venue, "near": town, "status": out["status"],
                        "name": (out.get("place") or {}).get("name") or "", "by": "check"})
        _remember_hours(hours_seen, {**out, "query": venue, "near": town}, coords_seen)
    lookups.extend(checked)

    need = {}
    for venue, town in stops():
        key = _plain(venue)
        if key not in evidence and _lookup_state(venue, lookups, destination) == "failed":
            need.setdefault(key, (venue, town))

    def left():
        return PLACE_CHECK_SECONDS - (time.monotonic() - started)

    found = _in_parallel([lambda v=v, t=t: venue_status_sources(v, t)
                          for v, t in need.values()], left()) if left() > 1 else []
    fresh = []
    for (key, (venue, town)), sources in zip(need.items(), found):
        if sources is not None:             # not finished in time: try again next pass
            evidence[key] = {"venue": venue, "town": town, "sources": sources}
            fresh.append(key)

    retried = _retry_local_names(evidence, fresh, lookups, hours_seen, coords_seen, left)
    _check_addresses(evidence, retried, destination, left)
    obs.log("places_checked_after_draft", run_id=run_id, looked_up=len(jobs),
            matched=sum(1 for lk in checked if lk["status"] == "match"),
            no_match=[lk["query"] for lk in checked if lk["status"] == "no_match"],
            errors=[lk["query"] for lk in checked if lk["status"] == "error"],
            sources_for=[v for v, _ in need.values()],
            retried={evidence[k]["venue"]: evidence[k].get("local_name") for k in retried},
            confirmed_by_retry=[evidence[k]["venue"] for k in retried
                                if evidence[k].get("confirmed_as")],
            at_address={evidence[k]["venue"]: evidence[k]["address"] for k in retried
                        if evidence[k].get("address")},
            seconds=round(time.monotonic() - started, 1))


# A suggested day trip farther than this from the destination is not a day trip.
DAY_TRIP_MAX_KM = int(os.environ.get("DAY_TRIP_MAX_KM", "300"))


def _check_day_trip(plan, prof, city_coords=None, run_id=None):
    """Check the planner's optional day trip, or drop it.

    Dropped when its town cannot be found, is the destination itself, or is too far for a
    day. Its stops are looked up around that town — the trip's own location, not the
    destination's — and any that no lookup confirms are listed as unconfirmed.
    """
    trip = plan.get("day_trip")
    if not trip:
        return plan
    rest = {k: v for k, v in plan.items() if k != "day_trip"}
    town = trip["town"]
    where = _safe_geocode(town)
    reason = None
    if not where:
        reason = "town not found"
    elif _plain(town.split(",")[0]) == _plain((prof.get("destination") or "").split(",")[0]):
        reason = "the destination itself"
    elif city_coords and audit.km_between(float(city_coords["lat"]), float(city_coords["lon"]),
                                          float(where["lat"]), float(where["lon"])) \
            > DAY_TRIP_MAX_KM:
        reason = f"more than {DAY_TRIP_MAX_KM} km away"
    if reason:
        obs.log("day_trip_dropped", run_id=run_id, town=town, reason=reason)
        return rest
    stops = trip.get("stops") or []
    results = _in_parallel([lambda s=s: run_tool("maps_tool", {"query": s, "near": town})
                            for s in stops], PLACE_CHECK_SECONDS)
    unconfirmed = [s for s, r in zip(stops, results)
                   if not isinstance(r, dict) or r.get("status") != "match"]
    obs.log("day_trip_checked", run_id=run_id, town=town, stops=stops, unconfirmed=unconfirmed)
    checked = {k: v for k, v in trip.items() if k != "unconfirmed"}
    if unconfirmed:
        checked["unconfirmed"] = unconfirmed
    return {**rest, "day_trip": checked}


def _retry_local_names(evidence, keys, lookups, hours_seen, coords_seen, left):
    """One more map lookup per failed stop, under a local name its sources give.

    "Lehel Market" is not on the map; "Lehel Csarnok" is, and a source says that is its name.
    The retry is recorded for the stop ("for"), so a match confirms it. Returns the keys
    that were retried.
    """
    jobs = []
    for key in keys:
        ev = evidence[key]
        names = places.local_names(ev["venue"], [f"{s['title']} {s['content']}"
                                                 for s in ev["sources"]])
        if names:
            ev["local_name"] = names[0]
            jobs.append(key)
    outs = _in_parallel([lambda k=k: run_tool("maps_tool", {"query": evidence[k]["local_name"],
                                                            "near": evidence[k]["town"]})
                         for k in jobs], left()) if jobs and left() > 1 else []
    retried = []
    for key, out in zip(jobs, outs):
        ev = evidence[key]
        if not out or out.get("status") not in ("match", "no_match", "error") \
                or out.get("error_type") == "bad_input":
            continue
        retried.append(key)
        place = out.get("place") or {}
        lookups.append({"query": ev["local_name"], "near": ev["town"], "status": out["status"],
                        "name": place.get("name") or "", "by": "retry", "for": ev["venue"]})
        if out["status"] == "match":
            ev["confirmed_as"] = place.get("name")
            ev["spot"] = {"lat": place.get("lat"), "lon": place.get("lon"),
                          "label": place.get("street") or place.get("address") or "",
                          "street": place.get("street") or "",
                          "housenumber": place.get("housenumber") or "",
                          "category": place.get("category") or ""}
            _remember_hours(hours_seen, {**out, "query": ev["venue"], "near": ev["town"]},
                            coords_seen)
    return retried


def _check_addresses(evidence, keys, destination, left):
    """What operates at the address of each stop a retry put on the map.

    A match confirms a place and where it is, not that it still operates: "Belvárosi Piac"
    matches as the building at Hold utca 13, and the map lists the Light Art Museum there,
    and no market. `operating` is True when something of the stop's own kind is there —
    the matched place itself, as Lehel Csarnok is a marketplace — False when only places of
    other kinds share its street address, None when the map cannot say.

    Only for a building, one with a house number: a promenade has none, and the hotels along
    it replace nothing. Places at a neighbouring address are not at this one, and cafés and
    food stalls share buildings with markets all the time, so neither counts as a replacement.
    """
    todo = []
    for key in keys:
        ev, spot = evidence[key], evidence[key].get("spot") or {}
        wanted = places.required_kinds(ev["venue"], places.town_words(destination, ev["town"]))
        if not wanted or spot.get("lat") is None:
            continue
        if places.kinds_of_categories([spot["category"]]) & wanted:
            ev["address"] = {"label": spot["label"], "operating": True, "others": []}
        elif spot.get("housenumber"):
            todo.append((key, wanted))
    outs = _in_parallel([lambda k=k: places_at(evidence[k]["spot"]["lat"],
                                               evidence[k]["spot"]["lon"])
                         for k, _ in todo], left()) if todo and left() > 0.5 else []
    for (key, wanted), here in zip(todo, outs):
        if here is None:
            continue
        spot = evidence[key]["spot"]
        same = [p for p in here if _plain(f"{p['street']} {p['housenumber']}") ==
                _plain(spot["street"])]
        listed = [(p["name"], places.kinds_of_categories(p["categories"])) for p in same]
        operating = any(kinds & wanted for _, kinds in listed)
        others = [name for name, kinds in listed
                  if kinds - {"food"} and not kinds & wanted]
        evidence[key]["address"] = {"label": spot["label"], "operating": operating,
                                    "others": list(dict.fromkeys(others))[:3]}


def _closure_candidates(plan, evidence, judged):
    """Stops still in the plan with sources the reviewer has not yet judged.

    A stop whose own kind the map lists at its address is operating, and is not asked about.
    Where the map lists something else there, the reviewer is told what.
    """
    present = {_plain(i.get("venue")) for d in plan.get("days", [])
               for i in d.get("items", []) if i.get("venue")}
    out = []
    for key, ev in evidence.items():
        found = ev.get("address") or {}
        if key in present and key not in judged and ev["sources"] \
                and found.get("operating") is not True:
            entry = {"venue": ev["venue"], "town": ev["town"],
                     "sources": [{"url": s["url"], "title": s["title"],
                                  "content": s["content"][:600]}
                                 for s in ev["sources"][:3]]}
            if found.get("others"):
                entry["map_at_its_address"] = (
                    f"At {found['label']} the map now lists {_and_list(found['others'])}, "
                    "and nothing of this stop's kind.")
            out.append(entry)
    return out[:4]


# Not evidence that a place closed: anyone can post there.
_UNRELIABLE_HOSTS = ("youtube.com", "youtu.be", "tiktok.com", "instagram.com", "facebook.com",
                     "reddit.com", "twitter.com", "x.com", "quora.com")
# The quote must say the change is permanent. "Closed on Mondays", "closed for renovation"
# and "temporarily closed" do not, and a stop is not removed over them.
_PERMANENT_CHANGE = re.compile(
    r"\b(permanently|demolish\w*|no longer|converted|now (?:houses?|home to|hosts)|"
    r"turned into|replaced by|ceased|defunct|former|repurposed|reopened as|"
    r"transformed into|closed (?:down|for good|in \d{4})|shut down|has (?:now )?closed|"
    r"went out of business)\b")


def _unreliable(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return "pinterest" in host or any(host == h or host.endswith("." + h)
                                      for h in _UNRELIABLE_HOSTS)


# Wording that says another place now uses the venue's building, without saying "closed":
# "the Light Art Museum ... housed in the historic Hold Street Market Hall".
_REUSE = re.compile(r"\b(housed in|houses|occupies|occupied by|is home to|in the (?:old|former|"
                    r"historic|restored|renovated))\b")


def _verified_closures(claims, evidence, destination=""):
    """The reviewer's closure claims that hold up against the sources it was shown.

    Each claim must cite one of that venue's sources by URL and quote it word for word; the
    source must name the venue and not be a site anyone can post to. Then either:

      * closed — the quote says the closure or change of use is permanent; or
      * replaced — the quote says another place now uses the building, and that place is of
        a different kind (a museum in a market hall): one the map lists at the venue's
        address, or one the quote names.

    Never when the map lists something of the venue's own kind at its address: that is the
    map saying it still operates, and a source about the market's restaurant closing must
    not remove the market. Anything short of this keeps the stop, marked as unconfirmed —
    removing a real place on a misread source is worse than keeping a doubtful one.
    """
    towns = places.town_words(destination)
    out = []
    for claim in claims or []:
        ev = next((e for e in evidence.values()
                   if places.same_place(claim["venue"], e["venue"],
                                        towns | places.town_words(e["town"]))), None)
        source = next((s for s in (ev or {}).get("sources", []) if s["url"] == claim["url"]),
                      None)
        if not source or _unreliable(source["url"]):
            continue
        found = ev.get("address") or {}
        if found.get("operating") is True:
            continue
        here = towns | places.town_words(ev["town"])
        text = " ".join(places.tokens(f"{source['title']} {source['content']}"))
        quote = " ".join(places.tokens(claim["quote"]))
        if len(quote) < 15 or quote not in text or not places.mentions(ev["venue"], text, here):
            continue
        now = (claim.get("now") or "").strip()
        if _PERMANENT_CHANGE.search(quote):
            change = "closed"
        elif now and _REUSE.search(quote) and _different_occupant(now, ev, found, quote, here):
            change = "replaced"
        else:
            continue
        listed = [n for n in found.get("others", [])
                  if now and (places.name_matches(now, n, here) or places.name_matches(n, now, here))]
        out.append({"venue": ev["venue"], "url": source["url"], "title": source["title"],
                    "quote": claim["quote"], "change": change, "now": now,
                    "now_on_map": listed[0] if listed else "",
                    "address": found.get("label", "") if listed else ""})
    return out


def _different_occupant(now, ev, found, quote, towns):
    """True when `now` is a different kind of place from the venue, and either the map lists
    it at the venue's address or the quote names it."""
    wanted = places.required_kinds(ev["venue"], towns)
    theirs = places.required_kinds(now, towns)
    if not wanted or not theirs or theirs & wanted:
        return False         # "modern architecture replaced the old market": still a market
    on_map = any(places.name_matches(now, n, towns) or places.name_matches(n, now, towns)
                 for n in found.get("others", []))
    return on_map or places.mentions(now, quote, towns)


def _remove_closed(plan, closed, destination=""):
    """The plan without stops a verified source says have closed, or journeys to them."""
    if not closed:
        return plan
    towns = places.town_words(destination)

    def gone(venue):
        return bool(venue) and any(
            places.same_place(venue, c["venue"], towns | places.town_words(c.get("town")))
            for c in closed)

    days = []
    for day in plan.get("days", []):
        items = []
        for item in day.get("items", []):
            if gone(item.get("venue")):
                continue
            if gone(item.get("venue_from")):
                item = {**item, "venue_from": ""}
            items.append(item)
        days.append({**day, "items": items})
    return {**plan, "days": days,
            "total_cost_eur": sum(i.get("cost_eur", 0) for d in days for i in d["items"])}


def _closure_note(closure):
    host = (urllib.parse.urlparse(closure["url"]).hostname or "").removeprefix("www.")
    note = (f"Left out {closure['venue']}: {closure['title'] or host} ({host}) says it has "
            "closed or changed use.")
    if closure.get("now_on_map") and closure.get("address"):
        note += f" The map now lists {closure['now_on_map']} at {closure['address']}."
    return note


def _days_phrase(numbers):
    if len(numbers) == 1:
        return f"day {numbers[0]}"
    return "days " + ", ".join(str(n) for n in numbers[:-1]) + f" and {numbers[-1]}"


def _drop_extra_days(plan, prof):
    """Take out, in place, the days after the last one asked for that have nothing in them.
    Returns their numbers.

    Live, the planner returned a seven-day trip as sixteen days, the last nine empty, and the
    itinerary showed "Day 8" to "Day 16" with nothing under them. An empty day within the trip
    stays: it is a day the plan is missing (audit.check_days), and is said to be."""
    total = int(prof.get("days") or 0)
    if total < 1:
        return []
    extra = [d.get("day") for d in plan.get("days", [])
             if not d.get("items") and isinstance(d.get("day"), int) and d["day"] > total]
    if extra:
        plan["days"] = [d for d in plan["days"] if d.get("day") not in extra or d.get("items")]
    return extra


def _flag_partial(plan, prof):
    """Record on the plan, in place, which requested days it has no plan for, after taking
    out empty days beyond the trip (_drop_extra_days).

    In place so the state every branch saves carries the flag, and the itinerary says it is
    partial each time it is shown. Returns the missing day numbers.
    """
    _drop_extra_days(plan, prof)
    missing = audit.missing_days(plan, prof)
    if missing:
        plan["partial"] = True
        plan["missing_days"] = missing
    else:
        plan.pop("partial", None)
        plan.pop("missing_days", None)
    return missing


def _carry_unconfirmed(old_plan, new_plan, days=None, add_only=False):
    """Keep the unconfirmed mark on stops that come through a fix or an edit unchanged.

    Matched by venue, so an item the edit replaced does not inherit the mark of the one it
    replaced, and one the model rewrote around the same venue keeps it. `days` limits this to
    the days that were rebuilt; the others came through as they were, mark included.
    `add_only` keeps marks the new plan already has — those a "continue" just found for the
    stops it added.
    """
    marked = {_plain(i.get("venue")) for d in old_plan.get("days", [])
              for i in d.get("items", []) if i.get("unconfirmed") and i.get("venue")}
    notes = {_plain(i.get("venue")): i["address_note"] for d in old_plan.get("days", [])
             for i in d.get("items", []) if i.get("address_note") and i.get("venue")}
    out = []
    for day in new_plan.get("days", []):
        if days is not None and day.get("day") not in days:
            out.append(day)
            continue
        items = []
        for item in day.get("items", []):
            if not add_only:
                item = {k: v for k, v in item.items()
                        if k not in ("unconfirmed", "address_note")}
            else:
                item = dict(item)
            key = _plain(item.get("venue"))
            if item.get("venue") and key in marked:
                item["unconfirmed"] = True
            if item.get("venue") and key in notes:
                item["address_note"] = notes[key]
            items.append(item)
        out.append({**day, "items": items})
    return {**new_plan, "days": out}


def _prices_for(prof):
    """Live local prices for the destination, or None.

    One search for the whole trip, fetched here rather than left to the planner. Costing a
    trip from model memory produces numbers that are years out of date, and looking each item
    up would cost a Thought/Action/Observation cycle per item. This is a single HTTP call
    that adds no LLM turns at all.

    Not cached: a stale price is the problem this exists to solve.
    """
    destination = (prof.get("destination") or "").strip()
    if not destination:
        return None
    year = datetime.date.today().year
    query = (f"{destination} typical tourist prices {year} coffee lunch dinner "
             "museum entry ticket public transport ticket")
    try:
        data = run_tool("search_tool", {"query": query})
    except Exception:
        return None                      # prices are a bonus; never block the plan
    if not isinstance(data, dict) or not data.get("ok") or data.get("fictive"):
        return None
    snippets = [x.get("content") for x in (data.get("snippets") or [])
                if isinstance(x, dict) and x.get("content")]
    if not (data.get("answer") or snippets):
        return None
    return {"summary": data.get("answer"), "sources": snippets[:3]}


def _forecast_for(prof, coords):
    """Compact daily forecast for the destination, or None.

    Fetched here, once, off the geocode we already did — so weather reaches the planner
    without it spending a tool turn asking for it.
    """
    if not coords:
        return None
    try:
        # Reuse the coordinates from the destination geocode rather than paying for another.
        data = run_tool("weather_tool", {"location": prof.get("destination", ""),
                                         "lat": coords.get("lat"), "lon": coords.get("lon")})
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("ok"):
        return None
    return [{"date": d.get("date"), "max_c": d.get("max_c"), "rain_pct": d.get("rain_pct")}
            for d in (data.get("daily") or [])[:8]]


# How far from the destination a looked-up place may be and still belong to the trip.
# Geoapify answers a query it cannot match with the nearest thing it CAN match, so a search
# for the 9/11 Memorial came back with the Oklahoma City National Memorial, and the salvage
# path put it in a New York itinerary. Generous enough for a day trip, tight enough to catch
# another state.
MAX_VENUE_KM = int(os.environ.get("MAX_VENUE_KM", "150"))


# Trips this long get one optional day trip suggested alongside the plan.
DAY_TRIP_MIN_DAYS = 5


def _dates_line(prof):
    """'Dates: Day 1 = Friday 17 December 2027; ...', or '' when the dates are not known."""
    on = dates.day_dates(prof)
    if not on:
        return ""
    return "Dates: " + "; ".join(f"Day {n} = {dates.long(d)}" for n, d in sorted(on.items()))


def _trip_context(prof):
    """What the planner needs that the profile states only implicitly. Goes in the user
    message, and only when it applies, so a trip without dates or an early arrival costs
    nothing extra.

      * The date of each day: weekly closing days and holiday hours depend on it. Without
        it, a Saturday visit to a market that closes at 16:00 on Saturdays looked fine.
      * A morning arrival: the planner wrote "check in at 10:00" for a flight landing at
        08:00. Hotels check guests in mid-afternoon.

    The optional day trip for a long trip is asked for separately (_day_trip_request).
    """
    out = []
    line = _dates_line(prof)
    if line:
        out.append(line + ". Use them for weekly closing days, opening hours and holidays.")
    arrival = dates.clock(prof.get("start_time"))
    if arrival is not None and arrival < 12 * 60:
        start = prof.get("start_point") or ""
        landing = "airport" in start.lower()
        # Live, "allow an hour after landing before the transfer" produced a day 1 that
        # began at the hotel and had no transfer at all, so the transfer is asked for.
        out.append(
            (f"Day 1 begins at {start} at {audit._hhmm(arrival)}. Make the transfer from there "
             "its own first item" if start else f"Arrival is at {audit._hhmm(arrival)}.")
            + (", starting about an hour after landing (passport control and bags)."
               if landing else "." if start else "")
            + " Hotel check-in is usually mid-afternoon: before then plan a luggage drop at "
              "the lodging, not a check-in, unless details say early check-in is arranged.")
    departure = _departure_line(prof)
    if departure:
        out.append(departure)
    if prof.get("request"):
        out.append("The traveller's request, in their own words (the profile above only "
                   f"summarises it):\n\"\"\"\n{prof['request']}\n\"\"\"")
    if prof.get("priorities"):
        out.append("They asked for each of these: " + "; ".join(prof["priorities"])
                   + ". Give each at least one item of its own on a day that suits it, labelled "
                   "so it is plainly that (a food market is not a Christmas market). Where it "
                   "asks for several or for places (\"markets\", \"cafés\"), spread a few "
                   "different ones over the trip.")
    return "".join(f"\n\n{x}" for x in out)


def _departure_line(prof):
    """When the last day must reach the end point, worked out from the departure: for an
    international flight 3 hours before it and never less than 2 h 30 min, otherwise 2 hours
    (audit.departure_rule). '' when the trip has no end point or end time.

    The planner was told "a 2-3h buffer" and left it to do the sum: live, the airport taxi
    arrived at 13:00 for a 14:00 flight. Given the arrival time it only has to subtract the
    transfer's travel time. The schedule is held to it in code either way (fit_departure).
    """
    end_point = prof.get("end_point") or ""
    departs = audit._clock_in(prof.get("end_time"))
    target, minimum, kind, assumed = audit.departure_rule(prof)
    if not end_point:
        return f"The trip ends at {audit._hhmm(departs)}: nothing after." if departs else ""
    what = f"{kind} flight" if kind else "departure"
    article = "an" if kind == "international" else "a"
    guess = " (taken to be international: its type was not given)" if assumed else ""
    if departs is None:
        return (f"The last day ends with {article} {what} from {end_point}{guess}: arrive "
                f"there {audit.span_text(target)} before it leaves, with nothing after.")
    line = (f"The last day ends with {article} {what} from {end_point} at "
            f"{audit._hhmm(departs)}{guess}. Arrive there by {audit._hhmm(departs - target)}, "
            f"{audit.span_text(target)} before departure")
    if minimum < target:
        line += f", and never after {audit._hhmm(departs - minimum)}"
    return line + (". Make the transfer there the last item, starting at that arrival time "
                   "minus its travel time; nothing after it.")


def _day_trip_request(prof):
    """The ask for one optional day trip on a long trip, or ''. Put last in the planner's
    message: live, placed among the other context, it was ignored."""
    days = int(prof.get("days") or 0)
    if days < DAY_TRIP_MIN_DAYS:
        return ""
    return (f"\n\nThis trip has {days} days. Your final draft_plan must ALSO include ONE "
            f"optional day trip from {prof.get('destination') or 'the destination'} that "
            'suits the traveller: "day_trip":{"town":"...","instead_of_day":<a day number it '
            'could replace>,"stops":["<searchable place names there>"],"note":"<what to do '
            'there, and how to get there with the travel time and cost>"}. Do not schedule it '
            "in the days unless the traveller asked for one.")


def _plan(prof, steps, feedback=None, run_id=None, deadline=None, draft=None,
          forecast=None, prices=None, hours_seen=None, coords_seen=None, city_coords=None,
          lookups=None):
    usage.set_module("ReAct Planner")
    sys = (
        "You are the ReAct Planner for a trip. Work in a Thought -> Action -> Observation loop.\n"
        "Tools:\n" + TOOL_CATALOG + "\n\n"
        "On EACH turn return ONLY JSON, one of:\n"
        '  {"thought":"...","tool":"<tool_name>","tool_input":{...}}\n'
        '  {"thought":"...","done":true,"draft_plan":{"days":[{"day":1,"title":"...","town":"",'
        '"items":[{"time":"09:00","name":"...","venue":"...","venue_from":"","duration_min":90,'
        '"cost_eur":0,"note":"..."}]}],"total_cost_eur":0,"day_trip":{...}}}\n\n'
        'FIELDS\n'
        '- venue: the exact searchable name of the place ("Charles Bridge", "Karlstejn '
        'Castle"). No descriptions, no "or similar". Empty only when the item happens '
        "nowhere. A wrong venue is worse than an empty one.\n"
        '- venue_from: for a journey, where it starts; venue is where it ends. Empty '
        "otherwise.\n"
        "- For MEALS and free time, venue is a NEIGHBOURHOOD or street, never a named "
        "restaurant. Put the cuisine, price level and where to look in the note.\n"
        "- note: shown to the traveller as written. Main stop: 1-2 short sentences on what to "
        "do there, why it suits THIS traveller, or a practical tip. Never just restate the "
        "name. Meals, transfers, free time: one practical sentence. Exact hours, prices or "
        "facilities only if a tool observation or the live prices give them. No assumptions "
        "(\"assumed free\").\n\n"
        "PLAN RULES\n"
        "- If the profile gives start_time/start_point, day 1 begins there and then. If it "
        "gives end_time/end_point, the last day must reach it by the arrival time given, "
        "nothing after.\n"
        "- Use lodging, when named, as each day's base.\n"
        "- Unless start_time, end_time or details say otherwise, a day runs about 09:00 to "
        "22:00.\n"
        "- Never schedule sleep: a night at the lodging is not an item, and lodging is "
        "costed once, not once per day.\n"
        "- Honour every entry in details, or say in a note why you could not.\n"
        "- EVERY item needs a cost_eur, as a plain number. Never omit the field, never "
        "write \"varies\" or \"depends\", and use 0 only for something actually free. An "
        "item with no number is read as free and the plan is sent back to be re-priced.\n"
        "- When live prices are given above, cost every item from them rather than from "
        "memory, and name the figure you used in the note (\"~EUR18, mid-range trattoria\") "
        "so the price can be checked against its source.\n"
        "- Every item that happens somewhere needs a venue, including free time. If an item "
        "offers alternatives, choose one and mention the other in the note.\n"
        "- Account for travel between locations, as its own item or inside the times. CHOOSE "
        "one way to make each journey and cost it — pick what suits the stated budget, put the "
        "price in cost_eur, and mention the alternatives in the note. \"Depends which you "
        "choose\" priced at 0 is not a plan; a train or taxi to an airport always costs "
        "something.\n"
        "- Note anything needing advance booking or timed entry.\n"
        "- town: the day's town; use it as maps_tool near. A match "
        "confirms place and location only. Act on a no_match as it says; omit a place a "
        "reliable source says closed or changed use. open_hours null = unknown: say "
        "\"check opening hours before you go\"; never mention tools or lookups.\n"
        "Costs are per person. Keep the plan realistic for the stated budget and pace.\n"
    )
    user = "Traveller profile:\n" + json.dumps(schemas.compact_profile(prof), ensure_ascii=False)
    user += _trip_context(prof)
    day_trip_ask = "" if feedback else _day_trip_request(prof)
    if prices:
        # Inlined as prose, not as {"summary": ..., "sources": [...]}. Handed the JSON, the
        # planner wrote our key names into traveller-facing notes — "~EUR18 (source summary)"
        # — which is the plan citing a variable rather than a price.
        lines = [prices.get("summary") or ""]
        lines += [str(x) for x in (prices.get("sources") or [])]
        user += ("\n\nCurrent local prices, from a live search. Cost the itinerary from these "
                 "rather than from memory, and do not mention where they came from:\n"
                 + "\n".join(x for x in lines if x))
    if forecast:
        # Handed over rather than left for the planner to fetch: it is the same data, minus
        # an LLM round trip spent deciding to ask for it.
        user += ("\n\nForecast for the destination (use it — put outdoor days on the dry ones):\n"
                 + json.dumps(forecast, ensure_ascii=False))
    user += day_trip_ask
    if feedback:
        user += ("\n\nFix the plan below against the listed defects. Do NOT look anything up — "
                 "everything you need is already here. Change only what the defects require "
                 "and return the corrected draft_plan.")
        if feedback.get("opening_hours"):
            user += (" opening_hours lists the hours already found for stops in the plan; "
                     "by_trip_day gives each one's hours on each day of the trip. For a stop "
                     "closed or outside its hours on its day, choose what suits the traveller: "
                     "move it to a day and time it is open (swapping with something on that "
                     "day if needed), or replace it with a similar place open then. Every stop "
                     "listed is already in the plan, so none of them is a replacement: that "
                     "must be a place the plan has on no day. Make the "
                     "change in the item's day, time and duration_min: those are re-checked "
                     "against the hours, the note is not. Notes describe the trip, never your "
                     "changes (no \"moved from Monday\").")
        if any(_REQUEST_ISSUE.match(i) for i in feedback.get("issues") or []):
            user += (" For something they asked for that nothing is scheduled for, put it in "
                     "place of the least important stop or free time on a day that suits it, "
                     "as an item labelled plainly as that.")
        user += "\n\nDefects to fix:\n" + json.dumps(feedback, ensure_ascii=False)
        if draft:
            user += "\n\nCurrent plan:\n" + json.dumps(draft, ensure_ascii=False)
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    # Room for the draft to come back whole. 3000 was sized for a 3-day plan; a 5-day one
    # with full days is close to it, and a draft that truncates mid-object is unparseable —
    # which costs a repair retry (a whole extra call, ~36s) and often the rest of the run.
    # A ceiling costs nothing when it is not used, so it scales with the trip instead.
    plan_tokens = min(6000, 1800 + 450 * max(1, int(prof.get("days") or 1)))

    seen_calls = set()  # repetition guard: (tool, canonical tool_input)
    tool_seconds = [0.0]
    failures = [0]         # consecutive failed lookups; see MAX_TOOL_FAILURES
    venues_seen = []       # real places found this run, so an abort has something to salvage   # list so the loop body can mutate it; see MAX_TOOL_SECONDS

    # A fix already has the plan and the list of defects, so it needs a fact or two at most
    # — not another round of research. Given the full budget it rebuilds from scratch.
    steps_allowed = MAX_FIX_STEPS if feedback else MAX_PLANNER_STEPS
    for _ in range(steps_allowed):
        if _expired(deadline):
            # Hard gate. The previous `break` fell through to the forced finalize below,
            # which spent another LLM call after the time budget was already gone.
            return _abort_plan(prof, steps, run_id, venues=list(venues_seen))
        # Leave room to write the plan. Without this the loop researches right up to the
        # deadline and the hard gate above then aborts to a salvaged skeleton — the run
        # spends its whole budget on lookups and delivers no itinerary. Breaking here
        # instead falls through to the forced finalize, which turns that research into a
        # plan. (This check was a copy of the gate above, so it could never fire.)
        if _expired(deadline, reserve=PLAN_WRITE_RESERVE_SECONDS):
            obs.log("research_budget_spent", run_id=run_id)
            break
        # 3000, not 1100. For a reasoning model this becomes a 3000 + llm._REASONING_HEADROOM
        # completion cap, and roughly 2000 of that goes on hidden reasoning. A 7-day plan is
        # ~2000 tokens of JSON, so a smaller budget truncates it mid-object on the finalize
        # attempt: unparseable -> repair retry -> ~36s burned -> repeat until the deadline.
        # This is a ceiling, not a target — tool-call turns still emit tiny JSON.
        try:
            turn = _chat_json(msgs, temperature=0.3, max_tokens=plan_tokens)
        except (ConfigError, CallLimitExceeded):
            # Misconfiguration and the spend guard must fail loudly: neither is a transient
            # fault and both need an operator, not a degraded itinerary.
            raise
        except Exception as e:
            # Everything else — a timeout, a provider 5xx, a malformed reply — degrades. The
            # lookups already made are salvaged rather than discarded with the turn.
            obs.log("planner_call_failed", run_id=run_id, where="loop",
                    error=type(e).__name__)
            return _abort_plan(prof, steps, run_id, reason="a planner call did not complete",
                               venues=list(venues_seen))
        kind = schemas.classify_turn(turn)

        if kind[0] == "done":
            plan = schemas.validate_draft_plan(kind[1]) or schemas.minimal_plan(prof)
            _trace(steps, "ReAct Planner",
                   {"thought": (turn or {}).get("thought"), "action": "finalize"},
                   {"draft_plan": plan})
            obs.log("planned", run_id=run_id, forced=False, cost_eur=plan.get("total_cost_eur"))
            return plan

        if kind[0] == "tool":
            _, tool, tool_input = kind
            if _expired(deadline):        # a slow tool may have consumed the rest of the run
                break
            key = (tool, json.dumps(tool_input, sort_keys=True, default=str))
            if key in seen_calls:
                observation = {"ok": False, "note": "Repeated identical call ignored. "
                                                     "Choose a different tool/input or finalize with a draft_plan."}
            elif tool_seconds[0] >= MAX_TOOL_SECONDS:
                # Out of network budget. Refusing here keeps the remaining time for writing
                # the itinerary; spending it on one more lookup buys a detail and loses the
                # whole plan.
                observation = {"ok": False, "note": "Research budget for this run is used up. "
                                                    "Finalize now with a draft_plan using what "
                                                    "you already know."}
                obs.log("tool_budget_exhausted", run_id=run_id, tool=tool)
            else:
                seen_calls.add(key)
                started = time.monotonic()
                observation = run_tool(tool, _localise(tool, tool_input, prof))
                tool_seconds[0] += time.monotonic() - started

            # Lookups that keep failing are a dead end, and every retry is a whole LLM turn.
            # After a couple, the plan is better served by writing it from what we know than
            # by spending the rest of the run on a tool that will not answer.
            if isinstance(observation, dict) and observation.get("ok") is False:
                failures[0] += 1
                if failures[0] >= MAX_TOOL_FAILURES:
                    observation = {**observation,
                                   "note": (observation.get("note", "") + " Several lookups "
                                            "have failed — stop researching and return a "
                                            "draft_plan built on what you already know.")}
            else:
                failures[0] = 0
                # Only a confirmed match leaves anything behind. A no_match carries no hours
                # or coordinates by design: they would belong to some other place.
                _remember_hours(hours_seen, observation, coords_seen)
                place = _matched_place(observation)
                if place:
                    if _in_region(city_coords, place):
                        venues_seen.append(place["name"])
                    else:
                        obs.log("venue_out_of_region", run_id=run_id, venue=place["name"])
            # Every map lookup's outcome, so the delivered plan can say which stops were
            # tried and could not be confirmed. A repeated call ignored above has no status
            # and records nothing; the first attempt's outcome stands.
            status = observation.get("status") if isinstance(observation, dict) else None
            if tool == "maps_tool" and status in ("match", "no_match", "error") \
                    and observation.get("error_type") != "bad_input" and lookups is not None:
                lookups.append({"query": observation.get("query") or "",
                                "near": observation.get("near") or "",
                                "status": status,
                                "name": (observation.get("place") or {}).get("name") or ""})
            _trace(steps, "ReAct Planner",
                   {"thought": (turn or {}).get("thought"), "tool": tool, "tool_input": tool_input},
                   {"observation": observation})
            obs.log("tool", run_id=run_id, tool=tool, ok=bool(observation.get("ok")),
                    status=status)
        else:  # invalid turn — nudge without crashing; still bounded by the loop
            observation = {"ok": False, "note": "Your last message was not a valid action. Return a tool "
                                                'call or {"done":true,"draft_plan":{...}} as a JSON object.'}
            _trace(steps, "ReAct Planner", {"thought": None, "action": "invalid"}, {"observation": observation})

        # Keep context lean: assistant turn plus the trimmed observation only.
        obs_json = json.dumps(observation, ensure_ascii=False)[:MAX_OBS_CHARS]
        tail = "\nContinue."
        if deadline is not None:
            left = int(deadline - time.monotonic())
            if left < RESEARCH_LOW_WATER_SECONDS:
                tail = ("\nTime is nearly up: stop looking things up and return your "
                        "draft_plan now, covering every day, using what you already know.")
                obs.log("research_low_water", run_id=run_id, left=left)
        if day_trip_ask:
            tail += " The final draft_plan must include day_trip."
        msgs.append({"role": "assistant", "content": json.dumps(turn, ensure_ascii=False) if turn is not None else "{}"})
        msgs.append({"role": "user", "content": "Observation: " + obs_json + tail})

    # Safety net: force a finalize and always return a valid plan (never None). Attempted
    # even with the research budget spent — that is the normal way the loop ends, and this
    # call is what turns the research into an itinerary. The wall truncates it, so it cannot
    # overrun; if there is genuinely no time it fails and the salvage path takes over.
    msgs.append({"role": "user",
                 "content": 'Stop now. Return ONLY {"thought":"...","done":true,"draft_plan":{...}}.'
                            + (" Include day_trip in the draft_plan." if day_trip_ask else "")})
    try:
        turn = _chat_json(msgs, temperature=0.2, max_tokens=plan_tokens)  # see the loop call
    except Exception as e:
        # Whatever went wrong — a timeout, a provider 5xx, a malformed reply — the research
        # already done is worth keeping. Salvage lays those venues out rather than binning
        # the turn.
        obs.log("planner_finalize_failed", run_id=run_id, error=type(e).__name__)
        return _abort_plan(prof, steps, run_id,
                           reason="the final planning call did not complete",
                           venues=list(venues_seen))
    draft = (turn or {}).get("draft_plan")
    plan = schemas.validate_draft_plan(draft) or schemas.minimal_plan(prof)
    _trace(steps, "ReAct Planner",
           {"thought": (turn or {}).get("thought", "forced finalize"), "action": "finalize"},
           {"draft_plan": plan})
    obs.log("planned", run_id=run_id, forced=True, degraded=bool(plan.get("degraded")),
            cost_eur=plan.get("total_cost_eur"))
    return plan


# ---------- Module: Plan Editor ----------
def _apply_patch(plan, patch):
    """Merge day-scoped edits into a plan. Returns (new_plan, changed_day_numbers).

    Days the patch does not name come through byte-identical — the model never gets the
    chance to quietly reword an untouched day. `total_cost_eur` is recomputed from the
    merged items, so the total stays consistent with what is displayed.
    """
    base = schemas.validate_draft_plan(plan) or {"days": [], "total_cost_eur": 0}
    by_day = {d["day"]: d for d in base["days"]}
    changed = []
    for raw in schemas._as_list(schemas.as_obj(patch).get("days")):
        d = schemas.as_obj(raw)
        num = schemas._as_int(d.get("day"), 0)
        if num < 1:
            continue                      # a patch day with no number cannot be placed
        one = schemas.validate_draft_plan({"days": [d]})
        if not one:
            continue                      # no usable items; leave the original day alone
        merged = dict(one["days"][0])
        merged["day"] = num               # index-based numbering must not clobber the target
        # The day's town survives the edit unless the editor moved the day somewhere else:
        # a day trip to Eger is still one after its lunch is changed.
        if not merged.get("town") and by_day.get(num, {}).get("town"):
            merged["town"] = by_day[num]["town"]
        by_day[num] = merged
        changed.append(num)
    days = [by_day[k] for k in sorted(by_day)]
    total = sum(i["cost_eur"] for d in days for i in d["items"])
    out = {"days": days, "total_cost_eur": total}
    # An edit to one day does not resolve defects found elsewhere, so the record of what is
    # still outstanding survives it. A later "continue" then re-reviews the edited plan,
    # which is also what clears any entry the edit happened to fix.
    if base.get("open_issues"):
        out["open_issues"] = base["open_issues"]
    # Travel tips come through verbatim too; _revise_advice then re-checks only the ones
    # about activities on the days this patch changed.
    if base.get("advice"):
        out["advice"] = base["advice"]
    # The optional day trip is not part of any day, so a day's edit leaves it as it was.
    if base.get("day_trip"):
        out["day_trip"] = base["day_trip"]
    # Facts about places, not about days: a stop moved by the edit is checked against them.
    if base.get("opening_hours"):
        out["opening_hours"] = base["opening_hours"]
    if base.get("local_names"):
        out["local_names"] = base["local_names"]
    # When the traveller asked for things to happen: every day is checked against it after
    # each edit, whichever days the edit touched. The caller replaces it when the edit says
    # something new about timing (_revise).
    for key in ("time_rules", "sunset"):
        if base.get(key):
            out[key] = base[key]
    # A stop the planner could not confirm is no more confirmed for having been edited
    # around. Recomputed by venue on the changed days, whatever the editor copied.
    return _carry_unconfirmed(base, out, days=set(changed)), sorted(changed)


# The editor returns each changed day whole, so a change to the whole trip writes all of it.
# At 1100 a two-day edit was cut off mid-object, and at 2400 live a seven-day one, on a plan
# of six or seven activities a day (about 9,500 characters). A ceiling, not a target: an edit
# to one day still writes, and is billed for, one day.
_EDIT_MAX_TOKENS = 4000
_DECODER = json.JSONDecoder()


def _salvaged_edit(raw):
    """What an editor reply cut off part way still holds: its rules, whether it is about
    timing only, and every day it finished writing. None when it holds none of those.

    The rules come before the days in the reply, so they survive the cut; the day it was
    cut off in is left as it was, and the rules are then held to on it like on any other."""
    text = str(raw or "")
    out = {}
    for key in ("thought", "rules", "only_times"):
        m = re.search(rf'"{key}"\s*:\s*', text)
        if m:
            try:
                out[key] = _DECODER.raw_decode(text, m.end())[0]
            except ValueError:
                pass
    days, m = [], re.search(r'"days"\s*:\s*\[', text)
    at = m.end() if m else len(text)
    while True:
        while at < len(text) and text[at] in " \r\n\t,":
            at += 1
        if at >= len(text) or text[at] != "{":
            break
        try:
            day, at = _DECODER.raw_decode(text, at)
        except ValueError:
            break
        days.append(day)
    if days:
        out["days"] = days
    return out if days or out.get("rules") else None


def _edit_plan(prof, plan, conversation, steps, run_id=None, sunsets=None, problems=None,
               only_days=None):
    """Revise an existing itinerary in one call, instead of re-running the whole planner.

    The model returns ONLY the days it changes. That keeps the completion small, removes
    any chance of a 35-item plan being silently truncated on the way back, and guarantees
    untouched days are preserved exactly rather than approximately.

    It also returns the request's wishes about timing as rules ("lunch" not before 13:00),
    which code then checks on every day (_revise), and what it left undone and why. With
    `problems` it is asked to fix just those activities: the second pass of an edit, or a
    "continue"; `only_days` then keeps what it returns for other days out. Returns (plan,
    changed days, summary, {"rules", "only_times", "unresolved"}).
    """
    usage.set_module("Plan Editor")
    sys = (
        "You are the Plan Editor. You are given an existing trip itinerary as JSON and the "
        "traveller's requested change. Apply ONLY that change.\n"
        'Return ONLY JSON, in this order: {"thought":"...",'
        '"rules":[{"what":"lunch","not_before":"13:00","not_after":"","preferred":false},'
        '{"what":"river cruise","not_before":"sunset","not_after":"","preferred":true}],'
        '"only_times":true,"days":[{"day":2,"title":"...","town":"...",'
        '"items":['
        '{"time":"09:00","name":"...","venue":"...","venue_from":"","duration_min":90,'
        '"cost_eur":0,"note":"..."}]}],'
        '"summary":"one line describing what you changed",'
        '"tips":[{"id":0,"verdict":"keep"}],'
        '"unresolved":[{"day":4,"name":"...","reason":"..."}]}\n'
        "RULES:\n"
        "- Include ONLY the days you are changing. Days you omit are kept exactly as they are.\n"
        "- Return each changed day COMPLETE, with all of its items — not just the edited item.\n"
        "- Copy every item you are not changing exactly as it is, venue and note included.\n"
        "- A new or changed item needs a note written for the traveller: for a main stop, one "
        "or two short sentences on what to do there, why it suits them, or a practical tip; "
        "for meals, transfers and free time, one short practical sentence. Never just restate "
        "the name, and state no opening time, price or facility the itinerary does not "
        "already give.\n"
        "- Keep the same day numbers. Do not renumber, add, or drop days.\n"
        "- Keep each changed day's town unless the change moves the day to another town.\n"
        "- Costs are per person in EUR for the whole trip.\n"
        "- If the request cannot be satisfied, return an empty days list and explain in summary.\n"
        '- "tips": one entry per listed travel tip (an empty list when none are listed). '
        'verdict "keep" if it still holds for the itinerary you return, "drop" if your change '
        'made it irrelevant or untrue, "rewrite" with the corrected "text" if only part of it '
        "no longer holds.\n"
        "- A change for the whole trip (\"lunch no earlier than 1 PM\") applies to every day: "
        "check each day, the last ones too, and return every day that needs it.\n"
        "- Leave an activity that already meets the request at its time, unless another "
        "change forces it to move. \"No earlier than 13:00\" includes 13:00.\n"
        "- A change about the time of day moves activities within their own day: do not add, "
        "drop, swap or copy them to other days for it.\n"
        "- Each timing wish moves only what it names: a time asked for markets never moves "
        "lunch. Move an activity only as far as its own wish needs (lunch at 12:00 asked to be "
        "no earlier than 13:00 goes to 13:00, not later).\n"
        "- opening_hours are for going inside a building; a Christmas market or fair held "
        "outside it keeps its own hours.\n"
        '- "rules": each wish in the change about WHEN something starts. "what" names it as '
        'the itinerary does ("lunch", "Christmas market"); "not_before"/"not_after" are '
        '"HH:MM", or "sunset" when they say sunset or dark (not its time); "preferred" true '
        'when they hedge ("if possible", "I\'d '
        'suggest"); "days" only if it is for some days. A rule with both times empty lifts '
        "one in time_rules. [] when the change says nothing about timing.\n"
        '- "only_times": true when the change asks for nothing beyond those rules.\n'
        '- "unresolved": each activity the change concerns that you left as it was, and why.'
    )
    destination = prof.get("destination", "")
    linked = [{"id": i, "tip": t} for i, t in enumerate(_advice(plan))
              if _tip_links(t, plan, destination)]
    itinerary = {k: v for k, v in plan.items() if k not in ("advice", "sunset")}
    sun = _sunset_line(prof, sunsets)
    todo = ("\n\nThese activities do not yet meet what the traveller asked for. Fix each one, "
            "changing only what it needs and what that pushes aside; leave every other "
            "activity where it is:\n" + "\n".join(f"- {p}" for p in problems)) if problems else ""
    said = (("\n\nConversation (what they asked for is in their messages):\n" if problems
             else "\n\nConversation (the requested change is the LAST user message):\n")
            + conversation) if conversation else ""
    user = ("Traveller profile:\n" + json.dumps(schemas.compact_profile(prof), ensure_ascii=False) +
            "\n\nCurrent itinerary:\n" + json.dumps(itinerary, ensure_ascii=False) +
            (f"\n\nSunset: {sun}." if sun else "") +
            ("\n\nTravel tips shown with this itinerary that mention its activities:\n"
             + json.dumps(linked, ensure_ascii=False)
             + '\nReturn "tips" with a verdict for each of these ids, judged against the '
               "itinerary after your change." if linked else "") + todo + said)
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    # A reply cut off at the ceiling (_EDIT_MAX_TOKENS) keeps what it finished
    # (_salvaged_edit), rather than becoming "I could not apply that change".
    turn = schemas.as_obj(_chat_json(msgs, temperature=0.3, max_tokens=_EDIT_MAX_TOKENS,
                                     salvage=_salvaged_edit))
    if only_days is not None:
        # Asked to fix days 4 and 5, live it returned all seven, rewritten.
        turn = {**turn, "days": [d for d in schemas._as_list(turn.get("days"))
                                 if schemas._as_int(schemas.as_obj(d).get("day"), 0) in only_days]}
    new_plan, changed = _apply_patch(plan, turn)
    summary = schemas._as_str(turn.get("summary"))
    tip_log = []
    if changed:
        new_plan, tip_log = _revise_advice(plan, new_plan, changed, turn.get("tips"),
                                           destination)
    info = {"rules": schemas.time_rules(turn.get("rules"), keep_empty=True),
            "only_times": turn.get("only_times") is True, "unresolved": []}
    for raw in schemas._as_list(turn.get("unresolved")):
        entry = schemas.as_obj(raw)
        day, reason = schemas._as_int(entry.get("day"), 0), schemas.clean_text(entry.get("reason"))
        if day > 0 and reason:
            info["unresolved"].append({"day": day, "name": schemas.clean_text(entry.get("name")),
                                       "reason": reason})

    _trace(steps, "Plan Editor",
           {"profile": schemas.compact_profile(prof), "current_itinerary": itinerary,
            "sunset": sun, "travel_tips": linked, "to_fix": problems or [],
            "conversation": conversation},
           {"thought": turn.get("thought"), "changed_days": changed, "summary": summary,
            "new_total_eur": new_plan.get("total_cost_eur"), "tips": tip_log, **info})
    obs.log("plan_edited", run_id=run_id, changed_days=changed,
            cost_eur=new_plan.get("total_cost_eur"), to_fix=len(problems or []),
            rules=len(info["rules"]),
            tips={o: sum(1 for t in tip_log if t["outcome"] == o)
                  for o in ("kept", "dropped", "rewritten")})
    return new_plan, changed, summary, info


# Seconds an edit's second pass needs: one editor call, as long as the first.
_EDIT_PASS_SECONDS = 20


# An editor's "reason" that only restates what was asked: live, "Needs to be moved to 13:00
# or later to meet lunch timing rule". The open issue already says that.
_RESTATED = re.compile(r"^\s*(?:it\s+)?(?:needs?|must|should|has to|to be)\b|\brule\b",
                       re.IGNORECASE)


def _days_named(problems, plan):
    """The days a list of defects is about: "Day 4: ..." is day 4; one about the departure is
    the last day's. None when it names none, so nothing is held back."""
    days = {int(m.group(1)) for m in (re.match(r"\s*Day (\d+)\b", p) for p in problems) if m}
    last = audit._last_day(plan.get("days") or [])
    if last and any(p.startswith(("The last day ", "Only ")) for p in problems):
        days.add(last.get("day"))
    return days or None


def _revise(prof, prior, conversation, steps, run_id=None, deadline=None):
    """Apply an edit, then check it on every day, whichever days the editor returned.

    Live, asked for lunch no earlier than 13:00 and the Christmas markets after sunset, the
    editor changed days 1 and 2 and left day 4's market at 09:30 and day 5's lunch at 12:00;
    in other runs it changed one day, or moved a lunch to 16:30 to make room for a market at
    13:00. So:
      * the request's timing wishes become rules on the plan, checked on every day;
      * when it asked for nothing else, each day keeps its activities (_same_activities),
        and those that already met it go back where they were (_keep_in_place);
      * what still breaks a rule, or is a defect the edit made, goes back to the editor once
        by name, day and time, and only those days may change;
      * what is left is shown and saved as an open issue that "continue" works on; what its
        day cannot fit — a flight leaves first, a place is shut by then — is said with why.
    Returns (plan, changed day numbers, summary, lines for the traveller, rules given).
    """
    hours = prior.get("opening_hours")
    sunsets = _trip_sunsets(prof) or _plan_sunsets(prior)
    plan, _, summary, info = _edit_plan(prof, prior, conversation, steps, run_id,
                                        sunsets=sunsets)
    rules = _merge_rules(prior.get("time_rules"), info["rules"])
    plan = _with_rules(plan, rules, sunsets)
    keep = info["only_times"] and bool(info["rules"])

    def settle(edited):
        return _settle_timing(prior, edited, prof, hours) if keep else edited
    plan = settle(plan)
    unresolved = info["unresolved"]
    before = set(_computed_defects(prior, prof, hours))
    timing = _rule_findings(plan, prof, hours)[0]
    problems = timing + [d for d in _computed_defects(plan, prof, hours)
                         if d not in before and d not in timing]
    if problems and not _expired(deadline, _EDIT_PASS_SECONDS):
        second, changed, _, again = _edit_plan(prof, plan, conversation, steps, run_id,
                                               sunsets=sunsets, problems=problems,
                                               only_days=_days_named(problems, plan))
        if changed:
            plan = _no_worse_days(plan, settle(second), prof, hours)
        unresolved = again["unresolved"] or unresolved
    # A place to eat the trip already goes to, and the departure, as on the first run.
    fixed_up = []
    plan = _trim_free_time(_reject_repeated_meals(plan, prof, fixed_up))
    plan = _fit_departure(plan, prof, fixed_up)
    open_, impossible = _rule_findings(plan, prof, hours)
    still = {int(m.group(1)) for m in (re.match(r"Day (\d+):", x) for x in open_) if m}
    lines = fixed_up + impossible + [f"Day {u['day']}: {u['name'] + ' — ' if u['name'] else ''}"
                          f"{u['reason'].rstrip('.')}." for u in unresolved
                          if u["day"] in still and not _RESTATED.search(u["reason"])]
    obs.log("edit_checked", run_id=run_id, rules=rules, problems=problems, open=open_,
            impossible=impossible)
    return plan, _changed_days(prior, plan), summary, lines, info["rules"]


# ---------- Travel tips across an edit ----------
def _plain(text):
    """Casefolded, accent-free, single-spaced: "Gellért Hill" and "gellert  hill" match.
    A typographic apostrophe is folded to a plain one, as models write either."""
    return places.plain(text)


def _tip_links(tip, plan, destination=""):
    """The (day, place) pairs a travel tip mentions, matched on the plan's place names.

    A label is an item's venue, or its name when the name is not a generic meal or free-time
    label ("Lunch" would otherwise match every tip that mentions lunch). The destination
    itself is skipped: a tip that says "Budapest" is about the trip, not one activity.
    """
    text, city = _plain(tip), _plain(destination)
    links = set()
    for day in plan.get("days", []):
        for it in day.get("items", []):
            name = it.get("name") or ""
            labels = [it.get("venue") or ""]
            if not (audit.is_meal(name) or audit.is_flexible(name)):
                labels.append(name)
            for label in labels:
                key = _plain(label)
                if len(key) >= 4 and key != city and key in text:
                    links.add((day.get("day"), key))
    return links


def _revise_advice(old_plan, new_plan, changed, verdicts, destination=""):
    """Carry the travel tips through an edit, re-checking those about changed activities.

    General tips, and tips that mention no activity on a changed day, are kept word for
    word. A tip that mentions an activity on a changed day is re-checked:
      * every place it names is gone from the itinerary -> dropped (it cannot apply);
      * every place it names is still there and one of them is on a day the edit did not
        touch -> kept word for word (it still applies there: "the Great Market Hall closes
        at 18:00" holds while day 3 still goes there, whatever happened to day 1);
      * otherwise the Plan Editor's verdict decides: keep, drop, or a corrected rewrite. That
        covers "Fisherman's Bastion and Buda Castle are a five-minute walk apart" once the
        Bastion is gone, though the castle on an untouched day is still there;
      * no usable verdict -> kept, since something it names is still in the plan.
    Returns (new_plan, log) where log records each re-checked tip and what happened to it.
    """
    by_id = {}
    for v in schemas._as_list(verdicts):
        v = schemas.as_obj(v)
        i = schemas._as_int(v.get("id"), -1)
        if i >= 0:
            by_id[i] = v
    still_there = set()
    for day in new_plan.get("days", []):
        for it in day.get("items", []):
            still_there.update(_plain(x) for x in (it.get("venue"), it.get("name")) if x)
    kept, log = [], []
    for i, tip in enumerate(_advice(old_plan)):
        links = _tip_links(tip, old_plan, destination)
        if not any(day in changed for day, _ in links):
            kept.append(tip)
            continue
        present = [key in still_there for _, key in links]
        if all(present) and any(day not in changed for day, _ in links):
            kept.append(tip)                     # still true of a day nobody touched
            continue
        verdict = schemas._as_str(by_id.get(i, {}).get("verdict")).lower()
        text = schemas.clean_text(by_id.get(i, {}).get("text"))
        if not any(present):
            outcome = "dropped"                  # the activity it was about is gone
        elif verdict == "drop":
            outcome = "dropped"
        elif verdict == "rewrite" and text:
            outcome, tip = "rewritten", text
        else:
            outcome = "kept"
        if outcome != "dropped":
            kept.append(tip)
        log.append({"tip": i, "outcome": outcome, "verdict": verdict or None})
    out = {k: v for k, v in new_plan.items() if k != "advice"}
    if kept:
        out["advice"] = list(dict.fromkeys(kept))
    return out, log


# ---------- Module: Itinerary Q&A ----------
def _answer_question(prof, plan, conversation, steps, run_id=None):
    """Answer a question about the delivered itinerary without touching it.

    One call, no planner, no formatter, and no risk of mutating a plan the user only asked
    about. Routing these here rather than through the editor is both cheaper and safer.
    """
    usage.set_module("Itinerary Q&A")
    sys = (
        "You answer questions about a trip itinerary that has already been produced. Use ONLY "
        "the itinerary and profile given — do not invent places, prices, or times. Costs are "
        "per person in EUR. Answer in one or two short sentences, in Markdown. If the answer "
        "is not in the itinerary, say so plainly and offer to revise the plan."
    )
    user = ("Profile:\n" + json.dumps(schemas.compact_profile(prof), ensure_ascii=False) +
            "\n\nItinerary:\n" + json.dumps(plan, ensure_ascii=False) +
            "\n\nConversation (the question is the LAST user message):\n" + conversation)
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    text = chat(msgs, temperature=0.2, max_tokens=400) or ""
    # The brief requires the step to carry the prompt. This used to record
    # {"plan_total_eur": N} — a summary of the input, not the input — so the trace could not
    # be read to see what the module was actually asked. The system prompt stays out: it is
    # the module's instructions rather than its prompt, and publishing it serves nobody.
    _trace(steps, "Itinerary Q&A",
           {"profile": schemas.compact_profile(prof), "itinerary": plan,
            "conversation": conversation},
           {"answer": text})
    obs.log("question_answered", run_id=run_id, chars=len(text))
    return text


# ---------- Module: Reflection Layer ----------
def _departure_defects(plan, prof):
    """What the trip-end check finds wrong with the last day's departure."""
    return [d for d in audit.check_schedule(plan, prof)
            if d.startswith(("The last day ", "Only "))]


_DEPARTURE_WORDS = re.compile(r"airport|flight|departure|depart|transfer|check-in|security",
                              re.IGNORECASE)


def _about_departure(remark, plan):
    """A review remark on the last day's departure: it names that day and its journey out."""
    last = audit._last_day(plan.get("days") or [])
    return bool(last) and bool(re.match(rf"\s*Day {last.get('day')}\b", remark or "")) \
        and bool(_DEPARTURE_WORDS.search(remark or ""))


def _reflect(prof, draft, steps, run_id=None, found=None, suspect=None, closures=None):
    usage.set_module("Reflection Layer")
    sys = (
        "You are the Reflection Layer (critic). Check the draft itinerary against the profile for: "
        "geographic logic, time feasibility, budget, rest breaks, opening hours, and balance.\n"
        "CONTEXT you must assume:\n"
        "- Every cost_eur is PER PERSON for the whole trip, and total_cost_eur is the per-person "
        "sum. Never raise this as an ambiguity.\n"
        "- The traveller has given no exact travel dates unless the profile contains a `when` "
        "field. Without dates, anything date-dependent — weekly closing days, seasonal hours, "
        "religious services, festivals — is ADVISORY, not a defect.\n"
        "- The planner cannot verify live ticket prices or real-time opening hours. Price drift "
        "and booking availability are advisory too.\n"
        'Return ONLY JSON: {"verdict":"PASS"|"FAIL","must_fix":[...],"be_aware":[...],'
        '"fixes":[...],"closed":[...],"local_names":{...}}\n'
        "- local_names: for each stop listed at the end of the message, {\"<stop as written>\":"
        "\"<the title of its Wikipedia article in the local language>\"}. Places with separate "
        "articles (a square and the church on it) get different titles. Never a must_fix.\n"
        "- closed: [] unless the message lists stops not confirmed as operating; then follow "
        "its rules for them. A closed stop is not a must_fix.\n"
        "- must_fix: concrete defects the planner could and should correct — impossible timing, a "
        "site scheduled before it opens, badly unbalanced days, geography that does not work, a "
        "total that breaks the stated budget.\n"
        "- be_aware: real but not fixable from here — booking advice, dress codes, accessibility, "
        "weather, price drift, date-dependent risks. Keep this list SHORT — only what genuinely "
        "changes what the traveller should do. Each one a single bullet of about 12 words, "
        'phrased as direct advice ("Book castle tours ahead — summer slots sell out"). No '
        "preamble, no restating the itinerary, no explaining why you cannot verify it.\n"
        '- verdict is "FAIL" only when must_fix is non-empty. be_aware items alone are a PASS.'
    )
    user = ("Profile:\n" + json.dumps(schemas.compact_profile(prof), ensure_ascii=False) +
            "\n\nDraft:\n" + json.dumps(draft, ensure_ascii=False))
    line = _dates_line(prof)
    if line:
        # With dates, a weekly closing day is no longer advisory: it is a fact about the plan.
        user += (f"\n\n{line}. These are the trip's actual dates: a stop scheduled on a day or "
                 "at an hour it is closed is a must_fix, not a be_aware.")
    if prof.get("request"):
        # The profile is a summary, and the review could not miss what that had dropped.
        user += ("\n\nThe traveller's request, in their own words (the profile only "
                 f"summarises it):\n\"\"\"\n{prof['request']}\n\"\"\"\nA must_fix if the "
                 "itinerary leaves out or contradicts something it plainly asks for.")
    departure = _departure_line(prof)
    if departure:
        # The rule the schedule is held to, so the review does not apply one of its own.
        user += (f"\n\n{departure} The last day's timing against it is checked in code: say "
                 "nothing about it.")
    if found:
        # Arithmetic and looked-up facts, computed deterministically. Handing these over
        # means the critic does not have to re-derive clock sums it checks unreliably, and
        # can spend its attention on judgement instead.
        user += ("\n\nAlready VERIFIED defects — these are computed, not guesses. Include "
                 "every one in must_fix verbatim, then add anything else you find:\n"
                 + json.dumps(found, ensure_ascii=False))
    if suspect:
        # A second channel, deliberately weaker than the one above. These are shapes that
        # usually mean something went wrong, but a correct plan can produce the same shape,
        # and only reading the itinerary tells the two apart. Asserted as fact they would
        # force a fix cycle over a meal the hotel includes; asked as questions they cost
        # the critic a moment's attention and nothing else.
        user += ("\n\nPossible problems — these are NOT verified. Judge each against the "
                 "itinerary: put it in must_fix only if it is really wrong, and ignore it "
                 "if the plan already accounts for it:\n"
                 + json.dumps(suspect, ensure_ascii=False))
    if closures:
        # Stops no map lookup confirmed, with web sources on whether they still operate.
        # The critic only reads; what it reports is checked against the sources in code
        # (_verified_closures) before anything is removed.
        user += ("\n\nThese stops could not be confirmed as operating. Read the sources given "
                 "for each, and what the map lists at its address where shown. If a source "
                 "states plainly that the venue has permanently closed, or that something else "
                 "now occupies its building, add {\"venue\":...,\"url\":<that source's url>,"
                 '"quote":<its exact words>,"now":<what operates there now, if the source '
                 'says>} to a "closed" list in your JSON. Temporary closures, renovation, '
                 "opening days, and a part of the venue closing (one stall, its restaurant) do "
                 "not count. If unsure, leave it out: the stop stays, marked. Do not put these "
                 "in must_fix.\n"
                 + json.dumps(closures, ensure_ascii=False))
    stops = _stops_to_name(draft, prof)
    if len(stops) > 1:
        # One place under two names is a repeat no comparison of the names finds: "Basilica
        # Square" on day 2 and "Szent István Square" on day 6, live.
        user += "\n\nStops to give local_names for: " + json.dumps(stops, ensure_ascii=False)
    msgs = [{"role": "system", "content": sys},
            {"role": "user", "content": user}]
    # A reasoning model reviewing a whole plan needs room: too small a completion budget is
    # spent entirely on hidden reasoning, returning nothing parseable. A timeout here must
    # not discard a finished plan, so a failure degrades to a verdict with no issues.
    try:
        raw = _chat_json(msgs, temperature=0.2, max_tokens=2000)
    except Exception as e:
        if not is_timeout(e):
            raise
        obs.log("reflect_timeout", run_id=run_id)
        raw = None
    verdict = schemas.validate_verdict(raw)
    # Whether the critic actually replied. `validate_verdict` defaults an unreadable reply
    # to FAIL with empty lists, which is deliberate — an unreadable critic must never
    # green-light a plan — but it makes "the critic failed" and "the critic found nothing"
    # identical in the result. They mean opposite things to the traveller, so the caller
    # needs to tell them apart.
    verdict["answered"] = raw is not None
    # The departure buffer is checked in code. Live, the review still listed a transfer
    # arriving exactly 3 hours before an international flight as "tight — leave earlier",
    # or as "meets the 3-hour rule", in must_fix; a repair acting on the first breaks the
    # schedule, and either costs a repair cycle. When the code check passes, the review's
    # own remarks on the last day's departure go. Computed defects are added after this.
    checked = prof.get("end_point") and audit._clock_in(prof.get("end_time")) is not None
    if checked and not _departure_defects(draft, prof):
        dropped = [m for m in verdict["must_fix"] if _about_departure(m, draft)]
        if dropped:
            verdict["must_fix"] = [m for m in verdict["must_fix"] if m not in dropped]
            if not verdict["must_fix"] and raw is not None:
                verdict["verdict"] = "PASS"
            obs.log("review_departure_dropped", run_id=run_id, dropped=dropped)
    settled = _still_true(verdict["must_fix"], draft, prof)
    if len(settled) < len(verdict["must_fix"]):
        verdict["must_fix"] = settled
        if not settled and raw is not None:
            verdict["verdict"] = "PASS"
    # The critic may drop or reword them; these are facts, so they are re-asserted here.
    for defect in (found or []):
        if defect not in verdict["must_fix"]:
            verdict["must_fix"].append(defect)
    if verdict["must_fix"]:
        verdict["verdict"] = "FAIL"
    obs.log("reflected", run_id=run_id, verdict=verdict["verdict"],
            must_fix=len(verdict["must_fix"]), be_aware=len(verdict["be_aware"]),
            closed_claims=len(verdict["closed"]))
    prompt = {"profile": prof, "draft": draft}
    if closures:
        prompt["unconfirmed_stops"] = closures
    _trace(steps, "Reflection Layer", prompt, verdict)
    return verdict


# ---------- Module: Output Formatter ----------
# Control characters have no place in a venue name, but models do emit them — a raw U+001F
# turned up where an em-dash belonged. Left in, quote_plus faithfully encodes it as %1F and
# the map link stops resolving.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _map_query(venue, city=""):
    """Build a Maps query from a venue name, qualified by the city.

    The city is appended only when the venue does not already name it — planners routinely
    return "Václav Havel Airport Prague", and blindly appending gave "... Prague Prague",
    which reads as a typo in a user-visible URL.
    """
    venue = " ".join(_CONTROL_CHARS.sub(" ", venue or "").split())
    city = " ".join(_CONTROL_CHARS.sub(" ", city or "").split())
    if city and city.casefold() not in venue.casefold():
        venue = f"{venue} {city}"
    return urllib.parse.quote_plus(venue)


# The Google Maps URL API accepts at most 9 waypoints between origin and destination.
_MAX_WAYPOINTS = 9


def _venue_of(item):
    """The item's proper place name, or "" when it is not a specific place.

    Links are built from `venue` alone, never from `name`. `name` is a human label
    ("Popular spot — stroll and photos"); putting that in a Maps URL yielded a keyword
    search that landed on no particular place. An item with no venue simply gets no link,
    which is more useful than a link to the wrong thing.
    """
    return _CONTROL_CHARS.sub(" ", (item.get("venue") or "").strip())


def _place_url(venue, destination):
    """A Maps link that resolves to one place.

    Uses the place search endpoint with the proper venue name plus the city, which Maps
    resolves to a single pin rather than a list of keyword matches.
    """
    return "https://www.google.com/maps/search/?api=1&query=" + _map_query(venue, destination)


def _leg_url(origin, destination, city, origin_city=None):
    """Directions between two consecutive stops, for a transfer item.

    A transfer's own pin is useless — what the traveller needs is the way there from where
    they just were. Built only when both ends are known venues. `origin_city` is the town
    the journey leaves from, when it is not the one it reaches (a train to Szentendre).
    """
    if not origin or not destination:
        return None
    return ("https://www.google.com/maps/dir/?api=1"
            f"&origin={_map_query(origin, origin_city or city)}"
            f"&destination={_map_query(destination, city)}")


# Words that make an item a journey for _item_towns, broader than the transfer words: "return
# to" and "back to" are left out of those so a stop is never linked as a route, but here they
# only say which town the traveller is in afterwards.
_JOURNEY_WORDS = re.compile(r"\b(return|returning|back|train|hév|hev|bus|ferry|boat|taxi|"
                            r"transfer|travel|drive)\b", re.IGNORECASE)


def _town_in(text, towns):
    """Which of `towns` the text names, the first-named one when it names several; or None."""
    have = places.tokens(text or "")
    found = []
    for name in towns:
        need = places.tokens((name or "").split(",")[0])
        if need and set(need) <= set(have):
            found.append((have.index(need[0]), name))
    return min(found)[1] if found else None


def _item_towns(day, destination):
    """(start, towns): the town a day starts in and the town the traveller is in after each
    of its items, for their map links.

    A day with no town of its own, or the destination's, is all in the destination. A day
    in another town — a day trip — usually starts and ends at the base, so the day is walked:
    a journey goes where its name says ("Train to Szentendre", "Return to Budapest") — live,
    the planner gave trains their departure station as the venue, and the return its
    "City Center" — and any other item whose venue names a town ("Szentendre Main Square")
    puts the traveller there. The items after it are in that town. The day starts at the
    base when the first item to name a town is a journey to the day's town. Live, linked in
    the destination, "Open-Air Ethnographic Museum" on the Szentendre day became a search for
    "... Budapest", which can open a different museum.
    """
    items = day.get("items", [])
    town = (day.get("town") or "").strip()
    if not town or _plain(town.split(",")[0]) == _plain(destination.split(",")[0]):
        return destination, [destination] * len(items)
    towns = (town, destination)

    def journey(item):
        name = item.get("name") or ""
        return _is_transfer(name) or bool(_JOURNEY_WORDS.search(name))

    def named(item):
        name = item.get("name") or ""
        if journey(item):
            goes = _town_in(re.split(r"\bto\b", name, flags=re.IGNORECASE)[-1], towns)
            if goes:
                return goes
        return _town_in(item.get("venue"), towns) or (_town_in(name, towns)
                                                       if journey(item) else None)

    first = next((it for it in items if named(it)), None)
    start = (destination if first is not None and named(first) == town and journey(first)
             else town)
    here, out = start, []
    for item in items:
        here = named(item) or here
        out.append(here)
    return start, out


# Items whose value is the journey rather than the place: they get a directions link from
# where the traveller was, instead of a pin on where they end up. The words are in audit,
# which also needs them to tell a journey from a stop (fit_departure).
_is_transfer = audit.is_transfer


def _with_map_links(plan, destination, coords=None):
    """Attach real, deterministically built links to the plan.

    Only two kinds now, both keyed off the planner's `venue` field:
      * map_url   — per item: a pin on the venue, or for a transfer, directions from the
                    previous stop to this one (`is_leg` marks which)
    A per-day route link used to be emitted too. It was dropped: every stop already links
    to itself and every transfer links to its own directions, so a third kind of link at day
    level restated what the bullets above it already said.

    An earlier version also emitted `site_url` for sights. It was a Google *search* URL
    labelled "official site", which is not an official site — so it is gone rather than
    mislabelled. Real official URLs need a Places API; guessing domains would invite
    hallucinated links.
    """
    out = {**plan, "days": []}
    for day in plan.get("days", []):
        items = []
        previous = ""          # the last venue the traveller was at, for transfer legs
        here, towns = _item_towns(day, destination)
        for it, town in zip(day.get("items", []), towns):
            new_it = {k: v for k, v in it.items() if k not in ("site_url", "route_url")}
            venue = _venue_of(it)
            # Backstop for the meal rule above. If the planner named a restaurant anyway, we
            # cannot verify it exists, so it gets no pin — a map link is an assertion that
            # the place is real and findable, and here we do not know that.
            # A map pin says "go here". It is wrong on two kinds of item: a meal named after
            # a restaurant we cannot verify exists, and an open block where the traveller
            # picks the destination themselves.
            name = it.get("name")
            if venue and audit.is_meal(name) and audit.looks_like_a_business(venue):
                venue = ""
            elif venue and audit.is_flexible(name):
                venue = ""
            if venue:
                # A journey links to directions, not to a pin on its destination. The start
                # is whatever the planner declared, falling back to where we actually were.
                start = _CONTROL_CHARS.sub(" ", (it.get("venue_from") or "").strip()) or previous
                # Both signals are required. The planner sets venue_from on ordinary stops
                # too, so on its own it would turn museum visits into driving routes.
                # A place whose name carries its town ("Budapest Nyugati Station") is searched
                # in that town, wherever the traveller is said to be.
                ends_in = _town_in(venue, (day.get("town"), destination)) or town
                leg = (_leg_url(start, venue, ends_in,
                                origin_city=_town_in(start, (day.get("town"), destination))
                                or here)
                       if (it.get("venue_from") and _is_transfer(it.get("name"))) else None)
                new_it["map_url"] = leg or _place_url(venue, ends_in)
                new_it["is_leg"] = bool(leg)
                previous = venue
            here = town
            items.append(new_it)
        new_day = {**day, "items": items}
        out["days"].append(new_day)
    return out


UNCONFIRMED_LINE = "_Not confirmed on the map — check that it exists before you go._"


def _render_plan(prof, plan, coords=None):
    """Render the plan as Markdown, in code, from the plan alone.

    This is how every itinerary is shown. Each item's name, time, duration, cost, note and
    map link are the saved values, and nothing is shown that the plan does not contain —
    a gap stays a gap rather than becoming "free time". The output depends only on the
    plan and the destination, so a day an edit did not touch renders exactly as before.
    Deterministic, costs no tokens, and needs no time budget.
    """
    plan = _with_map_links(plan, prof.get("destination", ""), coords)
    dest = prof.get("destination") or "your destination"
    out = [f"# {prof.get('days', '')}-day itinerary — {dest}".strip(), ""]
    missing = plan.get("missing_days") or []
    if missing:
        # Said under the title, before any day, so a partial plan cannot be read as whole.
        verb = "is" if len(missing) == 1 else "are"
        out += [f"**Partial itinerary — {_days_phrase(missing)} {verb} missing.**", ""]
    on = dates.day_dates(prof)       # day number -> calendar date, when the dates are known
    for day in plan.get("days", []):
        items = day.get("items", [])
        title = f" — {day['title']}" if day.get("title") else ""
        when = f" ({dates.short(on[day['day']])})" if day.get("day") in on else ""
        out.append(f"## Day {day.get('day', '')}{when}{title}")
        for it in items:
            name = it.get("name") or "Activity"
            link = f"[{name}]({it['map_url']})" if it.get("map_url") else name
            time_part = f"**{it['time']}** — " if it.get("time") else ""
            out.append(f"- {time_part}{link}")
            if it.get("note"):
                out.append(f"  - {it['note']}")
            # The planner tried to confirm this place on the map and could not, and kept it.
            # Said next to the stop, so it does not read as checked like the rest.
            if it.get("unconfirmed"):
                out.append(f"  - {UNCONFIRMED_LINE}")
            # On the map, but the map lists something else operating at its address.
            if it.get("address_note"):
                out.append(f"  - _{it['address_note']}_")
            # The name already links to the directions when this is a leg; repeating the URL
            # on the detail line would be the same link twice on one bullet.
            # An item nobody priced is not an item that costs nothing. Saying "€0" about a
            # museum the run never got round to checking is a claim about money, and on a
            # salvaged plan it produced a five-day New York trip totalling zero.
            cost = ("price not checked" if it.get("cost_missing")
                    else f"€{it.get('cost_eur', 0)} per person")
            out.append(f"  - {it.get('duration_min', 0)} min · {cost}")
            out.append("")          # blank line between items keeps the times scannable
        if any(i.get("cost_missing") for i in items):
            out += ["", "_Day total: not priced_"]
        else:
            out += ["", f"_Day total: €{sum(i.get('cost_eur', 0) for i in items)}_"]
        out.append("")
    unpriced = any(i.get("cost_missing")
                   for d in plan.get("days", []) for i in d.get("items", []))
    out.append("_Costs were not worked out for this itinerary._" if unpriced
               else f"**Total: €{plan.get('total_cost_eur', 0)} per person**")
    out += _day_trip_lines(plan.get("day_trip"), on)
    return _escape_tildes("\n".join(out))


def _day_trip_lines(trip, on):
    """The optional day trip, after the total: suggested, not part of the plan or its cost.
    Its stops link to the map around its own town."""
    if not trip or not trip.get("town"):
        return []
    town, swap = trip["town"], trip.get("instead_of_day")
    when = f" ({dates.short(on[swap])})" if swap in on else ""
    lead = (f"_Not in the plan above: it could replace day {swap}{when}, if you'd like a "
            "change of scene._" if swap else
            "_Not in the plan above: an option if you'd like a change of scene._")
    lines = ["", f"## Optional day trip — {town}", lead]
    if trip.get("note"):
        lines += ["", trip["note"]]
    if trip.get("stops"):
        lines.append("")
    for stop in trip.get("stops", []):
        flag = " — _not confirmed on the map_" if stop in trip.get("unconfirmed", []) else ""
        lines.append(f"- [{stop}]({_place_url(stop, town)}){flag}")
    return lines


# Markdown needs a blank line between list items for them to render as separate blocks. The
# formatter is asked for one, but a model that runs the bullets together produces a wall of
# text, so the spacing is guaranteed here instead of hoped for.
_TOP_BULLET = re.compile(r"(?m)^(?=[-*] )")

# A tilde is markdown, and planners write a lot of them: "~EUR14 ... alternative: taxi
# (~EUR50)" draws a strikethrough from the first to the second and the reader sees the price
# crossed out. Escaped rather than removed, because "~EUR14" means something the reader wants.
_LONE_TILDE = re.compile(r"(?<!\\)~")


def _escape_tildes(text):
    """Escape tildes so approximate prices render as written instead of as strikethrough."""
    return _LONE_TILDE.sub(r"\\~", text or "")


def _space_bullets(text):
    """Ensure one blank line before every top-level bullet, without touching sub-lines."""
    out, previous = [], ""
    for line in (text or "").splitlines():
        is_top = bool(_TOP_BULLET.match(line))
        # A sub-line under the previous bullet is indented; it stays attached to it.
        if is_top and previous.strip() and not previous.startswith("#"):
            out.append("")
        out.append(line)
        previous = line
    return "\n".join(out)


def _format(prof, plan, steps, run_id=None, warnings=None, coords=None, deadline=None):
    """The itinerary text for a plan: rendered in code unless ITINERARY_RENDERER=llm."""
    if ITINERARY_RENDERER == "llm":
        return _format_llm(prof, plan, steps, run_id, warnings, coords, deadline)
    return _render_plan(prof, plan, coords)


def _format_llm(prof, plan, steps, run_id=None, warnings=None, coords=None, deadline=None):
    """Render the plan via the LLM, degrading to the deterministic renderer if it cannot.

    Off by default (see ITINERARY_RENDERER): the model rewrites every day from the plan on
    every turn, so wording on untouched days drifts and it fills gaps the plan does not have.

    Two ways this call fails to produce text, and both were previously shipped straight to
    the user as an empty itinerary — a caveats banner with nothing underneath:

      * it times out (this is the last and slowest call in the pipeline), or
      * a reasoning model spends its entire completion budget thinking and returns "".

    Either way the plan itself is intact, so falling back to _render_plan always beats
    returning nothing.
    """
    usage.set_module("Output Formatter")
    linked = _with_map_links(plan, prof.get("destination", ""), coords)
    sys = (
        "You are the Output Formatter. Turn the validated plan into a clear, friendly day-by-day "
        "itinerary in Markdown. For each item show time, name, a one-line tip, duration and cost. "
        "Links: use ONLY the URLs present in the plan and never invent one, and never write a "
        "bare URL as text. An item may have a map_url — render its name as a Markdown link to "
        "it; if it has no map_url, leave the name as plain text. ALWAYS use the item's own name "
        "as the link text, including when is_leg is true — \"Walk to Old Town Square\", never the "
        "word \"directions\". A link labelled by what it does instead of where it goes tells the "
        "reader nothing.\n"
        "Start with a title line: \"# <N>-day itinerary — <destination>\".\n"
        "LAYOUT — the itinerary is scanned, not read:\n"
        "- One bullet per item, and put a blank line between bullets so the times separate.\n"
        "- Start each bullet with the time in bold, then the name: **09:00** — [Name](url)\n"
        "- The tip, duration and cost go on indented sub-lines under that bullet. Write the tip "
        "as a plain sentence with NO \"Tip:\" label — the reader can see it is a tip.\n"
        "- An item with unconfirmed: true gets one more sub-line, exactly: "
        f"{UNCONFIRMED_LINE}\n"
        "Costs are per person. End with a per-day and grand total cost. Be concise."
    )
    msgs = [{"role": "system", "content": sys},
            {"role": "user", "content": "Profile:\n" + json.dumps(schemas.compact_profile(prof), ensure_ascii=False) +
                                        "\n\nPlan:\n" + json.dumps(linked, ensure_ascii=False)}]
    # Writing a whole itinerary needs most of a full timeout. Starting the call with less
    # than that spends the remaining time and returns nothing, so below the threshold the
    # deterministic renderer is used directly.
    text = ""
    if _expired(deadline):
        obs.log("format_skipped_low_time", run_id=run_id)
    else:
        try:
            text = chat(msgs, temperature=0.4, max_tokens=3000) or ""
        except Exception as e:
            # Nothing that happens here is worth losing a finished plan over. Whatever the
            # cause — a timeout, the call budget, an upstream 500 — the deterministic
            # renderer below produces the same itinerary without a model call.
            obs.log("format_failed", run_id=run_id, error=type(e).__name__)
            text = ""

    if not _looks_like_itinerary(text, plan):
        text = _render_plan(prof, plan, coords)
        _trace(steps, "Output Formatter", {"plan": linked},
               {"itinerary_markdown": text, "fallback": True})
        obs.log("format_empty_fallback", run_id=run_id)
        return text

    text = _escape_tildes(_space_bullets(text))
    _trace(steps, "Output Formatter", {"plan": linked}, {"itinerary_markdown": text})
    return text


def _looks_like_itinerary(text, plan):
    """True when the formatter actually rendered the plan.

    An empty reply was already caught. This also catches a NON-empty one that describes the
    itinerary instead of writing it — "Great, your 5-day itinerary is ready. Tell me what to
    change" — which shipped as the whole answer, announcing a plan the traveller never saw.

    The test is the plan's own content: a rendering of it names the places in it. Deliberately
    lenient — a third of them, or three, whichever is smaller — so an unusual but real
    itinerary is never thrown away for phrasing.
    """
    body = (text or "").strip()
    if not body:
        return False
    names = [n for n in ((it.get("name") or "").strip()
                         for day in plan.get("days", []) for it in day.get("items", [])) if n]
    if not names:
        return True                       # nothing to check it against; keep what we have
    hits = sum(1 for n in names if n.lower() in body.lower())
    return hits >= min(3, max(1, len(names) // 3))


def _safe_geocode(name):
    """Geocode gate: returns a hit or None; never raises (the network call is best-effort)."""
    try:
        return geocode_place(name)
    except Exception:
        return None


# ---------- Pipeline ----------
class AgentError(RuntimeError):
    """Wraps a failed turn together with the steps recorded before it failed, so the
    partial trace is not lost with the exception. Carries the usage snapshot too, so a
    failed turn's spend still reaches the budget ledger."""

    def __init__(self, message, steps, usage_snapshot=None, ms=None):
        super().__init__(message)
        self.steps = steps
        self.usage = usage_snapshot or {}
        self.ms = ms


def run_agent(user_prompt, state=None):
    """Run one turn, preserving the trace and the spend on failure.

    `state` is the prior {profile, plan} for this conversation, loaded from Supabase by the
    API layer. Passing None simply means no itinerary exists yet, which is exactly how the
    agent behaved before persistence existed.

    Returns {"response", "steps", "state", "branch", "usage", "ms"}. The step list is owned
    here rather than inside the turn, so when something raises mid-run the steps taken so
    far travel out with the error and the UI can show where it stopped.
    """
    steps = []
    meter = usage.start_run()
    t0 = time.monotonic()
    try:
        out = _run_turn(user_prompt, steps, state)
        out["usage"] = meter.snapshot()
        out["ms"] = int((time.monotonic() - t0) * 1000)
        # Call count only. Token and cost figures are not recorded anywhere and the cost is
        # always zero without per-token rates, so logging them was noise.
        obs.log("run_usage", branch=out.get("branch"), calls=meter.snapshot()["calls"])
        return out
    except (ConfigError, CallLimitExceeded):
        # Not "something unforeseen broke": the server has no credentials, or the run hit
        # the spend ceiling. Neither is retryable and neither is the traveller's fault, so
        # they must reach the API layer, which turns each into its own error envelope. The
        # blanket handler below would answer a misconfigured deployment with status "ok"
        # and "try again", which can only ever fail — and hides the outage from the
        # operator. `_plan` re-raises both for the same reason.
        raise
    except Exception as e:
        # Last line of defence. Every stage already degrades on its own, so reaching here
        # means something unforeseen broke — and the traveller should still get a usable
        # reply rather than an error page. Whatever the run managed to produce is delivered
        # with an honest note; the real cause goes to the logs.
        obs.log("run_recovered", error=type(e).__name__, detail=str(e)[:200],
                steps=len(steps))
        return {
            "response": _salvage_response(state, steps),
            "steps": steps,
            "state": schemas.as_obj(state),
            "branch": "error",
            "usage": meter.snapshot(),
            "ms": int((time.monotonic() - t0) * 1000),
        }
    finally:
        usage.end_run()


def _salvage_response(state, steps):
    """The best reply available after an unexpected failure.

    A stored itinerary is worth showing again — the traveller can then edit it, or say
    "carry on" — and is far more use than an apology. With nothing stored, say plainly what
    happened and what to do next.
    """
    plan = schemas.as_obj(schemas.as_obj(state).get("plan"))
    if plan.get("days"):
        prof = schemas.as_obj(schemas.as_obj(state).get("profile"))
        return _with_caveats(
            _render_plan(prof, plan),
            ["Something went wrong partway through this turn, so here is the itinerary as it "
             "stood. Tell me what to change and I will pick up from here."]
            + _open_issues(plan), notes=_advice(plan))
    return ("Something went wrong while I was working on that, and I do not have a plan to "
            "show you yet. Sending the same request again usually works — trips of three or "
            "four days are the most reliable.")


def _with_caveats(response, warnings, notes=None, resumable=False):
    """Prefix the user-visible banners.

    Two distinct things, deliberately shown separately: `warnings` are defects we could not
    fix or verify, and `notes` are advisory travel tips. Merging them made a competent plan
    look broken — a wall of equally-alarming bullets reads as "this itinerary is wrong" when
    most of them are "book ahead" and "cover your shoulders at St. Peter's".
    """
    warn = list(dict.fromkeys(w for w in warnings if w))
    note = list(dict.fromkeys(n for n in (notes or []) if n))
    head = ""
    if warn:
        head += ("> ⚠️ **Delivered with caveats** — this plan was not fully validated:\n"
                 + "\n".join(f"> - {w}" for w in warn) + "\n")
        # The defects are recorded on the plan, so the fix cycle can be re-entered — but a
        # traveller has no way to know that from a list of problems. Saying so turns a dead
        # end into one more message. Only shown when "continue" will actually act on them.
        if resumable:
            head += ('>\n> Reply **continue** and I will work through these and hand back '
                     "the corrected itinerary.\n")
        head += "\n"
    if note:
        head += ("> ℹ️ **Good to know before you go**:\n"
                 + "\n".join(f"> - {n}" for n in note) + "\n\n")
    return head + response


def _open_issues(plan):
    """The defects recorded on a saved plan and not yet resolved."""
    return [i for i in (schemas.as_obj(plan).get("open_issues") or []) if i]


def _advice(plan):
    """The "good to know" travel tips saved with a plan."""
    return [t for t in (schemas.as_obj(plan).get("advice") or []) if t]


def _reverify_open_issues(old_plan, new_plan, prof):
    """Carry a plan's open issues through an edit, re-checking the ones code can check.

    A schedule defect is arithmetic over the plan, so after an edit it is recomputed: one
    the edit fixed is dropped and one the edit introduced is added. So is an opening-hours
    clash, against the hours saved with the plan. Everything else — the critic's judgements,
    clashes with hours not saved — cannot be re-checked here and is kept as written. An edit to day 2 therefore never
    clears a warning about day 1. It used to: the revision showed none of the plan's open
    issues, so a gap still in the saved itinerary vanished from the screen.
    """
    # The opening hours saved with the plan make its opening-hours clashes recomputable too.
    hours = schemas.as_obj(old_plan).get("opening_hours")
    before = set(_computed_defects(old_plan, prof, hours))
    after = _computed_defects(new_plan, prof, hours)
    kept = [i for i in _still_true(_open_issues(old_plan), new_plan, prof)
            if i not in before or i in after]
    added = [d for d in after if d not in before]
    issues = list(dict.fromkeys(kept + added))
    out = {k: v for k, v in new_plan.items() if k != "open_issues"}
    if issues:
        out["open_issues"] = issues
    return out


def _changed_days_line(changed, total_days):
    """One deterministic line saying what an edit touched, e.g. "Updated day 2."."""
    nums = [str(n) for n in changed]
    which = (f"day {nums[0]}" if len(nums) == 1
             else "days " + ", ".join(nums[:-1]) + f" and {nums[-1]}")
    rest = " The other days are unchanged." if len(nums) < total_days else ""
    return f"**Updated {which}.**{rest}"


def _deliver(prof, plan, steps, run_id, deadline, warnings, notes=None, coords=None,
             lead=None):
    """Shared tail for the branches that hand back an itinerary.

    Runs the deterministic budget guard, adds the plan's open issues to the warnings and
    its saved travel tips to the notes — both belong to the plan, so they are shown every
    time it is, not only on the turn that produced them — then renders the plan. `lead` is
    an optional line above the itinerary.
    """
    # Every branch that shows an itinerary comes through here, so every one says when days
    # are missing — after a new plan, an edit, or a "continue".
    _flag_partial(plan, prof)
    # And none offers a day trip it already schedules: an edit can make a day the trip.
    _absorb_day_trip(plan, prof)
    warnings.extend(i for i in _open_issues(plan) if i not in warnings)
    notes = list(notes or [])
    notes.extend(t for t in _advice(plan) if t not in notes)
    # The arrival is said as this schedule has it, whatever was written before.
    _sync_departure(plan, prof, notes)
    ceiling = schemas.budget_ceiling_eur(prof)
    total = plan.get("total_cost_eur", 0)
    if total > ceiling:
        basis = ("your stated budget" if prof.get("budget_amount_eur")
                 else f"the guide for a {prof['budget']} {prof['days']}-day trip")
        warnings.append(f"Estimated cost €{total} per person exceeds ~€{ceiling} — {basis}.")
    if plan.get("timed_out"):
        warnings.append("The agent ran out of time before it could build a full itinerary; "
                        "this is a skeleton. Try a shorter trip, or send the request again.")
    elif plan.get("degraded"):
        warnings.append("The planner could not fully build this itinerary; some days are placeholders.")

    if ITINERARY_RENDERER == "llm" and _expired(deadline):
        response = _render_plan(prof, plan, coords)
        _trace(steps, "Output Formatter", {"plan": plan},
               {"itinerary_markdown": response, "fallback": True})
        # Not surfaced to the traveller: the itinerary is the same itinerary either way, and
        # only the prose differs. Calling that a caveat makes a sound plan look defective.
        obs.log("format_fallback", run_id=run_id)
    else:
        response = _format(prof, plan, steps, run_id, warnings, coords, deadline)
    if lead:
        response = f"{lead}\n\n{response}"
    return _with_caveats(response, warnings, notes,
                         resumable=bool(plan.get("open_issues")))


# An open issue saying an activity starts when the traveller asked it not to (audit).
_TIMING_ISSUE = re.compile(r"^Day \d+: '.+' starts at \d{1,2}:\d{2}.*, but you asked for ")


def _resume_fix(prof, plan, outstanding, steps, run_id, deadline, conversation=""):
    """Work through defects an earlier turn delivered but never resolved.

    A plan can ship with a caveat listing what the critic found and nothing corrected — the
    run reached its cycle or time budget mid-review. The defects are recorded on the plan,
    so a later "continue" is a request to finish the job rather than a description of a new
    trip. One fix pass against the recorded list, then one review of the result: whatever is
    still outstanding is recorded again, so asking a second time makes further progress
    instead of repeating this turn. Stops the fix adds get the first run's checks before the
    plan is saved: looked up on the map around their day's town, their opening hours checked
    against the day they are on, and web sources put to the reviewer for any not confirmed.

    A repeated stop is settled first, at its own slot (_replace_repeats), and a saved warning
    the plan no longer earns is dropped (_still_true). When that leaves nothing outstanding
    the plan is not rewritten or reviewed again: every other item stays exactly as it was.

    An activity at a time the traveller asked it not to be is next: the editor is given each
    one by name, day and time, and what already kept to the request stays where it was
    (_keep_in_place). Re-planning the trip for a lunch at 12:00 would move everything else.

    Returns (plan, response).
    """
    warnings = []
    if _expired(deadline):
        return plan, _with_caveats(
            _render_plan(prof, plan),
            ["Ran out of time before I could work on the outstanding issues."] + outstanding,
            notes=_advice(plan))

    # The hours saved with the plan: the fix chooses a day the stop is open, and the result
    # is re-checked against them, as on the first run.
    hours = dict(plan.get("opening_hours") or {})
    destination = prof.get("destination") or ""
    extra = []          # this turn's own notes: the departure timing, stops left out as closed
    # The stops the plan already had were checked when it was made: only new ones are looked
    # up, and their hours join the saved ones for the checks below.
    lookups, evidence = _saved_lookups(plan, prof)
    given = plan
    plan = _replace_repeats(plan, prof, steps, lookups, hours, notes=extra, run_id=run_id,
                            deadline=deadline)
    outstanding = _still_true(outstanding, plan, prof)
    timing = _rule_findings(plan, prof, hours)[0]
    if timing and not _expired(deadline, _EDIT_PASS_SECONDS):
        edited, changed, _, info = _edit_plan(prof, plan, conversation, steps, run_id,
                                              sunsets=_plan_sunsets(plan), problems=timing,
                                              only_days=_days_named(timing, plan))
        if changed:
            plan = _no_worse_days(plan, _settle_timing(plan, edited, prof, hours), prof, hours)
        extra.extend(f"Day {u['day']}: {u['reason'].rstrip('.')}." for u in info["unresolved"]
                     if any(t.startswith(f"Day {u['day']}:")
                            for t in _rule_findings(plan, prof, hours)[0]))
    # What is still wrong with the timing is found again below with the other computed checks.
    outstanding = [i for i in outstanding if not _TIMING_ISSUE.match(i)]
    rewrite = bool(outstanding)
    obs.log("resume_plan", run_id=run_id, outstanding=outstanding, rewrite=rewrite)
    try:
        fixed = dict(plan)
        if rewrite:
            # The fix pass is told not to look anything up, so anything it needs has to be in
            # the prompt already. Costs are the commonest thing a review leaves outstanding,
            # and a correction made from model memory is years out of date; this is one HTTP
            # call and no extra model turn. It degrades to None, as on the planning path.
            feedback = {"issues": outstanding, "fixes": []}
            if hours:
                feedback["opening_hours"] = _hours_for_fix(plan, prof, hours)
            fixed = _plan(prof, steps, draft=plan, feedback=feedback, run_id=run_id,
                          deadline=deadline, prices=_prices_for(prof))
    except Exception:
        # Keep the itinerary the traveller already has rather than losing the turn to a
        # failed correction, and repeat the defects so nothing quietly disappears.
        obs.log("resume_fix_failed", run_id=run_id)
        fixed, remaining, notes = plan, list(outstanding), []
    else:
        # The checks the first run made, in its order, for what this fix changed. Observed:
        # a fix replaced a museum's closing day with three stops in Szentendre, none looked
        # up, so the open-air museum went onto a Monday with its hours never checked.
        if plan.get("day_trip") and not fixed.get("day_trip"):
            fixed["day_trip"] = plan["day_trip"]
        if plan.get("local_names"):
            fixed["local_names"] = {**(fixed.get("local_names") or {}), **plan["local_names"]}
        for key in ("time_rules", "sunset"):   # a re-plan is held to them as an edit is
            if plan.get(key):
                fixed[key] = plan[key]
        _absorb_day_trip(fixed, prof)          # that day's stops are looked up around its town
        _check_places(fixed, prof, lookups, evidence, hours, {}, run_id, deadline)
        fixed = _move_closed_stops(fixed, prof, hours, extra)
        if rewrite:                            # which may have brought a repeat back
            fixed = _replace_repeats(fixed, prof, steps, lookups, hours, notes=extra,
                                     run_id=run_id, deadline=deadline)
        fixed = _trim_free_time(_reject_repeated_meals(fixed, prof, extra))
        fixed = _fit_departure(fixed, prof, extra)
        # A request nothing is scheduled for, when that was outstanding or this repair's doing.
        # One the traveller edited out themselves is neither.
        before = _missing_requests(given, prof)
        computed = _computed_defects(fixed, prof, hours) + [
            m for m in _missing_requests(fixed, prof) if m in outstanding or m not in before]
        if _expired(deadline) or not rewrite:
            remaining, notes = computed, []
        else:
            try:
                verdict = _reflect(prof, fixed, steps, run_id, found=computed,
                                   suspect=audit.check_costs(fixed, prof)
                                   + audit.check_checkin(fixed, prof),
                                   closures=_closure_candidates(fixed, evidence, set()))
                fixed = _settle_names(fixed, verdict, prof, steps, lookups, hours, {}, set(),
                                      notes=extra, run_id=run_id, deadline=deadline)
                remaining, notes = verdict["must_fix"], verdict["be_aware"]
                gone = _verified_closures(verdict.get("closed"), evidence, destination)
                if gone:
                    fixed = _remove_closed(fixed, gone, destination)
                    extra.extend(_closure_note(g) for g in gone)
                    # No fix pass is left to fill the hole, so it is shipped as a defect.
                    remaining = ([m for m in remaining if not _is_computed_defect(m)]
                                 + _computed_defects(fixed, prof, hours))
            except Exception:
                # A review that cannot finish must not take the corrected plan with it. The
                # computed checks above cost nothing and already ran, so their findings still
                # reach the traveller.
                obs.log("resume_review_failed", run_id=run_id)
                remaining, notes = computed, []
        # New stops no lookup confirmed are marked; marks and address notes the plan already
        # had stay on the stops they belong to.
        fixed, _ = _mark_unconfirmed(fixed, lookups, prof, evidence)
        fixed = _carry_unconfirmed(given, fixed, add_only=True)
        obs.log("resume_places_checked", run_id=run_id,
                looked_up=[lk["query"] for lk in lookups if lk.get("by") == "check"],
                unconfirmed=[lk["query"] for lk in lookups
                             if lk.get("by") == "check" and lk["status"] != "match"])

    saved_hours = _plan_hours(fixed, hours)
    if saved_hours:
        fixed["opening_hours"] = saved_hours
    else:
        fixed.pop("opening_hours", None)
    if remaining:
        fixed["open_issues"] = list(dict.fromkeys(remaining))
        warnings.extend(fixed["open_issues"])
    else:
        fixed.pop("open_issues", None)
    # The review just read the whole corrected plan, so its tips replace the old ones. With
    # no review (out of time, or it failed) the tips already saved still stand.
    if notes:
        fixed["advice"] = list(dict.fromkeys(notes))
    # Timing asked for that a day cannot fit is said, with why; it is not an open issue.
    response = _deliver(prof, fixed, steps, run_id, deadline, warnings,
                        list(notes) + _current_notes(extra, fixed)
                        + _rule_findings(fixed, prof, hours)[1],
                        coords=_safe_geocode(prof.get("destination", "")))
    return fixed, response


def _run_turn(user_prompt, steps, state=None):
    """Run one turn. `user_prompt` is the conversation transcript; `state` is the prior
    {profile, plan}. Returns {"response", "steps", "state", "branch"} for every branch."""
    run_id = obs.new_run_id()
    deadline = time.monotonic() + MAX_RUN_SECONDS
    # No LLM call may run past this, whenever it starts.
    llm_set_wall(time.monotonic() + HARD_WALL_SECONDS)
    conversation = user_prompt or ""

    prior = schemas.as_obj(state)
    prior_plan = schemas.validate_draft_plan(prior.get("plan"))
    prior_profile = schemas.validate_profile(prior.get("profile")) if prior.get("profile") else None

    obs.log("run_start", run_id=run_id, chars=len(conversation), has_plan=bool(prior_plan))

    decision = _profile(conversation, has_plan=bool(prior_plan))
    missing = decision["missing"]

    # A stored profile answers for whatever this turn did not restate. Intake re-extracts
    # from the transcript alone, so a short follow-up on a conversation the server already
    # holds — "what does day 2 cost?" sent with its conversation_id — reads as a brand-new
    # request with every required field missing, and the traveller is asked where they want
    # to go while their itinerary is on screen. Only gaps are filled: anything the turn did
    # state still wins, so changing a required field is still seen and still re-confirmed.
    if missing and prior_profile:
        merged = dict(prior_profile)
        merged.update({k: v for k, v in schemas.as_obj(decision["profile"]).items()
                       if v not in (None, "", [], {})})
        if not schemas.missing_required(merged):
            obs.log("intake_filled_from_state", run_id=run_id, filled=missing)
            decision["profile"], missing = merged, []

    # ---- Branch A: required info still missing -> ask, stop (no planner, no token waste). ----
    if missing:
        question = decision["question"] or _fallback_question(missing)
        _trace(steps, "Conversational Intake", {"conversation": conversation},
               {"stage": "clarify", "missing": missing, "reply": question})
        obs.log("intake_clarify", run_id=run_id, missing=missing)
        return {"response": question, "steps": steps, "state": prior, "branch": "clarify"}

    prof = schemas.validate_profile(decision["profile"])
    intent, confirmed = decision["intent"], decision["confirmed"]

    # Deterministic override of the model's intent: changing a required field is a new trip,
    # not an edit. Force re-confirmation so an existing itinerary is never silently replaced.
    #
    # A question is exempt. The override exists to stop an itinerary being thrown away
    # without the traveller agreeing to it, and answering a question mutates nothing — it
    # replies from the stored profile and hands the stored plan straight back. Applying it
    # there costs the guard nothing and gains a failure mode: intake re-reads the whole
    # transcript every turn, so a profile it merely rephrases can differ from the stored one
    # even on a turn that asked for no change at all, and the traveller is answered with a
    # confirmation prompt for the plan they were asking about.
    changed_fields = (_required_changed(prior_profile, prof)
                      if prior_plan and prior_profile and intent != "question" else [])
    replacing = bool(changed_fields)
    if replacing:
        obs.log("intake_replace", run_id=run_id, changed=changed_fields)
        intent, confirmed = "replace", False

    # While the traveller is answering the confirmation question, intake owns the turn. A
    # stale plan from earlier in the conversation is still in state, so anything ambiguous —
    # a typo, a half-formed thought — was being read as a question or an edit and answered
    # against the itinerary being REPLACED: "the entry X is not in the itinerary", about a
    # trip the traveller had already moved on from. Nothing is planned, edited or answered
    # until the trip on the table is confirmed.
    if not confirmed and _awaiting_confirmation(conversation):
        obs.log("intake_holds_turn", run_id=run_id, intent=intent)
        intent = "confirm"

    # ---- Branch F: carry on with the plan we already have. -----------------------------
    # "continue" states nothing about where, how long, for whom or at what budget, so it
    # cannot be a request for a different trip — but intake reads the whole transcript and
    # would classify it off the trip described earlier, sending the traveller back to a
    # confirmation prompt for an itinerary they already have. This runs ahead of the intent
    # branches, and ahead of the `replacing` override above, for that reason.
    #
    # With defects recorded against the plan it means "finish what you started", which is a
    # fix cycle rather than a description of the plan. Without them there is nothing to
    # finish, and the plan is shown again as it is. A "carry on" used to go to the editor
    # then, which, given no request, made one up: live, it turned a day into a trip to
    # Szentendre nobody had asked for. A "validate" is still left to intake to route.
    resuming = _resume_phrase(conversation) if prior_plan else ""
    # A plan with open issues was shown with "Reply continue and I will work through these";
    # a bare "yes" or "go ahead" to that is a continue. Not while a new trip awaits
    # confirmation, where "yes" confirms it.
    if not resuming and prior_plan and _open_issues(prior_plan) \
            and not _awaiting_confirmation(conversation) \
            and _is_affirmative(_latest_user_message(conversation) or conversation):
        resuming = "resume"
    if resuming:
        base = prior_profile or prof
        outstanding = [i for i in (prior_plan.get("open_issues") or []) if i]
        if outstanding:
            _trace(steps, "Conversational Intake", {"conversation": conversation},
                   {"stage": "resume", "open_issues": outstanding})
            obs.log("intake_resume", run_id=run_id, outstanding=len(outstanding))
            plan, response = _resume_fix(_with_words(base, conversation), prior_plan,
                                         outstanding, steps, run_id, deadline, conversation)
            obs.log("run_end", run_id=run_id, branch="resume", steps=len(steps))
            return {"response": response, "steps": steps,
                    "state": {"profile": base, "plan": plan}, "branch": "resume"}
        if resuming == "resume":
            _trace(steps, "Conversational Intake", {"conversation": conversation},
                   {"stage": "resume", "open_issues": []})
            response = _deliver(base, prior_plan, steps, run_id, deadline, [],
                                coords=_safe_geocode(base.get("destination", "")),
                                lead=NOTHING_OUTSTANDING)
            obs.log("run_end", run_id=run_id, branch="resume", steps=len(steps))
            return {"response": response, "steps": steps,
                    "state": {"profile": base, "plan": prior_plan}, "branch": "resume"}

    # ---- Branch D: a question about the existing plan -> answer it, change nothing. ----
    if prior_plan and intent == "question":
        _trace(steps, "Conversational Intake", {"conversation": conversation},
               {"stage": "question", "intent": intent, "profile": prof})
        base = prior_profile or prof
        answer = _answer_question(base, prior_plan, conversation, steps, run_id)
        obs.log("run_end", run_id=run_id, branch="question", steps=len(steps))
        return {"response": answer or "I could not answer that from the itinerary.",
                "steps": steps, "state": {"profile": base, "plan": prior_plan},
                "branch": "question"}

    # ---- Branch E: revise the existing plan -> patch it, do not re-plan from scratch. ----
    if prior_plan and intent == "revise":
        _trace(steps, "Conversational Intake", {"conversation": conversation},
               {"stage": "revise", "intent": intent, "profile": prof})
        base = prior_profile or prof
        warnings = []
        if _expired(deadline):
            # No budget to edit; hand back what exists rather than nothing.
            return {"response": _with_caveats(
                        _render_plan(base, prior_plan),
                        ["Ran out of time before the change could be applied."]
                        + _open_issues(prior_plan), notes=_advice(prior_plan),
                        resumable=bool(_open_issues(prior_plan))),
                    "steps": steps, "state": {"profile": base, "plan": prior_plan},
                    "branch": "revise"}

        checks = _with_words(base, conversation)
        new_plan, changed, summary, lines, rules = _revise(checks, prior_plan, conversation,
                                                           steps, run_id, deadline)
        lead = None
        # Recomputed whether or not a day changed: the timing asked for is saved with the
        # plan either way, so what it still finds is shown and "continue" can work on it.
        new_plan = _reverify_open_issues(prior_plan, new_plan, checks)
        if changed:
            lead = _changed_days_line(changed, len(new_plan.get("days", [])))
        elif rules and not _rule_findings(new_plan, base)[0]:
            lead = ("**Nothing was changed.**" if lines else
                    "**Nothing needed to change:** every day already does what you asked.")
        else:
            warnings.append("I could not apply that change"
                            + (f" — {summary}" if summary else ", so the plan is unchanged."))
        if lines:
            lead = ((lead + "\n\n") if lead else "") + "\n".join(f"- {x}" for x in lines)
        # No critic pass here: a revision is a bounded, user-requested edit and the
        # deterministic budget guard below still runs. Code checks it on every day, and a
        # second editor call is made only for what that finds (_revise).
        response = _deliver(base, new_plan, steps, run_id, deadline, warnings,
                            coords=_safe_geocode(base.get('destination', '')), lead=lead)
        obs.log("run_end", run_id=run_id, branch="revise", changed_days=changed,
                steps=len(steps))
        return {"response": response, "steps": steps,
                "state": {"profile": base, "plan": new_plan}, "branch": "revise"}

    # ---- Branch B: complete but not confirmed -> show profile, ask to confirm, stop. ----
    # Still one LLM call so far; we do not plan against an unconfirmed profile.
    if not confirmed:
        reply = _confirmation_message(prof)
        if replacing:
            reply = ("That looks like a different trip from the one I already planned, so let me "
                     "check before I replace it.\n\n") + reply
        _trace(steps, "Conversational Intake", {"conversation": conversation},
               {"stage": "confirm", "intent": intent, "replacing": replacing,
                "changed_fields": changed_fields, "profile": prof, "reply": reply})
        obs.log("intake_confirm", run_id=run_id, replacing=replacing)
        # The existing plan is kept in state: if the user backs out, it is not lost.
        return {"response": reply, "steps": steps,
                "state": {"profile": prof, "plan": prior_plan}, "branch": "confirm"}

    # ---- Branch C: user confirmed -> only now spend tokens on the heavy loops. ----
    # Saved with the trip, so a "continue" still has them however the transcript is cut.
    prof["request"] = _traveller_words(conversation)
    _trace(steps, "Conversational Intake", {"conversation": conversation},
           {"stage": "plan", "profile": prof})
    obs.log("intake_confirmed", run_id=run_id, destination=prof["destination"], days=prof["days"])

    warnings = []
    # Already needed to validate the destination; keeping the hit gives the itinerary a real
    # centred map link for free, with no extra network call.
    coords = _safe_geocode(prof["destination"])
    # Filled in by maps_tool observations during planning; consumed by the hours check and
    # the travel-time pass, so neither has to look up what we already fetched.
    hours_seen, coords_seen = {}, {}
    lookups = []        # every map lookup's outcome; see _mark_unconfirmed
    if coords is None:
        warnings.append(f'Could not locate "{prof["destination"]}" — it may be invalid or the '
                        "itinerary may be generic.")

    forecast, prices = _forecast_for(prof, coords), _prices_for(prof)
    draft = _plan(prof, steps, run_id=run_id, deadline=deadline,
                  forecast=forecast, prices=prices, hours_seen=hours_seen,
                  coords_seen=coords_seen, city_coords=coords, lookups=lookups)
    extra = _drop_extra_days(draft, prof)     # before the checks and the review read it
    if extra:
        obs.log("extra_days_dropped", run_id=run_id, days=extra)
    # Stops the planner did not look up are looked up now, before the travel times and the
    # review use the draft; stops still unconfirmed get web sources for the reviewer.
    evidence, judged, removed = {}, set(), []
    pairs = set()       # stops already checked for being one place; see _settle_names
    destination = prof.get("destination") or ""
    # Before the lookups: a day trip the draft already schedules is not offered again, and
    # that day's stops are looked up around its town.
    _absorb_day_trip(draft, prof)
    _check_places(draft, prof, lookups, evidence, hours_seen, coords_seen, run_id, deadline)
    draft = _check_day_trip(draft, prof, coords, run_id)
    day_trip = draft.get("day_trip")     # a fix rewrites the days, not this; see below
    notes = []          # this turn's own notes (measured legs, stops left out as closed)
    tips = []           # the latest review's travel tips, saved with the plan as `advice`
    unresolved = []     # defects being shipped rather than fixed; see _unfixed() below

    def _unfixed(defects):
        """Ship these defects as caveats and remember that nothing corrected them.

        `warnings` also carries things that are not the plan's fault — a destination that
        would not geocode, a run that timed out — so it cannot double as the record of what
        is still wrong with the itinerary itself.
        """
        unresolved.extend(defects)
        warnings.extend(defects)

    for c in range(MAX_REFLECT_CYCLES):
        if _expired(deadline):
            break  # no budget left to review the draft; ship what we have
        # Costs nothing and never fails: arithmetic over the draft plus hours we already
        # looked up. Runs before the critic so its findings can be handed over as fact.
        if c == 0:
            # Once per turn, on the first draft: measured travel times before anything is
            # checked against them, so the schedule audit judges real durations.
            draft, legs_fixed = _apply_travel_times(draft, prof, coords_seen, run_id)
            if legs_fixed:
                notes.append(f"Travel times for {legs_fixed} legs are measured, not estimated.")
        # After the measured travel times, which can lengthen the airport transfer, and on
        # every draft a fix returns: stops on a day they are closed are moved where the
        # hours allow, then the last day is laid out back from the departure.
        draft = _move_closed_stops(draft, prof, hours_seen, notes)
        draft = _replace_repeats(draft, prof, steps, lookups, hours_seen, coords_seen,
                                 avoid=[g["venue"] for g in removed], notes=notes,
                                 run_id=run_id, deadline=deadline)
        draft = _reject_repeated_meals(draft, prof, notes)
        draft = _fit_departure(draft, prof, notes)
        found = _computed_defects(draft, prof, hours_seen) + _missing_requests(draft, prof)
        # Costs go down the weaker channel. Live prices were handed to the planner but
        # nothing proves it used them, and an item at EUR0 is the shape of having ignored
        # them — it is also the shape of a genuinely free one, which is why this is put to
        # the critic rather than counted as a defect. If it were counted as one, an
        # itinerary would be sent back for a fix over a breakfast the hotel includes.
        suspect = audit.check_costs(draft, prof) + audit.check_checkin(draft, prof)
        # The review is optional; writing the plan up is not. With little time left, skipping
        # it leaves the formatter enough to work with — a good plan reviewed by nobody beats
        # a reviewed plan nobody can read.
        if _expired(deadline):
            # Out of time for a review, but the checks above already ran and cost nothing,
            # so their findings still reach the traveller.
            _unfixed(found)
            break
        # A review that fails must not take the plan with it. The draft is already valid;
        # losing the whole turn because the critic timed out is the worst possible trade.
        closures = _closure_candidates(draft, evidence, judged)
        try:
            v = _reflect(prof, draft, steps, run_id, found=found, suspect=suspect,
                         closures=closures)
        except (CallLimitExceeded, Exception):
            obs.log("review_failed", run_id=run_id)
            _unfixed(found)
            break
        draft = _settle_names(draft, v, prof, steps, lookups, hours_seen, coords_seen, pairs,
                              avoid=[g["venue"] for g in removed], notes=notes, run_id=run_id,
                              deadline=deadline)
        judged.update(_plain(x["venue"]) for x in closures)
        # A stop is removed only on a claim that survives checking against its source.
        gone = _verified_closures(v.get("closed"), evidence, destination)
        if v.get("closed"):
            obs.log("closure_claims", run_id=run_id,
                    claimed=[x["venue"] for x in v["closed"]],
                    verified=[g["venue"] for g in gone])
        if gone:
            draft = _remove_closed(draft, gone, destination)
            removed.extend(gone)
            notes.extend(_closure_note(g) for g in gone)
            # Removing a stop can leave a hole or an empty day. Those go to the fix like any
            # other computed defect, rather than shipping unnoticed behind a PASS.
            v["must_fix"].extend(d for d in _computed_defects(draft, prof, hours_seen)
                                 if d not in v["must_fix"])
            if v["must_fix"]:
                v["verdict"] = "FAIL"
        # Kept even on PASS: these are useful, not failures. Each review reads the whole
        # current plan, so its tips replace the last review's rather than adding to them —
        # adding them up showed the traveller "Dress warmly…" and the taxi advice twice.
        # A review with nothing to add leaves the earlier tips in place.
        if v["be_aware"]:
            tips = list(v["be_aware"])
        if v["verdict"] == "PASS":
            break
        # Only the clock stops a fix. Reserving room for a whole fresh plan plus another
        # review meant the guard demanded most of the budget be unspent, so the fix never
        # ran — but a fix is a small call: it patches a draft against a list of defects
        # rather than researching a trip from scratch. Every call is truncated by the wall,
        # so an optimistic start cannot overrun; the worst case is this draft ships as-is.
        if c == MAX_REFLECT_CYCLES - 1 or _expired(deadline):
            # The re-planned draft may have fixed some of these. Re-run the free checks so
            # the traveller is only warned about defects that are still there.
            # An early check-in the review confirmed is kept like them: it was dropped here,
            # so the first reply hid what the next "continue" then reported.
            still_wrong = set(_computed_defects(draft, prof, hours_seen)
                              + audit.check_checkin(draft, prof))
            v["must_fix"] = [m for m in v["must_fix"]
                             if m in still_wrong or not _is_computed_defect(m)]
            # Out of cycles or time — deliver best effort, but say so. A FAIL carrying
            # nothing at all means the critic's own reply was unusable (validate_verdict
            # defaults to FAIL by design); shipping with no caveat would read to the user as
            # "fully validated".
            if v["must_fix"]:
                _unfixed(v["must_fix"])
            elif not v["answered"]:
                # Only when the critic genuinely did not answer. This used to fire whenever
                # it returned nothing at all, which is also what a clean second pass looks
                # like after the fix cycle repaired everything the first pass found — so a
                # plan whose defects had all been corrected was delivered under a banner
                # saying it had not been validated.
                warnings.append(
                    "The reviewer could not complete its check, so this itinerary has not "
                    "been validated. Times, opening hours and costs are worth confirming "
                    "yourself.")
            break
        # Same for the fix: if it cannot finish, keep the draft we already have.
        previous_draft = draft
        feedback = {"issues": v["must_fix"], "fixes": v["fixes"]}
        if removed:
            feedback["closed_do_not_add_back"] = [g["venue"] for g in removed]
        hours = _hours_for_fix(previous_draft, prof, hours_seen)
        if hours:
            feedback["opening_hours"] = hours
        try:
            draft = _plan(prof, steps, draft=previous_draft, feedback=feedback,
                          run_id=run_id, deadline=deadline, forecast=forecast,
                          prices=prices, hours_seen=hours_seen, coords_seen=coords_seen,
                          lookups=lookups)
        except Exception:
            obs.log("fix_failed", run_id=run_id)
            draft = previous_draft
            _unfixed(v["must_fix"])
            break
        # A fix may bring a closed stop back or add new ones: the first is undone whatever
        # the planner wrote, the second are looked up like the first draft's.
        draft = _remove_closed(draft, removed, destination)
        if day_trip and not draft.get("day_trip"):
            draft = {**draft, "day_trip": day_trip}
        # Found once, a second name stays known: the rewrite does not carry it.
        draft = {**draft, "local_names": {**(draft.get("local_names") or {}),
                                          **(previous_draft.get("local_names") or {})}}
        # A fix that replaced a closed stop's day with the suggested trip has scheduled it.
        if _absorb_day_trip(draft, prof):
            day_trip = None
        _check_places(draft, prof, lookups, evidence, hours_seen, coords_seen, run_id,
                      deadline)

    # When time ran out straight after a fix, the loop did not reach these for its draft;
    # and the last review may have found two names for one place to eat.
    draft = _move_closed_stops(draft, prof, hours_seen, notes)
    draft = _trim_free_time(_reject_repeated_meals(draft, prof, notes))
    draft = _fit_departure(draft, prof, notes)
    # The plan as saved is what is checked, not a fix's account of it: one fix wrote
    # "rescheduled from Monday" in a note and left the visit on Monday. Each day, start time
    # and duration is checked again here. The last review has usually done this already,
    # but when time ran out straight after a fix nothing had, and whatever the fix left wrong
    # shipped without a warning.
    missed = [d for d in _computed_defects(draft, prof, hours_seen)
              + _missing_requests(draft, prof) if d not in unresolved]
    if missed:
        obs.log("defects_after_fix", run_id=run_id, defects=missed)
        _unfixed(missed)
    # Recorded on the plan, not just announced in the reply. The caveat above the itinerary
    # tells the traveller what is still wrong; this is what lets them then say "continue"
    # and have the agent act on it, and it survives being stored and reloaded.
    if unresolved:
        draft["open_issues"] = list(dict.fromkeys(unresolved))
    # A tip about a stop that was left out as closed would send the traveller to it anyway.
    if removed:
        gone_names = [_plain(g["venue"]) for g in removed]
        tips = [t for t in tips if not any(g in _plain(t) for g in gone_names)]
        notes = [n for n in notes
                 if n.startswith("Left out ") or not any(g in _plain(n) for g in gone_names)]
    # Saved with the plan so they are shown again with it after an edit. The travel-times
    # line is left out: it describes this turn's measurement, not the trip.
    if tips:
        draft["advice"] = list(dict.fromkeys(tips))
    # Saved so an edit or a "continue" can re-check the stops' days and times against them.
    hours = _plan_hours(draft, hours_seen)
    if hours:
        draft["opening_hours"] = hours
    # After the last fix, so the marks describe the plan that is delivered and saved.
    draft, unconfirmed = _mark_unconfirmed(draft, lookups, prof, evidence)
    obs.log("places_checked", run_id=run_id, lookups=len(lookups),
            by_planner=sum(1 for lk in lookups if lk.get("by") != "check"),
            by_check=sum(1 for lk in lookups if lk.get("by") == "check"),
            matched=sum(1 for lk in lookups if lk["status"] == "match"),
            no_match=sum(1 for lk in lookups if lk["status"] == "no_match"),
            errors=sum(1 for lk in lookups if lk["status"] == "error"),
            kept_unconfirmed=unconfirmed, removed_closed=[g["venue"] for g in removed])
    response = _deliver(prof, draft, steps, run_id, deadline, warnings,
                        _current_notes(notes, draft), coords)
    obs.log("run_end", run_id=run_id, branch="plan", steps=len(steps), warnings=len(warnings))
    return {"response": response, "steps": steps,
            "state": {"profile": prof, "plan": draft}, "branch": "plan"}
