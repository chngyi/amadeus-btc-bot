"""Claude's morning note above the briefing, and the why that follows a bigger-than-forecast alert.

    python tests/test_narrate.py

Temporary database, a fake Claude client, no network, no Telegram.
"""
import asyncio, json, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
pl.set_kv("chat", "on")
import anthropic, httpx
import bot, chat, llm, narrate

chat.ANTHROPIC_API_KEY = "sk-ant-test-not-a-real-key"
bot.ALLOWED_CHAT_ID = "1"
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


def reply(text="Funding flipped negative overnight, which means shorts now pay longs.", stop="end_turn", tin=3000, tout=400):
    return NS(content=[NS(type="thinking", thinking="..."), NS(type="text", text=text)], stop_reason=stop,
              usage=NS(input_tokens=tin, output_tokens=tout, cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeClaude:
    """Stands in for the Anthropic client: records each request, answers with `self.reply` (or raises it)."""
    def __init__(self):
        self.calls, self.reply, self.opts = [], reply(), None
        self.messages = self
    def with_options(self, **kw):
        self.opts = kw
        return self
    def create(self, **kw):
        self.calls.append(kw)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


fake = FakeClaude()
llm._client = fake
now = datetime.now(timezone.utc)
usage = lambda: json.loads(pl.get_kv("chat_usage") or '{"tokens": 0, "msgs": 0}')

# --- the request itself ------------------------------------------------------------------------
parts = [("WHAT CHANGED SINCE YESTERDAY", "Funding -0.01% from +0.02%"), ("MARKET SNAPSHOT", "BTC 46,500"), ("EMPTY ONE", "  ")]
note = narrate.briefing_note(parts, now)
req = fake.calls[-1]
check("the note is Claude's text", note == fake.reply.content[1].text)
check("one request on the conversation's model and effort, with no tools", len(fake.calls) == 1 and req["model"] == narrate.CHAT_MODEL
      and req["output_config"] == {"effort": narrate.CHAT_EFFORT} and "tools" not in req and req["max_tokens"] == narrate.MAX_TOKENS)
user = req["messages"][0]["content"]
check("the readings are in the message, each under its name; an empty one is left out", len(req["messages"]) == 1
      and "=== WHAT CHANGED SINCE YESTERDAY ===\nFunding -0.01% from +0.02%" in user and "=== MARKET SNAPSHOT ===\nBTC 46,500" in user and "EMPTY ONE" not in user)
check("the date and time go in the message, not in the system prompt", f"{now.astimezone(narrate._tz()):%d %b %Y}" in user and f"{now.year}" not in req["system"])
for name, system in (("briefing", narrate.BRIEF_SYSTEM), ("why", narrate.WHY_SYSTEM)):
    check(f"the {name} prompt carries the honesty rules", narrate.RULES in system and "Do not add a direction opinion of your own" in system
          and "None has been tested as a signal" in system and "Every number you write must be in the material" in system and "No advice" in system)
check("the why prompt forbids reading the move as a forecast", "says nothing about what comes next" in narrate.WHY_SYSTEM)
u = usage()
check("what it cost is added to the conversation's daily budget, as tokens not as a message", u["tokens"] == 3400 and u["msgs"] == 0, u)

# --- when there is no text -----------------------------------------------------------------------
def fails(fn, why=""):
    try:
        fn()
    except narrate.Unavailable as e:
        return why in str(e)
    return False

n = len(fake.calls)
pl.set_kv("chat", "off")
check("/chat off: no note and no request", fails(lambda: narrate.briefing_note(parts, now), "switched off") and len(fake.calls) == n)
pl.set_kv("chat", "on")
pl.set_kv("chat_usage", json.dumps({"day": f"{now.astimezone(narrate._tz()):%Y-%m-%d}", "tokens": chat.CHAT_DAILY_TOKENS, "msgs": 3}))
check("budget used up: no note and no request", fails(lambda: narrate.briefing_note(parts, now), "budget") and len(fake.calls) == n)
pl.set_kv("chat_usage", "{}")
key, chat.ANTHROPIC_API_KEY = chat.ANTHROPIC_API_KEY, ""
check("no key: no note and no request", fails(lambda: narrate.briefing_note(parts, now), "ANTHROPIC_API_KEY") and len(fake.calls) == n)
chat.ANTHROPIC_API_KEY = key
check("nothing to write from: no request", fails(lambda: narrate.briefing_note([("A", "")], now)) and len(fake.calls) == n)
fake.reply = reply(stop="max_tokens")
check("a cut-off answer is not used", fails(lambda: narrate.briefing_note(parts, now), "max_tokens"))
check("...but its tokens are still counted", usage()["tokens"] == 3400)
fake.reply = reply(stop="refusal", text="")
check("a declined answer is not used", fails(lambda: narrate.briefing_note(parts, now), "refusal"))
fake.reply = anthropic.APIConnectionError(message="down", request=httpx.Request("POST", "https://api.anthropic.com"))
check("an API error becomes Unavailable, never a crash", fails(lambda: narrate.briefing_note(parts, now), "APIConnectionError"))
long = " ".join(f"Sentence number {i} is here." for i in range(200))
fake.reply = reply(text=long)
cut = narrate.briefing_note(parts, now)
check("a runaway answer is cut at a sentence end", len(cut) <= narrate.NOTE_MAX + 2 and cut.endswith(". …") and cut.startswith("Sentence number 0"), len(cut))
check("the why looks back to when the forecast was made, within limits", [narrate.why_hours(m) for m in (20, 130, 240, 999)] == [2, 3, 4, narrate.HORIZON_H + 1])

# --- the daily briefing --------------------------------------------------------------------------
bot.BRIEF_HOUR = 0
tz = narrate._tz()
bot.market.collect = lambda: {"px": 46500.0, "errors": {}}
bot.market.text = lambda snap, tz, title="x": "BOARD NUMBERS"
bot.whatchanged.text = lambda tz: "CHANGED NUMBERS"
chat.t_call = lambda: "CALL TEXT"
chat.t_news = lambda: "NEWS TEXT"
bot.traders.scorecard_text = lambda tz: "SCORECARD TEXT"
bot.report.text = lambda tz: "REPORT"
pl.set_kv("report_week", f"{datetime.now(tz):%G-W%V}")       # the weekly report is not under test


def brief(effects=None):
    ctx = MagicMock()
    ctx.bot.send_message = AsyncMock(side_effect=effects)
    asyncio.run(bot.brief_job(ctx))
    return [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]


def new_day():
    for k in ("brief_day", "brief_note", "chat_usage"):
        pl.set_kv(k, "")
    pl.set_kv("brief", "on")
    bot._health.pop("brief_job", None)
    return len(fake.calls)

n = new_day()
fake.reply = reply(text="The one thing that stands out today is funding.")
sent = brief()
check("the briefing opens with the note, then the numbers exactly as before", len(sent) == 2 and sent[1] == "CHANGED NUMBERS\n\nBOARD NUMBERS", len(sent))
check("the note message names itself and says who wrote it", sent[0].startswith(f"🗒 {bot.BOT_NAME}: what matters today") and "The one thing that stands out today is funding." in sent[0]
      and "Written by Claude" in sent[0] and "not a signal" in sent[0])
user = fake.calls[-1]["messages"][0]["content"]
check("Claude was shown all five readings", len(fake.calls) == n + 1 and all(x in user for x in ("CHANGED NUMBERS", "BOARD NUMBERS", "CALL TEXT", "NEWS TEXT", "SCORECARD TEXT")))
check("the day is marked done, so it is sent once", pl.get_kv("brief_day") == f"{datetime.now(tz):%Y-%m-%d}" and brief() == [] and len(fake.calls) == n + 1)

n = new_day()
pl.set_kv("chat", "off")
sent = brief()
check("with Claude unavailable the briefing is the plain numbers, as before", sent == ["CHANGED NUMBERS\n\nBOARD NUMBERS"] and len(fake.calls) == n and pl.get_kv("brief_day") != "")
pl.set_kv("chat", "on")

n = new_day()
fake.reply = anthropic.APIConnectionError(message="down", request=httpx.Request("POST", "https://api.anthropic.com"))
sent = brief()
check("a Claude error costs the note, not the briefing", sent == ["CHANGED NUMBERS\n\nBOARD NUMBERS"] and bot._health["brief_job"]["fails"] == 0)

n = new_day()
fake.reply = reply(text="Note for the retry test.")
sent = brief(effects=["ok", RuntimeError("telegram said no")])          # the note goes out, the numbers fail
check("if sending fails part-way the day is not marked done", pl.get_kv("brief_day") == "" and len(sent) == 2 and bot._health["brief_job"]["fails"] == 1)
sent = brief()
check("...and the next try reuses the same note instead of paying for another", len(fake.calls) == n + 1 and len(sent) == 2 and "Note for the retry test." in sent[0])

n = new_day()
def broken():
    raise RuntimeError("binance down")
chat.t_call = broken
sent = brief()
user = fake.calls[-1]["messages"][0]["content"]
check("a reading that fails is left out and the note is written from the rest", len(sent) == 2 and "CALL" not in user and "NEWS TEXT" in user)
chat.t_call = lambda: "CALL TEXT"

n = new_day()
pl.set_kv("brief", "off")
check("/market off still silences the whole briefing, note included", brief() == [] and len(fake.calls) == n)

# --- the why after a bigger-than-forecast alert ---------------------------------------------------
S = {"made": now - timedelta(minutes=130), "price_then": 46000.0, "range_med": 1.2, "range_hi": 2.0, "realised": 3.1,
     "high": 46900.0, "low": 45480.0, "price_now": 45600.0, "mins": 130}
asked = {}
def fake_why(hours=24, side="either"):
    asked["hours"] = hours
    return "EVIDENCE TEXT"
chat.t_why = fake_why
bot.flow.collect = lambda: {}
bot.flow.text = lambda s, tz: "FLOW TEXT"


def surprise(s=S, effects=None):
    pl.set_kv("surprise_t", "")
    bot._health.pop("surprise_job", None)
    bot.pl.vol_surprise = lambda fetch, now=None: s
    ctx = MagicMock()
    ctx.bot.send_message = AsyncMock(side_effect=effects)
    asyncio.run(bot.surprise_job(ctx))
    return [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]

pl.set_kv("alerts", "on")
pl.set_kv("chat_usage", "")
n = len(fake.calls)
fake.reply = reply(text="No clear trigger.\n• ETH and SOL fell about as much.")
sent = surprise()
check("the alert goes out first, the why second", len(sent) == 2 and sent[0] == bot._surprise_text(S) and sent[1].startswith(f"🔎 {bot.BOT_NAME}: why"))
check("the why says who wrote it and that it is not a forecast", "No clear trigger." in sent[1] and "Written by Claude" in sent[1] and "not what comes next" in sent[1])
req = fake.calls[-1]
user = req["messages"][0]["content"]
check("Claude saw the alert, the evidence and the flow", len(fake.calls) == n + 1 and req["system"] == narrate.WHY_SYSTEM and sent[0] in user and "EVIDENCE TEXT" in user and "FLOW TEXT" in user)
check("the evidence covers the stretch since the forecast", asked["hours"] == 3, asked)
check("the surprise is logged and the cooldown set", pl.get_kv("surprise_t") != "" and bot._health["surprise_job"]["fails"] == 0)

n = len(fake.calls)
pl.set_kv("alerts", "off")
check("alerts off: no ping, no why, no request", surprise() == [] and len(fake.calls) == n)
pl.set_kv("alerts", "on")
pl.set_kv("chat", "off")
sent = surprise()
check("Claude unavailable: the alert still goes out, alone", sent == [bot._surprise_text(S)] and len(fake.calls) == n)
pl.set_kv("chat", "on")
fake.reply = anthropic.APIConnectionError(message="down", request=httpx.Request("POST", "https://api.anthropic.com"))
sent = surprise()
check("a Claude error costs the why, not the alert or the job", sent == [bot._surprise_text(S)] and bot._health["surprise_job"]["fails"] == 0)
fake.reply = reply(text="Why text.")
def no_evidence(hours=24, side="either"):
    raise RuntimeError("Not enough price data for that window.")
chat.t_why = no_evidence
sent = surprise()
check("no evidence: the alert alone, and the job is still fine", sent == [bot._surprise_text(S)] and bot._health["surprise_job"]["fails"] == 0)
chat.t_why = fake_why
def no_flow():
    raise RuntimeError("no bars")
bot.flow.collect = no_flow
sent = surprise()
check("no flow read: the why is written from the evidence alone", len(sent) == 2 and "FLOW" not in fake.calls[-1]["messages"][0]["content"])
n = len(fake.calls)
check("nothing overshot: nothing sent, no request", surprise(s=None) == [] and len(fake.calls) == n)
for line in bot.alerts_text().splitlines():
    if "Bigger move than I forecast" in line:
        check("/alerts mentions the why", "a short why follows" in line)
    if "Daily market briefing" in line:
        check("/alerts mentions the note", "what matters today" in line)

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
