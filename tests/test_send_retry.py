"""A ping is not lost when the connection to Telegram drops: her own sends are retried.

    python tests/test_send_retry.py

Temporary database, no network, no Telegram, no Claude API.
"""
import asyncio, inspect, re, sys, tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
pl.set_kv("chat", "off")
import bot
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TimedOut

bot.ALLOWED_CHAT_ID = "1"
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


def run(effects, text="hello"):
    """Send one message through _send with the given outcomes per try. Returns (calls, waits, error)."""
    ctx = MagicMock()
    ctx.bot.send_message = AsyncMock(side_effect=effects)
    err = None
    with patch.object(bot.asyncio, "sleep", AsyncMock()) as nap:
        try:
            asyncio.run(bot._send(ctx, text))
        except Exception as e:
            err = e
    return ctx.bot.send_message, [c.args[0] for c in nap.call_args_list], err


sm, waits, err = run(["sent"])
check("a message that goes through is sent once, with no waiting", sm.call_count == 1 and waits == [] and err is None)
kw = sm.call_args.kwargs
check("...to the owner, with link previews off", kw["chat_id"] == 1 and kw["disable_web_page_preview"] is True and kw["text"] == "hello")

sm, waits, err = run([NetworkError("httpx.ConnectError: "), "sent"])
check("a dropped connection is retried and the ping arrives", sm.call_count == 2 and err is None and waits == [bot.SEND_WAITS[0]], waits)
sm, waits, err = run([NetworkError("Bad Gateway"), TimedOut(), "sent"])
check("two failures in a row still get through on the third try", sm.call_count == 3 and err is None and waits == list(bot.SEND_WAITS), waits)
check("...and every try carries the same text", len({c.kwargs["text"] for c in sm.call_args_list}) == 1)
sm, waits, err = run([NetworkError("Bad Gateway")] * 5)
check("after three failed tries she gives up and the error is raised as before", sm.call_count == 3 and isinstance(err, NetworkError) and len(waits) == 2, type(err).__name__)
check("the waits are short: a job is never held up for long", sum(bot.SEND_WAITS) <= 10 and len(bot.SEND_WAITS) == 2, bot.SEND_WAITS)

sm, waits, err = run([BadRequest("Message is too long"), "sent"])
check("a message Telegram refuses is not sent again", sm.call_count == 1 and isinstance(err, BadRequest) and waits == [])
sm, waits, err = run([Forbidden("bot was blocked by the user"), "sent"])
check("nor is an error that is not a network fault", sm.call_count == 1 and isinstance(err, Forbidden) and waits == [])
sm, waits, err = run([ValueError("bug"), "sent"])
check("nor a bug in my own code", sm.call_count == 1 and isinstance(err, ValueError))

sm, waits, err = run([RetryAfter(7), "sent"])
check("flood control: she waits as long as Telegram says, then sends", sm.call_count == 2 and err is None and waits == [8.0], waits)
sm, waits, err = run([RetryAfter(timedelta(seconds=600)), "sent"])
check("...but never longer than the cap", waits == [bot.SEND_FLOOD_MAX] and err is None, waits)

sm, waits, err = run(["sent"], text="x" * 5000)
check("long messages are still cut to fit Telegram", len(sm.call_args.kwargs["text"]) == 4000)

src = inspect.getsource(bot)
direct = [m.start() for m in re.finditer(r"bot\.send_message\(", src)]
check("nothing she sends on her own bypasses the retry", len(direct) == 2 and all("_deliver(lambda:" in src[max(0, i - 40):i] for i in direct), len(direct))
check("breaking-news pings go through _send too", "await _send(ctx, text)" in inspect.getsource(bot.news_job))

# --- inside a real job: two breaking headlines, the connection drops on the first ------------------
hits = [{"title": "Headline one", "source": "Reuters", "direction": -1, "reason": "keyword", "link": None},
        {"title": "Headline two", "source": "CoinDesk", "direction": 1, "reason": "keyword", "link": None}]
bot.news.refresh = lambda: None
bot.news.breaking_to_ping = lambda: hits
pl.set_kv("breaking", "on")
ctx = MagicMock()
ctx.bot.send_message = AsyncMock(side_effect=[NetworkError("httpx.ConnectError: "), "sent", "sent"])
with patch.object(bot.asyncio, "sleep", AsyncMock()):
    asyncio.run(bot.news_job(ctx))
texts = [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]
check("in the news job both headlines arrive although the first send failed once",
      len(texts) == 3 and texts[0] == texts[1] and "Headline one" in texts[1] and "Headline two" in texts[2])

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
