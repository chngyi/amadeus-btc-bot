"""Telegram bot: ask for a call any time, get pinged on strong setups,
and have every call paper-traded automatically.

    python bot.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import platform
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.error import BadRequest, NetworkError, RetryAfter
from telegram.ext import (Application, CommandHandler, ContextTypes, MessageHandler,
                          filters)

import chat
import dashboard
import explain
import flow
import hyperliquid as hl
import liqmap
import liqs
import market
import narrate
import news
import paper_log as pl
import report
import requests
import traders
import watch
import whatchanged

import whales
from config import (ALLOWED_CHAT_ID, ANTHROPIC_API_KEY, BOT_NAME, BRIEF_HOUR, DASHBOARD, DISPLAY_TZ, FEE_ROUND_TRIP, FIXED_LEVERAGE, HORIZON_H,
                    HEARTBEAT_URL, HL_PING_ALT_USD, HL_PING_USD, MIN_NOTIONAL, MODEL_PATH, REPORT_PATH, START_EQUITY, TELEGRAM_TOKEN)
from data import btc_5m_since, funding_since
from signal_engine import at_live, compute_signal, format_signal, levels_for, load_model

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("bot")

ASK_PATTERN = re.compile(r"\b(long|short|btc|bitcoin|buy|sell|position|call|signal|should i|volatil\w*|risk\w*|stop|calm|vol"
                         r"|go(ing|es)? (up|down)|fall\w*|drop\w*|ris(e|es|ing)|pump\w*|dump\w*|crash\w*|recover\w*|higher|lower"
                         r"|bull\w*|bear\w*|price)\b", re.I)
# Questions about the move happening now ("will it keep falling?", "who's selling?", "is this a cascade?").
FLOW_PATTERN = re.compile(r"\b(order ?flow|flow|tape|who(?:'s| is) (selling|buying)|keeps? (falling|dropping|going|rising|pumping|dumping|sliding)"
                          r"|still (falling|dropping|rising)|bounc\w*|bottom(ed)?|cascade|squeeze|absor\w*|defend\w*"
                          r"|(spot|futures)[- ](led|driven))\b", re.I)
NEWS_PATTERN = re.compile(r"\b(news|headlines?|happening|war|oil|fed|cpi)\b", re.I)
STATUS_PATTERN = re.compile(r"\b(status|alive|are you (there|up|on|awake))\b", re.I)
WHALE_PATTERN = re.compile(r"\b(whales?|liquidations?|walls?|spoof\w*|order ?books?|liquidity|clusters?|depth)\b", re.I)
MAP_PATTERN = re.compile(r"\b(heat ?map|liq\w* ?map)\b", re.I)
MARKET_PATTERN = re.compile(r"\b(market (snapshot|overview|update|brief\w*)|snapshot|briefing|positioning|open interest|funding"
                            r"|options?|implied vol\w*|skew|max pain|(key|price) levels|support|resistance|coinbase premium"
                            r"|stablecoins?|dominance)\b", re.I)
CHANGES_PATTERN = re.compile(r"\b(what(?:'s| has| is)? (changed|new|different)|since yesterday|overnight)\b", re.I)
WATCH_PATTERN = re.compile(r"\b(watch ?list|crowd(ed|ing)?|carry|calendar|scheduled (events?|releases?|data)"
                           r"|what (are|do) you (watching|tracking|watch|track))\b", re.I)
REPORT_PATTERN = re.compile(r"\b(report card|weekly (report|summary|review)|how (did|have) you (do|done))\b", re.I)
HL_PATTERN = re.compile(r"\b(hyperliquid|hl|top (traders?|wallets?|20)|smart money|copy ?(trad\w*|wallet))\b", re.I)
WALLET_PATTERN = re.compile(r"\b(wallet|balance|money (left|do you have)|how much (money|cash|have you))\b", re.I)
# "ping me if...", "alert me when...", "notify me", "let me know if..." - asking for pings, not for a call now.
ALERT_REQ_PATTERN = re.compile(r"\b((ping|alert|notify|message|text|warn) me|(tell me|let me know) (when|if)"
                               r"|notifications?)\b", re.I)

_model = {"art": None, "mtime": 0.0}
_last_sigma: dict = {"sig": None, "t": None}   # latest expected 4h move (fraction), for follow-trade stops

# Background-job health since this process started (in memory: a restart clears it).
_started = datetime.now(timezone.utc)
_health: dict[str, dict] = {}   # job name -> {"ok": time, "err": (time, text), "fails": n, "last": ...}
SCAN_FAIL_PING = 3              # ping after this many hourly scans fail in a row


def _job_ok(name: str) -> int:
    """Mark a job run as successful. Returns how many runs had failed in a row before it."""
    h = _health.setdefault(name, {"fails": 0})
    prev, h["ok"], h["fails"] = h["fails"], datetime.now(timezone.utc), 0
    return prev


def _job_failed(name: str, e: Exception) -> int:
    """Record a failed job run. Returns how many runs have now failed in a row."""
    h = _health.setdefault(name, {"fails": 0})
    h["err"] = (datetime.now(timezone.utc), f"{type(e).__name__}: {e}"[:200])
    h["fails"] += 1
    return h["fails"]


def _opened_note(tid: int) -> str:
    t = pl.get_trade(tid)
    note = f"\n\n📝 Paper trade #{tid} opened."
    if t["margin"] is not None:
        liq = f", liquidation {t['liq']:,.0f}" if t["liq"] is not None else ""
        return note + (f"\n💰 Wallet all-in: ${t['margin']:,.2f} × {t['leverage']:g}x = "
                       f"${t['margin'] * t['leverage']:,.0f} position{liq}.")
    w = pl.wallet(pl.book_of(t["source"]))
    why = "is broke - /wallet reset" if w["broke"] else f"is already in #{w['open']['id']}"
    return note + f" (The wallet {why}, so this one is logged unleveraged only.)"


def _closed_text(c: dict, balance: float) -> str:
    how = {"target": "take-profit hit ✅", "stop": "stop-loss hit ❌", "time": f"{HORIZON_H}h time stop ⏱"}[c["status"]]
    book = {"copy": "Copy wallet", "follow": "Follow wallet"}.get(c["source"])
    text = ((f"🐳 {book}: " if book else "") + f"Paper trade #{c['id']} {c['decision']} closed: {how}\n"
            f"{c['entry']:,.0f} → {c['exit']:,.0f}  ({c['ret_net']*100:+.2f}% after fees)")
    if c["margin"] is None:
        return text
    lev, notional = c["leverage"], c["margin"] * c["leverage"]
    if c["liquidated"]:
        text += (f"\n💥 At {lev:g}x the wallet was liquidated at {c['liq']:,.0f} before that - "
                 f"lost the whole ${c['margin']:,.2f}.")
    else:
        text += (f"\n💰 At {lev:g}x: {c['ret_acct']*100:+.1f}% → {'+' if c['pnl_usd'] >= 0 else '-'}"
                 f"${abs(c['pnl_usd']):,.2f} (fees ${notional * FEE_ROUND_TRIP:,.2f}, "
                 f"funding {'-' if c['funding'] >= 0 else '+'}${abs(notional * c['funding']):,.2f}).")
    text += f"\n{book or 'Wallet'} now ${balance:,.2f}."
    if balance * FIXED_LEVERAGE < MIN_NOTIONAL:
        text += " 💸 That's too little to open another position - /wallet reset to start again."
    return text


def _dur(td: timedelta) -> str:
    m = max(0, int(td.total_seconds() // 60))
    if m < 60:
        return f"{m}m"
    if m < 48 * 60:
        return f"{m // 60}h {m % 60}m"
    return f"{m // 1440}d {m % 1440 // 60}h"


def model() -> dict:
    """Load the model, reloading automatically after a retrain."""
    mt = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0
    if _model["art"] is None or mt != _model["mtime"]:
        _model["art"], _model["mtime"] = load_model(), mt
    return _model["art"]


def model_age_note() -> str:
    try:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(model()["trained_at"])
    except Exception:
        return ""
    if age > timedelta(days=14):
        return f"\n\n(Model is {age.days} days old - send /retrain.)"
    return ""


def authorised(update: Update) -> bool:
    return bool(ALLOWED_CHAT_ID) and str(update.effective_chat.id) == str(ALLOWED_CHAT_ID)


async def guard(update: Update) -> bool:
    if authorised(update):
        return True
    if not ALLOWED_CHAT_ID:
        await update.effective_message.reply_text(
            f"Hi! Your chat id is {update.effective_chat.id}.\n"
            f"Put  ALLOWED_CHAT_ID={update.effective_chat.id}  in the .env file and restart me.")
    else:
        await update.effective_message.reply_text("This is a private bot.")
    return False


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

HELP = (f"I'm {BOT_NAME}. I tell you how much BTC is likely to move in the next {HORIZON_H} hours, "
        "where to put stops, and why it moved.\n\n"
        "Just ask: \"long or short?\" or \"how volatile is it?\"  (or /signal)\n"
        "With a Claude API key you can simply talk to me: I look up what a question needs and answer in my own words, "
        "and I remember the last few messages. /chat on|off|reset\n"
        "/stats - how my paper-traded calls and volatility forecasts have done\n"
        "/open - paper trades still running\n"
        f"/wallet - how much of my paper ${START_EQUITY:,.0f} is left (I go all-in at {FIXED_LEVERAGE:g}x); "
        "/wallet reset starts over\n"
        "/status - am I alive, and are my hourly scan, trade checker and news reader working?\n"
        "Ask \"why did btc dump today?\" (or /why 24h) - I'll find the move and what caused it\n"
        "/news - headlines that matter for BTC + upcoming US data\n"
        "/alerts - what I ping you about (and what I don't); /alerts on|off - volatility + US data pings\n"
        "/breaking on|off - pings on major breaking news\n"
        "/whales - whale watch (Binance buying/selling bursts + liquidations, order walls on 7 exchanges); "
        "/whales on|off\n"
        "/changes - what changed since yesterday in positioning, funding, options and the top traders, most unusual first\n"
        "/watch - my watch list: is leverage crowded, who drove this week's moves, US releases and how they went, "
        "options vs my forecast, carry, and what followed big surprises\n"
        "/hl - the Hyperliquid top 20 traders: what they hold, and the two wallets that copy them; /hl on|off\n"
        "/heatmap - a picture of where the 1,000 biggest Hyperliquid accounts' BTC positions get liquidated\n"
        "/flow (or \"will it keep falling?\", \"who's selling?\") - the move happening now: is it futures or spot, "
        "forced liquidations or by choice, and is a level being defended\n"
        "/market - the wider picture: futures positioning and funding, what options price in, liquidations, "
        "key levels, what's coming up. I send it once a day too; /market on|off\n"
        "/report - my weekly report card: uptime, forecast accuracy, the three wallets\n"
        "/model - how the model did in its backtest\n"
        "/retrain - refresh the model with the latest data (~2-5 min)\n\n"
        "Every hour I quietly paper-trade my direction lean and log my volatility forecast, "
        "so we can keep checking if they're any good. "
        "Not financial advice.")


async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if await guard(update):
        await update.message.reply_text(HELP)


async def cmd_signal(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    msg = await update.effective_message.reply_text("Looking at the market...")
    try:
        s = await asyncio.to_thread(compute_signal, model(), True)   # with the live price
    except Exception as e:
        log.exception("signal failed")
        await msg.edit_text(f"Couldn't compute a call: {e}")
        return
    # A trade opened on request is entered NOW at the live price, like a follow trade. Entering it at
    # the last hourly close (up to an hour ago) would be a price nobody could still get - lookahead.
    tid = pl.log_signal(at_live(s), "asked")
    text = format_signal(s, header=f"{BOT_NAME}:")
    try:
        c = await asyncio.to_thread(hl.fresh_consensus)
        text += "\n\n" + hl.call_section(c, s["decision"])
    except Exception as e:
        log.warning("hyperliquid consensus failed: %s", e)
    books = whales.call_section()
    if books:
        text += "\n\n" + books
    if tid:
        text += _opened_note(tid)
    await msg.edit_text((text + model_age_note())[:4000])


async def cmd_stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if await guard(update):
        await update.effective_message.reply_text(
            (_all_wallets_text() + "\n\n" + pl.stats_text() + "\n\n" + pl.vol_stats_text())[:4000])


async def cmd_wallet(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() == "reset":
        before = hl.wallets_line()
        pl.wallet_reset()
        hl.mirror_reset()
        await update.message.reply_text(
            f"All wallets reset to ${START_EQUITY:,.0f}, so the race starts level.\nBefore: {before}\n"
            "The old trades stay in /stats; the next trades start the new wallets.")
        return
    await update.effective_message.reply_text(_all_wallets_text()[:4000])


def _all_wallets_text() -> str:
    return "\n\n".join([pl.wallet_text(), hl.mirror_text(), pl.wallet_text("follow")])


def _news_scorer_status(now: datetime) -> str:
    if not ANTHROPIC_API_KEY:
        return "keywords (no ANTHROPIC_API_KEY)."
    st = pl.get_kv("claude_news")
    if not st:
        return "Claude - no new headlines rated yet."
    st = json.loads(st)
    ago = _dur(now - datetime.fromisoformat(st["t"]))
    if st["ok"]:
        return f"Claude, working (last batch {ago} ago)."
    return f"⚠ Claude failed {ago} ago, so those headlines used keywords: {st['error']}"


JOB_LABELS = {"hourly_scan": "Hourly scan", "resolve_job": "Trade/forecast checker", "news_job": "News reader",
              "whale_job": "Whale watch", "hl_job": "Hyperliquid watch", "hl_refresh_job": "Hyperliquid leaderboard", "liqmap_job": "Liquidation map",
              "market_job": "Market snapshot log", "brief_job": "Daily briefing / weekly report",
              "surprise_job": "Bigger-than-forecast check", "watch_job": "Watch list log"}
if HEARTBEAT_URL:
    JOB_LABELS["heartbeat_job"] = "Heartbeat"
if DASHBOARD:
    JOB_LABELS["dash_job"] = "Dashboard snapshot"


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Is the bot alive, and are its background jobs actually working? No network calls,
    so it answers instantly even when Binance is down."""
    if not await guard(update):
        return
    now = datetime.now(timezone.utc)
    tz = ZoneInfo(DISPLAY_TZ)
    lines = [f"✅ {BOT_NAME} is alive on {platform.node() or 'this machine'}. "
             f"Up {_dur(now - _started)} (since {_started.astimezone(tz):%d %b %H:%M %Z})."]

    lines.append("")
    next_t = {j.name: j.next_t for j in ctx.job_queue.jobs()} if ctx.job_queue else {}
    for name, label in JOB_LABELS.items():
        h = _health.get(name, {})
        parts = [f"last OK {_dur(now - h['ok'])} ago" if h.get("ok") else "no successful run yet"]
        if next_t.get(name):
            parts.append(f"next in {_dur(next_t[name] - now)}")
        elif name not in next_t:
            parts.append("NOT SCHEDULED")
        lines.append(f"{'⚠' if h.get('fails') or name not in next_t else '•'} {label}: {', '.join(parts)}")
        if h.get("fails"):
            t, err = h["err"]
            lines.append(f"    failed {h['fails']}x in a row, last {_dur(now - t)} ago: {err}")

    last = _health.get("hourly_scan", {}).get("last")
    if last:
        lines.append("")
        call = last["decision"] if last["decision"] == "NO TRADE" else f"{last['decision']} ({last['strength']})"
        vol = f", vol {last['regime']} ~{last['range_med']:.1f}%" if last.get("regime") else ""
        lines.append(f"Last scan: {call}{vol}, BTC {last['price']:,.0f}")
        bar_age = now - last["bar"]
        if bar_age > timedelta(hours=2):
            lines.append(f"⚠ Its price data was {_dur(bar_age)} old - Binance may be lagging or unreachable.")

    lines.append("")
    try:
        art = model()
        age = now - datetime.fromisoformat(art["trained_at"])
        verdict = "no direction edge" if not any(art["stats"].get(k, {}).get("edge") for k in ("long", "short")) \
            else "direction edge found"
        lines.append(f"Model: trained {_dur(age)} ago, {verdict}, vol model {'on' if art.get('vol') else 'MISSING'}."
                     + (" ⚠ Over 14 days old - send /retrain." if age > timedelta(days=14) else ""))
    except Exception as e:
        lines.append(f"⚠ Model: {e}")

    c = pl.counts()
    w = pl.wallet()
    lines.append(f"Paper trades: {c['open']} open, {c['done']} finished.")
    lines.append(f"💰 Wallet: ${w['balance']:,.2f} at {FIXED_LEVERAGE:g}x"
                 + (" (broke - /wallet reset)" if w["broke"] else
                    f" (in #{w['open']['id']})" if w["open"] is not None else " (waiting for a lean)") + ".")
    lines.append("🐳 " + hl.wallets_line().split(" - ")[0] + ".")
    vol_last = f", last logged {_dur(now - c['vol_last'])} ago" if c["vol_last"] else ""
    lines.append(f"Vol forecasts: {c['vol_logged']} logged, {c['vol_checked']} checked{vol_last}.")
    lines.append(f"Alerts: {pl.get_kv('alerts', 'on').upper()} · Breaking news: {pl.get_kv('breaking', 'on').upper()}")
    lines.append("News scorer: " + _news_scorer_status(now))
    lines.append(chat.status_line(now) + ".")
    feed_ok, feed_txt = whales.feed_text(now)
    lines.append("Liquidation feed (Binance): " + ("" if feed_ok else "⚠ ") + feed_txt)
    bybit_ok, bybit_txt = liqs.bybit_text(now)
    lines.append("Liquidation feed (Bybit): " + ("" if bybit_ok else "⚠ ") + bybit_txt)
    t = hl.top_refreshed()
    lines.append(f"Hyperliquid: tracking {len(hl.top())}" + (f" (list refreshed {_dur(now - t)} ago)" if t else
                                                             " - ⚠ list not loaded yet")
                 + (f", {len(hl.state['errors'])} not answering" if hl.state["errors"] else "") + ".")
    await update.effective_message.reply_text("\n".join(lines)[:4000])


async def cmd_open(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if await guard(update):
        await update.message.reply_text(pl.open_text())


def alerts_text() -> str:
    """What Amadeus pings about by herself, what she doesn't and why, and the current switches."""
    alerts, breaking = pl.get_kv("alerts", "on") == "on", pl.get_kv("breaking", "on") == "on"
    onoff = lambda b: "ON" if b else "OFF"
    lines = ["Here's what I ping you about by myself:", "",
             f"⚡ Volatility rising or calming down - when my {HORIZON_H}h move forecast enters ELEVATED "
             "(top 25% of the past year) or HIGH (top 8%), and when it drops back. At most one every "
             f"3h, except a first jump to HIGH. [{onoff(alerts)}]",
             f"📅 US data heads-up - about 2h before CPI, jobs, FOMC and other big US releases, "
             f"when BTC often jumps either way. [{onoff(alerts)}]",
             f"📰 Breaking news - major headlines, checked every 10 min. [{onoff(breaking)}]",
             f"🐋 Whale watch - big market buying/selling and liquidation cascades on Binance, big order walls "
             f"on Binance, Coinbase, OKX, Kraken, Bitfinex and Bitstamp (/whales for details). "
             f"[{onoff(pl.get_kv('whales', 'on') == 'on')}]",
             f"🐳 Hyperliquid top 20 - when one of the 20 most profitable traders of the last 30 days opens, "
             f"flips or closes a {hl._m(HL_PING_USD)}+ BTC position ({hl._m(HL_PING_ALT_USD)}+ on other coins and "
             f"stock/commodity futures), or adds "
             f"or cuts a big piece of one. "
             f"Also when the mirror wallet switches between long, short and flat. "
             f"Context, not a signal: copying them is being tested by two paper wallets. "
             f"[{onoff(pl.get_kv('hl', 'on') == 'on')}]",
             f"📊 Daily market briefing - /market once a day, the first time I'm running after {BRIEF_HOUR:02d}:00, "
             f"and my report card once a week. With Claude available it opens with a short note on what matters today. "
             f"Description, not a signal. [{onoff(pl.get_kv('brief', 'on') == 'on')}]",
             f"⚡ Bigger move than I forecast - when BTC has already ranged past the top of my 80% band for a forecast that is "
             f"still running (about 1 forecast in 10 ends that way). At most one every {SURPRISE_COOLDOWN_H}h. It marks an "
             f"unusual stretch, not a direction. With Claude available a short why follows it. [{onoff(alerts)}]",
             f"🧨 Crowded leverage - when who is positioned (Binance accounts long, or top traders long) and what leverage costs "
             f"(funding, or the futures premium) both sit in the top, or both in the bottom, {watch.EXTREME:.0%} of my log. Once per "
             f"spell, at most one a side every {watch.CROWD_COOLDOWN_H}h. It says positions could be forced out, not when or "
             f"which way: /watch has the rest. [{onoff(alerts)}]",
             "⚠ If my hourly scan keeps failing. [always on]", ""]
    try:
        art = model()
        sides = [k.upper() for k in ("long", "short") if art["stats"].get(k, {}).get("edge")]
        auc = f"AUC {art['auc']:.2f}, 0.50 = coin flip"
    except Exception:
        sides, auc = [], "no model loaded"
    if sides:
        lines.append(f"🟢🔴 Strong {' / '.join(sides)} setups - my latest backtest found an edge after fees "
                     f"on that side, so I ping the strongest calls. [{onoff(alerts)}]")
        if len(sides) == 2:
            lines.append("")
    if len(sides) < 2:
        side = "either side" if not sides else f"the {'SHORT' if sides == ['LONG'] else 'LONG'} side"
        where = "in calling direction" if not sides else "on that side"
        lines.append(f"What I don't ping: \"go long/short now\" opportunities on {side}. My backtest found no "
                     f"edge after fees {where} ({auc}), so a ping would be a coin flip dressed "
                     "up as a setup. If a /retrain ever finds an edge, those pings switch on by themselves.")
        lines.append("")
    lines.append("Turn them on/off: /alerts on|off (volatility + US data), /breaking on|off (news). "
                 "Ask \"long or short?\" any time for my current read.")
    return "\n".join(lines)


chat.alerts_text_fn = alerts_text   # the conversation's get_alert_settings tool reads the same text


async def cmd_alerts(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() in ("on", "off"):
        pl.set_kv("alerts", ctx.args[0].lower())
        await update.message.reply_text(f"Alerts are {ctx.args[0].upper()}. (/alerts on or /alerts off)")
        return
    await update.effective_message.reply_text(alerts_text())


async def cmd_news(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    msg = await update.message.reply_text("Reading the news...")
    try:
        await asyncio.to_thread(news.refresh_if_stale, 5)
        text = await asyncio.to_thread(news.news_text)
    except Exception as e:
        log.exception("news failed")
        text = f"Couldn't read the news: {e}"
    await msg.edit_text(text[:4000], disable_web_page_preview=True)


async def cmd_why(update: Update, ctx: ContextTypes.DEFAULT_TYPE, text: str | None = None):
    if not await guard(update):
        return
    q = text or ("why did btc move " + " ".join(ctx.args or []))
    msg = await update.effective_message.reply_text("Digging into the move... (charts, stocks, leverage, headlines)")
    try:
        out = await asyncio.to_thread(explain.explain, q)
    except Exception as e:
        log.exception("explain failed")
        out = f"Couldn't work it out: {e}"
    await msg.edit_text(out[:4000], disable_web_page_preview=True)


async def cmd_breaking(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() in ("on", "off"):
        pl.set_kv("breaking", ctx.args[0].lower())
    state = pl.get_kv("breaking", "on")
    await update.message.reply_text(f"Breaking-news pings are {state.upper()}. (/breaking on or /breaking off)")


async def cmd_model(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if not REPORT_PATH.exists():
        await update.message.reply_text("No training report yet. Run /retrain.")
        return
    rep = REPORT_PATH.read_text(encoding="utf-8")
    # Telegram's message limit is 4096 characters; send the summary part.
    cut = rep.split("Final model weights")[0]
    if "=== Volatility" in rep:
        cut += "\n=== Volatility" + rep.split("=== Volatility")[1]
    await update.message.reply_text(cut[:4000])


async def cmd_retrain(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    await update.message.reply_text("Retraining with fresh data... this takes a few minutes.")
    try:
        import train
        await asyncio.to_thread(train.run, False)
        rep = REPORT_PATH.read_text(encoding="utf-8")
        verdicts = "\n".join(l for l in rep.splitlines() if l.startswith(("Verdict", "Direction accuracy", "R²")))
        await update.message.reply_text(f"Done. Model reloaded.\n{verdicts}")
    except Exception as e:
        log.exception("retrain failed")
        await update.message.reply_text(f"Retrain failed: {e}")


async def _keep_typing(ctx, chat_id: int, done: asyncio.Event) -> None:
    """Telegram's "typing..." lasts about 5 seconds, so it's renewed until the answer is ready."""
    while True:
        try:
            await ctx.bot.send_chat_action(chat_id=chat_id, action="typing")
        except Exception:
            pass
        try:
            await asyncio.wait_for(done.wait(), 4)
            return
        except asyncio.TimeoutError:
            pass


async def _chat_reply(update: Update, ctx: ContextTypes.DEFAULT_TYPE, text: str) -> bool:
    """Claude answers as Amadeus (chat.py). False = it couldn't, and the caller uses keyword routing."""
    done = asyncio.Event()
    typing = asyncio.create_task(_keep_typing(ctx, update.effective_chat.id, done))
    await asyncio.sleep(0)   # let the first "typing..." go out before the wait starts
    try:
        out = await asyncio.to_thread(chat.answer, text)
    except chat.ChatUnavailable as e:
        log.warning("chat unavailable, using keywords: %s", e)
        return False
    except Exception:
        log.exception("chat failed, using keywords")
        return False
    finally:
        done.set()
        await typing
    await update.message.reply_text(out["text"][:4096], disable_web_page_preview=True)
    return True


async def cmd_chat(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    arg = ctx.args[0].lower() if ctx.args else ""
    if arg in ("on", "off"):
        pl.set_kv("chat", arg)
    elif arg in ("reset", "forget", "new"):
        chat.reset()
        await update.effective_message.reply_text("Forgotten: the next message starts a fresh conversation.")
        return
    await update.effective_message.reply_text(
        chat.status_line() + ".\n/chat on|off switches between Claude answering in conversation and plain keyword replies; "
        "/chat reset makes me forget the conversation so far. Commands work the same either way.")


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    text = update.message.text or ""
    # Two things stay on keywords even with chat on: /status must answer when the network is down,
    # and the heatmap is a picture.
    if STATUS_PATTERN.search(text):
        await cmd_status(update, ctx)
    elif MAP_PATTERN.search(text):
        await cmd_heatmap(update, ctx)
    elif not chat.why_off() and await _chat_reply(update, ctx, text):
        pass
    elif HL_PATTERN.search(text) and not re.search(r"\b(long or short|should i)\b", text, re.I):
        await cmd_hl(update, ctx)
    elif WALLET_PATTERN.search(text):
        await cmd_wallet(update, ctx)
    elif FLOW_PATTERN.search(text) and not ALERT_REQ_PATTERN.search(text) \
            and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_flow(update, ctx)
    elif WHALE_PATTERN.search(text) and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_whales(update, ctx)
    elif WATCH_PATTERN.search(text) and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_watch(update, ctx)
    elif CHANGES_PATTERN.search(text) and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_changes(update, ctx)
    elif REPORT_PATTERN.search(text) and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_report(update, ctx)
    elif MARKET_PATTERN.search(text) and not re.search(r"\b(why|long or short|should i)\b", text, re.I):
        await cmd_market(update, ctx)
    elif ALERT_REQ_PATTERN.search(text) and not re.search(r"\b(should i|long or short)\b", text, re.I):
        await update.message.reply_text(alerts_text())
    elif explain.WHY_PATTERN.search(text) and not re.search(r"\b(should|long or short)\b", text, re.I):
        await cmd_why(update, ctx, text)
    elif NEWS_PATTERN.search(text) and not re.search(r"\b(long|short)\b", text, re.I):
        await cmd_news(update, ctx)
    elif ASK_PATTERN.search(text):
        await cmd_signal(update, ctx)
    else:
        await update.message.reply_text("Ask me \"long or short?\" any time, or /help.")


# --------------------------------------------------------------------------
# Background jobs
# --------------------------------------------------------------------------

REGIME_RANK = {"CALM": 0, "NORMAL": 1, "ELEVATED": 2, "HIGH": 3}
VOL_PING_COOLDOWN_H = 3
SURPRISE_COOLDOWN_H = HORIZON_H   # one "bigger than forecast" ping per forecast window


SEND_WAITS = (2, 6)     # seconds to wait before the 2nd and the 3rd try of a message I send on my own
SEND_FLOOD_MAX = 30     # the longest I wait when Telegram itself says "slow down"


async def _deliver(send, what: str = "ping"):
    """Run one Telegram send and, if the connection to Telegram fails, try again (3 tries in all).
    Before 2027-01-01 a ping was sent once: in nine days eight were lost to a dropped connection, a
    timeout or a 'Bad Gateway' from Telegram, each of them gone within a few seconds.
    Retried: NetworkError (that includes TimedOut) and RetryAfter (flood control: wait as told, capped).
    Not retried: BadRequest - Telegram refused the message itself, so sending it again can't help - and
    anything that isn't a network fault. After the last try the error is raised as before.
    A timeout can mean the message did arrive and only the answer was lost, so a retry can on rare
    occasions deliver a ping twice; a double ping is the cheaper mistake."""
    tries = len(SEND_WAITS) + 1
    for i in range(tries):
        try:
            return await send()
        except BadRequest:
            raise
        except (NetworkError, RetryAfter) as e:
            if i == tries - 1:
                log.error("%s not sent after %d tries: %s: %s", what, tries, type(e).__name__, e)
                raise
            wait = SEND_WAITS[i]
            if isinstance(e, RetryAfter):
                ra = e.retry_after
                wait = min((ra.total_seconds() if isinstance(ra, timedelta) else float(ra)) + 1, SEND_FLOOD_MAX)
            log.warning("%s not sent (%s: %s) - try %d of %d in %gs", what, type(e).__name__, e, i + 2, tries, wait)
        await asyncio.sleep(wait)


async def _send(ctx, text: str):
    """Every message I send on my own (pings, briefings, warnings) goes through here."""
    await _deliver(lambda: ctx.bot.send_message(chat_id=int(ALLOWED_CHAT_ID), text=text[:4000],
                                                disable_web_page_preview=True))


def _vol_ping(s: dict, now: datetime) -> str | None:
    """Message for a volatility regime change (or None), and update the stored regime.
    At most one ping per VOL_PING_COOLDOWN_H hours, so a forecast hovering on a regime
    boundary can't ping every hour. Exception: the first step up to HIGH always gets through."""
    v = s["vol"]
    prev = pl.get_kv("vol_regime")
    rank = REGIME_RANK[v["regime"]]
    rising = rank >= 2 and (prev is None or REGIME_RANK.get(prev, 0) < rank)
    calming = prev in ("ELEVATED", "HIGH") and rank <= 1
    if rising or calming:
        last_t = pl.get_kv("vol_ping_t")
        cooling = last_t is not None and \
            now - datetime.fromisoformat(last_t) < timedelta(hours=VOL_PING_COOLDOWN_H)
        if cooling and not (v["regime"] == "HIGH" and pl.get_kv("vol_ping_regime") != "HIGH"):
            # Keep the old regime stored: if the change lasts, it's announced after the cooldown.
            log.info("vol ping held (cooldown): %s -> %s", prev, v["regime"])
            return None
        pl.set_kv("vol_ping_t", now.isoformat())
        pl.set_kv("vol_ping_regime", v["regime"])
    pl.set_kv("vol_regime", v["regime"])
    if rising:
        return format_signal(s, header=f"⚡ {BOT_NAME}: volatility rising ({prev or '?'} → {v['regime']})")
    if calming:
        return (f"😌 {BOT_NAME}: things are calming down - next {HORIZON_H}h range "
                f"~{v['range_med']:.1f}% ({v['regime']}).")
    return None


async def hourly_scan(ctx: ContextTypes.DEFAULT_TYPE):
    try:
        s = await asyncio.to_thread(compute_signal, model())
    except Exception as e:
        log.exception("hourly scan failed")
        # Sent even with /alerts off: that switch is for market pings, not for "I'm broken".
        if _job_failed("hourly_scan", e) == SCAN_FAIL_PING:
            await _send(ctx, f"⚠ {BOT_NAME}: my hourly scan has failed {SCAN_FAIL_PING} times in a row, "
                             f"so no forecasts or paper trades are being logged.\n{_health['hourly_scan']['err'][1]}\n"
                             "Send /status for details.")
        return
    if s.get("sigma_pct"):
        _last_sigma.update(sig=s["sigma_pct"] / 100, t=datetime.now(timezone.utc))
    v = s.get("vol")
    log.info("scan: %s %s p_up=%.3f vol=%s", s["decision"], s["strength"], s["p_up"],
             v and f"{v['regime']} {v['range_med']:.2f}%")
    now = datetime.now(timezone.utc)
    alerts = pl.get_kv("alerts", "on") == "on"

    # Close whatever expired on this hour first, so the wallet is free to take the new trade
    # (otherwise a trade ending at HH:00 would block it until the 10-minute checker ran).
    await resolve_job(ctx)

    # Record-keeping runs even with alerts off: /alerts only silences the pings.
    # 1) Log the vol forecast; resolve_job scores it against the actual range after 4h.
    pl.log_vol(s)

    # 2) Paper-trade the direction lean every hour (lean or strong; NO TRADE logs nothing).
    #    A strong call with a backtested edge gets pinged, so it's logged as 'alert' instead.
    last_dir, last_t = pl.get_kv("last_alert_dir"), pl.get_kv("last_alert_t")
    repeat = last_dir == s["decision"] and last_t is not None and \
        now - datetime.fromisoformat(last_t) < timedelta(hours=HORIZON_H)
    ping_dir = alerts and s["strength"] == "strong" and s["edge"] and not repeat
    tid = pl.log_signal(s, "alert" if ping_dir else "auto")
    if tid:
        log.info("paper trade #%s opened (%s %s)", tid, s["decision"], s["strength"])

    # (The copy wallet - the top 20's majority side as a 4h trade - was retired on 2026-12-23: hl.COPY_LESSON.)

    if _job_ok("hourly_scan") >= SCAN_FAIL_PING:
        await _send(ctx, f"✅ {BOT_NAME}: hourly scan is working again.")
    _health["hourly_scan"]["last"] = {
        "bar": s["time"].astimezone(timezone.utc), "price": s["price"], "decision": s["decision"],
        "strength": s["strength"], "regime": v and v["regime"], "range_med": v and v["range_med"]}
    if not alerts:
        return

    # 3) Volatility stepping up (calm/normal -> elevated/high, or elevated -> high) or calming down
    if v:
        text = _vol_ping(s, now)
        if text:
            await _send(ctx, text)

    # 4) Heads-up before scheduled US data (CPI, jobs, FOMC...)
    try:
        upcoming = await asyncio.to_thread(news.upcoming_events, 2, 0)
    except Exception:
        upcoming = []
    for e in upcoming:
        key = f"event_{e['title']}_{e['time'].isoformat()}"
        if pl.get_kv(key) or e["mins"] < 0:
            continue
        pl.set_kv(key, "1")
        rng = f" Right now I expect a ~{v['range_med']:.1f}% range over {HORIZON_H}h without it." if v else ""
        await _send(ctx, f"📅 {BOT_NAME}: {news.fmt_event(e)}.\nBTC often jumps on US data releases "
                         f"- either direction.{rng}\nWiden stops, size down, or wait until it's out.")

    # 5) Direction pings - only if the latest backtest found a real edge
    if ping_dir:
        pl.set_kv("last_alert_dir", s["decision"])
        pl.set_kv("last_alert_t", now.isoformat())
        emoji = "🟢" if s["decision"] == "LONG" else "🔴"
        text = format_signal(s, header=f"{emoji} {BOT_NAME}: strong {s['decision'].lower()} setup")
        if tid:
            text += _opened_note(tid)
        await _send(ctx, text)


async def resolve_job(ctx: ContextTypes.DEFAULT_TYPE):
    # Separate tries: trades are already marked closed in the DB by resolve_open,
    # so a vol-resolve failure must not stop them being announced.
    err = None
    try:
        closed = await asyncio.to_thread(pl.resolve_open, btc_5m_since, funding_since)
    except Exception as e:
        log.exception("resolve failed")
        err, closed = e, []
    try:
        await asyncio.to_thread(pl.resolve_vol, btc_5m_since)
    except Exception as e:
        log.exception("vol resolve failed")
        err = err or e
    if err:
        _job_failed("resolve_job", err)
    else:
        _job_ok("resolve_job")
    balances = {b: pl.wallet(b)["balance"] for b in pl.BOOKS} if closed else {}
    for c in closed:
        # Hourly, copy and follow trades close quietly unless the wallet was in them - then the money moved.
        if c["source"] in ("auto", "copy", "follow") and c["margin"] is None:
            continue
        await _send(ctx, _closed_text(c, balances[pl.book_of(c["source"])]))


async def whale_job(ctx: ContextTypes.DEFAULT_TYPE):
    try:
        events = await asyncio.to_thread(whales.check_all)   # runs (and logs) even when muted
        _job_ok("whale_job")
    except Exception as e:
        log.exception("whale job failed")
        _job_failed("whale_job", e)
        return
    if pl.get_kv("whales", "on") != "on":
        return
    for ev in events:
        await _send(ctx, whales.format_event(ev, BOT_NAME, ZoneInfo(DISPLAY_TZ)))


async def cmd_whales(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() in ("on", "off"):
        pl.set_kv("whales", ctx.args[0].lower())
    on = pl.get_kv("whales", "on") == "on"
    await update.effective_message.reply_text(whales.status_text(on, ZoneInfo(DISPLAY_TZ)))


async def _follow_trade(ev: dict) -> int | None:
    """The follow wallet: a fresh big BTC open/add by a top-20 trader becomes a 4h paper trade their
    way, entered now at the current price with the same stops/targets/leverage as my own trades."""
    side = "LONG" if ev["usd"] > 0 else "SHORT"
    now = datetime.now(timezone.utc)
    sig = _last_sigma["sig"]
    if sig is None or now - _last_sigma["t"] > timedelta(hours=2):
        s = await asyncio.to_thread(compute_signal, model())
        sig = s["sigma_pct"] / 100
        _last_sigma.update(sig=sig, t=now)
    price = await asyncio.to_thread(hl.btc_price)
    return pl.log_signal({"time": now, "price": price, "decision": side, "strength": "follow", "p_up": None,
                          "levels": levels_for(price, sig)[side], "news": None}, "follow")


async def hl_job(ctx: ContextTypes.DEFAULT_TYPE):
    try:
        events = await asyncio.to_thread(hl.check_all)    # runs (and logs) even when muted
        _job_ok("hl_job")
    except Exception as e:
        log.exception("hyperliquid job failed")
        _job_failed("hl_job", e)
        return
    on = pl.get_kv("hl", "on") == "on"
    for ev in events:
        text = hl.format_event(ev, BOT_NAME)
        if ev["coin"] == "BTC" and ev["kind"] in ("open", "add"):
            try:   # paper-traded even when the pings are muted
                tid = await _follow_trade(ev)
                if tid:
                    t = pl.get_trade(tid)
                    text += (f"\n📝 Follow wallet: paper {t['decision']} #{tid} at {t['entry']:,.0f}, "
                             f"stop {t['sl']:,.0f}, target {t['tp']:,.0f}, {HORIZON_H}h"
                             + (f", all-in ${t['margin']:,.0f} × {t['leverage']:g}x." if t["margin"] else
                                " (wallet busy - logged unleveraged)."))
            except Exception:
                log.exception("follow trade failed")
        if on:
            await _send(ctx, text)
    try:
        mev = await asyncio.to_thread(hl.mirror_check, funding_since)
    except Exception:
        log.exception("mirror wallet step failed")
        return
    if mev and mev["side_change"] and on:
        await _send(ctx, hl.mirror_event_text(mev, BOT_NAME))


async def liqmap_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Reads the next 100 of the biggest Hyperliquid accounts. Never pings: /heatmap shows the result."""
    try:
        await asyncio.to_thread(liqmap.poll_batch)
        _job_ok("liqmap_job")
    except Exception as e:
        if _job_failed("liqmap_job", e) == 1:
            log.warning("liquidation map read failed: %s", e)


async def cmd_heatmap(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if not liqmap.accounts():   # normally saved by the daily leaderboard download; fetch it now if that hasn't worked
        msg = await update.effective_message.reply_text("Downloading the Hyperliquid leaderboard (~40MB) for the account list...")
        try:
            await asyncio.to_thread(hl.refresh_top, True)
        except Exception as e:
            log.exception("leaderboard download for the map failed")
            await msg.edit_text(f"Couldn't download the Hyperliquid leaderboard: {e}. Try /heatmap again in a few minutes.")
            return
        await msg.edit_text(liqmap.progress_text())
        return
    m = liqmap.build()
    if not liqmap.ready(m):
        await update.effective_message.reply_text(liqmap.progress_text())
        return
    tz = ZoneInfo(DISPLAY_TZ)
    try:
        png = await asyncio.to_thread(liqmap.draw, m, tz)
    except Exception as e:
        log.exception("liquidation map drawing failed")
        await update.effective_message.reply_text(f"Couldn't draw the map ({e}). The numbers:\n\n{liqmap.summary(m, tz)}")
        return
    text = liqmap.summary(m, tz)
    if len(text) <= 1024:   # Telegram's limit for a caption
        await update.effective_message.reply_photo(png, caption=text)
    else:
        await update.effective_message.reply_photo(png)
        await update.effective_message.reply_text(text[:4000])


async def hl_refresh_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Hourly check; re-picks the top 20 once the list is a day old (one ~40MB download)."""
    try:
        ch = await asyncio.to_thread(hl.refresh_top)
        _job_ok("hl_refresh_job")
    except Exception as e:
        log.exception("hyperliquid refresh failed")
        _job_failed("hl_refresh_job", e)
        if ctx.job and ctx.job.name == "hl_refresh_job":   # the hourly run failed: one retry in 5 minutes
            ctx.job_queue.run_once(hl_refresh_job, 300, name="hl_refresh_retry")
        return
    if ch and pl.get_kv("hl", "on") == "on":
        text = hl.refresh_text(ch)
        if text:
            await _send(ctx, text)


async def market_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Hourly: logs one market snapshot row for later tests. Never pings."""
    try:
        snap = await asyncio.to_thread(market.collect)
        if not snap["px"]:
            raise RuntimeError("no price: " + "; ".join(sorted(set(snap["errors"].values())))[:200])
        await asyncio.to_thread(market.log_snap, snap)
        _job_ok("market_job")
    except Exception as e:
        if _job_failed("market_job", e) == 1:
            log.warning("market snapshot failed: %s", e)


async def watch_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Hourly, two minutes after the market snapshot: the watch list's logs (watch.py). Saves the flow read, keeps the
    release calendar and times each release, and checks for a new crowded-leverage spell - the only part that can ping,
    and it logs the spell even with /alerts off. Each part runs on its own, so one source failing doesn't cost the rest."""
    errs = []

    async def part(name, fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}: {e}"[:120])
    await part("flow", watch.log_flow)
    await part("calendar", watch.sync_events)
    await part("releases", watch.resolve_events, btc_5m_since)
    c = await part("crowding", watch.crowd_check)
    if c and pl.get_kv("alerts", "on") == "on":
        try:
            await _send(ctx, watch.crowd_ping_text(c, BOT_NAME))
        except Exception as e:
            errs.append(f"ping: {type(e).__name__}: {e}"[:120])
    if not errs:
        _job_ok("watch_job")
    elif _job_failed("watch_job", RuntimeError("; ".join(errs))) == 1:
        log.warning("watch list log: %s", "; ".join(errs))


async def cmd_watch(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    try:
        await update.effective_message.reply_text((await asyncio.to_thread(watch.text, ZoneInfo(DISPLAY_TZ)))[:4096])
    except Exception as e:
        log.exception("watch list failed")
        await update.effective_message.reply_text(f"Couldn't put the watch list together: {e}")


async def cmd_flow(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    msg = await update.effective_message.reply_text("Reading the order flow (a few seconds)...")
    try:
        snap = await asyncio.to_thread(flow.collect)
        await msg.edit_text(flow.text(snap, ZoneInfo(DISPLAY_TZ))[:4096])
    except Exception as e:
        log.exception("flow read failed")
        await msg.edit_text(f"Couldn't read the flow: {e}")


async def cmd_market(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() in ("on", "off"):
        pl.set_kv("brief", ctx.args[0].lower())
        await update.effective_message.reply_text(
            f"Daily briefing and weekly report card: {ctx.args[0].upper()}. /market still works any time.")
        return
    msg = await update.effective_message.reply_text("Reading the market (a few seconds)...")
    try:
        snap = await asyncio.to_thread(market.collect)
        await msg.edit_text(market.text(snap, ZoneInfo(DISPLAY_TZ))[:4096])
    except Exception as e:
        log.exception("market snapshot failed")
        await msg.edit_text(f"Couldn't put the snapshot together: {e}")


async def cmd_report(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    try:
        await update.effective_message.reply_text(await asyncio.to_thread(report.text, ZoneInfo(DISPLAY_TZ)))
    except Exception as e:
        log.exception("report failed")
        await update.effective_message.reply_text(f"Couldn't write the report: {e}")


async def _brief_note(tz, local: datetime, changed: str, board: str) -> str | None:
    """Claude's note for the top of today's briefing, or None (no key, /chat off, budget spent, API trouble).
    The outcome is kept in kv `brief_note` for the day, so a briefing that has to be sent again after a
    failed send neither pays for the note twice nor writes a different one."""
    day = f"{local:%Y-%m-%d}"
    try:
        saved = json.loads(pl.get_kv("brief_note") or "{}")
    except ValueError:
        saved = {}
    if saved.get("day") == day:
        return saved.get("text") or None
    text = None
    if not chat.why_off():
        def build() -> str:
            parts = [("WHAT CHANGED SINCE YESTERDAY", changed), ("MARKET SNAPSHOT", board)]
            for name, fn in (("YOUR MODEL'S CALL RIGHT NOW", chat.t_call), ("HEADLINES", chat.t_news),
                             ("TOP TRADERS ON HYPERLIQUID", lambda: traders.scorecard_text(tz)),
                             ("YOUR WATCH LIST", lambda: watch.text(tz, fetch_funding=False))):
                try:   # a reading that fails is left out; the note is written from the rest
                    parts.append((name, fn()))
                except Exception as e:
                    log.warning("briefing note: %s unavailable: %s", name.lower(), e)
            return narrate.briefing_note(parts)
        try:
            text = await asyncio.to_thread(build)
        except narrate.Unavailable as e:
            log.info("briefing note skipped: %s", e)
        except Exception:
            log.exception("briefing note failed")
    pl.set_kv("brief_note", json.dumps({"day": day, "text": text}))
    return text


async def brief_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Every 10 min: sends the daily briefing the first time she's running at or after BRIEF_HOUR
    (so a morning she slept through still gets one when she wakes), and the report card the first
    time in a new week. kv `brief_day` / `report_week` remember what was sent."""
    if pl.get_kv("brief", "on") != "on":
        return
    tz = ZoneInfo(DISPLAY_TZ)
    local = datetime.now(tz)
    try:
        if local.hour >= BRIEF_HOUR and pl.get_kv("brief_day") != f"{local:%Y-%m-%d}":
            snap = await asyncio.to_thread(market.collect)
            if not snap["px"]:
                raise RuntimeError("no price: " + "; ".join(sorted(set(snap["errors"].values())))[:200])
            # What changed leads; where things stand follows. One message if it fits, otherwise two.
            changed = await asyncio.to_thread(whatchanged.text, tz)
            board = market.text(snap, tz, title="Daily briefing")
            # With Claude available a short note on what matters today goes first; the numbers follow unchanged.
            note = await _brief_note(tz, local, changed, board)
            if note:
                await _send(ctx, f"🗒 {BOT_NAME}: what matters today · {local:%a %d %b}\n\n{note}\n\n"
                                 "(Written by Claude from the numbers that follow. Description, not a signal.)")
            parts = [changed + "\n\n" + board] if len(changed) + len(board) + 2 <= 4000 else [changed, board]
            try:   # four lines from the watch list at the foot; the briefing doesn't depend on them
                foot = await asyncio.to_thread(watch.short, tz)
            except Exception as e:
                log.warning("briefing: no watch list lines: %s", e)
                foot = ""
            if foot and len(parts[-1]) + len(foot) + 2 <= 4000:
                parts[-1] += "\n\n" + foot
            elif foot:
                parts.append(foot)
            for part in parts:
                await _send(ctx, part)
            pl.set_kv("brief_day", f"{local:%Y-%m-%d}")
        week = f"{local:%G-W%V}"   # ISO week, starts Monday
        if (local.weekday(), local.hour) >= (0, BRIEF_HOUR) and pl.get_kv("report_week") != week:
            await _send(ctx, await asyncio.to_thread(report.text, tz))
            try:   # the watch list in full goes with the weekly report; a failure here doesn't resend the report
                await _send(ctx, await asyncio.to_thread(watch.text, tz))
            except Exception:
                log.exception("weekly watch list failed")
            pl.set_kv("report_week", week)
        _job_ok("brief_job")
    except Exception as e:
        if _job_failed("brief_job", e) == 1:
            log.warning("briefing failed: %s", e)


async def cmd_changes(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    try:
        await update.effective_message.reply_text((await asyncio.to_thread(whatchanged.text, ZoneInfo(DISPLAY_TZ)))[:4096])
    except Exception as e:
        log.exception("what-changed failed")
        await update.effective_message.reply_text(f"Couldn't work out what changed: {e}")


def _surprise_text(s: dict) -> str:
    h, m = divmod(s["mins"], 60)
    since = f"{h}h{m:02d}" if h else f"{m} min"
    chg = s["price_now"] / s["price_then"] - 1
    return (f"⚡ {BOT_NAME}: a bigger move than I forecast. In the {since} since my "
            f"{s['made'].astimezone(ZoneInfo(DISPLAY_TZ)):%H:%M} forecast BTC has ranged {s['realised']:.1f}% "
            f"(high {s['high']:,.0f}, low {s['low']:,.0f}). I expected about {s['range_med']:.1f}% over {HORIZON_H}h, and the top "
            f"of my 80% band was {s['range_hi']:.1f}%.\n"
            f"Now {s['price_now']:,.0f}, {chg:+.1%} from where it was then.\n"
            "About 1 forecast in 10 gets overshot like this, so it marks an unusual stretch, not a direction. "
            "/flow shows who is driving it; /why looks for a cause.")


async def surprise_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Every 5 min: has BTC already moved past the top of the band of a forecast that is still running?
    Logged once per SURPRISE_COOLDOWN_H whether or not pings are on (table `surprises`); pinged if alerts are on."""
    try:
        now = datetime.now(timezone.utc)
        last = pl.get_kv("surprise_t")
        if last and now - datetime.fromisoformat(last) < timedelta(hours=SURPRISE_COOLDOWN_H):
            _job_ok("surprise_job")
            return
        s = await asyncio.to_thread(pl.vol_surprise, btc_5m_since, now)
        _job_ok("surprise_job")
    except Exception as e:
        if _job_failed("surprise_job", e) == 1:
            log.warning("surprise check failed: %s", e)
        return
    if not s:
        return
    pl.set_kv("surprise_t", now.isoformat())
    pl.log_surprise(s, now)
    if pl.get_kv("alerts", "on") == "on":
        alert = _surprise_text(s)
        await _send(ctx, alert)          # the alert goes out first: the why takes Claude half a minute
        await _surprise_why(ctx, s, alert, now)


async def _surprise_why(ctx, s: dict, alert: str, now: datetime) -> None:
    """Follow a bigger-than-forecast alert with Claude's read of why, when Claude is available.
    Whatever goes wrong here, the alert has been sent and the job is fine: it only logs."""
    if chat.why_off(now):
        return

    def build() -> str:
        evidence = chat.t_why(narrate.why_hours(s["mins"]))     # what /why gathers, for the stretch since the forecast
        try:
            flow_now = flow.text(flow.collect(), ZoneInfo(DISPLAY_TZ))
        except Exception as e:
            log.warning("surprise why: no flow read: %s", e)
            flow_now = None
        return narrate.surprise_why(alert, evidence, flow_now, now)
    try:
        text = await asyncio.to_thread(build)
        await _send(ctx, f"🔎 {BOT_NAME}: why, as far as I can tell\n\n{text}\n\n"
                         "(Written by Claude from the evidence /why gathers. It explains the move so far, not what comes next.)")
    except narrate.Unavailable as e:
        log.info("surprise why skipped: %s", e)
    except Exception:
        log.exception("surprise why failed")


async def dash_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Every minute: rewrites dash/data.json for the web page. Never pings; a failure only shows in /status."""
    try:
        await asyncio.to_thread(dashboard.refresh)
        _job_ok("dash_job")
    except Exception as e:
        if _job_failed("dash_job", e) == 1:
            log.warning("dashboard snapshot failed: %s", e)


async def heartbeat_job(ctx: ContextTypes.DEFAULT_TYPE):
    """Dead-man's switch: tells HEARTBEAT_URL she's alive. The pings stopping is the alert,
    so a failed ping is only logged (once per outage), never sent to Telegram."""
    try:
        r = await asyncio.to_thread(requests.get, HEARTBEAT_URL, timeout=10)
        r.raise_for_status()
        _job_ok("heartbeat_job")
    except Exception as e:
        if _job_failed("heartbeat_job", e) == 1:
            log.warning("heartbeat ping failed: %s", e)


async def cmd_hl(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    if ctx.args and ctx.args[0].lower() in ("on", "off"):
        pl.set_kv("hl", ctx.args[0].lower())
    on = pl.get_kv("hl", "on") == "on"
    msg = None
    if not hl.top():
        msg = await update.effective_message.reply_text("Downloading the Hyperliquid leaderboard (~40MB)...")
        try:
            await asyncio.to_thread(hl.refresh_top, True)
        except Exception as e:
            await msg.edit_text(f"Couldn't load the Hyperliquid leaderboard: {e}")
            return
    if hl.state["polled"] is None:
        await asyncio.to_thread(hl.poll)
    text = hl.status_text(on, ZoneInfo(DISPLAY_TZ))[:4000]
    if msg:
        await msg.edit_text(text, disable_web_page_preview=True)
    else:
        await update.effective_message.reply_text(text, disable_web_page_preview=True)
    # A second message (the list above is already close to Telegram's 4096 limit): how to read their record, then
    # where they get liquidated.
    try:
        card = await asyncio.to_thread(traders.scorecard_text, ZoneInfo(DISPLAY_TZ))
    except Exception as e:
        log.warning("top-trader scorecard failed: %s", e)
        card = ""
    second = "\n\n".join(x for x in (card, hl.liq_line()) if x)
    if second:
        await update.effective_message.reply_text(second[:4096])


async def news_job(ctx: ContextTypes.DEFAULT_TYPE):
    try:
        await asyncio.to_thread(news.refresh)
        hits = await asyncio.to_thread(news.breaking_to_ping)
        _job_ok("news_job")
    except Exception as e:
        log.exception("news job failed")
        _job_failed("news_job", e)
        return
    if not hits or pl.get_kv("breaking", "on") != "on":
        return
    for it in hits:
        lean = {-1: "likely risk-off / bearish for BTC", 1: "likely risk-on / bullish for BTC",
                0: "direction unclear - expect volatility"}[it["direction"]]
        text = (f"📰 {BOT_NAME}: breaking\n{it['title']}\n- {it['source']}\n\n"
                f"My read: {lean}.")
        if it.get("reason") and not it["reason"].startswith("keyword"):
            text += f"\n({it['reason']})"
        text += "\n\nAsk me \"long or short?\" for an updated call."
        if it.get("link"):
            text += f"\n{it['link']}"
        await _send(ctx, text)


async def on_startup(app: Application):
    if not ALLOWED_CHAT_ID:
        log.warning("ALLOWED_CHAT_ID not set: message the bot once to get your chat id.")
        return
    now = datetime.now(timezone.utc)
    # Run 90s after each hour, once Binance has closed the hourly bar.
    nxt = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, seconds=90))
    app.job_queue.run_repeating(hourly_scan, interval=3600, first=(nxt - now).total_seconds())
    app.job_queue.run_repeating(resolve_job, interval=600, first=30)
    app.job_queue.run_repeating(news_job, interval=600, first=10)
    # Whale watch: every minute, 5s after Binance closes the 1-minute bar; liquidations stream live.
    nxt_min = now.replace(second=0, microsecond=0) + timedelta(minutes=1, seconds=5)
    app.job_queue.run_repeating(whale_job, interval=60, first=(nxt_min - now).total_seconds())
    app.bot_data["liq_task"] = asyncio.create_task(whales.liquidation_listener())
    app.bot_data["bybit_task"] = asyncio.create_task(liqs.bybit_listener())
    # Hyperliquid: the list is re-picked daily (checked hourly); positions polled every minute, 30s off the whale job.
    app.job_queue.run_repeating(hl_refresh_job, interval=3600, first=15)
    app.job_queue.run_repeating(hl_job, interval=60, first=(nxt_min - now).total_seconds() + 30)
    app.job_queue.run_repeating(liqmap_job, interval=60, first=(nxt_min - now).total_seconds() + 45)
    # Market snapshot: logged 3 min after each hour; the briefing check waits 2 min so the liquidation feed has data.
    app.job_queue.run_repeating(market_job, interval=3600, first=(nxt - now).total_seconds() + 90)
    app.job_queue.run_repeating(watch_job, interval=3600, first=(nxt - now).total_seconds() + 210)   # after the snapshot row exists
    app.job_queue.run_repeating(brief_job, interval=600, first=120)
    if HEARTBEAT_URL:
        app.job_queue.run_repeating(heartbeat_job, interval=60, first=5)
    app.job_queue.run_repeating(surprise_job, interval=300, first=75)
    if DASHBOARD:   # 20s after the minute: after the whale job's book reading, before the Hyperliquid poll
        app.job_queue.run_repeating(dash_job, interval=60, first=(nxt_min - now).total_seconds() + 15)
    try:
        model()
        note = f"Model loaded (trained {model()['trained_at'][:10]})."
    except Exception as e:
        note = f"⚠ {e}"
    hello = (f"{BOT_NAME} is online. {note}\nAlerts: {pl.get_kv('alerts', 'on').upper()} · "
             f"Breaking news: {pl.get_kv('breaking', 'on').upper()}. Next scan at {nxt:%H:%M} UTC.")
    await _deliver(lambda: app.bot.send_message(chat_id=int(ALLOWED_CHAT_ID), text=hello), "online message")


async def on_shutdown(app: Application):
    for name in ("liq_task", "bybit_task"):
        task = app.bot_data.get(name)
        if task:
            task.cancel()


def main():
    if not TELEGRAM_TOKEN:
        raise SystemExit("TELEGRAM_TOKEN missing - copy .env.example to .env and fill it in.")
    app = Application.builder().token(TELEGRAM_TOKEN).post_init(on_startup).post_shutdown(on_shutdown).build()
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    app.add_handler(CommandHandler(["signal", "call", "vol"], cmd_signal))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("open", cmd_open))
    app.add_handler(CommandHandler(["wallet", "balance"], cmd_wallet))
    app.add_handler(CommandHandler(["status", "ping"], cmd_status))
    app.add_handler(CommandHandler("alerts", cmd_alerts))
    app.add_handler(CommandHandler("chat", cmd_chat))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("news", cmd_news))
    app.add_handler(CommandHandler("why", cmd_why))
    app.add_handler(CommandHandler("breaking", cmd_breaking))
    app.add_handler(CommandHandler(["whales", "whale"], cmd_whales))
    app.add_handler(CommandHandler(["hl", "hyperliquid", "top", "copy"], cmd_hl))
    app.add_handler(CommandHandler(["heatmap", "liqmap", "map"], cmd_heatmap))
    app.add_handler(CommandHandler(["flow", "tape", "orderflow"], cmd_flow))
    app.add_handler(CommandHandler(["market", "snapshot", "brief"], cmd_market))
    app.add_handler(CommandHandler("report", cmd_report))
    app.add_handler(CommandHandler(["changes", "changed"], cmd_changes))
    app.add_handler(CommandHandler(["watch", "watchlist", "signals"], cmd_watch))
    app.add_handler(CommandHandler("retrain", cmd_retrain))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    log.info("%s running. Ctrl+C to stop.", BOT_NAME)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
