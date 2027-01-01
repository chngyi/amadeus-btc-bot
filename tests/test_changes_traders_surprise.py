"""Offline checks for traders.py, whatchanged.py, the surprise alert, the news-feed fallback and their wiring.

    python tests/test_changes_traders_surprise.py

Uses a temporary database and fake network calls: it never touches paper_log.db, the exchanges,
Telegram or the Claude API, so it is safe to run next to a live bot.
"""
import asyncio, json, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
pl.set_kv("chat", "off")          # never call the real Claude API from tests
import news
news.DB_PATH = pl.DB_PATH
import traders, whatchanged as wc

TZ, UTC = ZoneInfo("Asia/Tokyo"), timezone.utc
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

# ---------------------------------------------------------------- traders
def pos(t, addr, usd, mark, entry=50000.0, acct=1e6):
    """One hl_positions row whose entry and unrealised profit imply `mark`."""
    upnl = usd * (1 - entry / mark) if usd else 0.0
    return {"t": t.isoformat(), "addr": addr, "acct": acct, "btc_usd": usd, "entry": entry if usd else None, "upnl": upnl if usd else None}

rows = []
hours = [now - timedelta(hours=h) for h in range(239, -1, -1)]          # 10 days, hourly
price = [60000.0 - 50 * i for i in range(240)]                          # falls steadily to 48,050
for i, (t, p) in enumerate(zip(hours, price)):
    side = -1 if i >= 48 else 1                                         # long for 2 days, then short: one flip
    big = 3e6 if i < 216 else 4.5e6                                     # the biggest short adds in the last day
    rows += [pos(t, "a", side * big, p), pos(t, "b", side * 2e6, p), pos(t, "c", side * 1e6, p), pos(t, "d", 5e4, p), pos(t, "e", 0.0, p)]
f = traders.frame(pd.DataFrame(rows))
last = f.iloc[-1]
check("price is recovered from entry and unrealised profit", abs(last["mark"] - price[-1]) < 1e-6 and abs(f["mark"].iloc[0] - price[0]) < 1e-6, last["mark"])
check("positions counted in BTC; under $100k is flat", last["n_short"] == 3 and last["n_long"] == 0 and abs(last["short_btc"] - 7.5e6 / price[-1]) < 1e-6
      and abs(last["net_btc"] - (5e4 - 7.5e6) / price[-1]) < 1e-6, (last["n_short"], last["net_btc"]))
check("average exposure counts flat traders as zero", abs(last["avg_x"] - (-4.5 - 2 - 1 + 0.05 + 0) / 5) < 1e-9, last["avg_x"])
check("majority side: 60%+ of 3+ holders", f["side"].iloc[0] == 1 and last["side"] == -1)
two = traders.frame(pd.DataFrame([pos(now, "a", -3e6, 50000), pos(now, "b", -2e6, 50000)]))
check("fewer than 3 holders is no majority", two["side"].iloc[0] == 0)
check("empty log gives an empty frame and no scorecard", traders.frame(pd.DataFrame(columns=["t", "addr", "acct", "btc_usd", "entry", "upnl"])).empty and traders.scorecard(pd.DataFrame()) is None)

s = traders.scorecard(f, seen=5)
check("scorecard: one flip, current run starts at the flip, price move since", s["flips"] == 1 and s["run_side"] == -1 and s["since"] == hours[48]
      and abs(s["move_since"] - (price[-1] / price[48] - 1)) < 1e-9 and s["hours"] == 240 and abs(s["coverage"] - 1) < 0.01, (s["flips"], s["since"]))
h24 = s["hits"][24]
# price falls every hour: shorts (hours 48..215 have a 24h-later price) are right, longs (0..47) are wrong
check("hit rate sits next to both baselines", h24["n"] == 216 and abs(h24["hit"] - 168 / 216) < 1e-9 and h24["always_short"] == 1.0 and h24["always_long"] == 0.0, h24)
c = traders.changes(f)
d24 = last["net_btc"] - f["net_btc"].iloc[-25]
check("24h change in BTC, with its rank among logged daily changes", abs(c["d24"] - d24) < 1e-9 and c["d24"] < 0 and c["pct"] is not None and c["pct"] > 0.8 and c["n_changes"] == 216, (round(c["d24"], 1), c["pct"]))
check("position and change in words", traders.position_line(c).startswith("Net 155 BTC short (-1.5x their accounts on average): 3 short, 0 long.")
      and "more short - a bigger change than" in traders.change_line(c), traders.change_line(c))
W = lambda d, net: traders._way(d, net)
check("direction of a change in words", [W(-5, -10), W(5, -10), W(5, 2), W(-5, 2), W(-5, -2), W(5, 10), W(-5, 10)]
      == ["more short", "less short", "less short (now net long)", "less long", "less long (now net short)", "more long", "less long"])
flat = {**c, "d24": 0.0}
check("no change says so; no reading a day ago gives no line", traders.change_line(flat).startswith("No change") and traders.change_line({**c, "d24": None}) is None)

with pl._db() as con:
    con.execute("CREATE TABLE IF NOT EXISTS hl_positions (t TEXT, addr TEXT, acct REAL, btc_usd REAL, entry REAL, upnl REAL, lev REAL)")
    con.executemany("INSERT INTO hl_positions VALUES (?,?,?,?,?,?,?)", [(r["t"], r["addr"], r["acct"], r["btc_usd"], r["entry"], r["upnl"], None) for r in rows])
txt = traders.scorecard_text(TZ, now)
print("\n" + txt + "\n")
check("scorecard text: side, flips, baselines and the warning", "Majority SHORT for 8 days" in txt and "changed side 1 time" in txt and "Always short would score 100%, always long 0%" in txt
      and "2 decisions counted hour after hour" in txt and "picked by last month's profit" in txt and len(txt) < 1500, len(txt))
sec = traders.section(now)
check("dashboard section is JSON-ready apart from dates", len(sec["series"]) == 240 and sec["series"][-1][3] == -1 and isinstance(sec["series"][-1][0], int) and sec["position"].startswith("Net 155 BTC short"))

# ---------------------------------------------------------------- what changed
def snap_row(t, px, **d):
    base = {"oi_usd": 5e9, "acc_long": 0.68, "top_long": 0.62, "f_bn": 1e-5, "f_bybit": 1e-5, "f_okx": 1e-5, "f_hl": 1e-5, "basis_ann": 0.03, "dvol": 60.0, "skew": 5.0, "pc": 0.7,
            "prem_adj": 0.0001, "fng": 20, "liq_btc_long": 1e6, "liq_btc_short": 2e6, "okx_liq_long": 1e6, "okx_liq_short": 0.0, "liq_feed_ok": True, "liq_min": "Binance"}
    return (t.isoformat(), px, json.dumps({**base, **d}))

rng = np.random.default_rng(3)
with pl._db() as con:
    con.execute("CREATE TABLE IF NOT EXISTS market_snap (t TEXT PRIMARY KEY, px REAL, data TEXT)")
    for i, t in enumerate(hours):
        extra = {"dvol": 60.0 + rng.normal(0, 0.3), "acc_long": 0.68 + rng.normal(0, 0.002), "skew": 5.0 + rng.normal(0, 0.2), "oi_usd": 5e9 * price[i] / price[0]}   # OI flat in BTC terms
        if i == 239:
            extra.update(dvol=75.0, f_bn=6e-5, f_bybit=6e-5, f_okx=6e-5, f_hl=6e-5, liq_btc_long=40e6)   # today: implied vol and funding jump
        con.execute("INSERT INTO market_snap VALUES (?,?,?)", snap_row(t, price[i], **extra))
    for i, t in enumerate(hours):
        con.execute("INSERT INTO vol_forecasts (created_utc, expires_utc, price, range_med, range_lo, range_hi, p_big2, regime, percentile, actual) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (t.isoformat(), (t + timedelta(hours=4)).isoformat(), price[i], 1.0 if i < 239 else 2.5, 0.6, 1.9, 0.1, "NORMAL" if i < 239 else "HIGH", 0.5, None))
w = wc.build(now)
names = [i["name"] for i in w["items"]]
rank = {i["name"]: i["rank"] for i in w["items"]}
check("price then and now, log length in days of readings", w["px"] == price[-1] and w["px_then"] == price[-25] and abs(w["days"] - 10) < 1e-9 and w["fresh"])
check("the jumps rank as unusual and lead the list", rank["implied volatility"] > 0.95 and rank["funding"] > 0.95 and rank["my forecast"] > 0.95 and set(names[:4]) >= {"implied volatility", "funding", "my forecast"}, names[:5])
check("open interest is compared in BTC, so a falling price alone is not a change", rank["open interest"] < wc.STEADY or next(i for i in w["items"] if i["name"] == "open interest")["text"] is None, rank["open interest"])
check("the top traders' change is one of the items", "top traders" in names and "Hyperliquid top 20: in the last 24h they got" in next(i["text"] for i in w["items"] if i["name"] == "top traders"))
check("liquidations: last 24 logged hours against the 24 before", abs(w["liq"]["long"] - (23 * 2e6 + 41e6)) < 1 and abs(w["liq"]["long_prev"] - 24 * 2e6) < 1 and abs(w["liq"]["short"] - 24 * 2e6) < 1, w["liq"])
t = wc.text(TZ, now)
print("\n" + t + "\n")
for frag in ("What changed since yesterday", "MOVED MORE THAN USUAL", "Implied volatility (DVOL)", "→ 75.0: options are pricing bigger moves", "Funding +1.1% → +6.6% a year: longs are paying more",
             "My expected 4h range 1.0% → 2.5% (NORMAL → HIGH)", "The biggest daily change in my log", "Liquidated in 24h on the exchanges I read: longs $87M / shorts $48M (the day before: $48M / $48M)",
             "Little or no change:", "10 days of hourly readings", "none of this is a signal"):
    check(f"text has: {frag[:60]}", frag in t)
check("fits one Telegram message with room for the snapshot after it", len(t) < 1500, len(t))
check("a change too small to show is not reported, and the top traders' rank is said once", "68% → 68%" not in t and t.count("a bigger change than") == 0 and "accounts long" in t.split("Little or no change:")[1])
check("no more than the allowed number of middling changes are spelled out", t.split("ALSO CHANGED")[1].split("Liquidated")[0].count("• ") <= wc.ALSO_MAX if "ALSO CHANGED" in t else True)
old = wc.build(now + timedelta(hours=5))
check("a stale log is flagged", not old["fresh"] and "over 2 hours old" in wc.text(TZ, now + timedelta(hours=5)))

# ---------------------------------------------------------------- surprise
def bars(start, n, hi, lo, close):
    idx = pd.date_range(start, periods=n, freq="5min", tz="UTC") + pd.Timedelta(minutes=5)
    return pd.DataFrame({"high": hi, "low": lo, "close": close}, index=idx)

t0 = now - timedelta(hours=1)                         # the forecast made an hour ago: band top 1.9% (see above; the newest row has range_hi 1.9 too)
calm = lambda start: bars(start, 60, 48100.0, 47900.0, 48000.0)
check("a quiet hour is no surprise", pl.vol_surprise(calm, now) is None)
wild = lambda start: bars(start, 60, 49000.0, 47500.0, 47600.0)        # log(49000/47500) = 3.1% > 1.9%
sp = pl.vol_surprise(wild, now)
check("a range past the top of the band is caught, with the numbers for the message", sp is not None and abs(sp["realised"] - np.log(49000 / 47500) * 100) < 1e-9 and sp["range_hi"] == 1.9
      and sp["high"] == 49000.0 and sp["low"] == 47500.0 and sp["price_now"] == 47600.0 and sp["mins"] > 0, sp and (round(sp["realised"], 2), sp["mins"]))
check("only forecasts still running are tested", pl.vol_surprise(wild, now + timedelta(hours=9)) is None)
pl.log_surprise(sp, now)
with pl._db() as con:
    check("each surprise is logged for a later test", con.execute("SELECT COUNT(*), MAX(realised) FROM surprises").fetchone() == (1, sp["realised"]))

# ---------------------------------------------------------------- news feeds
calls = []
class Resp:
    def __init__(self, code, body=b"<rss/>"): self.status_code, self.content = code, body
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(f"{self.status_code} Client Error")
def fake_get(url, timeout=None, headers=None):
    calls.append((url, headers["User-Agent"]))
    if "coindesk.com" in url and headers["User-Agent"].startswith("Mozilla"): return Resp(429)
    if "always-down" in url or "feedburner" in url and "dead" in url: return Resp(503)
    return Resp(200, b"<rss>ok</rss>")
news.requests = MagicMock(get=fake_get)
check("a feed reader name is tried first (CoinDesk refuses browser names from a server)", news._get_feed("CoinDesk", news.FEEDS["CoinDesk"]) == b"<rss>ok</rss>" and len(calls) == 1 and calls[0][1].startswith("feedparser/"))
calls.clear()
def only_mirror(url, timeout=None, headers=None):
    calls.append((url, headers["User-Agent"]))
    return Resp(200, b"<rss>mirror</rss>") if "feedburner" in url else Resp(429)
news.requests = MagicMock(get=only_mirror)
check("if the site refuses every name, the mirror is used", news._get_feed("CoinDesk", news.FEEDS["CoinDesk"]) == b"<rss>mirror</rss>" and len(calls) == 3 and "feedburner" in calls[-1][0])
news.requests = MagicMock(get=lambda url, timeout=None, headers=None: Resp(503))
try:
    news._get_feed("Decrypt", news.FEEDS["Decrypt"]); check("a dead feed raises", False)
except RuntimeError as e:
    check("a dead feed with no mirror raises its first error (and is skipped by the caller)", "503" in str(e))

# ---------------------------------------------------------------- bot wiring
import bot
bot.guard = AsyncMock(return_value=True)
bot.ALLOWED_CHAT_ID = "1"
def update(text=""):
    u = MagicMock(); u.message.text = text; u.message.reply_text = AsyncMock(); u.effective_message.reply_text = AsyncMock(); return u
ctx = MagicMock(); ctx.args = []; ctx.bot.send_message = AsyncMock()
for q, want in (("what changed since yesterday", True), ("what's new", True), ("anything different overnight?", True), ("long or short?", False), ("why did it change", False)):
    hit = bool(bot.CHANGES_PATTERN.search(q)) and not bot.re.search(r"\b(why|long or short|should i)\b", q, bot.re.I)
    check(f"'{q}' -> changes: {want}", hit == want)
u = update(); asyncio.run(bot.cmd_changes(u, ctx))
check("/changes replies with the report", "What changed since yesterday" in u.effective_message.reply_text.call_args.args[0])

bot.btc_5m_since = wild
pl.set_kv("alerts", "on"); pl.set_kv("surprise_t", "")
real_now = datetime.now(UTC)
with pl._db() as con:                      # a forecast that is running right now (the job uses the real clock)
    con.execute("INSERT OR REPLACE INTO vol_forecasts (created_utc, expires_utc, price, range_med, range_lo, range_hi, p_big2, regime, percentile, actual) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ((real_now - timedelta(hours=1)).isoformat(), (real_now + timedelta(hours=3)).isoformat(), 48000.0, 1.0, 0.6, 1.9, 0.1, "NORMAL", 0.5, None))
asyncio.run(bot.surprise_job(ctx))
sent = [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]
check("a surprise is pinged once, with the forecast it broke", len(sent) == 1 and "a bigger move than I forecast" in sent[0] and "ranged 3.1%" in sent[0] and "top of my 80% band was 1.9%" in sent[0]
      and "not a direction" in sent[0] and len(sent[0]) < 1000, sent[:1])
asyncio.run(bot.surprise_job(ctx))
check("not again inside the cooldown", ctx.bot.send_message.call_count == 1 and bot._health["surprise_job"].get("ok"))
pl.set_kv("surprise_t", ""); pl.set_kv("alerts", "off"); asyncio.run(bot.surprise_job(ctx))
with pl._db() as con:
    n = con.execute("SELECT COUNT(*) FROM surprises").fetchone()[0]
check("with alerts off it is still logged but not sent", ctx.bot.send_message.call_count == 1 and n == 3, n)
bot.btc_5m_since = MagicMock(side_effect=ConnectionError("down")); pl.set_kv("surprise_t", ""); asyncio.run(bot.surprise_job(ctx))
check("a failed check is recorded for /status, nothing sent", bot._health["surprise_job"]["fails"] == 1 and ctx.bot.send_message.call_count == 1)

pl.set_kv("alerts", "on"); pl.set_kv("brief", "on"); pl.set_kv("brief_day", ""); pl.set_kv("report_week", "x")
bot.BRIEF_HOUR = 0
board = "📊 Daily briefing\nBTC 48,050\n" + "x" * 600
bot.market.collect = MagicMock(return_value={"px": 48050.0, "errors": {}}); bot.market.text = MagicMock(return_value=board)
bot.report.text = MagicMock(return_value="report"); ctx.bot.send_message.reset_mock()
asyncio.run(bot.brief_job(ctx))
sent = [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]
check("the briefing leads with what changed, then the snapshot, in one message when it fits", len(sent) >= 1 and sent[0].startswith("🔁 What changed since yesterday") and "📊 Daily briefing" in sent[0]
      and sent[0].index("What changed") < sent[0].index("Daily briefing"), [x[:40] for x in sent])
pl.set_kv("brief_day", ""); bot.market.text = MagicMock(return_value="📊 Daily briefing\n" + "y" * 3900); ctx.bot.send_message.reset_mock(); asyncio.run(bot.brief_job(ctx))
sent = [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list if "report" != c.kwargs["text"]]
# since 2027-01-01 the watch list's few lines follow, in a message of their own when the snapshot has no room left
check("too long for one message: each part is sent whole, nothing is cut", sent[0].startswith("🔁") and sent[1].startswith("📊") and len(sent[1]) > 3900
      and all(x.startswith("👁 Watch list") for x in sent[2:]) and len(sent) <= 3 and all(len(x) <= 4000 for x in sent), [len(x) for x in sent])

bot.hl.top = lambda: [{"addr": "a"}]; bot.hl.state["polled"] = now; bot.hl.status_text = lambda on, tz: "top 20 list"; bot.hl.liq_line = lambda: "BTC liquidation prices: ..."
u = update(); asyncio.run(bot.cmd_hl(u, ctx))
msgs = [c.args[0] for c in u.effective_message.reply_text.call_args_list]
check("/hl sends the list, then the scorecard with the liquidation prices", len(msgs) == 2 and msgs[0] == "top 20 list" and msgs[1].startswith("📋 Top-20 scorecard") and msgs[1].rstrip().endswith("BTC liquidation prices: ...") and len(msgs[1]) < 4096)
check("status, help and the alert list know the new pieces", "surprise_job" in bot.JOB_LABELS and "/changes" in bot.HELP and len(bot.HELP) < 4096
      and "Bigger move than I forecast" in bot.alerts_text() and len(bot.alerts_text()) < 4096, (len(bot.HELP), len(bot.alerts_text())))

import chat
names = [t["name"] for t in chat.TOOLS]
check("the conversation can pull both new readings", "get_what_changed" in names and set(names) == set(chat.RUN) and "What changed since yesterday" in chat.run_tool("get_what_changed", {})[0])
out, bad = chat.run_tool("get_top_traders", {})
check("...and the top-trader reading now carries the scorecard", not bad and "Top-20 scorecard" in out and len(out) < chat.TOOL_CHARS, len(out))

import dashboard as d
cs = d._clean(d.changed_section(now))
ts = d._clean(traders.section(now))
check("dashboard sections are JSON-safe and carry what the page draws", json.dumps([cs, ts], allow_nan=False) and cs["items"] and {"unusual", "steady", "also_max", "liq", "days"} <= set(cs)
      and ts["scorecard"]["flips"] == 1 and len(ts["series"]) == 240 and d.VERSION == 2)
page = (ROOT / "dash" / "index.html").read_text(encoding="utf-8")
check("the page draws both new cards and keeps the honesty notes", "What changed since yesterday" in page and "exposureChart" in page and "always short" in page and "one decision counted hour after hour" in page)
print("ALL PASS" if ok else "SOME FAILED")
