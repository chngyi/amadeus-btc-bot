"""The watch list: crowding, the hourly flow log, release windows, options vs her forecast, carry, after a surprise.

    python tests/test_watch.py

Temporary databases, made-up logs, no network, no Telegram.
"""
import asyncio, json, math, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl


def fresh_db():
    pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"


fresh_db()
pl.set_kv("chat", "off")
import bot, chat, flow, liqmap, market, watch

bot.ALLOWED_CHAT_ID = "1"
chat.ANTHROPIC_API_KEY = ""      # no key = Claude is off whatever the database says: this test must never reach the API
assert chat.why_off() is not None
TZ = ZoneInfo("Asia/Tokyo")
NOW = datetime(2027, 1, 10, 12, 4, tzinfo=timezone.utc)
H = NOW.replace(minute=0)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


# --- a made-up hourly market log -------------------------------------------------------------------
RATE = 0.00012       # funding per 8h; 13.1% a year, clear of a rounding edge
RANGES = {"f_bn": (0.00001, RATE), "acc_long": (0.45, 0.65), "top_long": (0.50, 0.70), "basis_ann": (0.02, 0.08), "oi_usd": (5e9, 6e9)}


def gen(kind, i, n, lo, hi):
    if kind == "rising":     # the newest reading is the highest in the log
        return lo + (hi - lo) * i / (n - 1)
    if kind == "falling":    # ... the lowest
        return hi - (hi - lo) * i / (n - 1)
    return (lo + hi) / 2 if i == n - 1 else (lo if i % 2 else hi)   # "mid": the newest sits in the middle


def put_log(end=H, n=200, px=lambda t: 50000.0, dvol=50.0, **kinds):
    rows = []
    for i in range(n):
        t = end - timedelta(hours=n - 1 - i)
        d = {k: gen(kinds.get(k, "mid"), i, n, *r) for k, r in RANGES.items()}
        d["dvol"] = dvol
        rows.append((t.isoformat(), px(t), json.dumps(d)))
    with pl._db() as con:
        con.execute(market.SCHEMA)
        con.execute("DELETE FROM market_snap")
        con.executemany("INSERT INTO market_snap VALUES (?,?,?)", rows)


def put_forecast(t, actual=1.0, med=1.0, hi=1.8, price=50000.0):
    with pl._db() as con:
        con.execute("INSERT OR REPLACE INTO vol_forecasts VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (t.isoformat(), (t + timedelta(hours=4)).isoformat(), price, med, 0.5, hi, 0.1, "NORMAL", 0.5, actual))


# ====================================================================================================
# 1. Crowded leverage
# ====================================================================================================
put_log(f_bn="rising", acc_long="rising")
c = watch.crowding(NOW)
by = {i["key"]: i for i in c["items"]}
check("two sided readings at their top = crowded long", c["side"] == "long" and c["n"] == {"high": 2, "low": 0} and c["ready"] and c["fresh"], c["n"])
check("each reading carries its value and its rank in the log", by["funding"]["ext"] == "high" and by["funding"]["below"] == 1.0
      and abs(by["funding"]["value"] - RATE * 3 * 365) < 1e-9 and by["top_long"]["ext"] is None and 0.4 < by["top_long"]["below"] < 0.6)
check("the head line says so", "CROWDED LONG (2 of 4" in watch._crowd_head(c))

put_log(f_bn="falling", basis_ann="falling", top_long="falling")
c = watch.crowding(NOW)
check("three at their bottom = crowded short", c["side"] == "short" and c["n"]["low"] == 3)
put_log(acc_long="rising", oi_usd="rising")
c = watch.crowding(NOW)
check("open interest has no side: one sided reading plus high open interest is not crowded", c["side"] is None and c["n"]["high"] == 1
      and {i["key"]: i for i in c["items"]}["oi"]["ext"] == "high" and "not crowded (1 of 4" in watch._crowd_head(c))
put_log(acc_long="rising", top_long="rising")
c = watch.crowding(NOW)
check("two readings of the same kind are one fact, not a crowd", c["side"] is None and c["n"]["high"] == 2 and "not crowded (2 of 4 readings at an extreme, but of the same kind)" in watch._crowd_head(c))
put_log(f_bn="rising", basis_ann="rising", acc_long="falling", top_long="falling")
c = watch.crowding(NOW)
check("positioning one way and the price of leverage the other is not a crowd either", c["side"] is None and not c["mixed"])
put_log(f_bn="rising", acc_long="rising", basis_ann="falling", top_long="falling")
c = watch.crowding(NOW)
check("a full pair at each extreme = mixed, no side", c["side"] is None and c["mixed"] and "mixed" in watch._crowd_head(c))
put_log(n=100, f_bn="rising", acc_long="rising")
c = watch.crowding(NOW)
check("under 7 days of log nothing is ranked as extreme", c["side"] is None and not c["ready"] and all(i["ext"] is None for i in c["items"])
      and "too little log" in watch._crowd_head(c))
put_log(f_bn="rising", acc_long="rising")
c = watch.crowding(NOW + timedelta(hours=5))
check("a stale log gives no verdict", c["side"] is None and not c["fresh"] and "no fresh reading" in watch._crowd_head(c))
put_log(n=24 * 120, f_bn="rising", acc_long="rising")
check("only the last 90 days are ranked", abs(watch.crowding(NOW)["days"] - watch.CROWD_LOOKBACK_D) < 0.1)

# a new spell is logged once
fresh_db()
put_log(f_bn="rising", acc_long="rising")
c = watch.crowd_check(NOW)
n_log = lambda: pl._db().execute("SELECT COUNT(*) FROM crowding_log").fetchone()[0]
check("a new crowded spell is returned and logged", c and c["side"] == "long" and n_log() == 1 and pl.get_kv("crowd_state") == "long")
check("the same spell an hour later is not new", watch.crowd_check(NOW) is None and n_log() == 1)
put_log(end=H + timedelta(hours=1))
check("when it eases the state is cleared, nothing is logged", watch.crowd_check(NOW + timedelta(hours=1)) is None and pl.get_kv("crowd_state") == "" and n_log() == 1)
put_log(end=H + timedelta(hours=2), f_bn="rising", acc_long="rising")
check("back on the same side within 24h: not a new spell", watch.crowd_check(NOW + timedelta(hours=2)) is None and n_log() == 1
      and pl.get_kv("crowd_state") == "long")
check("no fresh reading: the remembered state is left alone", watch.crowd_check(NOW + timedelta(hours=9)) is None and pl.get_kv("crowd_state") == "long")
put_log(end=H + timedelta(hours=30))
watch.crowd_check(NOW + timedelta(hours=30))
put_log(end=H + timedelta(hours=31), f_bn="rising", acc_long="rising")
check("after the cooldown the same side is a new spell", watch.crowd_check(NOW + timedelta(hours=31)) is not None and n_log() == 2)
put_log(end=H + timedelta(hours=32), f_bn="falling", acc_long="falling")
check("the other side is a new spell at once", (watch.crowd_check(NOW + timedelta(hours=32)) or {}).get("side") == "short" and n_log() == 3)

# what followed a spell
fresh_db()
T0 = H - timedelta(hours=30)
put_log(px=lambda t: 50000.0 if t <= T0 else 50000.0 - 1000.0 * min(1.0, (t - T0).total_seconds() / 86400))
with watch._db() as con:
    con.execute("INSERT INTO crowding_log VALUES (?,?,?,?)", ((T0 + timedelta(minutes=4)).isoformat(), "long", 50000.0, "{}"))
    con.execute("INSERT INTO crowding_log VALUES (?,?,?,?)", ((H - timedelta(hours=3)).isoformat(), "short", 49000.0, "{}"))
r = watch.crowd_record(now=NOW)
check("a spell is scored once its 24h are up; a newer one waits", r["n"] == 2 and r["done"] == 1 and r["against"] == 1, r)
check("its next-24h range is measured from the hourly prices, next to the usual", abs(r["range"] - math.log(50000 / 49000) * 100) < 0.1 and r["usual"] < r["range"], (r["range"], r["usual"]))
lines = watch.crowd_lines(watch.crowding(NOW), r, NOW)
check("the record line says it is too few to judge", any("against the crowd in 1 of 1" in l and "Too few to judge (1 of the 30" in l for l in lines))

with pl._db() as con:
    con.execute(liqmap.SCHEMA)
    con.execute("INSERT INTO hl_liqmap VALUES (?,?,?,?,?,?,?)", ((NOW - timedelta(minutes=30)).isoformat(), 50000.0, 900, 100, 1e9, 2e9,
                json.dumps({"long": [[44000, 5e6], [48000, 7e6], [49500, 3e6]], "short": [[50500, 2e6], [52400, 4e6], [53000, 9e6]]})))
near = watch.liq_near(NOW)
check("liquidations near price: only positions within 5% of the mark", near == {"n": 900, "long": 10e6, "short": 6e6}, near)
with pl._db() as con:
    con.execute("INSERT INTO hl_liqmap VALUES (?,?,?,?,?,?,?)", ((NOW - timedelta(minutes=5)).isoformat(), 50000.0, 200, 20, 1e8, 2e8, '{"long": [], "short": []}'))
check("...not from a map still filling up after a restart", watch.liq_near(NOW) is None)
with pl._db() as con:
    con.execute("DELETE FROM hl_liqmap WHERE n_read = 200")
check("...and not from a stale map", watch.liq_near(NOW + timedelta(hours=3)) is None)
put_log(f_bn="rising", acc_long="rising")
ping = watch.crowd_ping_text(watch.crowding(NOW), "Amadeus")
check("the ping names the side and the readings, and says what it is not", "crowded on the LONG side" in ping and "Funding" in ping and "Binance accounts long" in ping
      and "top traders" not in ping and "not a direction call" in ping and "judge the idea once, at 30" in ping and len(ping) < 1500, len(ping))

# ====================================================================================================
# 2. Who drove the moves
# ====================================================================================================
W = lambda perp, spot, chg=0.0, oi=0.0: {"minutes": 60, "perp": {"imb": perp, "net": -1e8, "sell_usd": 1e9, "buy_usd": 1e9}, "spot": {"imb": spot, "net": 2e7}, "chg": chg, "oi": oi, "px": 50000.0}
L = lambda long=0.0, short=0.0: {"venues": {"OKX": {"long": long, "short": short, "floor": False, "mins": None}}, "down": {}, "total": {"long": long, "short": short}}
drv = lambda p, s: flow.codes(W(p, s), None)["driver"]
check("driver codes", [drv(-0.2, -0.2), drv(0.2, 0.2), drv(0.2, -0.2), drv(0.2, 0), drv(-0.2, 0), drv(0, 0.2), drv(0, -0.2), drv(0, 0)]
      == ["both-sell", "both-buy", "opposed", "futures-buy", "futures-sell", "spot-buy", "spot-sell", "balanced"])
for p, s in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0), (0, -0.2), (0, 0)):
    word = {"both": "Both futures and spot", "opposed": "Futures are", "futures": "Futures-led", "spot": "Spot-led", "balanced": "Balanced"}[drv(p, s).split("-")[0]]
    check(f"...and the code agrees with the sentence /flow writes ({drv(p, s)})", flow.driver(W(p, s)).startswith(word))
lev = lambda oi: flow.codes(W(0, 0, 0.001, oi), None)["lev"]
check("leverage codes", [lev(0.01), lev(-0.01), lev(0.001), lev(None)] == ["opened", "closed", "normal", None])
check("...agree with /flow's sentence", "OPENED" in flow.oi_read(W(0, 0, 0.001, 0.01)) and "CLOSED" in flow.oi_read(W(0, 0, 0.001, -0.01)) and "about normal" in flow.oi_read(W(0, 0, 0.001, 0.001)))
forced = lambda chg, oi, l: flow.codes(W(-0.2, 0, chg, oi), l)["forced"]
big = flow.WHALE_LIQ_USD * 2
check("forced codes", [forced(-0.01, -0.01, L(long=big)), forced(0.01, -0.01, L(short=big)), forced(-0.01, 0.01, L(long=big)), forced(-0.01, -0.01, L(long=1000)), forced(-0.01, -0.01, None)]
      == ["cascade", "squeeze", "liqs", "choice", None])
check("...agree with /flow's sentence", "liquidation cascade" in "\n".join(flow.forced(W(-0.2, 0, -0.01, -0.01), L(long=big)))
      and "short squeeze" in "\n".join(flow.forced(W(0.2, 0, 0.01, -0.01), L(short=big)))
      and "Not a cascade" in "\n".join(flow.forced(W(-0.2, 0, -0.01, -0.01), L(long=1000))))

fresh_db()
flow.collect = lambda now=None: {"t": NOW, "w": {60: W(-0.2, 0, -0.008, -0.01)}, "liqs": L(long=big)}
code = watch.log_flow()
watch.log_flow()
rows = pl._db().execute("SELECT t, chg, driver, lev, forced, liq_long FROM flow_log").fetchall()
check("the hour's read is saved once, keyed by the hour", rows == [(H.isoformat(), -0.008, "futures-sell", "closed", "cascade", big)] and code["driver"] == "futures-sell", rows)
flow.collect = lambda now=None: {"t": NOW, "w": {60: None}, "liqs": None}
try:
    watch.log_flow()
    raised = False
except RuntimeError:
    raised = True
check("no full hour of bars: nothing saved, and the job is told", raised and len(rows) == 1)
with watch._db() as con:
    con.execute("DELETE FROM flow_log")
    hours = [(0.008, "futures-buy", "opened", "choice"), (-0.006, "futures-sell", "closed", "cascade"), (0.007, "spot-buy", "normal", "choice"),
             (-0.009, "both-sell", "closed", "liqs"), (0.001, "balanced", "normal", "choice"), (0.002, "futures-buy", "normal", "choice"),
             (0.0061, "opposed", None, None)]
    con.executemany("INSERT INTO flow_log (t, chg, driver, lev, forced) VALUES (?,?,?,?,?)",
                    [((H - timedelta(hours=i)).isoformat(), *h) for i, h in enumerate(hours)])
    con.execute("INSERT INTO flow_log (t, chg, driver, lev, forced) VALUES (?,?,?,?,?)", ((H - timedelta(days=9)).isoformat(), 0.02, "spot-buy", "opened", "squeeze"))
f = watch.flow_week(NOW)
check("the week counts only its own hours, and sorts the big ones", f["hours"] == 7 and f["big"] == 5 and f["up"] == 3
      and f["driver"] == {"futures": 2, "spot": 1, "both": 1, "opposed": 1} and f["lev"] == {"closed": 2, "opened": 1, "normal": 1} and f["forced"] == 1, f)
fl = "\n".join(watch.flow_lines(f, TZ))
check("...and says it in one paragraph", "7 hours logged" in fl and "5 had a move of 0.5% or more (3 up, 2 down)" in fl and "futures-led 2, spot-led 1, both together 1" in fl
      and "opened in 1, closed in 2" in fl and "1 had the marks" in fl)

# ====================================================================================================
# 3. Scheduled US releases
# ====================================================================================================
fresh_db()
R0, R1, R2, R3 = (H - timedelta(hours=30) + timedelta(minutes=30), H - timedelta(hours=10) + timedelta(minutes=30),
                  NOW - timedelta(minutes=30), H + timedelta(hours=20))
ev = lambda t, title: {"title": title, "time": t, "mins": 0, "forecast": "0.3%", "previous": "0.2%"}
watch.news.events_between = lambda t0, t1: [ev(R0, "FOMC Statement"), ev(R1, "CPI m/m"), ev(R1, "Core CPI m/m"), ev(R2, "Unemployment Claims"), ev(R3, "Non-Farm Employment Change")]
check("this week's releases are copied into her own log", watch.sync_events(NOW) == 5)
check("...once", watch.sync_events(NOW) == 0)


def bars(start):
    idx = pd.date_range(pd.Timestamp(start).ceil("5min"), pd.Timestamp(NOW).floor("5min"), freq="5min")
    calm = pd.DataFrame({"open": 50000.0, "high": 50010.0, "low": 49990.0, "close": 50000.0}, index=idx)
    for r in (R0, R1, R2):
        hot = (idx > pd.Timestamp(r)) & (idx <= pd.Timestamp(r) + pd.Timedelta(hours=1))
        calm.loc[hot, ["high", "low", "close"]] = [50500.0, 49900.0, 50400.0]
    return calm


asked = []
def fetch(start):
    asked.append(start)
    return bars(start)
check("releases an hour old are timed, with one download", watch.resolve_events(fetch, NOW) == 2 and len(asked) == 1 and asked[0] == R0 - timedelta(minutes=65))
rows = pl._db().execute("SELECT title, px, range_before, range_1h, ret_1h FROM event_log ORDER BY t, title").fetchall()
got = {r[0]: r[1:] for r in rows}
check("the hour after and the hour before use the forecasts' range definition", abs(got["CPI m/m"][2] - math.log(50500 / 49900) * 100) < 1e-6
      and abs(got["CPI m/m"][1] - math.log(50010 / 49990) * 100) < 1e-6 and got["CPI m/m"][0] == 50000.0 and abs(got["CPI m/m"][3] - 0.008) < 1e-9)
check("two releases at the same minute share the numbers", got["Core CPI m/m"] == got["CPI m/m"])
check("one that is 30 minutes old waits; a future one is untouched", got["Unemployment Claims"][2] is None and got["Non-Farm Employment Change"][2] is None)
check("nothing left to do: no download", watch.resolve_events(fetch, NOW) == 0 and len(asked) == 1)

for i in range(5, 41):
    put_forecast(H - timedelta(hours=i))
for r in (R0, R1):
    f0 = pd.Timestamp(r).floor("h").to_pydatetime()
    put_forecast(f0, actual=2.0)                       # the window made at the last hourly close before the release
    for back in (1, 2, 3):
        put_forecast(f0 - timedelta(hours=back), actual=5.0)   # windows that also hold it: neither scored nor "other"
e = watch.events(NOW)
check("the next release is listed", len(e["next"]) == 1 and e["next"][0] == (R3, "Non-Farm Employment Change"))
check("each past release time is one case, scored on the window made just before it", e["n"] == 3 and e["scored"] == 2 and e["ratio"] == 2.0 and e["above"] == 2, e)
check("windows with no release in them are the comparison", e["other_ratio"] == 1.0 and e["other_above"] == 0.0)
check("the hour after against the hour before", e["hour_n"] == 2 and abs(e["hour"] - math.log(50500 / 49900) / math.log(50010 / 49990)) < 1e-6)
el = "\n".join(watch.event_lines(e, TZ, NOW))
check("the section reads right", "Next: Mon 11 Jan 17:00 Non-Farm Employment Change (in 19h56)" in el and "3 release times logged, 2 scored" in el
      and "2.0x my forecast and above my band in 2 of 2 (windows with no release: 1.0x, above the band 0%)" in el and "Too few to judge (2 of the 20" in el, el)

# ====================================================================================================
# 4. Options vs her forecast
# ====================================================================================================
fresh_db()
put_log(dvol=2.0 * math.sqrt(365 * 6) / watch.RANGE_TO_SIGMA)          # options imply a 2.0% range per 4h
for i in range(0, 200):
    put_forecast(H - timedelta(hours=i), actual=None if i < 4 else 1.2)
o = watch.options_gap()
check("the gap now: implied range over hers", abs(o["implied"] - 2.0) < 1e-9 and o["mine"] == 1.0 and abs(o["gap"] - 2.0) < 1e-9 and o["t"] == H)
check("both are scored on what happened", o["n"] == 196 and abs(o["mine_err"] - 0.2) < 1e-9 and abs(o["opt_err"] - 0.8) < 1e-9 and o["closer"] == 1.0
      and o["opt_over"] == 1.0 and o["mine_over"] == 0.0, o)
ol = "\n".join(watch.options_lines(o, NOW))
check("the section reads right", "options imply about a 2.0% range per 4h, I expect 1.0%" in ol and "at 2.0x mine" in ol and "Scored on 196 forecasts" in ol
      and "my typical miss was 0.20 points, the options figure's 0.80" in ol)
check("a stale reading drops the 'now' line but keeps the score", "Now:" not in "\n".join(watch.options_lines(o, NOW + timedelta(hours=6))))

# ====================================================================================================
# 5. Carry
# ====================================================================================================
put_log(f_bn="rising")
ca = watch.carry()
check("funding and the premium now, each with its rank", abs(ca["funding"]["v"] - RATE * 3 * 365) < 1e-9 and ca["funding"]["below"] == 1.0 and ca["venues"] == 1
      and abs(ca["basis"]["v"] - 0.05) < 1e-9)
calls = []
def funding(start):
    calls.append(start)
    idx = pd.date_range(pd.Timestamp(NOW).floor("8h") - pd.Timedelta(hours=8 * 89), periods=90, freq="8h")
    return pd.Series(RATE, index=idx)
watch._funding_cache.update(t=0.0, v=None)
paid = watch.funding_paid(funding, NOW)
check("what longs actually paid over 7 and 30 days", abs(paid["d7"] - 21 * RATE) < 1e-9 and abs(paid["d30"] - 90 * RATE) < 1e-9 and abs(paid["days30"] - 30) < 0.01, paid)
watch.funding_paid(funding, NOW)
check("the funding history is reused for an hour", len(calls) == 1)
cl = "\n".join(watch.carry_lines(ca, paid, NOW))
FY = f"{RATE * 3 * 365:+.1%}"     # the same rate, a year
check("the section reads right", f"Funding now {FY} a year across 1 exchange (higher than 100% of my log): longs pay shorts" in cl
      and f"longs actually paid {21 * RATE:+.2%} over the last 7 days ({21 * RATE * 365 / 7:+.1%} a year) and {90 * RATE:+.2%} over the last 30 ({90 * RATE * 365 / paid['days30']:+.1%} a year)" in cl
      and "Not free money" in cl, cl)

# ====================================================================================================
# 6. After a bigger-than-forecast move
# ====================================================================================================
fresh_db()
S1, S2, S3 = H - timedelta(hours=40) + timedelta(minutes=15), H - timedelta(hours=8) + timedelta(minutes=15), H - timedelta(hours=1)
for t, then, px_now in ((S1, 50000.0, 51000.0), (S2, 50000.0, 49000.0), (S3, 50000.0, 50500.0)):
    pl.log_surprise({"made": t - timedelta(hours=1), "range_med": 1.0, "range_hi": 1.8, "realised": 2.5, "price_then": then, "price_now": px_now}, t)
h1, h2 = H - timedelta(hours=39), H - timedelta(hours=7)
put_forecast(h1, actual=2.5, price=51000.0)                     # after the up-move: above the band again...
put_forecast(h1 + timedelta(hours=4), price=51500.0)            # ...and it kept rising after 4h
put_forecast(h1 + timedelta(hours=24), price=50000.0)           # ...but was lower after 24h
put_forecast(h2, actual=1.0, price=49000.0)                     # after the down-move: inside the band...
put_forecast(h2 + timedelta(hours=4), price=49400.0)            # ...and it bounced
s = watch.after_surprise(NOW)
check("each surprise is scored on the forecast made at the next hourly close", s["n"] == 3 and s["n4"] == 2 and s["above"] == 1 and abs(s["ratio"] - 1.75) < 1e-9, s)
check("continuing or reversing, 4h and 24h on", s["cont4"] == 1 and s["n24"] == 1 and s["cont24"] == 0)
sl = "\n".join(watch.surprise_lines(s))
check("the section reads right", "3 logged, 2 scored" in sl and "above my band in 1 of 2 (1 in 10 expected)" in sl and "same way in 1 of 2 after 4h and 0 of 1 after 24h" in sl
      and "Too few to judge (2 of the 50" in sl)

# ====================================================================================================
# The message
# ====================================================================================================
put_log(f_bn="rising", acc_long="rising")
watch._funding_cache.update(t=0.0, v=None)
msg = watch.text(TZ, NOW, fetch_funding=funding)
heads = ["1) CROWDED LEVERAGE", "2) WHO DROVE THE MOVES", "3) SCHEDULED US RELEASES", "4) OPTIONS vs MY FORECAST", "5) CARRY", "6) AFTER A BIGGER-THAN-FORECAST MOVE"]
check("all six sections, in order, in one Telegram message", all(h in msg for h in heads) and [msg.index(h) for h in heads] == sorted(msg.index(h) for h in heads) and len(msg) < 4000, len(msg))
check("it opens by saying what it is not", "none has been tested as a signal" in msg.split("\n\n")[0] and "coin flip" in msg.split("\n\n")[0])
n_calls = len(calls)
watch._funding_cache.update(t=0.0, v=None)
quiet = watch.text(TZ, NOW, fetch_funding=False)
check("asked not to download, it doesn't", len(calls) == n_calls and "5) CARRY" in quiet and "actually paid" not in quiet)
real_week = watch.flow_week
def broken(*a, **k):
    raise RuntimeError("boom")
watch.flow_week = broken
msg = watch.text(TZ, NOW, fetch_funding=False)
check("a section that fails is named and the other five still show", "2) WHO DROVE THE MOVES: couldn't read it (RuntimeError: boom)" in msg and all(h in msg for h in heads if not h.startswith("2")))
watch.flow_week = real_week
foot = watch.short(TZ, NOW)
check("a stale log leaves the leverage line out of the briefing", "Leverage" not in watch.short(TZ, NOW + timedelta(hours=5)))
check("the briefing's four lines", foot.startswith("👁 Watch list") and f"• Leverage: CROWDED LONG (2 of 4 readings at the same extreme): Binance accounts long 65%, Funding {FY} a year." in foot
      and f"• Carry: funding {FY} a year, future premium +5.0%." in foot and len(foot) < 700, foot)
fresh_db()
check("with nothing logged the briefing gets no watch lines", watch.short(TZ, NOW) == "")
empty = watch.text(TZ, NOW, fetch_funding=False)
check("...and /watch still answers, section by section", all(h in empty for h in heads) and "no readings logged yet" in empty and "no rows yet" in empty)

# ====================================================================================================
# The bot
# ====================================================================================================
def job(crowd=None, alerts="on", fail=None):
    pl.set_kv("alerts", alerts)
    bot._health.pop("watch_job", None)
    ran = []
    def part(name, out=None):
        def fn(*a):
            ran.append(name)
            if name == fail:
                raise RuntimeError("down")
            return out
        return fn
    watch.log_flow, watch.sync_events, watch.resolve_events, watch.crowd_check = part("flow"), part("calendar"), part("releases"), part("crowding", crowd)
    ctx = MagicMock()
    ctx.bot.send_message = AsyncMock()
    asyncio.run(bot.watch_job(ctx))
    return ran, [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]

put_log(f_bn="rising", acc_long="rising")
C = watch.crowding(NOW)
ran, sent = job()
check("the hourly job runs all four parts and pings nothing on a normal hour", ran == ["flow", "calendar", "releases", "crowding"] and sent == [] and bot._health["watch_job"]["fails"] == 0)
ran, sent = job(crowd=C)
check("a new crowded spell is pinged", len(sent) == 1 and sent[0] == watch.crowd_ping_text(C, bot.BOT_NAME))
ran, sent = job(crowd=C, alerts="off")
check("with /alerts off the check still runs (and logs) but nothing is sent", ran[-1] == "crowding" and sent == [])
ran, sent = job(crowd=C, fail="flow")
check("one part failing doesn't stop the others or the ping, and shows in /status", ran == ["flow", "calendar", "releases", "crowding"] and len(sent) == 1
      and bot._health["watch_job"]["fails"] == 1 and "flow: RuntimeError: down" in bot._health["watch_job"]["err"][1])
check("the job has a /status line", bot.JOB_LABELS.get("watch_job") == "Watch list log")
alerts = bot.alerts_text()
check("/alerts explains the crowding ping", "🧨 Crowded leverage" in alerts and "who is positioned" in alerts and "what leverage costs" in alerts and "bottom, 10% of my log" in alerts)
check("/help lists /watch", "/watch - my watch list" in bot.HELP if hasattr(bot, "HELP") else True)
for q, want in (("is leverage crowded?", True), ("what are you watching", True), ("show me the watch list", True), ("what's carry paying", True),
                ("anything on the calendar", True), ("long or short?", False), ("what changed", False)):
    check(f"free text {q!r} {'goes' if want else 'does not go'} to the watch list", bool(bot.WATCH_PATTERN.search(q)) == want)
check("the conversation has the tool, and every tool has a runner", "get_watchlist" in chat.RUN and {t["name"] for t in chat.TOOLS} == set(chat.RUN))

bot.guard = AsyncMock(return_value=True)
watch.text = lambda tz, *a, **k: "WATCH TEXT"
upd = MagicMock()
upd.effective_message.reply_text = AsyncMock()
asyncio.run(bot.cmd_watch(upd, MagicMock()))
check("/watch replies with the list", upd.effective_message.reply_text.call_args.args[0] == "WATCH TEXT")

# the briefing's foot
bot.BRIEF_HOUR = 0
bot.market.collect = lambda: {"px": 46500.0, "errors": {}}
bot.market.text = lambda snap, tz, title="x": "BOARD"
bot.whatchanged.text = lambda tz: "CHANGED"
pl.set_kv("report_week", f"{datetime.now(TZ):%G-W%V}")
def brief():
    pl.set_kv("brief_day", "")
    pl.set_kv("brief", "on")
    ctx = MagicMock()
    ctx.bot.send_message = AsyncMock()
    asyncio.run(bot.brief_job(ctx))
    return [c.kwargs["text"] for c in ctx.bot.send_message.call_args_list]
watch.short = lambda tz: "FOOT"
check("the daily briefing ends with the watch lines, in the same message", brief() == ["CHANGED\n\nBOARD\n\nFOOT"])
watch.short = lambda tz: "F" * 3995
check("...or in a message of their own when they don't fit", brief() == ["CHANGED\n\nBOARD", "F" * 3995])
watch.short = broken
check("...and the briefing doesn't depend on them", brief() == ["CHANGED\n\nBOARD"] and pl.get_kv("brief_day") != "")
pl.set_kv("report_week", "")
bot.report.text = lambda tz: "REPORT"
watch.short = lambda tz: ""
sent = brief()
check("the weekly report is followed by the watch list in full", sent == ["CHANGED\n\nBOARD", "REPORT", "WATCH TEXT"] and pl.get_kv("report_week") != "", sent)
pl.set_kv("report_week", "")
watch.text = broken
sent = brief()
check("...and a failing watch list doesn't hold the report back or resend it", sent == ["CHANGED\n\nBOARD", "REPORT"] and pl.get_kv("report_week") != "")

# ====================================================================================================
# The dashboard
# ====================================================================================================
import dashboard
fresh_db()
put_log(f_bn="rising", acc_long="rising")
for i in range(0, 200):
    put_forecast(H - timedelta(hours=i), actual=None if i < 4 else 1.2)
watch._funding_cache.update(t=0.0, v=None)
n_calls = len(calls)
sec = watch.section(NOW, fetch_funding=funding)
js = json.dumps(dashboard._clean(sec))
check("the dashboard section has the six parts and is JSON-safe", set(sec) == {"crowd", "flow", "events", "options", "carry", "surprise"} and all(v is not None for v in sec.values()) and len(js) < 4000, len(js))
cr = json.loads(js)["crowd"]
check("crowding carries what the page draws: verdict, five placed readings, the rule's numbers", cr["side"] == "long" and len(cr["items"]) == 5
      and set(cr["items"][0]) == {"key", "name", "shown", "below", "ext", "sided"} and cr["extreme"] == watch.EXTREME and cr["judge"] == 30 and "last" not in cr["record"])
check("carry has what longs paid; options says whether its reading is fresh", len(calls) == n_calls + 1 and abs(sec["carry"]["paid"]["d7"] - 21 * RATE) < 1e-9 and sec["options"]["fresh"] is True and sec["carry"]["fresh"] is True)
check("nothing but market readings goes to the public page", not any(x in js.lower() for x in ("chat", "token", "sk-ant", "amazonaws", "16.179", ".env")))
real_events = watch.events
watch.events = broken
sec = watch.section(NOW, fetch_funding=False)
check("a part that fails is left out; the rest still show; no download when told not to", sec["events"] is None and sec["crowd"] and sec["carry"]["paid"] is None and len(calls) == n_calls + 1)
watch.events = real_events
built = []
real_section = watch.section
watch.section = lambda now: built.append(now) or {"crowd": None}
dashboard._watch.update(t=0.0, v=None)
dashboard.watch_section(NOW), dashboard.watch_section(NOW)
check("the page's copy is rebuilt every few minutes, not every minute", len(built) == 1)
dashboard._watch.update(t=0.0, v=None)
watch.section = real_section
page = (ROOT / "dash" / "index.html").read_text(encoding="utf-8")
check("the page draws both cards and keeps the honesty notes", "d.watch" in page and '"Crowded leverage"' in page and '"Watch list"' in page and ".rank" in page
      and "none has been tested as a signal" in page and "it says nothing about when, or which way first" in page)

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
