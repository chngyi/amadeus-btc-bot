"""The call quotes the live price, while the model keeps reading closed hourly candles.

    python tests/test_live_price.py

Temporary database, no network, no Telegram, no Claude API. Needs model.joblib and the cached candles in
data/ (both made by train.py); the candles may be old, the test does not care.
"""
import asyncio, inspect, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
pl.set_kv("chat", "off")
import data
import signal_engine as se
from config import FIXED_LEVERAGE, HORIZON_H, SL_MULT

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


def cached(name):
    p = ROOT / "data" / f"{name}.parquet"
    if not p.exists():
        sys.exit(f"missing {p} - run train.py first")
    return pd.read_parquet(p)


btc = cached("BTCUSDT_spot_1h")
end = btc.index[-1]
cut = lambda d: d[d.index > end - pd.Timedelta(days=40)]
BUNDLE = {"btc": cut(btc), "eth": cut(cached("ETHUSDT_spot_1h")), "sol": cut(cached("SOLUSDT_spot_1h")),
          "perp": cut(cached("BTCUSDT_futures_1h")), "funding": cached("BTCUSDT_funding"), "cross": cached("yahoo_cross_1h")}
se.load_bundle = lambda days, live=False: BUNDLE
se.NEWS_OVERLAY = False                          # the news overlay would read the network
art = se.load_model()
bar = float(BUNDLE["btc"]["close"].iloc[-1])

calls = {"n": 0}
def fake_price(p):
    def f(*a, **k):
        calls["n"] += 1
        if isinstance(p, Exception):
            raise p
        return p
    return f

# --- the forecast itself ---------------------------------------------------------------------
se.last_price = fake_price(bar * 1.01)
plain = se.compute_signal(art)
check("without live the call is as before: no live quote, and the price is not even fetched", plain["live"] is None and calls["n"] == 0)
check("...and its price and time are the last closed hourly candle", plain["price"] == bar and plain["time"] == end.to_pydatetime())
live = se.compute_signal(art, live=True)
same = ["time", "price", "p_up", "decision", "strength", "sigma_pct", "levels", "both_levels", "sizing", "drivers"]
check("asking for the live price changes nothing in the forecast", all(live[k] == plain[k] for k in same) and live["vol"]["range_med"] == plain["vol"]["range_med"],
      [k for k in same if live[k] != plain[k]])
lv = live["live"]
check("the live quote carries the price now and a time of now", lv["price"] == bar * 1.01 and abs((datetime.now(timezone.utc) - lv["time"]).total_seconds()) < 5 and calls["n"] == 1)
sig = live["sigma_pct"] / 100
check("live levels are measured from the live price", lv["levels"] == se.levels_for(bar * 1.01, sig))
d_live = 1 - lv["levels"]["LONG"]["sl"] / lv["price"]
d_bar = 1 - live["both_levels"]["LONG"]["sl"] / bar
check("...with the same stop distance in percent, only the anchor moved", abs(d_live - d_bar) < 1e-12 and abs(d_live - (1 - 2.718281828459045 ** (-SL_MULT * sig))) < 1e-9, f"{d_live:.4%}")

# --- what she says ---------------------------------------------------------------------------
f = lambda x: f"{x:,.0f}"
old_text, new_text = se.format_signal(plain), se.format_signal(live)
check("the plain message still starts with the candle price", old_text.splitlines()[0].startswith(f"BTC {f(bar)}  ·  ") and "now" not in old_text.splitlines()[0])
l1, l2 = new_text.splitlines()[:2]
check("the live message leads with the live price, marked 'now'", l1.startswith(f"BTC {f(bar * 1.01)} now  ·  "), l1)
check("...then names the hourly close it was made from and how far price has moved", f(bar) in l2 and "+1.00%" in l2 and "hourly close" in l2, l2)
check("...and when the forecast's window ends", f"{(end + pd.Timedelta(hours=HORIZON_H)).tz_convert(se.DISPLAY_TZ):%H:%M}" in l2)
shown = se._both(live)
side = live["decision"] if live["decision"] in shown else "LONG"
check("the levels shown are the live ones, not the candle's", f(shown[side]["sl"]) in new_text and f(lv["levels"][side]["sl"]) in new_text
      and f(live["both_levels"][side]["sl"]) not in new_text.replace(l2, ""), f(shown[side]["sl"]))
check("...and the message says where they are measured from", f"at {f(bar * 1.01)}" in new_text.replace(l1, ""))
strong = {**live, "decision": "LONG", "strength": "strong", "edge": True, "levels": live["both_levels"]["LONG"], "hist": None}
st = se.format_signal(strong)
check("a call with an edge shows its stop from the live price too", f"Stop loss:        {f(lv['levels']['LONG']['sl'])}" in st and f"Entering now at {f(bar * 1.01)}:" in st)
check("both messages fit in Telegram", len(new_text) < 4000 and len(st) < 4000, len(new_text))

se.last_price = fake_price(RuntimeError("binance down"))
down = se.compute_signal(art, live=True)
check("if the live price can't be fetched she falls back to the candle, without failing", down["live"] is None and se.format_signal(down) == old_text)

se.last_price = fake_price(bar * 0.98)
fell = se.format_signal(se.compute_signal(art, live=True))
check("a fall since the close is shown with its sign", "-2.00%" in fell.splitlines()[1], fell.splitlines()[1])

# --- paper trades ----------------------------------------------------------------------------
pl.wallet()
long_call = {**live, "decision": "LONG", "strength": "lean", "levels": live["both_levels"]["LONG"]}
check("at_live without a live quote returns the call untouched", se.at_live(plain) is plain)
now_trade = se.at_live(long_call)
check("at_live moves entry, time and levels to now", now_trade["price"] == lv["price"] and now_trade["time"] == lv["time"] and now_trade["levels"] == lv["levels"]["LONG"]
      and long_call["price"] == bar)
check("at_live copes with NO TRADE", se.at_live({**live, "decision": "NO TRADE", "levels": None})["levels"] is None)
tid = pl.log_signal(now_trade, "asked")
t = pl.get_trade(tid)
created = datetime.fromisoformat(t["created_utc"])
check("a trade opened on request enters at the live price, now", t["entry"] == lv["price"] and created == lv["time"] and t["sl"] == lv["levels"]["LONG"]["sl"] and t["tp"] == lv["levels"]["LONG"]["tp_near"])
check("...runs 4h from now, with its liquidation price from the live entry", datetime.fromisoformat(t["expires_utc"]) == lv["time"] + timedelta(hours=HORIZON_H)
      and abs(t["liq"] - pl.liq_price(lv["price"], "LONG", FIXED_LEVERAGE)) < 1e-9)
with pl._db() as con:
    con.execute("UPDATE trades SET status='time', pnl_usd=0, ret_acct=0, ret_net=0 WHERE id=?", (tid,))   # closed flat, wallet free again
tid2 = pl.log_signal({**plain, "decision": "LONG", "strength": "lean", "levels": plain["both_levels"]["LONG"]}, "auto")
t2 = pl.get_trade(tid2)
check("the hourly scan's trade still enters at the candle close", t2["entry"] == bar and datetime.fromisoformat(t2["created_utc"]) == end.to_pydatetime())
pl.log_vol(live)
with pl._db() as con:
    row = con.execute("SELECT created_utc, price FROM vol_forecasts ORDER BY rowid DESC LIMIT 1").fetchone()
check("the volatility forecast is still logged against the candle, live quote or not", row[1] == bar and datetime.fromisoformat(row[0]) == end.to_pydatetime())

# --- who asks for it -------------------------------------------------------------------------
import bot, chat
check("the hourly scan and the follow wallet do not ask for a live quote", "compute_signal, model())" in inspect.getsource(bot.hourly_scan)
      and "True" not in inspect.getsource(bot.hourly_scan).split("compute_signal")[1][:20] and "compute_signal, model())" in inspect.getsource(bot._follow_trade))
seen = {}
def fake_compute(a, live=False):
    seen["live"] = live
    return {**long_call, "decision": "SHORT", "levels": live_short}
live_short = live["both_levels"]["SHORT"]
bot.compute_signal = fake_compute
bot.model = lambda: art
bot.guard = AsyncMock(return_value=True)
bot.hl.fresh_consensus = MagicMock(side_effect=RuntimeError("offline"))
bot.whales.call_section = lambda: ""
u = MagicMock(); msg = MagicMock(); msg.edit_text = AsyncMock(); u.effective_message.reply_text = AsyncMock(return_value=msg)
asyncio.run(bot.cmd_signal(u, MagicMock()))
sent = msg.edit_text.call_args[0][0]
with pl._db() as con:
    last = con.execute("SELECT source, decision, entry, sl, created_utc FROM trades ORDER BY id DESC LIMIT 1").fetchone()
check("/signal asks for the live price", seen.get("live") is True)
check("/signal shows it", f"BTC {f(lv['price'])} now" in sent and "Paper trade #" in sent, sent.splitlines()[1])
check("/signal's paper trade is entered at the live price, not the candle's", last[0] == "asked" and last[1] == "SHORT" and last[2] == lv["price"]
      and last[3] == lv["levels"]["SHORT"]["sl"] and datetime.fromisoformat(last[4]) == lv["time"], last[2])
got = {}
live_call = live
def chat_compute(a, live=False):
    got["live"] = live
    return live_call
chat.compute_signal = chat_compute
chat.load_model = lambda: art
out = chat.t_call()
check("the conversation's get_call asks for the live price and shows it", got.get("live") is True and f"BTC {f(lv['price'])} now" in out)
desc = next(t["description"] for t in chat.TOOLS if t["name"] == "get_call")
check("...and its description tells her which price is the one now", "live price" in desc and "hourly close" in desc)

# --- the price fetch itself ------------------------------------------------------------------
class R:
    def __init__(self, body=None, err=None): self.body, self.err = body, err
    def raise_for_status(self):
        if self.err: raise self.err
    def json(self): return self.body
hits = []
def fake_get(url, params=None, timeout=None):
    hits.append((url, timeout))
    if "api.binance.com" in url:
        return R(err=data.requests.HTTPError("451"))
    return R({"symbol": "BTCUSDT", "price": "46912.34"})
real_get, data._session.get, data._spot_base_ok = data._session.get, fake_get, None
check("last_price falls back to the second host, one quick try each", data.last_price() == 46912.34 and len(hits) == 2 and all(t and t <= 5 for _, t in hits), hits)
data._session.get = lambda *a, **k: R(err=data.requests.ConnectionError("down"))
try:
    data.last_price(); check("last_price raises when no host answers", False)
except RuntimeError:
    check("last_price raises when no host answers", True)
data._session.get = real_get

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
