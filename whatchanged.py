"""What changed since yesterday (/changes, the top of the daily briefing, a card on the dashboard).

A level that has been true for weeks ("the top 20 are short", "funding is slightly positive") is
not news. This compares now with 24 hours ago for positioning, funding, options, the top traders
and her own forecast, and ranks each change by how unusual it is against every 24-hour change in
her own hourly log. The unusual ones lead; the rest are listed as steady.

It reads the log only (market_snap, vol_forecasts, hl_positions): no network, so it is instant.
"Unusual" is relative to her log, which is short - the message says how many days it covers.
Description only: nothing here is a signal or changes the call.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

import paper_log as pl
import traders

DAY_H = 24
NEAR_H = 2                # a log row this close to "24h ago" counts as yesterday's
MIN_CHANGES = 72          # 24h changes needed in the log before a change is ranked
UNUSUAL = 0.75            # ranked above this share of logged changes = "moved more than usual"
STEADY = 0.40             # ranked below this = "steady"
ALSO_MAX = 4              # at most this many middling changes are spelled out; the rest are named as steady
LIQ_KEYS = ("liq_btc", "okx_liq", "liq_bybit", "liq_gate", "liq_htx", "liq_bitfinex")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _usd(x: float) -> str:
    a = abs(x)
    return f"${a / 1e9:.2f}B" if a >= 1e9 else f"${a / 1e6:.0f}M" if a >= 1e7 else f"${a / 1e6:.1f}M" if a >= 1e6 else f"${a / 1e3:.0f}k"


def _funding(d: dict):
    """Average funding across the exchanges that answered, as a yearly rate."""
    f = [d[k] for k in ("f_bn", "f_bybit", "f_okx", "f_hl") if d.get(k) is not None]
    return sum(f) / len(f) * 3 * 365 if f else None


# name, how to read it from a log row, how to show one value, and the sentence built from the shown values.
# A change too small to show (68% -> 68%) is treated as no change, however it ranks.
METRICS = [
    ("open interest", lambda d, px: d["oi_usd"] / px if d.get("oi_usd") and px else None, None,
     lambda x, y, a, b: f"Open interest {b / a - 1:+.1%} in BTC terms: {'more' if b > a else 'fewer'} futures contracts are open."),
    ("accounts long", lambda d, px: d.get("acc_long"), lambda v: f"{v:.0%}",
     lambda x, y, a, b: f"Binance accounts that are long: {x} → {y}."),
    ("top traders' longs", lambda d, px: d.get("top_long"), lambda v: f"{v:.0%}",
     lambda x, y, a, b: f"Binance top traders' positions long: {x} → {y}."),
    ("funding", lambda d, px: _funding(d), lambda v: f"{v:+.1%}",
     lambda x, y, a, b: f"Funding {x} → {y} a year: {'longs' if b > 0 else 'shorts'} are paying{' more' if abs(b) > abs(a) and a * b > 0 else ''}."),
    ("futures premium", lambda d, px: d.get("basis_ann"), lambda v: f"{v:+.1%}",
     lambda x, y, a, b: f"Dated-future premium {x} → {y} a year."),
    ("implied volatility", lambda d, px: d.get("dvol"), lambda v: f"{v:.1f}",
     lambda x, y, a, b: f"Implied volatility (DVOL) {x} → {y}: options are pricing {'bigger' if b > a else 'smaller'} moves."),
    ("options skew", lambda d, px: d.get("skew"), lambda v: f"{v:+.1f}",
     lambda x, y, a, b: f"Options skew {x} → {y}: protection against a fall got {'dearer' if b > a else 'cheaper'} next to bets on a rise."),
    ("puts per call", lambda d, px: d.get("pc"), lambda v: f"{v:.2f}",
     lambda x, y, a, b: f"Open puts per call {x} → {y}."),
    ("Coinbase premium", lambda d, px: d.get("prem_adj"), lambda v: f"{v:+.2%}",
     lambda x, y, a, b: f"Coinbase premium {x} → {y} ({'US buyers paying more' if b > a else 'US buying cooler'})."),
    ("Fear & Greed", lambda d, px: d.get("fng"), lambda v: f"{v:.0f}",
     lambda x, y, a, b: f"Fear & Greed {x} → {y}."),
]


def load_log() -> pd.DataFrame:
    """market_snap as one row per hour: px plus every logged number."""
    try:
        with pl._db() as con:
            rows = con.execute("SELECT t, px, data FROM market_snap ORDER BY t").fetchall()
    except Exception:
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([{"t": t, "px": px, **{k: v for k, v in json.loads(d).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}
                       for t, px, d in rows])
    df["t"] = pd.to_datetime(df["t"], format="ISO8601", utc=True)
    return df.set_index("t").sort_index()


def _then_now(s: pd.Series):
    """(value 24h before the newest reading, newest value, share of logged 24h changes that were smaller)."""
    s = s.dropna()
    if len(s) < 2:
        return None
    t = s.index[-1]
    i = s.index.get_indexer([t - pd.Timedelta(hours=DAY_H)], method="nearest")[0]
    if abs(s.index[i] - (t - pd.Timedelta(hours=DAY_H))) > pd.Timedelta(hours=NEAR_H):
        return None
    then, now = float(s.iloc[i]), float(s.iloc[-1])
    hourly = s.resample("1h").last()
    d = (hourly - hourly.shift(DAY_H)).dropna()
    rank = float((d.abs() < abs(now - then)).mean()) if len(d) >= MIN_CHANGES else None
    return then, now, rank


def build(now: datetime | None = None) -> dict:
    now = now or _now()
    log = load_log()
    out: dict = {"t": now, "px": None, "px_then": None, "days": 0.0, "items": [], "liq": None, "fresh": False}
    if log.empty:
        return out
    out["days"] = len(log) / 24   # hours actually logged, not the calendar span (she was often off before the server)
    out["fresh"] = now - log.index[-1].to_pydatetime() <= timedelta(hours=NEAR_H)
    px = _then_now(log["px"])
    if px:
        out["px_then"], out["px"] = px[0], px[1]
    items = []
    for name, get, show, say in METRICS:
        s = pd.Series({t: get(r.to_dict(), r["px"]) for t, r in log.iterrows()}, dtype="float64")
        v = _then_now(s)
        if not v:
            continue
        x, y = (show(v[0]), show(v[1])) if show else (None, None)
        moved = x != y if show else abs(v[1] / v[0] - 1) >= 0.0005
        items.append({"name": name, "text": say(x, y, v[0], v[1]), "rank": v[2]} if moved else {"name": name, "text": None, "rank": 0.0})
    # her own volatility forecast
    with pl._db() as con:
        vf = pd.read_sql_query("SELECT created_utc, range_med, regime FROM vol_forecasts ORDER BY created_utc", con)
    if len(vf):
        vf["t"] = pd.to_datetime(vf["created_utc"], format="ISO8601", utc=True)
        v = _then_now(vf.set_index("t")["range_med"])
        if v and v[0] != v[1]:
            reg = vf.set_index("t")["regime"]
            i = reg.index.get_indexer([reg.index[-1] - pd.Timedelta(hours=DAY_H)], method="nearest")[0]
            regime = f" ({reg.iloc[i]} → {reg.iloc[-1]})" if reg.iloc[i] != reg.iloc[-1] else f" (still {reg.iloc[-1]})"
            items.append({"name": "my forecast", "rank": v[2],
                          "text": f"My expected 4h range {v[0]:.1f}% → {v[1]:.1f}%{regime}."})
    # the Hyperliquid top 20
    f, _ = traders.load()
    c = traders.changes(f)
    if c and c["d24"] is not None:
        line = traders.change_line({**c, "pct": None})   # the rank is added once, with the others
        items.append({"name": "top traders", "rank": c["pct"],
                      "text": "Hyperliquid top 20: " + line[0].lower() + line[1:] + " " + traders.position_line(c)})
    out["items"] = sorted(items, key=lambda i: -(i["rank"] if i["rank"] is not None else -1))
    # liquidations: the last 24 logged hours against the 24 before
    tot = {s: sum(log[f"{k}_{s}"].fillna(0) for k in LIQ_KEYS if f"{k}_{s}" in log) for s in ("long", "short")}
    if isinstance(tot["long"], pd.Series):
        t = log.index[-1]
        day = lambda a, b, s: float(tot[s][(log.index > t - pd.Timedelta(hours=a)) & (log.index <= t - pd.Timedelta(hours=b))].sum())
        hours = int(((log.index > t - pd.Timedelta(hours=48)) & (log.index <= t - pd.Timedelta(hours=24))).sum())
        out["liq"] = {"long": day(24, 0, "long"), "short": day(24, 0, "short"),
                      "long_prev": day(48, 24, "long") if hours >= 18 else None, "short_prev": day(48, 24, "short") if hours >= 18 else None}
    return out


def rank_words(rank: float) -> str:
    return "The biggest daily change in my log" if rank >= 0.995 else f"Bigger than {rank:.0%} of the daily changes in my log"


def lines(w: dict) -> list[str]:
    """The body, without a heading: unusual changes first, then the rest, then what stayed put."""
    if not w["items"]:
        return ["I need a full day of hourly log before I can say what changed. Ask again tomorrow."]
    ranked = w["items"][0]["rank"] is not None
    out = []
    big = [i for i in w["items"] if i["text"] and i["rank"] is not None and i["rank"] >= UNUSUAL]
    mid = [i for i in w["items"] if i["text"] and (i["rank"] is None or STEADY <= i["rank"] < UNUSUAL)]
    mid, rest = mid[:ALSO_MAX], mid[ALSO_MAX:]
    steady = [i["name"] for i in rest] + [i["name"] for i in w["items"] if not i["text"] or (i["rank"] is not None and i["rank"] < STEADY)]
    if big:
        out.append("MOVED MORE THAN USUAL")
        out += [f"• {i['text']} {rank_words(i['rank'])}." for i in big]
    if mid:
        out += ([""] if out else []) + ["ALSO CHANGED" if ranked else "CHANGED"] + [f"• {i['text']}" for i in mid]
    lq = w["liq"]
    if lq:
        prev = f" (the day before: {_usd(lq['long_prev'])} / {_usd(lq['short_prev'])})" if lq["long_prev"] is not None else ""
        out += ([""] if out else []) + [f"• Liquidated in 24h on the exchanges I read: longs {_usd(lq['long'])} / shorts {_usd(lq['short'])}{prev}."]
    if steady:
        out += ([""] if out else []) + ["Little or no change: " + ", ".join(steady) + "."]
    if not big and not mid:
        out.insert(0, "Nothing moved much: every reading is close to where it was yesterday.")
    return out


def text(tz, now: datetime | None = None) -> str:
    w = build(now)
    head = f"🔁 What changed since yesterday · {w['t'].astimezone(tz):%a %d %b %H:%M %Z}"
    if w["px"] and w["px_then"]:
        head += f"\nBTC {w['px_then']:,.0f} → {w['px']:,.0f} ({w['px'] / w['px_then'] - 1:+.1%})"
    foot = (f"\n\nCompared with the {w['days']:.0f} days of hourly readings in my log, so \"unusual\" means unusual lately. "
            "Description only: none of this is a signal." if w["items"] else "")
    stale = "" if w["fresh"] or not w["items"] else "\n⚠ My newest log entry is over 2 hours old."
    return head + stale + "\n\n" + "\n".join(lines(w)) + foot
