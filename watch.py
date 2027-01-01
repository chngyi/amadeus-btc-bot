"""The watch list (/watch): six things she tracks because the mechanism behind them is real.

  1. crowded leverage    - how stretched positioning is against her own log, a ping when it gets crowded
  2. who drove the moves - the /flow read saved once an hour, so a week can be summed up
  3. scheduled releases  - what BTC did around high-impact US data, against her forecast for that window
  4. options vs her      - the range options imply next to her own forecast, both scored on what happened
  5. carry               - funding and the dated-future premium: what is paid for holding, not for guessing
  6. after a surprise    - what followed each bigger-than-forecast move

Everything here is DESCRIPTION. Nothing feeds the model, the call or a wallet (rules 3-4). Three of the six
carry an idea about what happens next; each has its hypothesis written here, a fixed rule and a fixed number
of cases at which it is judged ONCE. All constants were set on 2027-01-01, before a single outcome was
logged: do not tune them on the results.

  crowding   rule: crowded = a POSITIONING reading (Binance accounts long, or top traders' positions long) and a
             PRICE-OF-LEVERAGE reading (funding, or the dated-future premium) both in the top EXTREME of her log
             (crowded long) or both in the bottom (crowded short): many are leaning one way and paying to do it.
             The first draft was "any two of the four"; a replay of the log for how OFTEN each version fires
             (nothing about what followed) gave 8 spells in 15 days for that and 5 for this one, and showed why:
             the two Binance ratios move together, as do funding and the premium, so "any two" was often one
             fact counted twice.
             hypothesis: after leverage gets crowded, the next 24h range is bigger than usual and price moves
             against the crowded side more often than not.                        Judged at CROWD_JUDGE_N spells.
  releases   hypothesis: 4h windows holding a high-impact US release end bigger, relative to her forecast, than
             other windows (her volatility model has no calendar input).          Judged at EVENT_JUDGE_N times.
  surprises  hypothesis: after a bigger-than-forecast move the next 4h end above her (updated) band more than
             the 1-in-10 a calibrated band allows; continuing vs reversing is a coin flip. Judged at SURPRISE_JUDGE_N.

Reads the log only, except: log_flow (the hourly flow read), sync_events/resolve_events (the calendar and
5-minute bars around a release) and the funding history in text().
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import flow
import news
import paper_log as pl
import whatchanged
from config import HORIZON_H
from vol_model import RANGE_TO_SIGMA

log = logging.getLogger("watch")

# --- crowding --------------------------------------------------------------------------------------
CROWD_LOOKBACK_D = 90     # a reading is ranked against this much of her hourly log (all of it while shorter)
CROWD_MIN_ROWS = 168      # hours of log needed before anything is ranked
EXTREME = 0.10            # top or bottom share of the log that counts as an extreme
LIQ_MIN_READ = 500        # accounts the liquidation map must have read (it starts empty after a restart)
CROWD_COOLDOWN_H = 24     # a new spell on the same side is not logged or pinged sooner than this
CROWD_AFTER_H = 24        # what is measured after a spell starts
CROWD_JUDGE_N = 30
LIQ_NEAR = 0.05           # Hyperliquid liquidation prices this close to the mark are "near"
FRESH_H = 2               # a log row older than this is not "now"
# --- releases --------------------------------------------------------------------------------------
EVENT_JUDGE_N = 20
EVENT_KEEP_D = 7          # a release that never got its bars is left alone after this long
# --- surprises -------------------------------------------------------------------------------------
SURPRISE_JUDGE_N = 50
# --- flow ------------------------------------------------------------------------------------------
FLOW_DAYS = 7
FUNDING_TTL = 3600        # seconds the funding history is reused for

SCHEMA = """
CREATE TABLE IF NOT EXISTS flow_log (t TEXT PRIMARY KEY, px REAL, chg REAL, perp_imb REAL, spot_imb REAL, perp_net REAL,
    spot_net REAL, oi REAL, liq_long REAL, liq_short REAL, driver TEXT, lev TEXT, forced TEXT);
CREATE TABLE IF NOT EXISTS crowding_log (t TEXT PRIMARY KEY, side TEXT, px REAL, data TEXT);
CREATE TABLE IF NOT EXISTS event_log (t TEXT, title TEXT, forecast TEXT, previous TEXT, px REAL, range_before REAL,
    range_1h REAL, ret_1h REAL, PRIMARY KEY (t, title));
"""

# key, name, how to read it from one cleaned log row, how to show it, kind. The first four have a side (high =
# longs are the crowd): "pos" = who is positioned, "cost" = what leverage costs. Open interest is the amount of
# leverage and has no side.
SIDED = [
    ("acc_long", "Binance accounts long", lambda d, px: d.get("acc_long"), lambda v: f"{v:.0%}", "pos"),
    ("top_long", "Binance top traders' positions long", lambda d, px: d.get("top_long"), lambda v: f"{v:.0%}", "pos"),
    ("funding", "Funding", lambda d, px: whatchanged._funding(d), lambda v: f"{v:+.1%} a year", "cost"),
    ("basis", "Dated-future premium", lambda d, px: d.get("basis_ann"), lambda v: f"{v:+.1%} a year", "cost"),
]
AMOUNT = ("oi", "Open interest", lambda d, px: d["oi_usd"] / px if d.get("oi_usd") and px else None, lambda v: f"{v:,.0f} BTC", None)
GET = {k: get for k, _, get, _, _ in SIDED}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _db():
    con = pl._db()
    con.executescript(SCHEMA)
    return con


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _usd(x: float) -> str:
    a = abs(x)
    return "$0" if a < 500 else f"${a / 1e9:.2f}B" if a >= 1e9 else f"${a / 1e6:.0f}M" if a >= 1e6 else f"${a / 1e3:.0f}k"


def _s(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _of(k: int, n: int) -> str:
    return f"{k} of {n}"


def _forecasts() -> pd.DataFrame:
    """vol_forecasts indexed by the hourly close each was made at."""
    with pl._db() as con:
        vf = pd.read_sql_query("SELECT created_utc, price, range_med, range_hi, actual FROM vol_forecasts ORDER BY created_utc", con)
    if vf.empty:
        return vf
    vf.index = pd.to_datetime(vf.pop("created_utc"), format="ISO8601", utc=True)
    return vf[~vf.index.duplicated()]


def _rows(log_: pd.DataFrame) -> list[tuple]:
    """(time, price, {logged numbers that are present}) per log row."""
    return [(t, r["px"], {k: v for k, v in r.items() if pd.notna(v)}) for t, r in log_.iterrows()]


def _rank(s: pd.Series, newest: pd.Timestamp):
    """(newest value, share of earlier readings below it, share above it), or None if the newest row has none."""
    s = s.dropna()
    if len(s) < 2 or s.index[-1] != newest:
        return None
    v, prior = float(s.iloc[-1]), s.iloc[:-1]
    return v, float((prior < v).mean()), float((prior > v).mean())


# --------------------------------------------------------------------------------------------------
# 1. Crowded leverage
# --------------------------------------------------------------------------------------------------

def liq_near(now: datetime) -> dict | None:
    """$ of BTC positions on Hyperliquid's biggest accounts that would be liquidated within LIQ_NEAR of the mark
    (real liquidation prices, from the newest hourly liquidation-map row). None if there is no fresh row."""
    try:
        with pl._db() as con:
            r = con.execute("SELECT t, mark, bands, n_read FROM hl_liqmap ORDER BY t DESC LIMIT 1").fetchone()
    except Exception:
        return None
    if not r or now - datetime.fromisoformat(r[0]) > timedelta(hours=FRESH_H) or not r[1] or (r[3] or 0) < LIQ_MIN_READ:
        return None
    mark, bands = r[1], json.loads(r[2])
    return {"n": r[3], "long": sum(u for b, u in bands.get("long", []) if mark * (1 - LIQ_NEAR) <= b <= mark),
            "short": sum(u for b, u in bands.get("short", []) if mark <= b <= mark * (1 + LIQ_NEAR))}


def crowding(now: datetime | None = None, log_: pd.DataFrame | None = None) -> dict:
    """How stretched positioning is right now against her own log. side: 'long', 'short' or None."""
    now = now or _now()
    log_ = whatchanged.load_log() if log_ is None else log_
    out: dict = {"t": now, "px": None, "days": 0.0, "fresh": False, "ready": False, "items": [], "side": None,
                 "mixed": False, "n": {"high": 0, "low": 0}}
    if log_.empty:
        return out
    log_ = log_[log_.index > log_.index[-1] - pd.Timedelta(days=CROWD_LOOKBACK_D)]
    newest = log_.index[-1]
    out.update(px=float(log_["px"].iloc[-1]), days=len(log_) / 24, fresh=now - newest.to_pydatetime() <= timedelta(hours=FRESH_H),
               ready=len(log_) >= CROWD_MIN_ROWS)
    rows = _rows(log_)
    for key, name, get, show, kind in SIDED + [AMOUNT]:
        v = _rank(pd.Series({t: get(d, px) for t, px, d in rows}, dtype="float64"), newest)
        if not v:
            continue
        ext = None
        if out["ready"]:
            ext = "high" if v[1] >= 1 - EXTREME else "low" if v[2] >= 1 - EXTREME else None
        out["items"].append({"key": key, "name": name, "value": v[0], "shown": show(v[0]), "below": v[1], "ext": ext,
                             "sided": kind is not None, "kind": kind})
    for i in out["items"]:
        if i["sided"] and i["ext"]:
            out["n"][i["ext"]] += 1
    both = lambda ext: all(any(i["kind"] == k and i["ext"] == ext for i in out["items"]) for k in ("pos", "cost"))
    hi, lo = both("high"), both("low")
    if out["ready"] and out["fresh"]:
        out["mixed"] = hi and lo
        out["side"] = None if hi == lo else "long" if hi else "short"
    return out


def crowd_check(now: datetime | None = None) -> dict | None:
    """Hourly. Returns the reading when a NEW crowded spell has just started (and logs it), else None.
    A spell that simply continues, or one that flickers back inside CROWD_COOLDOWN_H, is not new."""
    now = now or _now()
    c = crowding(now)
    if not (c["ready"] and c["fresh"]):
        return None      # no fresh reading: leave the remembered state alone
    prev = pl.get_kv("crowd_state") or ""
    side = c["side"] or ""
    pl.set_kv("crowd_state", side)
    if not side or side == prev:
        return None
    try:
        last = json.loads(pl.get_kv("crowd_last") or "{}")
    except ValueError:
        last = {}
    if last.get("side") == side and now - datetime.fromisoformat(last["t"]) < timedelta(hours=CROWD_COOLDOWN_H):
        return None
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO crowding_log VALUES (?,?,?,?)",
                    (now.isoformat(), side, c["px"], json.dumps({i["key"]: [round(i["value"], 6), round(i["below"], 3), i["ext"]]
                                                                  for i in c["items"]})))
    pl.set_kv("crowd_last", json.dumps({"side": side, "t": now.isoformat()}))
    return c


def crowd_record(log_: pd.DataFrame | None = None, now: datetime | None = None) -> dict:
    """What followed each logged spell: the next 24h's range (from hourly prices) and whether price went against the crowd."""
    now = now or _now()
    with _db() as con:
        spells = con.execute("SELECT t, side, px FROM crowding_log ORDER BY t").fetchall()
    out = {"n": len(spells), "done": 0, "against": 0, "range": None, "usual": None, "last": spells[-1] if spells else None}
    log_ = whatchanged.load_log() if log_ is None else log_
    if not spells or log_.empty:
        return out
    hp = log_["px"].resample("1h").last()
    fwd = lambda f: getattr(hp[::-1].rolling(CROWD_AFTER_H, min_periods=CROWD_AFTER_H - 4), f)()[::-1].shift(-1)
    rng = np.log(fwd("max") / fwd("min")) * 100        # range of the 24 hourly prices after each hour
    ranges = []
    for t, side, px in spells:
        h = _ts(t).floor("h")
        end = h + pd.Timedelta(hours=CROWD_AFTER_H)
        if end not in hp.index or pd.isna(hp.get(end)) or pd.isna(rng.get(h)) or _ts(now) < end:
            continue
        out["done"] += 1
        ranges.append(float(rng[h]))
        ret = float(hp[end]) / px - 1
        out["against"] += int(ret < 0 if side == "long" else ret > 0)
    if ranges:
        out["range"] = float(np.median(ranges))
        out["usual"] = float(rng.dropna().median())
    return out


def _crowd_head(c: dict) -> str:
    if not c["items"]:
        return "no readings logged yet"
    if not c["ready"]:
        return f"too little log to rank yet ({c['days']:.0f} of {CROWD_MIN_ROWS // 24} days)"
    if not c["fresh"]:
        return "no fresh reading (my last market log row is over 2h old)"
    n = max(c["n"].values())
    if c["side"]:
        return f"CROWDED {'LONG' if c['side'] == 'long' else 'SHORT'} ({c['n']['high' if c['side'] == 'long' else 'low']} of {len(SIDED)} readings at the same extreme)"
    if c["mixed"]:
        return "mixed (readings at opposite extremes)"
    return f"not crowded ({n} of {len(SIDED)} readings at an extreme" + (", but of the same kind)" if n >= 2 else ")")


def _item_line(i: dict) -> str:
    mark = "" if not i["ext"] else f" ⚠ {'top' if i['ext'] == 'high' else 'bottom'} {EXTREME:.0%}"
    return f"• {i['name']} {i['shown']} · higher than {i['below']:.0%} of my log{mark}"


def crowd_lines(c: dict, rec: dict, now: datetime) -> list[str]:
    lines = ["1) CROWDED LEVERAGE → " + _crowd_head(c)] + [_item_line(i) for i in c["items"]]
    if any(not i["sided"] for i in c["items"]):
        lines[-1] += " (the amount of leverage: it has no side)"
    near = liq_near(now)
    if near:
        lines.append(f"• Hyperliquid's biggest accounts ({near['n']} read): {_usd(near['long'])} of longs would be liquidated within {LIQ_NEAR:.0%} below "
                     f"price, {_usd(near['short'])} of shorts within {LIQ_NEAR:.0%} above.")
    lines.append(f"Crowded = a positioning reading (the first two) AND a price-of-leverage reading (funding or the premium) both in "
                 f"their top {EXTREME:.0%} (crowded long) or both in their bottom {EXTREME:.0%} (crowded short), against the last "
                 f"{c['days']:.0f} days of my log: many leaning one way and paying to do it. Crowded positions can be forced out, "
                 "which makes moves bigger; it doesn't say when, or which way first.")
    if rec["done"]:
        lines.append(f"Record: {rec['n']} spells logged, {rec['done']} with {CROWD_AFTER_H}h passed. Next-{CROWD_AFTER_H}h range: median "
                     f"{rec['range']:.1f}% (any {CROWD_AFTER_H}h in my log: {rec['usual']:.1f}%). Price went against the crowd in "
                     f"{_of(rec['against'], rec['done'])}. " + _judge(rec["done"], CROWD_JUDGE_N))
    else:
        lines.append(f"Record: {_s(rec['n'], 'spell')} logged so far. Judged once, at {CROWD_JUDGE_N}: was the "
                     f"next {CROWD_AFTER_H}h bigger than usual, and did price go against the crowd?")
    return lines


def _judge(n: int, need: int) -> str:
    return f"Too few to judge ({n} of the {need} I decide at)." if n < need else f"That is the {need} I said I would judge at: time for the verdict."


def crowd_ping_text(c: dict, name: str) -> str:
    side = c["side"]
    ext = "high" if side == "long" else "low"
    hot = [i for i in c["items"] if i["sided"] and i["ext"] == ext]
    lines = [f"🧨 {name}: leverage looks crowded on the {side.upper()} side."]
    lines += [f"• {i['name']} {i['shown']} (higher than {i['below']:.0%} of my log)" for i in hot]
    oi = next((i for i in c["items"] if not i["sided"]), None)
    if oi:
        lines.append(f"• Open interest {oi['shown']} (higher than {oi['below']:.0%}): the amount of leverage in play.")
    lines += ["", f"Who is positioned and what leverage costs are both in their {'top' if side == 'long' else 'bottom'} {EXTREME:.0%}, "
                  f"against the last {c['days']:.0f} days of my log: many are leaning {side} and paying to do it. A crowd on one side can be forced out "
                  f"({'longs sell' if side == 'long' else 'shorts buy back'} to close), which makes moves bigger. It doesn't say when, "
                  "and it is not a direction call: crowding can last for weeks.",
              f"Logged. I check what the next {CROWD_AFTER_H}h did and judge the idea once, at {CROWD_JUDGE_N} spells. /watch shows the rest."]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# 2. Who drove the moves
# --------------------------------------------------------------------------------------------------

def log_flow(now: datetime | None = None) -> dict:
    """Hourly: save the /flow read for the last 60 minutes. Raises when there is no full hour of bars."""
    s = flow.collect(now)
    w = s["w"].get(flow.MAIN)
    if not w:
        raise RuntimeError("no full hour of 1-minute bars")
    c = flow.codes(w, s["liqs"])
    l = s["liqs"] if s["liqs"] and s["liqs"].get("venues") else None
    row = (s["t"].replace(minute=0, second=0, microsecond=0).isoformat(), w["px"], w["chg"], w["perp"]["imb"], w["spot"]["imb"],
           w["perp"]["net"], w["spot"]["net"], w["oi"], l["total"]["long"] if l else None, l["total"]["short"] if l else None,
           c["driver"], c["lev"], c["forced"])
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO flow_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
    return c


def flow_week(now: datetime | None = None, days: int = FLOW_DAYS) -> dict:
    now = now or _now()
    with _db() as con:
        df = pd.read_sql_query("SELECT t, chg, driver, lev, forced FROM flow_log WHERE t >= ? ORDER BY t", con,
                               params=((now - timedelta(days=days)).isoformat(),))
        first = con.execute("SELECT MIN(t) FROM flow_log").fetchone()[0]
    big = df[df["chg"].abs() >= flow.BIG_MOVE[flow.MAIN]]
    fam = big["driver"].str.split("-").str[0].value_counts().to_dict() if len(big) else {}
    return {"hours": len(df), "big": len(big), "first": first, "driver": fam,
            "lev": big["lev"].value_counts().to_dict() if len(big) else {},
            "forced": int(big["forced"].isin(["cascade", "squeeze"]).sum()) if len(big) else 0,
            "up": int((big["chg"] > 0).sum()) if len(big) else 0}


def flow_lines(f: dict, tz) -> list[str]:
    head = f"2) WHO DROVE THE MOVES · last {FLOW_DAYS} days"
    if not f["hours"]:
        return [head, "• My hourly flow log has no rows yet: it saves the /flow read once an hour from now on."]
    big_pct = flow.BIG_MOVE[flow.MAIN]
    lines = [head, f"• {_s(f['hours'], 'hour')} logged" + (f" (since {_ts(f['first']).tz_convert(tz):%d %b})" if f["hours"] < FLOW_DAYS * 24 - 6 else "")
             + f"; {f['big']} had a move of {big_pct:.1%} or more ({f['up']} up, {f['big'] - f['up']} down)."]
    if f["big"]:
        d, l = f["driver"], f["lev"]
        lines.append(f"• In those {f['big']}: futures-led {d.get('futures', 0)}, spot-led {d.get('spot', 0)}, both together "
                     f"{d.get('both', 0)}, pulling opposite ways {d.get('opposed', 0)}, neither pressing {d.get('balanced', 0)}.")
        lines.append(f"• Leverage in those hours: positions opened in {l.get('opened', 0)}, closed in {l.get('closed', 0)}, about "
                     f"normal in {l.get('normal', 0)}. {f['forced']} had the marks of a liquidation cascade or squeeze.")
    lines.append("Futures-led moves run on leverage, which can be forced to unwind; spot-led moves have coins changing hands. "
                 "A description of what happened, not a forecast.")
    return lines


# --------------------------------------------------------------------------------------------------
# 3. Scheduled US releases
# --------------------------------------------------------------------------------------------------

def sync_events(now: datetime | None = None) -> int:
    """Copy this week's high-impact US releases from the calendar into event_log (the calendar keeps no history)."""
    now = now or _now()
    evs = news.events_between(now - timedelta(days=8), now + timedelta(days=8))
    with _db() as con:
        before = con.total_changes
        con.executemany("INSERT OR IGNORE INTO event_log (t, title, forecast, previous) VALUES (?,?,?,?)",
                        [(e["time"].isoformat(), e["title"], str(e.get("forecast") or ""), str(e.get("previous") or "")) for e in evs])
        return con.total_changes - before


def resolve_events(fetch_5m, now: datetime | None = None) -> int:
    """Fill in the hour before and the hour after each release that is an hour old (same range definition as the
    forecasts: log(highest high / lowest low), in %). One download for all that are due."""
    now = now or _now()
    with _db() as con:
        due = [datetime.fromisoformat(r[0]) for r in con.execute("SELECT DISTINCT t FROM event_log WHERE range_1h IS NULL ORDER BY t")]
    due = [t for t in due if t + timedelta(hours=1) <= now and now - t < timedelta(days=EVENT_KEEP_D)]
    if not due:
        return 0
    bars = fetch_5m(due[0] - timedelta(minutes=65))
    done = 0
    for t in due:
        ts = pd.Timestamp(t)
        pre = bars[(bars.index > ts - pd.Timedelta(hours=1)) & (bars.index <= ts)]
        post = bars[(bars.index > ts) & (bars.index <= ts + pd.Timedelta(hours=1))]
        if len(pre) < 10 or len(post) < 10 or bars.index[-1] < ts + pd.Timedelta(hours=1):
            continue
        rng = lambda w: float(np.log(w["high"].max() / w["low"].min()) * 100)
        px = float(pre["close"].iloc[-1])
        with _db() as con:
            con.execute("UPDATE event_log SET px=?, range_before=?, range_1h=?, ret_1h=? WHERE t=?",
                        (px, rng(pre), rng(post), float(post["close"].iloc[-1] / px - 1), t.isoformat()))
        done += 1
    return done


def events(now: datetime | None = None) -> dict:
    """Upcoming release times, and how the 4h forecast window that held each past one turned out.
    The window is the forecast made at the last hourly close at or before the release (it can't know the result)."""
    now = now or _now()
    with _db() as con:
        df = pd.read_sql_query("SELECT * FROM event_log ORDER BY t", con)
    out = {"next": [], "n": 0, "scored": 0, "ratio": None, "above": 0, "other_ratio": None, "other_above": None,
           "hour": None, "hour_n": 0}
    if df.empty:
        return out
    df["ts"] = pd.to_datetime(df["t"], format="ISO8601", utc=True)
    times = df.groupby("ts").agg(titles=("title", lambda s: ", ".join(s)), range_before=("range_before", "first"),
                                 range_1h=("range_1h", "first"))
    out["next"] = [(t.to_pydatetime(), r["titles"]) for t, r in times[times.index > _ts(now)].head(3).iterrows()]
    past = times[times.index <= _ts(now)]
    out["n"] = len(past)
    hr = past.dropna(subset=["range_1h", "range_before"])
    hr = hr[hr["range_before"] > 0]
    if len(hr):
        out["hour"], out["hour_n"] = float((hr["range_1h"] / hr["range_before"]).median()), len(hr)
    vf = _forecasts()
    if vf.empty or past.empty:
        return out
    vf = vf.dropna(subset=["actual", "range_med", "range_hi"])
    vf = vf[vf.index >= past.index[0].floor("h")]           # before the first logged release nobody knows which windows held one
    held = pd.Series(False, index=vf.index)                  # windows with a release anywhere inside them
    for t in past.index:
        held |= (vf.index > t - pd.Timedelta(hours=HORIZON_H)) & (vf.index <= t)
    win = vf[vf.index.isin(past.index.floor("h"))]
    other = vf[~held]
    if len(win):
        out.update(scored=len(win), ratio=float((win["actual"] / win["range_med"]).median()),
                   above=int((win["actual"] > win["range_hi"]).sum()))
    if len(other):
        out.update(other_ratio=float((other["actual"] / other["range_med"]).median()),
                   other_above=float((other["actual"] > other["range_hi"]).mean()))
    return out


def _in(td: timedelta) -> str:
    m = max(0, int(td.total_seconds() // 60))
    return f"{m // 1440}d {m % 1440 // 60}h" if m >= 1440 else f"{m // 60}h{m % 60:02d}"


def event_lines(e: dict, tz, now: datetime) -> list[str]:
    lines = ["3) SCHEDULED US RELEASES (high-impact)"]
    if e["next"]:
        lines += [f"• {'Next' if i == 0 else 'Then'}: {t.astimezone(tz):%a %d %b %H:%M} {titles[:90]} (in {_in(t - now)})"
                  for i, (t, titles) in enumerate(e["next"])]
    else:
        lines.append("• Nothing more on this week's calendar (it only covers the current week).")
    if e["scored"]:
        rec = (f"• Record: {_s(e['n'], 'release time')} logged, {e['scored']} scored. The 4h window holding one ended at a median "
               f"{e['ratio']:.1f}x my forecast and above my band in {_of(e['above'], e['scored'])}")
        if e["other_ratio"] is not None:
            rec += f" (windows with no release: {e['other_ratio']:.1f}x, above the band {e['other_above']:.0%})"
        lines.append(rec + ".")
    else:
        lines.append(f"• Record: {_s(e['n'], 'release time')} logged, none scored yet.")
    if e["hour"] is not None:
        lines.append(f"• The hour after a release ran a median {e['hour']:.1f}x the hour before it ({e['hour_n']} timed).")
    lines.append("My volatility model has no calendar in it, so this checks whether I undershoot release windows. "
                 + (_judge(e["scored"], EVENT_JUDGE_N) if e["scored"] else f"Judged once, at {EVENT_JUDGE_N} release times."))
    return lines


# --------------------------------------------------------------------------------------------------
# 4. Options vs her forecast
# --------------------------------------------------------------------------------------------------

def options_gap(log_: pd.DataFrame | None = None) -> dict | None:
    """Implied 4h range (DVOL turned into 4h, as /market does) next to her forecast made at the same hour, and both
    against what happened. The DVOL row is logged three minutes after her forecast: a small head start for options."""
    log_ = whatchanged.load_log() if log_ is None else log_
    vf = _forecasts()
    if log_.empty or vf.empty or "dvol" not in log_:
        return None
    df = vf.join((log_["dvol"] / math.sqrt(365 * 6) * RANGE_TO_SIGMA).rename("implied"), how="inner").dropna(subset=["implied", "range_med"])
    if df.empty:
        return None
    gap = df["implied"] / df["range_med"]
    out = {"t": df.index[-1].to_pydatetime(), "implied": float(df["implied"].iloc[-1]), "mine": float(df["range_med"].iloc[-1]),
           "gap": float(gap.iloc[-1]), "below": float((gap.iloc[:-1] < gap.iloc[-1]).mean()) if len(gap) >= CROWD_MIN_ROWS else None,
           "n": 0}
    sc = df.dropna(subset=["actual"])
    if len(sc):
        mine, opt = (sc["range_med"] - sc["actual"]).abs(), (sc["implied"] - sc["actual"]).abs()
        out.update(n=len(sc), mine_err=float(mine.median()), opt_err=float(opt.median()), closer=float((mine < opt).mean()),
                   opt_over=float((sc["implied"] > sc["actual"]).mean()), mine_over=float((sc["range_med"] > sc["actual"]).mean()))
    return out


def options_lines(o: dict | None, now: datetime) -> list[str]:
    lines = ["4) OPTIONS vs MY FORECAST (the size of the move, never its direction)"]
    if not o:
        return lines + ["• No hour with both an options reading and a forecast of mine yet."]
    if now - o["t"] <= timedelta(hours=FRESH_H):
        rank = "" if o["below"] is None else f", a wider gap than {o['below']:.0%} of my log"
        lines.append(f"• Now: options imply about a {o['implied']:.1f}% range per 4h, I expect {o['mine']:.1f}%: "
                     f"options are at {o['gap']:.1f}x mine{rank}.")
    if o["n"]:
        lines.append(f"• Scored on {o['n']} forecasts: my typical miss was {o['mine_err']:.2f} points, the options figure's "
                     f"{o['opt_err']:.2f}; mine was the closer one {o['closer']:.0%} of the time. Options priced more than then "
                     f"happened {o['opt_over']:.0%} of the time (mine: {o['mine_over']:.0%}).")
    lines.append("Rough by nature: DVOL is a 30-day figure turned into a 4h one. Options normally price in extra; that "
                 "margin is what their sellers are paid for.")
    return lines


# --------------------------------------------------------------------------------------------------
# 5. Carry
# --------------------------------------------------------------------------------------------------

_funding_cache: dict = {"t": 0.0, "v": None}


def funding_paid(fetch_funding, now: datetime) -> dict | None:
    """What Binance BTC perp longs actually paid over the last 7 and 30 days (sum of the settled rates)."""
    if time.time() - _funding_cache["t"] < FUNDING_TTL and _funding_cache["v"] is not None:
        return _funding_cache["v"]
    s = fetch_funding(now - timedelta(days=30))
    s = s[s.index <= pd.Timestamp(now)]
    if not len(s):
        return None
    w = s[s.index > pd.Timestamp(now - timedelta(days=7))]
    days30 = max(1.0, (s.index[-1] - s.index[0]).total_seconds() / 86400 + 1 / 3)
    v = {"d7": float(w.sum()), "d30": float(s.sum()), "days30": days30}
    _funding_cache.update(t=time.time(), v=v)
    return v


def carry(log_: pd.DataFrame | None = None) -> dict | None:
    log_ = whatchanged.load_log() if log_ is None else log_
    if log_.empty:
        return None
    log_ = log_[log_.index > log_.index[-1] - pd.Timedelta(days=CROWD_LOOKBACK_D)]
    rows, newest = _rows(log_), log_.index[-1]
    out = {"t": newest.to_pydatetime(), "venues": sum(1 for k in ("f_bn", "f_bybit", "f_okx", "f_hl") if k in rows[-1][2])}
    for key, get in (("funding", GET["funding"]), ("basis", GET["basis"])):
        v = _rank(pd.Series({t: get(d, px) for t, px, d in rows}, dtype="float64"), newest)
        out[key] = None if not v else {"v": v[0], "below": v[1] if len(rows) >= CROWD_MIN_ROWS else None}
    return out


def carry_lines(c: dict | None, paid: dict | None, now: datetime) -> list[str]:
    lines = ["5) CARRY (what holding spot and shorting the future earns, with no bet on direction)"]
    rank = lambda x: "" if x["below"] is None else f" (higher than {x['below']:.0%} of my log)"
    if c and c["funding"] and now - c["t"] <= timedelta(hours=FRESH_H):
        f = c["funding"]
        lines.append(f"• Funding now {f['v']:+.1%} a year across {_s(c['venues'], 'exchange')}{rank(f)}: "
                     f"{'longs pay shorts' if f['v'] > 0 else 'shorts pay longs'}.")
    if paid:
        lines.append(f"• On Binance longs actually paid {paid['d7']:+.2%} over the last 7 days ({paid['d7'] * 365 / 7:+.1%} a year) "
                     f"and {paid['d30']:+.2%} over the last {paid['days30']:.0f} ({paid['d30'] * 365 / paid['days30']:+.1%} a year).")
    if c and c["basis"] and now - c["t"] <= timedelta(hours=FRESH_H):
        lines.append(f"• Dated-future premium {c['basis']['v']:+.1%} a year{rank(c['basis'])}.")
    if len(lines) == 1:
        lines.append("• No fresh reading.")
    lines.append("Not free money: funding changes sign, the exchange holding the position can fail, and fees eat small rates.")
    return lines


# --------------------------------------------------------------------------------------------------
# 6. After a bigger-than-forecast move
# --------------------------------------------------------------------------------------------------

def after_surprise(now: datetime | None = None) -> dict:
    """For each logged surprise: the forecast made at the next hourly close (did the 4h after it end above her band
    again?) and whether price kept going the way it had moved, 4h and 24h after that close. Log only."""
    now = now or _now()
    try:
        with pl._db() as con:
            rows = con.execute("SELECT t, price_then, price_now FROM surprises ORDER BY t").fetchall()
    except Exception:
        rows = []
    out = {"n": len(rows), "n4": 0, "ratio": None, "above": 0, "cont4": 0, "n24": 0, "cont24": 0}
    vf = _forecasts()
    if not rows or vf.empty:
        return out
    ratios = []
    for t, then, px_now in rows:
        if px_now == then:
            continue
        up = px_now > then
        h = _ts(t).ceil("h")
        f = vf.loc[h] if h in vf.index else None
        p4 = vf["price"].get(h + pd.Timedelta(hours=HORIZON_H))
        if f is not None and pd.notna(f["actual"]) and pd.notna(p4):
            out["n4"] += 1
            ratios.append(f["actual"] / f["range_med"])
            out["above"] += int(f["actual"] > f["range_hi"])
            out["cont4"] += int((p4 > f["price"]) == up)
            p24 = vf["price"].get(h + pd.Timedelta(hours=24))
            if pd.notna(p24):
                out["n24"] += 1
                out["cont24"] += int((p24 > f["price"]) == up)
    if ratios:
        out["ratio"] = float(np.median(ratios))
    return out


def surprise_lines(s: dict) -> list[str]:
    lines = ["6) AFTER A BIGGER-THAN-FORECAST MOVE"]
    if not s["n4"]:
        return lines + [f"• {s['n']} logged, none with a scored forecast after it yet. Judged once, at {SURPRISE_JUDGE_N}."]
    lines.append(f"• {s['n']} logged, {s['n4']} scored. In the 4h after the next hourly close the range ran a median "
                 f"{s['ratio']:.1f}x my new forecast and ended above my band in {_of(s['above'], s['n4'])} (1 in 10 expected).")
    lines.append(f"• Price kept going the same way in {_of(s['cont4'], s['n4'])} after 4h"
                 + (f" and {_of(s['cont24'], s['n24'])} after 24h" if s["n24"] else "") + ".")
    lines.append(_judge(s["n4"], SURPRISE_JUDGE_N))
    return lines


# --------------------------------------------------------------------------------------------------
# The message
# --------------------------------------------------------------------------------------------------

def _part(fn, name: str) -> list[str]:
    try:
        return fn()
    except Exception as e:
        log.exception("watch list: %s failed", name)
        return [f"{name}: couldn't read it ({type(e).__name__}: {e})"[:200]]


def text(tz, now: datetime | None = None, fetch_funding=None) -> str:
    """All six. fetch_funding(start) -> Series of settled rates; None = data.funding_since; False = skip the download."""
    now = now or _now()
    log_ = whatchanged.load_log()
    if fetch_funding is None:
        from data import funding_since as fetch_funding

    def paid():
        if fetch_funding is False:
            return None
        try:
            return funding_paid(fetch_funding, now)
        except Exception as e:
            log.warning("funding history: %s", e)
            return None
    px = f" · BTC {log_['px'].iloc[-1]:,.0f}" if not log_.empty else ""
    parts = [
        [f"👁 Watch list · {now.astimezone(tz):%a %d %b %H:%M %Z}{px}",
         "Six things I track because the mechanism behind them is real. All description: none has been tested as a "
         "signal, none changes my call, and direction stays a coin flip."],
        _part(lambda: crowd_lines(crowding(now, log_), crowd_record(log_, now), now), "1) CROWDED LEVERAGE"),
        _part(lambda: flow_lines(flow_week(now), tz), "2) WHO DROVE THE MOVES"),
        _part(lambda: event_lines(events(now), tz, now), "3) SCHEDULED US RELEASES"),
        _part(lambda: options_lines(options_gap(log_), now), "4) OPTIONS vs MY FORECAST"),
        _part(lambda: carry_lines(carry(log_), paid(), now), "5) CARRY"),
        _part(lambda: surprise_lines(after_surprise(now)), "6) AFTER A BIGGER-THAN-FORECAST MOVE"),
    ]
    return "\n\n".join("\n".join(p) for p in parts)


def section(now: datetime | None = None, fetch_funding=None) -> dict:
    """The watch list as plain numbers for the dashboard. The page is PUBLIC: market readings only, nothing
    about the host, the chat or a key. A part that fails is None and the rest still show."""
    now = now or _now()
    log_ = whatchanged.load_log()
    if fetch_funding is None:
        from data import funding_since as fetch_funding

    def safe(name, fn):
        try:
            return fn()
        except Exception as e:
            log.warning("watch list section %s: %s: %s", name, type(e).__name__, e)
            return None

    def crowd():
        c = crowding(now, log_)
        rec = crowd_record(log_, now)
        rec.pop("last", None)
        return {**{k: c[k] for k in ("side", "mixed", "ready", "fresh", "days", "n")},
                "items": [{k: i[k] for k in ("key", "name", "shown", "below", "ext", "sided")} for i in c["items"]],
                "near": liq_near(now), "record": rec, "extreme": EXTREME, "judge": CROWD_JUDGE_N, "after_h": CROWD_AFTER_H}

    def releases():
        e = events(now)
        return {**e, "next": [{"t": t, "titles": titles} for t, titles in e["next"]], "judge": EVENT_JUDGE_N}

    def options():
        o = options_gap(log_)
        return None if not o else {**o, "fresh": now - o["t"] <= timedelta(hours=FRESH_H)}

    def carried():
        c = carry(log_)
        if not c:
            return None
        paid = None if fetch_funding is False else safe("funding history", lambda: funding_paid(fetch_funding, now))
        return {**c, "paid": paid, "fresh": now - c["t"] <= timedelta(hours=FRESH_H)}
    return {"crowd": safe("crowding", crowd),
            "flow": safe("flow", lambda: {**flow_week(now), "big_move": flow.BIG_MOVE[flow.MAIN], "days": FLOW_DAYS}),
            "events": safe("releases", releases), "options": safe("options", options), "carry": safe("carry", carried),
            "surprise": safe("surprises", lambda: {**after_surprise(now), "judge": SURPRISE_JUDGE_N})}


def short(tz, now: datetime | None = None) -> str:
    """Four lines for the foot of the daily briefing. Log only, no network."""
    now = now or _now()
    log_ = whatchanged.load_log()
    lines = ["👁 Watch list (/watch has all six)"]

    def crowd():
        c = crowding(now, log_)
        if not c["items"] or not (c["ready"] and c["fresh"]):
            return []
        hot = [f"{i['name']} {i['shown']}" for i in c["items"] if i["sided"] and i["ext"]]
        return ["• Leverage: " + _crowd_head(c) + (": " + ", ".join(hot) if hot else "") + "."]

    def release():
        e = events(now)
        return [f"• Next US release: {e['next'][0][0].astimezone(tz):%a %H:%M} {e['next'][0][1][:70]} (in {_in(e['next'][0][0] - now)})."] if e["next"] else []

    def opts():
        o = options_gap(log_)
        return [f"• Options imply {o['gap']:.1f}x my 4h range ({o['implied']:.1f}% vs {o['mine']:.1f}%)."] if o and now - o["t"] <= timedelta(hours=FRESH_H) else []

    def carried():
        c = carry(log_)
        if not c or now - c["t"] > timedelta(hours=FRESH_H):
            return []
        bits = ([f"funding {c['funding']['v']:+.1%} a year"] if c["funding"] else []) + ([f"future premium {c['basis']['v']:+.1%}"] if c["basis"] else [])
        return ["• Carry: " + ", ".join(bits) + "."] if bits else []
    for fn in (crowd, release, opts, carried):
        try:
            lines += fn()
        except Exception as e:
            log.warning("watch list (short): %s", e)
    return "\n".join(lines) if len(lines) > 1 else ""
