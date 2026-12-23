"""Top-trader tracker and scorecard: what the Hyperliquid top 20 hold in BTC over time, and an
honest reading of "how often are they right?".

Built from `hl_positions`, the hourly log of each tracked trader's BTC position. Everything is
counted in BTC, not dollars: a short shrinks in dollars when price falls even if nobody closes
anything, which makes "they covered $100M" easy to say and easy to get wrong.

Why a scorecard: on 2026-12-23 the top 20 had been short for all 519 logged hours while BTC fell
41%. "Right 62% of the time over the next day" was therefore exactly what always-short scored -
one bet counted hundreds of times. And the list is chosen by 30-day profit, so in a falling
market it is the shorts by construction. So every hit rate here is shown next to the always-short
and always-long baselines, with the number of times they actually changed side.

Description only: nothing here feeds the call or a wallet, and nothing is tuned on it.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import paper_log as pl
from hyperliquid import CONSENSUS_SHARE, MIN_POS_USD

MIN_HOLDERS = 3           # a majority needs at least this many traders holding BTC (as in hl.consensus)
HORIZONS_H = (24, 72)     # "were they right over the next day / three days"
CHANGE_H = 24             # the change that gets a percentile
MIN_CHANGES = 48          # 24h changes needed in the log before a percentile is quoted
NEAR_H = 2                # a reading this close to the wanted hour counts as that hour
CHART_DAYS = 45           # history sent to the dashboard


def _now() -> datetime:
    return datetime.now(timezone.utc)


def frame(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: hl_positions (t, addr, acct, btc_usd, entry, upnl). One line per logged hour:
    mark (the price, worked out from each position's entry and unrealised profit), how many are
    long / short, their long, short and net position in BTC, avg_x (average position as a multiple
    of each trader's own account, flat = 0 - what the mirror wallet holds) and side (+1 / -1 when
    60%+ of 3+ holders agree, else 0)."""
    if rows.empty:
        return pd.DataFrame()
    r = rows.copy()
    r["t"] = pd.to_datetime(r["t"], format="ISO8601", utc=True).dt.floor("h")
    r = r.drop_duplicates(["t", "addr"], keep="last")
    held = r[(r["btc_usd"].abs() >= MIN_POS_USD) & r["entry"].notna() & r["upnl"].notna()]
    # unrealised profit = size x (mark - entry) and size = $position / mark, so mark = entry / (1 - upnl / $position)
    mark = (held["entry"] / (1 - held["upnl"] / held["btc_usd"])).groupby(held["t"]).median()
    g = r.groupby("t")
    out = pd.DataFrame({
        "n": g.size(),
        "n_long": g["btc_usd"].apply(lambda v: int((v >= MIN_POS_USD).sum())),
        "n_short": g["btc_usd"].apply(lambda v: int((v <= -MIN_POS_USD).sum())),
        "long_usd": g["btc_usd"].apply(lambda v: float(v[v > 0].sum())),
        "short_usd": g["btc_usd"].apply(lambda v: float(-v[v < 0].sum())),
        "avg_x": g.apply(lambda d: float((d["btc_usd"] / d["acct"]).where(d["acct"] > 0).mean())),
    })
    out["mark"] = mark.reindex(out.index).ffill().bfill()
    for k in ("long", "short"):
        out[f"{k}_btc"] = out[f"{k}_usd"] / out["mark"]
    out["net_btc"] = out["long_btc"] - out["short_btc"]
    holders = out["n_long"] + out["n_short"]
    out["side"] = np.where((holders >= MIN_HOLDERS) & (out["n_long"] >= CONSENSUS_SHARE * holders), 1,
                           np.where((holders >= MIN_HOLDERS) & (out["n_short"] >= CONSENSUS_SHARE * holders), -1, 0))
    return out


def load() -> tuple[pd.DataFrame, int]:
    """(frame, how many different traders have been in the list). Empty frame if nothing is logged yet."""
    try:
        with pl._db() as con:
            rows = pd.read_sql_query("SELECT t, addr, acct, btc_usd, entry, upnl FROM hl_positions", con)
    except Exception:
        return pd.DataFrame(), 0
    return frame(rows), int(rows["addr"].nunique())


def _at(f: pd.DataFrame, t: pd.Timestamp):
    """The reading nearest to t, if one is within NEAR_H hours."""
    i = f.index.get_indexer([t], method="nearest")[0]
    return f.iloc[i] if i >= 0 and abs(f.index[i] - t) <= pd.Timedelta(hours=NEAR_H) else None


def scorecard(f: pd.DataFrame, seen: int = 0) -> dict | None:
    if f.empty:
        return None
    sides = f["side"][f["side"] != 0]
    out: dict = {"hours": len(f), "start": f.index[0].to_pydatetime(), "end": f.index[-1].to_pydatetime(), "seen": seen,
                 "coverage": len(f) / max(1.0, (f.index[-1] - f.index[0]).total_seconds() / 3600 + 1),
                 "side": int(f["side"].iloc[-1]), "flips": 0, "since": None, "move_since": None, "hits": {}}
    if len(sides):
        change = sides != sides.shift()
        out["flips"] = int(change.sum()) - 1
        run_start = sides.index[np.flatnonzero(change.values)[-1]]
        out["run_side"] = int(sides.iloc[-1])
        out["since"] = run_start.to_pydatetime()
        out["move_since"] = float(f["mark"].iloc[-1] / f["mark"].loc[run_start] - 1)
    hourly = f["mark"].resample("1h").last().ffill(limit=NEAR_H)   # price at every hour, small gaps filled
    for h in HORIZONS_H:
        fwd = (hourly.shift(-h) / hourly - 1).reindex(sides.index).dropna()
        fwd = fwd[fwd != 0]
        if len(fwd) >= 24:
            s = sides.loc[fwd.index]
            out["hits"][h] = {"n": len(fwd), "days": int(fwd.index.normalize().nunique()), "hit": float((np.sign(fwd) == s).mean()),
                              "always_short": float((fwd < 0).mean()), "always_long": float((fwd > 0).mean())}
    return out


def changes(f: pd.DataFrame) -> dict | None:
    """Their net BTC position now, a day ago and a week ago, and how unusual the last day's change is."""
    if f.empty:
        return None
    last, t = f.iloc[-1], f.index[-1]
    out = {"t": t.to_pydatetime(), "net_btc": float(last["net_btc"]), "short_btc": float(last["short_btc"]), "long_btc": float(last["long_btc"]),
           "avg_x": float(last["avg_x"]) if pd.notna(last["avg_x"]) else None, "n_long": int(last["n_long"]), "n_short": int(last["n_short"]),
           "mark": float(last["mark"]), "d24": None, "d7": None, "pct": None, "n_changes": 0}
    for key, hours in (("d24", CHANGE_H), ("d7", 168)):
        prev = _at(f, t - pd.Timedelta(hours=hours))
        if prev is not None:
            out[key] = float(last["net_btc"] - prev["net_btc"])
    hourly = f["net_btc"].resample("1h").last()
    d = (hourly - hourly.shift(CHANGE_H)).dropna()
    out["n_changes"] = len(d)
    if out["d24"] is not None and len(d) >= MIN_CHANGES:
        out["pct"] = float((d.abs() < abs(out["d24"])).mean())
    return out


def _btc(x: float) -> str:
    return f"{abs(x):,.0f} BTC"


def _way(delta: float, net_now: float) -> str:
    """Which way a change in the net position went, in words."""
    before = net_now - delta
    if delta < 0:
        return "more short" if before <= 0 else "less long (now net short)" if net_now < 0 else "less long"
    return "more long" if before >= 0 else "less short (now net long)" if net_now > 0 else "less short"


def position_line(c: dict) -> str:
    """'Net 6,900 BTC short (-2.3x their accounts on average): 13 short, 2 long.'"""
    side = "short" if c["net_btc"] < 0 else "long"
    x = f" ({c['avg_x']:+.1f}x their accounts on average)" if c["avg_x"] is not None else ""
    return f"Net {_btc(c['net_btc'])} {side}{x}: {c['n_short']} short, {c['n_long']} long."


def change_line(c: dict) -> str | None:
    """'In the last 24h they got 420 BTC more short - a bigger change than 81% of the days I've logged.'"""
    if c["d24"] is None:
        return None
    d = c["d24"]
    if abs(d) < 1:
        return "No change in their net position in the last 24h."
    rank = f" - a bigger change than {c['pct']:.0%} of the 24h changes I've logged" if c["pct"] is not None else ""
    week = f" Over 7 days: {_btc(c['d7'])} {_way(c['d7'], c['net_btc'])}." if c["d7"] is not None and abs(c["d7"]) >= 1 else ""
    return f"In the last 24h they got {_btc(d)} {_way(d, c['net_btc'])}{rank}.{week}"


def scorecard_text(tz, now: datetime | None = None) -> str:
    """The /hl scorecard. Reads the log only."""
    now = now or _now()
    f, seen = load()
    s, c = scorecard(f, seen), changes(f)
    if not s:
        return "Top-20 scorecard: nothing logged yet (I record their BTC positions once an hour)."
    lines = [f"📋 Top-20 scorecard · my own log, {s['hours']:,} hours since {s['start'].astimezone(tz):%d %b} "
             f"({s['coverage']:.0%} of the hours; {s['seen']} different traders have been in the 20)"]
    if s["since"]:
        name = "SHORT" if s["run_side"] < 0 else "LONG"
        days = (now - s["since"]).total_seconds() / 86400
        held = f"{days:.0f} days" if days >= 2 else f"{days * 24:.0f} hours"
        flips = "never changed side" if s["flips"] == 0 else f"changed side {s['flips']} time{'s' if s['flips'] > 1 else ''}"
        lines.append(f"• Majority {name} for {held} (since {s['since'].astimezone(tz):%d %b}); in my whole log they have {flips}. "
                     f"BTC since then: {s['move_since']:+.0%}." + ("" if s["side"] else " Right now there is no clear majority."))
    else:
        lines.append("• No majority side in my log yet.")
    if c:
        lines.append("• " + position_line(c) + (" " + change_line(c) if change_line(c) else ""))
    for h, v in s["hits"].items():
        span = "day" if h == 24 else f"{h // 24} days"
        lines.append(f"• \"Were they right?\" over the next {span}: {v['hit']:.0%} of {v['n']:,} hours. "
                     f"Always short would score {v['always_short']:.0%}, always long {v['always_long']:.0%}.")
    if s["hits"]:
        decisions = s["flips"] + 1
        lines.append(f"  That is {decisions} decision{'s' if decisions > 1 else ''} counted hour after hour, not {max(v['n'] for v in s['hits'].values()):,} "
                     "separate calls. And the list is picked by last month's profit, so in a falling market it is the shorts by "
                     "construction. What would show skill is changing side before the market does - that is what to watch.")
    return "\n".join(lines)


def section(now: datetime | None = None) -> dict | None:
    """For the dashboard: scorecard, changes and the hourly history of their net position and price."""
    now = now or _now()
    f, seen = load()
    if f.empty:
        return None
    recent = f[f.index >= pd.Timestamp(now - timedelta(days=CHART_DAYS))]
    return {"scorecard": scorecard(f, seen), "changes": changes(f),
            "position": position_line(changes(f)), "change": change_line(changes(f)),
            "series": [[int(t.timestamp()), round(r.net_btc, 1), round(r.mark, 1), int(r.side)] for t, r in recent.iterrows()]}
