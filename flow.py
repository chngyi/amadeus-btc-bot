"""Order-flow read (/flow, "will it keep falling?", "who's selling?"): what the trading itself
says about the move happening NOW.

Three questions, each answered from real numbers:
1. Who is driving it - leveraged futures, spot holders, or both? (market-order buying vs selling
   on Binance futures and spot, and whether open interest is growing or shrinking)
2. Is it forced? (liquidations against the selling, and open interest falling = a cascade)
3. Is a level being defended? (heavy one-sided market orders that fail to move price, and the
   biggest resting orders either side)

This reads the present. It is NOT a forecast and never changes the call or a wallet: net buying
and selling like this is already a feature of the direction model, which scores a coin flip.

"One-sided", "more than usual" and "barely moved" are fixed cut-offs measured once on 30 days of
15-minute bars (2026-11-04 to 2026-12-04), not tuned on any result: see the tables below.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import pandas as pd

import liqs
import market
import whales
from config import WHALE_LIQ_USD
from data import klines, open_interest

log = logging.getLogger("flow")

WINDOWS = (15, 60, 240)   # minutes; the read is about the middle one, the others are shown for context
MAIN = 60
# Net market-order imbalance (buys minus sells, over volume) that only 1 window in 4 exceeds.
# Spot runs more lopsided than futures, so each has its own bar.
ONE_SIDED = {15: {"perp": 0.18, "spot": 0.25}, 60: {"perp": 0.11, "spot": 0.17}, 240: {"perp": 0.06, "spot": 0.11}}
OI_MOVE = {15: 0.0021, 60: 0.0062, 240: 0.0116}       # open-interest change only 1 window in 4 exceeds
TYPICAL_MOVE = {15: 0.0013, 60: 0.0026, 240: 0.0054}  # median absolute price change
BIG_MOVE = {15: 0.0026, 60: 0.0052, 240: 0.0115}      # price change only 1 window in 4 exceeds
NEAR_LEVEL = 0.005        # a cluster this close to price is named as the level being tested
FLOW_TIMEOUT = 20


def _now() -> datetime:
    return datetime.now(timezone.utc)


def window(spot: pd.DataFrame, perp: pd.DataFrame, oi: pd.Series | None, now: datetime, minutes: int) -> dict | None:
    """One window's numbers from 1-minute bars (index = bar close). imb = net market buying / volume,
    from -1 (all sells) to +1 (all buys). Open interest is in BTC, so its change isn't just the price."""
    cut = pd.Timestamp(now - timedelta(minutes=minutes))
    out: dict = {"minutes": minutes}
    for name, df in (("perp", perp), ("spot", spot)):
        w = df[df.index > cut]
        vol = float(w["volume"].sum())
        if len(w) < minutes * 0.8 or vol <= 0:
            return None    # bars missing: better no read than a read on half the window
        buy = float(w["taker_buy_base"].sum())
        out[name] = {"imb": 2 * buy / vol - 1, "sell": 1 - buy / vol,
                     "net": float(((2 * w["taker_buy_base"] - w["volume"]) * w["close"]).sum()),
                     "sell_usd": float(((w["volume"] - w["taker_buy_base"]) * w["close"]).sum()),
                     "buy_usd": float((w["taker_buy_base"] * w["close"]).sum())}
        if name == "perp":
            out["chg"] = float(w["close"].iloc[-1] / w["open"].iloc[0] - 1)
            out["px"] = float(w["close"].iloc[-1])
    out["oi"] = None
    if oi is not None and len(oi):
        before = oi[oi.index <= oi.index[-1] - pd.Timedelta(minutes=minutes)]
        if len(before) and oi.index[-1] >= pd.Timestamp(now - timedelta(minutes=20)):
            out["oi"] = float(oi.iloc[-1] / before.iloc[-1] - 1)
    return out


def _side(w: dict, key: str) -> int:
    """-1 = clearly net selling, +1 = clearly net buying, 0 = balanced."""
    thr = ONE_SIDED[w["minutes"]][key]
    return -1 if w[key]["imb"] <= -thr else 1 if w[key]["imb"] >= thr else 0


def driver(w: dict) -> str:
    f, s = _side(w, "perp"), _side(w, "spot")
    verb = lambda x: "selling" if x < 0 else "buying"
    if f and f == s:
        return f"Both futures and spot are net {verb(f)}: the move has real coins behind it, not only leverage."
    if f and s == -f:
        return f"Futures are {verb(f)} while spot is {verb(s)}: leverage is pushing one way and spot is taking the other side."
    if f:
        return f"Futures-led {verb(f)}: leveraged traders are pushing, spot is balanced."
    if s:
        return f"Spot-led {verb(s)}: actual coins are changing hands, futures are balanced."
    return "Balanced: neither futures nor spot is pressing one way."


def oi_read(w: dict) -> str | None:
    if w["oi"] is None:
        return None
    oi, big = w["oi"], OI_MOVE[w["minutes"]]
    head = f"Open interest {oi:+.1%}"
    if abs(oi) < big:
        return head + ": about normal, no rush to open or close leveraged positions."
    f = _side(w, "perp")
    if oi > 0:
        who = "mostly new shorts" if f < 0 else "mostly new longs" if f > 0 else "on both sides"
        return head + f" (more than usual): new leveraged positions are being OPENED into this, {who}."
    who = "longs getting out or being liquidated" if w["chg"] < 0 else "shorts closing" if w["chg"] > 0 else "both sides"
    return head + f" (more than usual): leveraged positions are being CLOSED - {who}."


def codes(w: dict, l: dict | None) -> dict:
    """The read of driver(), oi_read() and forced() as short codes, for the hourly flow log (watch.py).
    Same cut-offs, same order of tests: keep the three in step with this."""
    f, s = _side(w, "perp"), _side(w, "spot")
    word = lambda x: "sell" if x < 0 else "buy"
    drv = (f"both-{word(f)}" if f and f == s else "opposed" if f and s == -f else f"futures-{word(f)}" if f
           else f"spot-{word(s)}" if s else "balanced")
    oi = w["oi"]
    lev = None if oi is None else "normal" if abs(oi) < OI_MOVE[w["minutes"]] else "opened" if oi > 0 else "closed"
    how = None
    if l and l["venues"]:
        down = w["chg"] < 0
        total = l["total"]["long" if down or w["chg"] == 0 else "short"]
        moved = abs(w["chg"]) >= BIG_MOVE[w["minutes"]]
        how = (("cascade" if down else "squeeze") if moved and oi is not None and oi <= -OI_MOVE[w["minutes"]] and total >= WHALE_LIQ_USD
               else "liqs" if total >= WHALE_LIQ_USD else "choice")
    return {"driver": drv, "lev": lev, "forced": how}


def forced(w: dict, l: dict | None) -> list[str]:
    """l: liqs.collect() - confirmed BTC liquidations per exchange over the last hour, or None."""
    out = []
    m = market._usd
    down = w["chg"] < 0
    side, word = ("long", "Longs") if down or w["chg"] == 0 else ("short", "Shorts")
    if not l or not l["venues"]:
        why = "; ".join(f"{n}: {r}" for n, r in (l or {}).get("down", {}).items()) or "no exchange answered"
        return [f"• No liquidation data right now ({why})."]
    total = l["total"][side]
    note = liqs.caveats(l)
    out.append(f"• {word} force-closed in the last hour, on {len(l['venues'])} exchanges: {m(total)}.")
    out.append(f"  {liqs.breakdown(l, m, side)}" + (f". {note[0].upper() + note[1:]}." if note else ""))
    if l["down"]:
        out.append("• ⚠ No figure from: " + ", ".join(l["down"]) + ".")
    bn = l["venues"].get("Binance")
    if bn and bn["mins"] is None:
        flow_usd = w["perp"]["sell_usd"] if side == "long" else w["perp"]["buy_usd"]
        if flow_usd > 0:
            out.append(f"• On Binance that is at least {bn[side] / flow_usd:.1%} of the futures market "
                       f"{'selling' if side == 'long' else 'buying'} in that hour.")
    oi = w["oi"]
    moved = abs(w["chg"]) >= BIG_MOVE[w["minutes"]]
    if moved and oi is not None and oi <= -OI_MOVE[w["minutes"]] and total >= WHALE_LIQ_USD:
        out.append(f"→ This has the marks of a {'liquidation cascade' if down else 'short squeeze'}: price {w['chg']:+.1%}, "
                   f"open interest {oi:+.1%}, {m(total)} force-closed. Forced {'selling' if down else 'buying'} "
                   "ends when the positions run out, which is why these moves can stop abruptly.")
    elif total >= WHALE_LIQ_USD:
        out.append(f"→ Liquidations are real ({m(total)}) but open interest isn't falling with them: new positions are replacing "
                   "the closed ones, so this isn't a clean flush.")
    else:
        out.append(f"→ Not a cascade: little is being force-closed, so the {'selling' if down else 'buying'} is by choice.")
    return out


def absorption(ws: dict) -> str:
    """Heavy one-sided market orders that fail to move price = someone is taking the other side with resting orders."""
    for mins in (15, 60):
        w = ws.get(mins)
        if not w:
            continue
        f = _side(w, "perp")
        span = "15 minutes" if mins == 15 else "hour"
        if f < 0 and w["chg"] > -TYPICAL_MOVE[mins] / 2:
            return (f"In the last {span} {w['perp']['sell']:.0%} of futures market orders were sells, yet price is {w['chg']:+.2%}: "
                    "the selling is being absorbed by resting buy orders.")
        if f > 0 and w["chg"] < TYPICAL_MOVE[mins] / 2:
            return (f"In the last {span} {1 - w['perp']['sell']:.0%} of futures market orders were buys, yet price is {w['chg']:+.2%}: "
                    "the buying is being absorbed by resting sell orders.")
    return "No absorption: price is moving the way the market orders push it."


def level_lines(depth: dict | None, walls: list[dict], px: float) -> list[str]:
    """depth: whales.depth_stats(); walls: [{"venue","side","band","usd","mins"}] standing long enough to count."""
    if not depth:
        return ["• No fresh order-book reading."]
    out = []
    for side, word, where in (("bid", "buy", "Below"), ("ask", "sell", "Above")):
        cl = depth["clusters"][side]
        if cl:
            c = cl[0]
            dist = (c["band"] + whales.CLUSTER_BAND / 2) / px - 1
            if c["band"] <= px <= c["band"] + whales.CLUSTER_BAND:
                note = " (price is inside this band right now)"
            else:
                note = f" ({dist:+.1%})" + (" - close enough to be tested" if abs(dist) <= NEAR_LEVEL else "")
            out.append(f"• {where}: biggest {word} orders at {c['band']:,.0f}-{c['band'] + whales.CLUSTER_BAND:,.0f}, "
                       f"{market._usd(c['usd'])} on {c['venues']} exchanges{note}.")
    for wl in walls[:2]:
        out.append(f"• Wall still standing: {wl['venue']} {'buy' if wl['side'] == 'bid' else 'sell'} {wl['band']:,.0f}, "
                   f"{market._usd(wl['usd'])}, {wl['mins']} min. (Walls are often pulled before price arrives.)")
    return out


def standing_walls(now: datetime) -> list[dict]:
    rows = [{"venue": v, "side": s, "band": b, "usd": d["usd"], "mins": int((now - d["first"]).total_seconds() // 60)}
            for (v, s, b), d in list(whales._walls.items())]
    return sorted((r for r in rows if r["mins"] >= whales.WALL_MIN_STANDING), key=lambda r: -r["usd"])


def collect(now: datetime | None = None) -> dict:
    now = now or _now()
    start = int((time.time() - (max(WINDOWS) + 10) * 60) * 1000)

    def depth():
        return whales.fresh_depth(now) or whales.depth_stats(whales.fetch_books(), now)   # the bot's own reading if it has one
    jobs = {"spot": lambda: klines("BTCUSDT", "1m", start), "perp": lambda: klines("BTCUSDT", "1m", start, market="futures"),
            "oi": lambda: open_interest(period="5m", limit=60), "liqs": lambda: liqs.collect(now, MAIN), "depth": depth}
    ex = ThreadPoolExecutor(len(jobs))
    futs = {k: ex.submit(fn) for k, fn in jobs.items()}
    wait(futs.values(), timeout=FLOW_TIMEOUT)
    got, errors = {}, {}
    for k, f in futs.items():
        try:
            got[k] = f.result(timeout=0)
        except Exception as e:
            got[k] = None
            errors[k] = f"{type(e).__name__}: {e}"[:120] if str(e) else "too slow"
    ex.shutdown(wait=False, cancel_futures=True)
    if got["spot"] is None or got["perp"] is None:
        raise RuntimeError("Binance isn't answering (" + "; ".join(errors.values())[:150] + ")")
    ws = {m: window(got["spot"], got["perp"], got["oi"], now, m) for m in WINDOWS}
    try:
        forecast = market.last_forecast(now)
    except Exception:
        forecast = None
    return {"t": now, "w": ws, "liqs": got["liqs"], "depth": got["depth"], "walls": standing_walls(now),
            "forecast": forecast, "errors": errors}


def text(s: dict, tz) -> str:
    w = s["w"].get(MAIN)
    if not w:
        return "I don't have a full hour of 1-minute bars from Binance right now, so I can't read the flow. Try again in a minute."
    m = market._usd
    going = "falling" if w["chg"] <= -TYPICAL_MOVE[MAIN] else "rising" if w["chg"] >= TYPICAL_MOVE[MAIN] else "flat"
    lines = [f"🌊 Order flow · {s['t'].astimezone(tz):%a %d %b %H:%M %Z} · BTC {w['px']:,.0f}",
             f"Last hour: {w['chg']:+.2%} ({going}).", "",
             "WHO IS DRIVING IT",
             f"• Futures: {w['perp']['sell']:.0%} of market orders were sells (net {m(w['perp']['net'], True)}).",
             f"• Spot: {w['spot']['sell']:.0%} sells (net {m(w['spot']['net'], True)}).",
             "→ " + driver(w)]
    o = oi_read(w)
    if o:
        lines.append("• " + o)
    also = [f"{'15 min' if k == 15 else '4h'} {x['chg']:+.2%} (futures {x['perp']['sell']:.0%} sells, spot {x['spot']['sell']:.0%})"
            for k in (15, 240) if (x := s["w"].get(k))]
    if also:
        lines.append("• Also: " + " · ".join(also) + ".")
    lines += ["", "FORCED OR BY CHOICE"] + forced(w, s["liqs"])
    lines += ["", "IS A LEVEL BEING DEFENDED", "• " + absorption(s["w"])] + level_lines(s["depth"], s["walls"], w["px"])
    fc = s.get("forecast")
    lines += ["", "This reads the present, it doesn't forecast. Net buying and selling like this is already in my model, "
                  "and my direction calls are a coin flip, so I can't tell you whether it keeps going."
              + (f" What I can forecast is size: about a {fc['range']:.1f}% range over the next 4h (/signal)." if fc else
                 " What I can forecast is the size of the move: /signal.")]
    return "\n".join(lines)
