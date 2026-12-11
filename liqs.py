"""Confirmed BTC liquidations, exchange by exchange, over the last hour.

Every figure is a liquidation an exchange itself published - nothing is estimated or modelled:
- Binance: the live feed in whales.py (capped at one a second per coin, so a minimum)
- Bybit:   live feed here (`bybit_listener`), every liquidation
- OKX, Gate, HTX, Bitfinex: each exchange's public history, asked for on demand

The live feeds only know what happened while the bot was running; the four histories cover the
full hour even if she just started. Exchanges that publish no liquidations are simply absent
(Hyperliquid, Bitget, Coinbase, Kraken, Deribit's would need thousands of trades paged per hour;
BitMEX doesn't resolve from this network). So the total is "what these exchanges reported", not
the whole market - the message says how many exchanges it covers.

Description only: shown in /flow and /market and logged hourly. Never pinged, never a signal.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import whales
from data import _session

log = logging.getLogger("liqs")

TIMEOUT = 8               # seconds per request, one try
REST_TIMEOUT = 15         # all four histories together
MAX_PAGES = 8             # pages of history per exchange; if that doesn't reach back the hour, the figure is a minimum
OKX_CT_BTC = 0.01         # BTC per OKX BTC-USDT-SWAP contract
GATE_CT_BTC = 0.0001      # BTC per Gate BTC_USDT contract
GATE_LIMIT = 1000         # most rows Gate returns for one hour
BITFINEX_SYMBOLS = {"tBTCUSD", "tBTCUST", "tBTCF0:USTF0"}   # margin (spot) pairs and the perp
BYBIT_URL = "wss://stream.bybit.com/v5/public/linear"
# Only BTC is counted. The others are subscribed so that a working stream shows signs of life
# even when no BTC position has been liquidated for a while.
BYBIT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT")
BYBIT_PING_S = 20         # Bybit drops a connection that sends nothing for 30s
BYBIT_QUIET_MIN = 120     # no liquidation on any of them for this long: reconnect, to be safe

_bybit: deque = deque(maxlen=20000)     # (time, side, usd) - BTCUSDT only; side "long" = a long was liquidated
bybit_feed: dict = {"connected": False, "since": None, "error": None, "last": None, "started": None, "pong": None}


class _Quiet(Exception):
    """The Bybit stream has carried nothing for BYBIT_QUIET_MIN."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ms(x) -> datetime:
    return datetime.fromtimestamp(int(x) / 1000, timezone.utc)


def _get(url: str, params: dict | None = None):
    r = _session.get(url, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------
# Histories: pure "view" functions (tested on made-up rows) + the fetch that feeds each
# --------------------------------------------------------------------------

def okx_view(details: list[dict], now: datetime, minutes: int = 60) -> dict:
    """posSide is the position that was closed; sz is in contracts of 0.01 BTC; bkPx is the price it was closed at."""
    cutoff = now - timedelta(minutes=minutes)
    out = {"long": 0.0, "short": 0.0}
    for x in details:
        if _ms(x["ts"]) >= cutoff and x.get("posSide") in out:
            out[x["posSide"]] += float(x["sz"]) * OKX_CT_BTC * float(x["bkPx"])
    return out


def f_okx(now: datetime, minutes: int = 60) -> dict:
    """Newest 100 per page; `after` asks for the ones before a time. Pages until the hour is covered."""
    cutoff, details, after = now - timedelta(minutes=minutes), [], None
    for _ in range(MAX_PAGES):
        p = {"instType": "SWAP", "uly": "BTC-USDT", "state": "filled", "limit": 100}
        if after:
            p["after"] = after
        page = [x for d in _get("https://www.okx.com/api/v5/public/liquidation-orders", p)["data"] for x in d.get("details", [])]
        details += page
        if len(page) < 100 or min(_ms(x["ts"]) for x in page) < cutoff:
            return {**okx_view(details, now, minutes), "floor": False}
        after = str(min(int(x["ts"]) for x in page))
    return {**okx_view(details, now, minutes), "floor": True}


def gate_view(rows: list[dict], now: datetime, minutes: int = 60) -> dict:
    """size is the position: above zero a long, below zero a short, in contracts of 0.0001 BTC."""
    cutoff = (now - timedelta(minutes=minutes)).timestamp()
    out = {"long": 0.0, "short": 0.0}
    for x in rows:
        size = float(x["size"])
        if x["time"] >= cutoff and size:
            out["long" if size > 0 else "short"] += abs(size) * GATE_CT_BTC * float(x["fill_price"])
    return out


def f_gate(now: datetime, minutes: int = 60) -> dict:
    t = int(now.timestamp())
    rows = _get("https://api.gateio.ws/api/v4/futures/usdt/liq_orders",
                {"contract": "BTC_USDT", "from": t - minutes * 60 + 1, "to": t, "limit": GATE_LIMIT})   # Gate allows 1h at most
    return {**gate_view(rows, now, minutes), "floor": len(rows) >= GATE_LIMIT}


def htx_view(rows: list[dict], now: datetime, minutes: int = 60) -> dict:
    """direction is the closing order: a sell closes a long, a buy closes a short. trade_turnover is in USDT."""
    cutoff = now - timedelta(minutes=minutes)
    out = {"long": 0.0, "short": 0.0}
    for x in rows:
        if _ms(x["created_at"]) >= cutoff and x.get("direction") in ("sell", "buy"):
            out["long" if x["direction"] == "sell" else "short"] += float(x["trade_turnover"])
    return out


def f_htx(now: datetime, minutes: int = 60) -> dict:
    """Newest first; `from_id` with direct=prev asks for the ones before an id."""
    end = int(now.timestamp() * 1000)
    q = {"contract": "BTC-USDT", "trade_type": 0, "start_time": end - minutes * 60_000, "end_time": end, "direct": "prev"}
    rows: list = []
    for _ in range(MAX_PAGES):
        d = _get("https://api.hbdm.com/linear-swap-api/v3/swap_liquidation_orders", q)
        if d.get("code") != 200:
            raise RuntimeError(f"HTX said {d.get('code')}: {d.get('msg')}"[:120])
        page = d.get("data") or []
        if not page:
            return {**htx_view(rows, now, minutes), "floor": False}
        rows += page
        q = {**q, "from_id": min(x["query_id"] for x in page)}
    return {**htx_view(rows, now, minutes), "floor": True}


def bitfinex_view(rows: list, now: datetime, minutes: int = 60) -> dict:
    """Each row is [["pos", id, time, _, symbol, amount, entry price, _, is_match, is_market_sold, _, price]].
    One liquidation shows up as several rows: the trigger with the full amount, then one per piece
    sold with what was still left. So per position only the biggest amount counts. amount > 0 is a long."""
    cutoff = now - timedelta(minutes=minutes)
    pos: dict = {}
    for r in rows:
        x = r[0] if r and isinstance(r[0], list) else r
        if not x or len(x) < 12 or x[4] not in BITFINEX_SYMBOLS or x[5] is None or _ms(x[2]) < cutoff:
            continue
        p = pos.setdefault(x[1], {"amount": 0.0, "price": None, "entry": x[6]})
        if abs(x[5]) > abs(p["amount"]):
            p["amount"] = float(x[5])
        if x[11] and not p["price"]:
            p["price"] = float(x[11])
    out = {"long": 0.0, "short": 0.0}
    for p in pos.values():
        price = p["price"] or p["entry"]
        if price and p["amount"]:
            out["long" if p["amount"] > 0 else "short"] += abs(p["amount"]) * float(price)
    return out


def f_bitfinex(now: datetime, minutes: int = 60) -> dict:
    end = int(now.timestamp() * 1000)
    rows = _get("https://api-pub.bitfinex.com/v2/liquidations/hist", {"start": end - minutes * 60_000, "end": end, "limit": 500, "sort": -1})
    return {**bitfinex_view(rows, now, minutes), "floor": len(rows) >= 500}


HISTORIES = {"OKX": f_okx, "Gate": f_gate, "HTX": f_htx, "Bitfinex": f_bitfinex}


# --------------------------------------------------------------------------
# Bybit live feed
# --------------------------------------------------------------------------

def on_bybit(m: dict, now: datetime | None = None) -> None:
    """One message from the stream. In `allLiquidation`, S is the side of the POSITION that was
    liquidated (Buy = a long), v its size in coins and p the bankruptcy price."""
    if m.get("op") == "pong" or m.get("ret_msg") == "pong":
        bybit_feed["pong"] = now or _now()
        return
    if m.get("success") is False:
        raise RuntimeError(f"Bybit refused the subscription: {m.get('ret_msg')}"[:150])
    if not str(m.get("topic", "")).startswith("allLiquidation."):
        return
    for x in m.get("data") or []:
        try:
            side = "long" if x["S"] == "Buy" else "short"
            t, usd = _ms(x["T"]), float(x["v"]) * float(x["p"])
        except (KeyError, TypeError, ValueError):
            continue   # one odd row mustn't drop the connection
        bybit_feed.update(last=now or _now(), error=None)
        if x.get("s") == "BTCUSDT":
            _bybit.append((t, side, usd))


async def bybit_listener() -> None:
    """Runs for the bot's lifetime, like whales.liquidation_listener."""
    import websockets
    backoff = 5
    while True:
        try:
            async with websockets.connect(BYBIT_URL, open_timeout=15, ping_interval=None) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": [f"allLiquidation.{s}" for s in BYBIT_SYMBOLS]}))
                bybit_feed.update(connected=True, since=_now(), started=bybit_feed["started"] or _now())
                backoff, quiet_since, pinged = 5, _now(), _now()
                while True:
                    try:
                        on_bybit(json.loads(await asyncio.wait_for(ws.recv(), 5)))
                    except asyncio.TimeoutError:
                        pass
                    if _now() - pinged >= timedelta(seconds=BYBIT_PING_S):
                        await ws.send(json.dumps({"op": "ping"}))
                        pinged = _now()
                    if _now() - max(bybit_feed["last"] or quiet_since, quiet_since) > timedelta(minutes=BYBIT_QUIET_MIN):
                        raise _Quiet()   # probably just a calm market: reconnect quietly, to be safe
        except asyncio.CancelledError:
            raise
        except _Quiet:
            pass
        except Exception as e:
            bybit_feed["error"] = f"{type(e).__name__}: {e}"[:150]
            log.warning("bybit liquidation feed: %s (retry in %ss)", bybit_feed["error"], backoff)
        bybit_feed["connected"] = False
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 300)


def bybit_text(now: datetime | None = None) -> tuple[bool, str]:
    """(working?, one phrase) for /status."""
    now = now or _now()
    mins = lambda t: int((now - t).total_seconds() // 60)
    if not bybit_feed["connected"]:
        return False, f"down ({bybit_feed['error'] or 'not started'})"
    if bybit_feed["last"]:
        return True, f"connected {mins(bybit_feed['since'])} min, last liquidation {mins(bybit_feed['last'])} min ago"
    return True, f"connected {mins(bybit_feed['since'])} min, nothing liquidated yet"


def _totals(rows, minutes: float, now: datetime) -> dict:
    cutoff = now - timedelta(minutes=minutes)
    out = {"long": 0.0, "short": 0.0}
    for t, side, usd in list(rows):
        if t >= cutoff:
            out[side] += usd
    return out


def _listened(started: datetime | None, now: datetime, minutes: int) -> int | None:
    """Minutes a live feed has been listening, if that is less than the window (she may have just started)."""
    if not started:
        return 0
    m = int((now - started).total_seconds() // 60)
    return m if m < minutes else None


# --------------------------------------------------------------------------
# Everything together
# --------------------------------------------------------------------------

def collect(now: datetime | None = None, minutes: int = 60) -> dict:
    """venues: name -> {"long", "short", "floor" (a minimum?), "mins" (listened less than the window?)}.
    down: name -> why there is no figure. Never raises: a missing exchange is just left out."""
    now = now or _now()
    venues, down = {}, {}
    ok, why = whales.feed_text(now)
    if ok:
        venues["Binance"] = {**whales.liq_totals(minutes, now), "floor": True, "mins": _listened(whales.feed.get("started"), now, minutes)}
    else:
        down["Binance"] = why
    ok, why = bybit_text(now)
    if ok:
        venues["Bybit"] = {**_totals(_bybit, minutes, now), "floor": False, "mins": _listened(bybit_feed["started"], now, minutes)}
    else:
        down["Bybit"] = why
    ex = ThreadPoolExecutor(max(1, len(HISTORIES)))
    futs = {name: ex.submit(fn, now, minutes) for name, fn in HISTORIES.items()}
    wait(futs.values(), timeout=REST_TIMEOUT)
    for name, f in futs.items():
        try:
            venues[name] = {**f.result(timeout=0), "mins": None}
        except Exception as e:
            down[name] = (f"{type(e).__name__}: {e}"[:80] if str(e) else "too slow")
    ex.shutdown(wait=False, cancel_futures=True)
    return {"t": now, "minutes": minutes, "venues": venues, "down": down,
            "total": {s: sum(v[s] for v in venues.values()) for s in ("long", "short")}}


def breakdown(l: dict, usd, side: str | None = None) -> str:
    """'Binance ≥$1.2M / ≥$0.3M · Bybit $2.0M / $0 (12 min) · ...' (longs / shorts) - or one side only. ≥ marks a minimum."""
    parts = []
    for name, v in l["venues"].items():
        ge = "≥" if v["floor"] else ""
        fig = ge + usd(v[side]) if side else f"{ge}{usd(v['long'])} / {ge}{usd(v['short'])}"
        parts.append(f"{name} {fig}" + (f" ({v['mins']} min)" if v["mins"] is not None else ""))
    return " · ".join(parts)


def caveats(l: dict) -> str:
    """What the reader needs to know about the figures, in one sentence (or '')."""
    out = []
    if any(v["floor"] for v in l["venues"].values()):
        out.append("≥ = a minimum (Binance's feed is capped at one a second)")
    if any(v["mins"] is not None for v in l["venues"].values()):
        out.append("(n min) = a live feed I've only been listening to that long")
    return "; ".join(out)
