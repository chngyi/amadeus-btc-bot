"""Can this machine reach everything Amadeus reads?  Run it on the server BEFORE setting her up:

    python3 deploy/check_server.py

Some exchanges refuse connections from certain countries or from cloud servers (Binance and Bybit
block US addresses, for example), and it is better to find that out in one minute than after an
hour of setup. It needs nothing installed: plain Python only. If the `websockets` package happens
to be there (after setup, with .venv/bin/python) it also listens to the two live liquidation feeds.

Exit code 0 = everything she cannot work without answered.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 12
UA = {"User-Agent": "btc-signal-bot/1.0", "Accept": "application/json"}
NOW = int(time.time())

# (name, url, POST body or None, must-have?)   must-have = the bot's core stops working without it
SOURCES = [
    ("Telegram", "https://api.telegram.org/", None, True),
    ("Binance spot", "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT", None, False),
    ("Binance spot (mirror)", "https://data-api.binance.vision/api/v3/ticker/price?symbol=BTCUSDT", None, True),
    ("Binance futures", "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT", None, True),
    ("Binance futures data", "https://fapi.binance.com/futures/data/openInterestHist?symbol=BTCUSDT&period=1h&limit=1", None, True),
    ("Yahoo Finance", "https://query1.finance.yahoo.com/v8/finance/chart/ES=F?range=1d&interval=1h", None, False),
    ("Hyperliquid", "https://api.hyperliquid.xyz/info", {"type": "metaAndAssetCtxs"}, False),
    ("Hyperliquid leaderboard", "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard", "HEAD", False),
    ("Bybit", "https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT", None, False),
    ("OKX", "https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP", None, False),
    ("OKX liquidations", "https://www.okx.com/api/v5/public/liquidation-orders?instType=SWAP&uly=BTC-USDT&state=filled&limit=1", None, False),
    ("Gate liquidations", f"https://api.gateio.ws/api/v4/futures/usdt/liq_orders?contract=BTC_USDT&from={NOW - 600}&to={NOW}&limit=1", None, False),
    ("HTX liquidations", f"https://api.hbdm.com/linear-swap-api/v3/swap_liquidation_orders?contract=BTC-USDT&trade_type=0&start_time={(NOW - 600) * 1000}&end_time={NOW * 1000}", None, False),
    ("Bitfinex", "https://api-pub.bitfinex.com/v2/liquidations/hist?limit=1", None, False),
    ("Deribit", "https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd", None, False),
    ("Coinbase", "https://api.exchange.coinbase.com/products/BTC-USD/ticker", None, False),
    ("Kraken", "https://api.kraken.com/0/public/Ticker?pair=XBTUSD", None, False),
    ("Bitstamp", "https://www.bitstamp.net/api/v2/ticker/btcusd/", None, False),
    ("DefiLlama", "https://stablecoins.llama.fi/stablecoins?includePrices=false", "HEAD", False),
    ("Fear & Greed", "https://api.alternative.me/fng/?limit=1", None, False),
    ("CoinGecko", "https://api.coingecko.com/api/v3/ping", None, False),
    ("Google News", "https://news.google.com/rss/search?q=bitcoin&hl=en-US&gl=US&ceid=US:en", "HEAD", False),
    ("ForexFactory calendar", "https://nfs.faireconomy.media/ff_calendar_thisweek.json", "HEAD", False),
    ("Claude API", "https://api.anthropic.com/v1/models", None, False),
]
# Answers that mean "reached it" even though they are not 200: these need a key or a token we don't send here.
FINE = {"Telegram": (200, 302, 404), "Claude API": (401, 403)}
BLOCKED = (403, 451)


def probe(src) -> tuple[str, bool, str, bool]:
    name, url, body, must = src
    try:
        if body == "HEAD":
            req = urllib.request.Request(url, headers=UA, method="HEAD")
        elif body is not None:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**UA, "Content-Type": "application/json"})
        else:
            req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            code = r.status
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception as e:
        return name, False, f"no answer ({type(e).__name__}: {str(e)[:60]})", must
    if code in FINE.get(name, (200,)) or (200 <= code < 400 and name not in FINE):
        return name, True, f"HTTP {code}", must
    if code == 429:
        return name, True, "HTTP 429 (reached; it is asking us to slow down)", must
    if code in BLOCKED:
        return name, False, f"HTTP {code} - refused, probably because of where this server is", must
    return name, False, f"HTTP {code}", must


def feeds() -> list[tuple[str, bool, str]]:
    """The two live liquidation streams: connect, subscribe, wait up to 20s for any message."""
    try:
        import asyncio
        import websockets
    except ImportError:
        return [("Live feeds", True, "skipped: run with .venv/bin/python after setup to test them")]

    async def one(name, url, sub):
        try:
            async with websockets.connect(url, open_timeout=TIMEOUT) as ws:
                if sub:
                    await ws.send(json.dumps(sub))
                try:
                    await asyncio.wait_for(ws.recv(), 20)
                    return name, True, "connected and receiving"
                except asyncio.TimeoutError:
                    return name, True, "connected, nothing in 20s (fine if the market is calm)"
        except Exception as e:
            return name, False, f"{type(e).__name__}: {str(e)[:60]}"

    async def both():
        return await asyncio.gather(
            one("Binance liquidation feed", "wss://fstream.binance.com/market/ws/!forceOrder@arr", None),
            one("Bybit liquidation feed", "wss://stream.bybit.com/v5/public/linear", {"op": "subscribe", "args": ["allLiquidation.BTCUSDT"]}))
    return list(asyncio.run(both()))


def main() -> int:
    with ThreadPoolExecutor(12) as ex:
        results = list(ex.map(probe, SOURCES))
    results += [(n, good, why, False) for n, good, why in feeds()]
    width = max(len(r[0]) for r in results)
    for name, good, why, must in results:
        print(f"{'ok  ' if good else 'FAIL'}  {name:<{width}}  {why}" + ("   <- she needs this one" if must and not good else ""))
    bad = [r for r in results if not r[1]]
    core = [r[0] for r in bad if r[3]]
    print()
    if core:
        print(f"NOT READY: {', '.join(core)} did not answer from here. Try another region before setting her up.")
        return 1
    if bad:
        print(f"Usable: the core works. {len(bad)} source(s) did not answer ({', '.join(r[0] for r in bad)}); "
              "she leaves those out of her messages and says so.")
        return 0
    print("All good: everything she reads answers from this machine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
