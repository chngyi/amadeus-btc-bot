"""Dashboard snapshot: everything Amadeus knows right now, as one JSON file for the web page in dash/.

The bot rewrites `dash/data.json` every minute (bot.dash_job); `dash/index.html` is a static page
that reads it. Nothing here serves the web or listens on a port. With DASH_BUCKET set, `publish`
uploads both files to a private S3 bucket that a CloudFront address serves to the public, so the
server itself stays closed. The page is read-only and holds no secrets - only market data and
the paper wallets.

Stage 1 of the dashboard: the readings she already has, drawn instead of written. Real data
only. (The owner has asked for an ESTIMATED cross-exchange liquidation heatmap in a later stage;
when it comes it must be labelled as an estimate and scored against real liquidations.)

Like everything outside the model, this is description: it never changes the call or a wallet.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import flow
import hyperliquid as hl
import liqmap
import market
import news
import paper_log as pl
import traders
import watch
import whatchanged
from config import BOT_NAME, DASH_BUCKET, DASH_REGION, DISPLAY_TZ, FIXED_LEVERAGE, HORIZON_H, ROOT, START_EQUITY
from data import klines

log = logging.getLogger("dashboard")

DASH_DIR = ROOT / "dash"
DATA_FILE = DASH_DIR / "data.json"
MARKET_EVERY_S = 300      # the wide market snapshot (17 sources) is refreshed this often; the rest every minute
PRICE_HOURS = 48          # price chart: 15-minute candles over this long
LIQ_HIST_ROWS = 48        # hourly liquidation history shown
SCORE_ROWS = 72           # volatility forecasts shown against what happened
HEADLINES = 8
VERSION = 2               # bump when the page needs a field the old snapshot lacks
DATA_MAX_AGE = 20         # seconds a browser or CloudFront may reuse data.json (the page asks every 20s)
PAGE_MAX_AGE = 300        # ...and the page itself

_started = datetime.now(timezone.utc)
WATCH_EVERY_S = 300       # the watch list's readings change once an hour: rebuilt this often, not every minute
_watch: dict = {"t": 0.0, "v": None}
_market: dict = {"t": 0.0, "snap": None}   # the last wide snapshot and when it was taken


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _clean(x):
    """Make a value JSON-safe: datetimes to ISO text, NaN/inf to null, numpy numbers to plain ones."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (datetime, pd.Timestamp)):
        return x.isoformat()
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


def _try(name: str, fn, errors: dict):
    """One section failing must not cost the whole page: it is left out and named."""
    try:
        return fn()
    except Exception as e:
        errors[name] = f"{type(e).__name__}: {e}"[:140]
        log.warning("dashboard %s: %s", name, errors[name])
        return None


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------

def price_section() -> dict:
    df = klines("BTCUSDT", "15m", int((time.time() - (PRICE_HOURS + 1) * 3600) * 1000)).tail(PRICE_HOURS * 4)
    return {"interval_min": 15,
            "candles": [[int(t.timestamp()) - 900, r.open, r.high, r.low, r.close] for t, r in df.iterrows()]}   # t = bar open


def forecast_section(now: datetime) -> dict | None:
    """Her newest volatility forecast and how the recent ones compared with what happened."""
    with pl._db() as con:
        df = pd.read_sql_query("SELECT * FROM vol_forecasts ORDER BY created_utc DESC LIMIT ?", con, params=(SCORE_ROWS,))
        scored = pd.read_sql_query("SELECT range_lo, range_hi, actual FROM vol_forecasts WHERE actual IS NOT NULL", con)
    if df.empty:
        return None
    last = df.iloc[0]
    age_min = (now - datetime.fromisoformat(last["created_utc"])).total_seconds() / 60
    inside = float(((scored["actual"] >= scored["range_lo"]) & (scored["actual"] <= scored["range_hi"])).mean()) if len(scored) else None
    series = [[r.created_utc, r.range_med, r.range_lo, r.range_hi, r.actual] for r in df.iloc[::-1].itertuples()]
    return {"horizon_h": HORIZON_H, "made": last["created_utc"], "age_min": age_min, "price": last["price"],
            "range": last["range_med"], "lo": last["range_lo"], "hi": last["range_hi"], "p_big2": last["p_big2"],
            "regime": last["regime"], "percentile": last["percentile"],
            "checked": len(scored), "inside": inside, "series": series}


def model_section() -> dict | None:
    """What the backtest said about direction - the reason she makes no directional claim."""
    from signal_engine import load_model
    art = load_model()
    return {"auc": art.get("auc"), "accuracy": art.get("accuracy"), "trained": art.get("trained_at"),
            "edge": {k: bool(art["stats"].get(k, {}).get("edge")) for k in ("long", "short")}}


def flow_section(f: dict) -> dict | None:
    w = f["w"].get(flow.MAIN)
    if not w:
        return None
    wins = {str(m): {"chg": x["chg"], "perp_sell": x["perp"]["sell"], "spot_sell": x["spot"]["sell"],
                     "perp_net": x["perp"]["net"], "spot_net": x["spot"]["net"], "oi": x["oi"]}
            for m, x in f["w"].items() if x}
    return {"px": w["px"], "windows": wins, "driver": flow.driver(w), "oi": flow.oi_read(w),
            "forced": flow.forced(w, f.get("liqs")), "absorption": flow.absorption(f["w"])}


def book_section(f: dict) -> dict | None:
    d = f.get("depth")
    if not d:
        return None
    return {"mid": d["mid"], "spot_n": d["spot_n"], "spot": d["spot"], "perp": d["perp"], "clusters": d["clusters"],
            "walls": f.get("walls") or []}


def liq_history() -> list:
    """Hourly BTC liquidations across exchanges, from the market log (one row an hour while she runs)."""
    try:
        with pl._db() as con:
            rows = con.execute("SELECT t, data FROM market_snap ORDER BY t DESC LIMIT ?", (LIQ_HIST_ROWS,)).fetchall()
    except Exception:
        return []   # no table yet
    out = []
    for t, raw in reversed(rows):
        d = json.loads(raw)
        tot = {s: sum(v for k, v in d.items() if isinstance(v, (int, float)) and k.endswith("_" + s)
                      and (k.startswith("liq_") or k.startswith("okx_liq")) and not k.startswith("liq_all")) for s in ("long", "short")}
        out.append([t, tot["long"], tot["short"]])
    return out


def hlmap_section(now: datetime) -> dict:
    """The real Hyperliquid liquidation map (the 1,000 biggest accounts' own liquidation prices)."""
    m = liqmap.build(now)
    if not liqmap.ready(m):
        return {"ready": False, "note": liqmap.progress_text()}
    return {"ready": True, "mark": m["mark"], "band": liqmap.MAP_BAND, "n_read": m["n_read"], "n_btc": m["n_btc"],
            "usd": m["usd"], "near": m["near"], "far": m["far"], "safe": m["safe"], "oldest": m["oldest"],
            "bands": {s: sorted([b, u] for b, u in m["bands"][s].items()) for s in ("long", "short")}}


def wallets_section() -> dict:
    out = {"start": START_EQUITY, "leverage": FIXED_LEVERAGE, "books": {}}
    names = {"amadeus": "Her own calls", "follow": "Follow (fresh entries)"}
    out["retired"] = hl.COPY_LESSON.replace("🪦 ", "")
    for book, name in names.items():
        w = pl.wallet(book)
        done = w["done"]
        bal, curve = w["start"], []
        for r in done.itertuples():
            bal += r.pnl_usd
            curve.append([r.exit_utc, bal])
        out["books"][book] = {"name": name, "balance": w["balance"], "trades": len(done),
                              "won": int((done["pnl_usd"] > 0).sum()) if len(done) else 0, "broke": w["broke"],
                              "open": bool(w["open"]), "curve": curve}
    st = hl.mirror_state()
    if st:
        try:
            with pl._db() as con:
                rows = con.execute("SELECT t, equity FROM hl_mirror WHERE t >= ? ORDER BY t", (st["start_t"],)).fetchall()
        except Exception:
            rows = []
        out["books"]["mirror"] = {"name": "Mirror (top-20 exposure)", "balance": st["eq"], "trades": st["n"], "won": None,
                                  "broke": st["broke"], "open": bool(st["q"]),
                                  "curve": [[t, e] for t, e in rows] + [[st["t"], st["eq"]]],
                                  "btc_since": st["px"] / st["start_px"] - 1}
    return out


def news_section() -> dict:
    st = news.news_state()
    items = sorted(news.recent(6, min_impact=2), key=lambda x: (-x["impact"], x["age_h"]))[:HEADLINES]
    return {"label": st["label"], "score": st["score"],
            "items": [{"t": i["published"], "title": i["title"], "source": i["source"], "impact": i["impact"],
                       "direction": i["direction"], "category": i["category"]} for i in items]}


def changed_section(now: datetime) -> dict:
    """What changed since yesterday, ranked by how unusual (whatchanged.py)."""
    w = whatchanged.build(now)
    return {"px": w["px"], "px_then": w["px_then"], "days": w["days"], "fresh": w["fresh"], "liq": w["liq"],
            "unusual": whatchanged.UNUSUAL, "steady": whatchanged.STEADY, "also_max": whatchanged.ALSO_MAX,
            "items": [{"name": i["name"], "text": i["text"], "rank": i["rank"]} for i in w["items"]]}


def watch_section(now: datetime) -> dict:
    """The watch list (watch.py): crowded leverage, who drove the week's moves, release windows, options against
    her forecast, carry, and what followed big surprises. Market readings only - the page is public."""
    if time.time() - _watch["t"] >= WATCH_EVERY_S or _watch["v"] is None:
        _watch.update(v=watch.section(now), t=time.time())
    return _watch["v"]


def market_section(m: dict) -> dict:
    """The wide snapshot, trimmed to what the page draws."""
    g = lambda k: m.get(k) or {}
    opts = g("opts")
    return {"t": m["t"],
            "oi": {n: v for n, v in (("Binance", g("oi").get("usd")), ("Bybit", g("bybit").get("oi_usd")), ("Hyperliquid", g("hl").get("oi_usd"))) if v},
            "oi_chg": g("oi").get("chg"),
            "funding": {n: v for n, v in (("Binance", g("bn").get("funding")), ("Bybit", g("bybit").get("funding")),
                                           ("OKX", g("okx").get("funding")), ("Hyperliquid", g("hl").get("funding"))) if v is not None},
            "next_funding": g("bn").get("next"), "acc_long": g("ls").get("acc_long"), "top_long": g("ls").get("top_long"),
            "basis": m.get("futs"), "dvol": m.get("dvol"), "skew": opts.get("skew"), "pc": opts.get("pc"), "expiry": opts.get("big"),
            "day": m.get("flows"), "premium": m.get("prem"), "levels": m.get("levels"), "stables": m.get("stables"),
            "fng": m.get("fng"), "dom": g("dom").get("btc"), "corr": m.get("corr"), "all_coin_liq": (m.get("liq") or {}).get("all"),
            "events": [{"t": e["time"], "title": e["title"]} for e in (m.get("events") or [])],
            "errors": [market.NAMES.get(k, k) for k in m.get("errors", {})]}


# --------------------------------------------------------------------------
# Build and write
# --------------------------------------------------------------------------

def build(now: datetime | None = None) -> dict:
    now = now or _now()
    errors: dict = {}
    f = _try("flow", lambda: flow.collect(now), errors) or {"w": {}, "liqs": None, "depth": None, "walls": [], "errors": {}}
    if time.time() - _market["t"] >= MARKET_EVERY_S or _market["snap"] is None:
        fresh = _try("market", lambda: market.collect(now), errors)
        if fresh:
            _market.update(t=time.time(), snap=fresh)
    m = _market["snap"]
    snap = {
        "version": VERSION, "t": now, "name": BOT_NAME, "tz": DISPLAY_TZ, "up_since": _started,
        "price": _try("price", price_section, errors),
        "forecast": _try("forecast", lambda: forecast_section(now), errors),
        "model": _try("model", model_section, errors),
        "flow": _try("flow read", lambda: flow_section(f), errors),
        "liqs": f.get("liqs"),
        "liq_history": _try("liquidation history", liq_history, errors) or [],
        "book": _try("order book", lambda: book_section(f), errors),
        "hlmap": _try("liquidation map", lambda: hlmap_section(now), errors),
        "changed": _try("what changed", lambda: changed_section(now), errors),
        "traders": _try("top traders", lambda: traders.section(now), errors),
        "watch": _try("watch list", lambda: watch_section(now), errors),
        "wallets": _try("wallets", wallets_section, errors),
        "news": _try("news", news_section, errors),
        "market": _try("market", lambda: market_section(m), errors) if m else None,
        "errors": {**errors, **{f"flow: {k}": v for k, v in (f.get("errors") or {}).items()}},
    }
    return _clean(snap)


def write(snap: dict, path: Path = DATA_FILE) -> int:
    """Written to a temporary file and swapped in, so the page never reads half a file. Returns the size."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    text = json.dumps(snap, separators=(",", ":"), allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return len(text)


_s3 = None
_page_sent: dict = {"mtime": None}   # index.html is uploaded once per process, and again if the file changes


def _client():
    """One S3 client for the life of the process. Credentials come from the server's own role;
    nothing is stored in .env."""
    global _s3
    if _s3 is None:
        import boto3
        from botocore.config import Config
        _s3 = boto3.client("s3", region_name=DASH_REGION, config=Config(
            connect_timeout=5, read_timeout=15, retries={"total_max_attempts": 2, "mode": "standard"}))
    return _s3


def publish() -> bool:
    """Upload the data file (every time) and the page (when it changed) to DASH_BUCKET.
    Returns False when publishing is switched off. Errors propagate: dash_job records them for /status."""
    if not DASH_BUCKET:
        return False
    s3 = _client()
    page = DASH_DIR / "index.html"
    mtime = page.stat().st_mtime
    if _page_sent["mtime"] != mtime:
        s3.upload_file(str(page), DASH_BUCKET, "index.html",
                       ExtraArgs={"ContentType": "text/html; charset=utf-8", "CacheControl": f"max-age={PAGE_MAX_AGE}"})
        _page_sent["mtime"] = mtime
    s3.upload_file(str(DATA_FILE), DASH_BUCKET, "data.json",
                   ExtraArgs={"ContentType": "application/json", "CacheControl": f"max-age={DATA_MAX_AGE}"})
    return True


def refresh() -> int:
    n = write(build())
    publish()
    return n


if __name__ == "__main__":
    print(f"wrote {DATA_FILE} ({refresh():,} bytes)")
