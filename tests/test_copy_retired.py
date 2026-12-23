"""The copy wallet is retired: no new trades, no wallet, but its history stays and never leaks into her own.

    python tests/test_copy_retired.py

Temporary database, no network, no Telegram, no Claude API.
"""
import inspect, json, shutil, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
pl.set_kv("chat", "off")
import hyperliquid as hl

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


now = datetime.now(timezone.utc)

def old_trade(source, pnl, margin=1000.0, status="stop", hours_ago=30):
    """A finished trade as the old bot logged it."""
    t = now - timedelta(hours=hours_ago)
    with pl._db() as con:
        con.execute("INSERT INTO trades (created_utc, source, decision, strength, p_up, entry, tp, tp_far, sl, expires_utc, status, exit_price, exit_utc, ret_net,"
                    " leverage, liq, funding, liquidated, ret_acct, margin, pnl_usd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (t.isoformat(), source, "SHORT", "copy" if source == "copy" else "lean", 0.4, 50000.0, 49500.0, 49000.0, 50600.0, (t + timedelta(hours=4)).isoformat(),
                     status, 50600.0, (t + timedelta(hours=2)).isoformat(), pnl / margin / 40 if margin else -0.012, 40.0, 51000.0, 0.0, 0, pnl / margin if margin else None, margin, pnl if margin else None))

pl.wallet()                                   # creates the tables
old_trade("copy", -1000.0)                    # the copy wallet's wipe-out
old_trade("copy", 0.0, margin=None, status="target", hours_ago=20)   # ...and a later trade it sat out
old_trade("auto", -50.0, hours_ago=25)        # one of her own
old_trade("follow", 120.0, status="target", hours_ago=10)

check("the copy book is gone from the wallets, and marked retired", "copy" not in pl.BOOKS and "copy" not in pl.TITLES and pl.RETIRED == ("copy",) and list(pl.BOOKS) == ["amadeus", "follow"])
w = pl.wallet()
check("old copy trades never count as her own", len(w["done"]) == 1 and abs(w["balance"] - 950.0) < 1e-9 and pl.book_of("copy") == "copy" and pl.book_of("asked") == "amadeus", w["balance"])
check("the follow wallet is untouched", abs(pl.wallet("follow")["balance"] - 1120.0) < 1e-9)
sig = {"decision": "SHORT", "strength": "copy", "p_up": 0.3, "price": 50000.0, "levels": {"entry": 50000.0, "tp": 49500.0, "tp_far": 49000.0, "sl": 50600.0}, "news": None,
       "time": now, "sigma_pct": 0.8}
with pl._db() as con:
    before = con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
check("a copy trade can no longer be logged", pl.log_signal(sig, "copy") is None)
with pl._db() as con:
    check("...and nothing was written", con.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == before)
try:
    pl.wallet("copy"); check("there is no copy wallet to read", False)
except KeyError:
    check("there is no copy wallet to read", True)
pl.wallet_reset()
check("/wallet reset still works with two books", pl.wallet()["balance"] == pl.START_EQUITY and pl.get_kv("copy_wallet_since") is None)
st = pl.stats_text()
check("/stats keeps its record, labelled retired, apart from her own numbers", "Copy (HL top 20, retired): 2 trades" in st and "All: 1 trades" in st, st.splitlines()[1:8])

L = hl.COPY_LESSON
check("the lesson says what happened and why", all(k in L for k in ("retired 23 Dec 2026", "181 trades", "all short", "fell 41%", "lost its whole $1,000", "cross margin", "40x", "4h stop")) and len(L) < 450, len(L))
hl.mirror_state = lambda: None
hl.mirror_text = lambda: "🪞 Mirror wallet: $1,720"
wl = hl.wallets_line()
check("the one-line wallet race has no copy wallet", "copy" not in wl and "mine $" in wl and "follow $" in wl and "mirror -" in wl, wl)
hl.top = lambda: [{"addr": "0x1"}]
hl.consensus_line = lambda c: "1 long, 1 short"
cs = hl.call_section({"side": None, "long": 1, "short": 1, "stale": False, "avg_x": None}, "LONG")
check("the long-or-short section no longer talks about the copy wallet", "copy wallet" not in cs and "No clear majority" in cs, cs[:200])

import bot
src = inspect.getsource(bot.hourly_scan)
check("the hourly scan opens no copy trade", not hasattr(bot, "_copy_signal") and '"copy"' not in src and "fresh_consensus" not in src)
aw = bot._all_wallets_text()
check("/wallet shows three wallets", "Copy wallet" not in aw and "Amadeus's wallet" in aw and "Follow wallet" in aw, aw[:120])
check("help and the alert list say two", "two wallets that copy them" in bot.HELP and "the three wallets" in bot.HELP and "two paper wallets" in bot.alerts_text() and len(bot.HELP) < 4096)
check("a copy trade left open at the switch still closes quietly", bot._closed_text({"id": 9, "source": "copy", "decision": "SHORT", "status": "time", "entry": 50000.0, "exit": 50100.0,
      "ret_net": -0.003, "margin": None, "leverage": 40.0, "liq": None, "liquidated": False, "funding": 0.0, "ret_acct": None, "pnl_usd": None}, 0.0).startswith("🐳 Copy wallet: Paper trade #9"))

import chat, report, dashboard as d
tw = chat.t_wallets()
check("the conversation's wallet reading drops it and carries the lesson", "Copy wallet (HL top 20 majority)" not in tw and L in tw and "Follow wallet" in tw)
desc = next(t["description"] for t in chat.TOOLS if t["name"] == "get_wallets")
check("...and its tool description matches", "three paper wallets" in desc and "copy wallet was retired" in desc)
rt = report.text(ZoneInfo("Asia/Tokyo"))
check("the weekly report lists two trade wallets", "• Copy" not in rt and "• Mine" in rt and "• Follow" in rt, [l for l in rt.splitlines() if l.startswith("•")][:4])
ws = d._clean(d.wallets_section())
check("the dashboard shows her own, follow and the note", "copy" not in ws["books"] and {"amadeus", "follow"} <= set(ws["books"]) and ws["retired"].startswith("Copy wallet, retired") and json.dumps(ws, allow_nan=False))
page = (ROOT / "dash" / "index.html").read_text(encoding="utf-8")
check("the page prints the note and no longer says three wallets go all-in", "w.retired" in page and "Three wallets go all-in" not in page)
print("ALL PASS" if ok else "SOME FAILED")
