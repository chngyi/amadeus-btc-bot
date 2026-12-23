"""How dollar amounts are written in the Hyperliquid, whale and liquidation-map messages.

    python tests/test_money_format.py
"""
import sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paper_log as pl
pl.DB_PATH = Path(tempfile.mkdtemp()) / "t.db"
import hyperliquid as hl, whales, liqmap

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


cases = [(0, "$0"), (320, "$320"), (999, "$999"), (1_000, "$1k"), (12_400, "$12k"), (749_600, "$750k"), (-750_000, "$750k"), (999_499, "$999k"),
         (999_500, "$1.0M"), (1_000_000, "$1.0M"), (7_100_000, "$7.1M"), (-46_300_000, "$46.3M"), (999_949_999, "$999.9M")]
got = [(v, hl._m(v)) for v, _ in cases]
check("Hyperliquid amounts: thousands under a million, never $0.0M", got == [(v, w) for v, w in cases], [g for g, c in zip(got, cases) if g[1] != c[1]])
check("billions keep two decimals", hl._m(1_250_000_000) == "$1.25B" and hl._m(1e9) == "$1.00B")
check("whale messages use the same rule", [whales._m(v) for v, _ in cases] == [w for _, w in cases])
check("the liquidation map borrows the Hyperliquid one rather than keeping its own", not hasattr(liqmap, "_m") and liqmap.hl._m is hl._m)

ch = {"first": False, "joined": [{"addr": "0x5d2822aaaa", "pnl30": 7_100_000}], "left": [{"addr": "0x8e0969bbbb", "pnl7": -32_000}, {"addr": "0xabcdef0000", "pnl7": 750_000}]}
hl.top = lambda: [{}] * 20
t = hl.refresh_text(ch) if hasattr(hl, "refresh_text") else None
if t is None:   # find the function that writes the "refreshed" message, whatever it is called
    import inspect
    fn = next(f for n, f in inspect.getmembers(hl, inspect.isfunction) if "refreshed:" in inspect.getsource(f))
    t = fn(ch)
print(t)
check("the 'top 20 refreshed' message shows small weekly results in thousands", "(7d -$32k)" in t and "(7d +$750k)" in t and "(+$7.1M 30d)" in t and "0.0M" not in t, t)
print("ALL PASS" if ok else "SOME FAILED")
