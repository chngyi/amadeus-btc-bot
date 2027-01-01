"""deploy/set_env.py swaps one secret in .env and never shows it.

    python tests/test_set_env.py

Works on a temporary file only: the real .env is never read or written.
"""
import contextlib, io, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deploy"))
import set_env

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra != "" else ""))


OLD = "sk-ant-usr-OLDOLDOLDOLDOLDOLDOLD-aaaa"
NEW = "sk-ant-usr-NEWNEWNEWNEWNEWNEWNEW-zzQQ"
START = f"TELEGRAM_TOKEN=123:abc\nALLOWED_CHAT_ID=42\n# a comment\nANTHROPIC_API_KEY={OLD}\nDASH_BUCKET=some-bucket\n"


def fresh(text=START):
    p = Path(tempfile.mkdtemp()) / ".env"
    p.write_text(text, encoding="utf-8", newline="\n")
    return p


def run(p, stdin_text):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = set_env.main(["--file", str(p)], io.StringIO(stdin_text))
    return code, out.getvalue()


p = fresh()
code, out = run(p, f"ANTHROPIC_API_KEY={NEW}\r\n")          # PowerShell ends the line with CRLF
after = p.read_text(encoding="utf-8")
check("the key line is replaced", code == 0 and f"ANTHROPIC_API_KEY={NEW}\n" in after and OLD not in after)
check("every other line is untouched, in the same order", after == START.replace(OLD, NEW))
check("the key is never printed, old or new", NEW not in out and OLD not in out and "NEWNEW" not in out, out.strip())
check("...only its name, length and last four characters", "ANTHROPIC_API_KEY replaced" in out and f"{len(NEW)} characters" in out and "...zzQQ" in out)
check("it reminds you to restart her", "systemctl restart amadeus" in out)
if os.name != "nt":
    check("the file stays private to its owner", oct(p.stat().st_mode & 0o777) == "0o600", oct(p.stat().st_mode & 0o777))
check("no temporary file is left behind", [f.name for f in p.parent.iterdir()] == [".env"])

code, out = run(p, f"ANTHROPIC_API_KEY={NEW}\n")
check("sending the same key again changes nothing and says so", code == 0 and "already has that value" in out and p.read_text(encoding="utf-8") == after)

code, out = run(fresh(), f"\ufeffANTHROPIC_API_KEY={NEW}\r\n\r\n")
check("a byte-order mark and blank lines from PowerShell are tolerated", code == 0 and "replaced" in out)

p = fresh("TELEGRAM_TOKEN=123:abc\n")
code, out = run(p, f"ANTHROPIC_API_KEY={NEW}\n")
check("a missing key line is added at the end", code == 0 and "added" in out and p.read_text(encoding="utf-8") == f"TELEGRAM_TOKEN=123:abc\nANTHROPIC_API_KEY={NEW}\n")

for label, text in [("an empty pipe (no such line in the PC's .env)", ""),
                    ("two lines at once", f"ANTHROPIC_API_KEY={NEW}\nDASH_BUCKET=x\n"),
                    ("a setting that is not on the list", "TELEGRAM_TOKEN=999:zzzzzzzzzzzzzzzzzzzzzzzz\n"),
                    ("a line with no '='", NEW + "\n"),
                    ("an empty value", "ANTHROPIC_API_KEY=\n"),
                    ("a value that is not an Anthropic key", "ANTHROPIC_API_KEY=paste-your-key-here-please\n"),
                    ("a value with a space in it", f"ANTHROPIC_API_KEY={NEW} extra\n")]:
    p = fresh()
    code, out = run(p, text)
    check(f"refused, file untouched: {label}", code == 1 and out.startswith("Nothing changed") and p.read_text(encoding="utf-8") == START and NEW not in out, out.strip()[:70])

p = fresh(START + f"ANTHROPIC_API_KEY={OLD}\n")
code, out = run(p, f"ANTHROPIC_API_KEY={NEW}\n")
check("refused when the key is in the file twice", code == 1 and "2 times" in out)
code, out = run(Path(tempfile.mkdtemp()) / ".env", f"ANTHROPIC_API_KEY={NEW}\n")
check("refused when there is no .env at all", code == 1 and "does not exist" in out)

# --- as it is really run: a separate process fed through a pipe ---------------------------------
p = fresh()
r = subprocess.run([sys.executable, str(ROOT / "deploy" / "set_env.py"), "--file", str(p)], input=f"ANTHROPIC_API_KEY={NEW}\r\n",
                   capture_output=True, text=True)
check("run as a script through a pipe it does the same", r.returncode == 0 and NEW not in r.stdout + r.stderr and f"={NEW}\n" in p.read_text(encoding="utf-8"), r.stdout.strip())
src = (ROOT / "deploy" / "set_env.py").read_text(encoding="utf-8")
check("it uses the standard library only, and by default the .env beside the code", "import requests" not in src and set_env.ENV == ROOT / ".env")

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
