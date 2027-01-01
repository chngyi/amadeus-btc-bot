"""Replace one secret in the server's .env without ever showing it. Python standard library only.

The Claude API key expires (the one made on 2026-12-04 ran to 2027-01-03), so it has to be swapped now
and then. Put the new key in the .env on the PC, then send just that one line to the server:

    Get-Content .env | Where-Object { $_ -like 'ANTHROPIC_API_KEY=*' } | ssh -i $HOME\\.ssh\\amadeus-key ubuntu@<address> "python3 amadeus-btc-bot/deploy/set_env.py"

(PowerShell, from the project folder.) Then restart her:  sudo systemctl restart amadeus

The line arrives on standard input, so the value is never on a command line, in the shell history or on
screen; this script prints the setting's name, its length and its last four characters only. Every other
line of .env is left exactly as it is, and the file stays readable by its owner alone.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ALLOWED = {"ANTHROPIC_API_KEY": "sk-ant-"}   # setting -> what its value must start with
ENV = Path(__file__).resolve().parent.parent / ".env"


class Refused(Exception):
    pass


def parse(text: str) -> tuple[str, str]:
    """One NAME=value line (PowerShell adds a line ending and sometimes a byte-order mark)."""
    lines = [ln.strip() for ln in text.lstrip("\ufeff").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise Refused(f"expected exactly one NAME=value line, got {len(lines)}")
    name, sep, value = lines[0].partition("=")
    name, value = name.strip(), value.strip()
    if not sep or name not in ALLOWED:
        raise Refused(f"only these can be set this way: {', '.join(sorted(ALLOWED))}")
    if not value.strip("\"'").startswith(ALLOWED[name]) or len(value) < 20 or " " in value:
        raise Refused(f"that does not look like a value for {name}")
    return name, value


def replace(path: Path, name: str, value: str) -> str:
    """Swap the line in place (or add it). Written to a new file first, so a failure leaves .env whole."""
    if not path.exists():
        raise Refused(f"{path} does not exist")
    old = path.read_text(encoding="utf-8").splitlines()
    hits = [i for i, ln in enumerate(old) if ln.split("=", 1)[0].strip() == name]
    if len(hits) > 1:
        raise Refused(f"{name} is in {path.name} {len(hits)} times - fix that by hand first")
    new = list(old)
    if hits and old[hits[0]].split("=", 1)[1].strip() == value:
        return "unchanged"
    if hits:
        new[hits[0]] = f"{name}={value}"
    else:
        new.append(f"{name}={value}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(new) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return "replaced" if hits else "added"


def main(argv: list[str], stdin) -> int:
    path = Path(argv[argv.index("--file") + 1]) if "--file" in argv else ENV
    try:
        name, value = parse(stdin.read())
        did = replace(path, name, value)
    except Refused as e:
        print(f"Nothing changed: {e}.")
        return 1
    shown = f"{len(value)} characters, ending ...{value.strip(chr(34) + chr(39))[-4:]}"
    if did == "unchanged":
        print(f"{name} in {path.name} already has that value ({shown}). Nothing changed.")
    else:
        print(f"{name} {did} in {path.name} ({shown}). Now restart her: sudo systemctl restart amadeus")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], sys.stdin))
