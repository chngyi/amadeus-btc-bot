#!/usr/bin/env bash
# Bring the server's copy up to date with GitHub and restart her:   bash deploy/update.sh
set -euo pipefail
cd "$(dirname "$0")/.."

git pull --ff-only
.venv/bin/pip install --quiet -r requirements.txt
sudo systemctl restart amadeus
sleep 3
systemctl --no-pager --lines=5 status amadeus || true
