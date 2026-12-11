#!/usr/bin/env bash
# One-time setup of Amadeus on a fresh Ubuntu server (written for an AWS EC2 t4g.small).
# Run it from the project folder, as the normal login user (not root):
#
#     bash deploy/setup.sh
#
# It is safe to run again: every step checks what is already there.
# It does NOT start the bot - only one copy may run at a time, so stop the one on your PC first,
# then:  sudo systemctl start amadeus
set -euo pipefail

cd "$(dirname "$0")/.."
APP_DIR="$(pwd)"
APP_USER="$(id -un)"
SERVICE=/etc/systemd/system/amadeus.service

if [ "$APP_USER" = root ]; then
    echo "Run this as your normal user (for example 'ubuntu'), not as root." >&2
    exit 1
fi

echo "== 1/5  System packages"
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or newer is needed; this server has " + sys.version.split()[0])'

echo "== 2/5  Swap file (a safety margin for the 2 GB of memory)"
if [ "$(swapon --noheadings | wc -l)" -eq 0 ] && [ ! -e /swapfile ]; then
    sudo fallocate -l 1G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile >/dev/null
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
    echo "   1 GB swap file created."
else
    echo "   Swap already present, left alone."
fi

echo "== 3/5  Python packages (a few minutes the first time)"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
.venv/bin/python -c "import telegram, pandas, sklearn, matplotlib, websockets, anthropic; print('   Packages import fine.')"

echo "== 4/5  Model"
if [ -f model.joblib ]; then
    echo "   model.joblib is already here, left alone (send /retrain in Telegram to refresh it)."
else
    echo "   No model yet: downloading two years of hourly data and training (2-5 minutes)..."
    .venv/bin/python train.py >/tmp/amadeus-train.log 2>&1 || { tail -20 /tmp/amadeus-train.log; echo "Training failed - see above." >&2; exit 1; }
    tail -3 /tmp/amadeus-train.log
fi

echo "== 5/5  Service (starts her at boot and restarts her if she stops)"
sudo tee "$SERVICE" >/dev/null <<EOF
[Unit]
Description=Amadeus - BTC Telegram bot
After=network-online.target
Wants=network-online.target
# Keep retrying for ever (the default gives up after 5 quick failures).
StartLimitIntervalSec=0

[Service]
Type=simple
User=$APP_USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python bot.py
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable amadeus >/dev/null 2>&1
echo "   Installed and set to start at boot."

echo
if [ -f .env ]; then
    chmod 600 .env
    echo "Setup done. .env is here."
else
    echo "Setup done, but .env is NOT here yet - copy it from your PC first (deploy/README.md, step 6)."
fi
[ -f paper_log.db ] || echo "paper_log.db is not here: she would start with fresh wallets and no history. Copy it from your PC to keep them."
echo
echo "When the copy on your PC is stopped, start her with:   sudo systemctl start amadeus"
echo "Then watch her log with:                              journalctl -u amadeus -f"
