#!/bin/bash
# (Re)start the dashboard in the background on the Pi; console output -> logs/dashboard_console.log.
# Usage: tools/restart_dashboard.sh      (use the systemd service in README for start-on-boot instead)
cd "$(dirname "$0")/.." || exit 1
pkill -f "src[.]app"   # bracket pattern so pkill never matches this script's own command line
sleep 2
. .venv/bin/activate
mkdir -p logs
nohup python -m src.app > logs/dashboard_console.log 2>&1 &
for i in $(seq 1 20); do curl -s -o /dev/null "http://127.0.0.1:5000/api/status" && break; sleep 1; done
grep -A4 "Network:" logs/dashboard_console.log | head -5
