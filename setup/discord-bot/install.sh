#!/usr/bin/env bash
# Set up the bot's venv in this folder (no sudo). Rerun after changing requirements.txt.
set -e
cd "$(dirname "$0")"
[[ -d venv ]] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q -r requirements.txt
[[ -f config.toml ]] || { cp config.example.toml config.toml; echo "created config.toml: add your IDs"; }
[[ -f token.txt ]] || echo "next: put the bot token in $(pwd)/token.txt, then chmod 600 token.txt"
echo "ok"
