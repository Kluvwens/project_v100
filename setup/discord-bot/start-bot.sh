#!/usr/bin/env bash
# (Re)start the bot in tmux session "bot" (for testing; the v100-bot systemd service is the normal way).
cd "$(dirname "$0")"
tmux kill-session -t bot 2>/dev/null && sleep 1
tmux new -d -s bot "venv/bin/python bot.py 2>&1 | tee -a bot.log"
echo "bot started in tmux session 'bot' (log: $(pwd)/bot.log)"
