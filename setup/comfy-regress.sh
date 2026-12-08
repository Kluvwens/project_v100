#!/bin/bash
# Same-seed regression run for a ComfyUI update: every bot image model (both cards at once, each on its own lane),
# one Qwen 2.1 edit, one H3-Image edit and one 5 s Pika clip, all seed 42. Results go to
# ~/discord-bot/test-out.<TAG>/{big,small}/ with a log (per-job times). The full/hires extras run on both cards.
# Compare two runs per card with setup/img-diff.py (e.g. img-diff.py test-out.A/small test-out.B/small).
#   bash ~/comfy-regress.sh TAG          (run it in tmux; ~8-10 min; check the bot queue is empty first)
set -u
TAG=${1:?usage: comfy-regress.sh TAG}
cd ~/discord-bot
DEST=~/discord-bot/test-out.$TAG
[[ -e $DEST ]] && { echo "$DEST exists"; exit 1; }
mkdir -p "$DEST/big" "$DEST/small"
PIC=~/ComfyUI/input/qi21test/bookshop.png
EDIT="Turn the scene into a snowy winter evening, keep the shop and its sign."
LOG=$DEST.log
{
    echo "== $(cd ~/ComfyUI && git log -1 --format='%h %s') $(date -u)"
    (export TEST_OUT=$DEST/big COMFY_URL=http://127.0.0.1:8188
     LANE=big venv/bin/python test-graphs.py 2>&1 | sed 's/^/[big] /'
     MODEL=h3image venv/bin/python test-graphs.py edit "$EDIT" "$PIC" 2>&1 | sed 's/^/[big] /'
     venv/bin/python test-graphs.py video 2>&1 | sed 's/^/[big] /') &
    (export TEST_OUT=$DEST/small COMFY_URL=http://127.0.0.1:8189
     LANE=small venv/bin/python test-graphs.py 2>&1 | sed 's/^/[small] /'
     MODEL=qwen21base venv/bin/python test-graphs.py edit "$EDIT" "$PIC" 2>&1 | sed 's/^/[small] /') &
    wait
    echo "== done $(date -u)"
} 2>&1 | grep --line-buffered -vE '^\[(big|small)\] +[0-9]+s ' | tee "$LOG"
echo "results: $DEST"
