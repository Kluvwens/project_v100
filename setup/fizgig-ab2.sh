#!/bin/bash
# Trimmed rest of fizgig-ab.sh (2026-11-04, user going to bed; edits matter most): 5 edits, 2 text-to-image prompts at 2 MP.
# Picks up after outfit + sign_text (Pika) were done and style_anime (Pika) was still running in ComfyUI.
cd ~ || exit 1
PY=~/ComfyUI/venv/bin/python
LOG=~/h3img/fizgig-ab.log
# the style_anime Pika job left in ComfyUI's queue when fizgig-ab.sh was stopped: wait, then keep its picture
while curl -s localhost:8188/queue | grep -q '"queue_running": \[\['; do sleep 5; done
cp "$(ls -t ~/ComfyUI/output/h3img/*.png | head -1)" ~/h3img/style_anime_ab_pika.png
echo "style_anime_ab_pika: (time not recorded, job finished after the first script was stopped)" >> $LOG
EDITS="outfit sign_text style_anime two_cat_in_shop fox_tavern"
T2I="t2i_portrait t2i_poster"
LORA=pika TAG=_ab_pika WRAP=1 MP=2 $PY h3img-test.py two_cat_in_shop fox_tavern >> $LOG 2>&1
LORA=turbo SAMPLER=er_sde STEPS=20 TAG=_ab_fiz WRAP=1 MP=2 $PY h3img-test.py $EDITS >> $LOG 2>&1
LORA=pika TAG=_ab_pika2 MP=2 $PY h3img-test.py $T2I >> $LOG 2>&1
LORA=turbo SAMPLER=er_sde STEPS=20 TAG=_ab_fiz2 MP=2 $PY h3img-test.py $T2I >> $LOG 2>&1
# page with whatever finished
mkdir -p ~/fizgig-page && python3 -I ~/fizgig-compare-page.py ~/fizgig-page/template.html >> $LOG 2>&1
echo ALL DONE >> $LOG
