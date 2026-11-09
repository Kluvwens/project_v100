#!/bin/bash
# A/B 2026-11-04: our bot's H3 Pika (6 steps lcm) vs Fizgig H3 Still's recipe (larryvrh turbo v4 step600 EMA at
# 0.38, er_sde, 20 steps, simple), both on fl2va + SOL VAE, one frame, CFG 1, seed 42. Edits at 2 MP (the bot's
# size, = Fizgig's edit workflow), text to image at 2 and 3 MP (Fizgig: best from 3 MP up).
# Run on the server: bash ~/fizgig-ab.sh > ~/h3img/fizgig-ab.log 2>&1
cd ~ || exit 1
PY=~/ComfyUI/venv/bin/python
EDITS="outfit sign_text style_anime relight_snow two_cat_in_shop fox_tavern"
T2I="t2i_portrait t2i_bookshop t2i_poster t2i_fox t2i_tags_anthro t2i_short"
# the same setup back to back, so model loads happen once per block
LORA=pika TAG=_ab_pika WRAP=1 MP=2 $PY h3img-test.py $EDITS
LORA=turbo SAMPLER=er_sde STEPS=20 TAG=_ab_fiz WRAP=1 MP=2 $PY h3img-test.py $EDITS
LORA=pika TAG=_ab_pika2 MP=2 $PY h3img-test.py $T2I
LORA=pika TAG=_ab_pika3 MP=3 $PY h3img-test.py $T2I
LORA=turbo SAMPLER=er_sde STEPS=20 TAG=_ab_fiz2 MP=2 $PY h3img-test.py $T2I
LORA=turbo SAMPLER=er_sde STEPS=20 TAG=_ab_fiz3 MP=3 $PY h3img-test.py $T2I
echo ALL DONE
