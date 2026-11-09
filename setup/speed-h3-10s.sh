#!/bin/bash
# 10 s H3 SPEED A/B (2026-11-06): stock vs 2 / 3 of 6 steps at half size, same prompt and seed as the 5 s run.
for v in base m2 m3; do LENGTH=243 TAG=10s ~/ComfyUI/venv/bin/python ~/speed-test.py h3 $v 42 2>&1 | tail -1; done
echo ALL DONE
