#!/bin/bash
for v in base m2 m3; do ~/ComfyUI/venv/bin/python ~/speed-test.py h3 $v 42 2>&1 | tail -1; done
echo ALL DONE
