#!/usr/bin/env bash
# ComfyUI on the 16 GB V100 (:8189, tmux "comfy16"). Same as: CARD=16 bash ~/start-comfy.sh
CARD=16 exec bash ~/start-comfy.sh "$@"
