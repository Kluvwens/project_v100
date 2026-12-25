#!/bin/bash
# test helper: stops the LLM engine under test when free RAM falls below 4 GB
while sleep 0.3; do read -r _ a _ < <(grep MemAvailable /proc/meminfo); if [ "$a" -lt 4000000 ]; then pkill -9 -x ninfer-serve; pkill -9 -x llama-server; echo "$(date +%T) stopped the engine at $a kB free"; sleep 5; fi; done
