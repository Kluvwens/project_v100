#!/usr/bin/env bash
# (Re)start ninfer-serve in lean text-only mode (no vision, --partial-ram-residency):
# ~15 GiB host RAM (4 of it for saved chats) and ~12 s boot instead of ~24 GiB RAM / ~21 s with --vision.
# Thin wrapper around start-ninfer.sh so all model/context/MTP flags stay in sync.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION=0 exec bash "$SCRIPT_DIR/start-ninfer.sh" "$@"
