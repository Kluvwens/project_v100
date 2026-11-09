#!/bin/bash
# Run once on the server (2026-11-09):   sudo bash ~/upgrades-off-remove-ollama.sh      (safe to run again)
#
# 1. Turns off automatic upgrades. The box now stays up for days, and an NVIDIA driver library upgraded under a
#    running system gives "driver/library version mismatch" for every new GPU process (the next ComfyUI start,
#    nvidia-smi in templog) until a reboot. Upgrade on purpose instead, with the bot queue empty:
#        sudo apt update && sudo apt full-upgrade && sudo reboot
#    The package lists still refresh daily, so "apt list --upgradable" shows what is waiting.
#    To undo: sudo rm /etc/apt/apt.conf.d/99-v100-no-auto-upgrades
# 2. Removes Ollama (unused: the LLM runs on the llama.cpp V100 fork in ~/llm; Ollama was also listening on
#    0.0.0.0:11434 without a password). Service, binary, libraries (2.3 GB), its model folder, its user and group.
#    ~/llm, ~/models/llm and start-llm.sh are not touched.
set -e
[[ $EUID -eq 0 ]] || { echo "run it with sudo: sudo bash $0"; exit 1; }

echo "== 1. automatic upgrades off"
# a later file wins over 20auto-upgrades, and a package update can't overwrite this one
cat > /etc/apt/apt.conf.d/99-v100-no-auto-upgrades <<'EOF'
// V100 box: no unattended upgrades (see setup/upgrades-off-remove-ollama.sh). Upgrade by hand, then reboot.
APT::Periodic::Unattended-Upgrade "0";
EOF
apt-config dump | grep -E 'APT::Periodic::(Unattended-Upgrade|Update-Package-Lists) '

echo "== 2. removing Ollama"
if [[ -d /usr/share/ollama ]]; then
    echo "its data folder: $(du -sh /usr/share/ollama | cut -f1), models: $(find /usr/share/ollama -path '*manifests*' -type f 2>/dev/null | wc -l)"
fi
systemctl disable --now ollama.service 2>/dev/null || true
rm -rf /etc/systemd/system/ollama.service /etc/systemd/system/ollama.service.d
rm -f /usr/local/bin/ollama
rm -rf /usr/local/lib/ollama
rm -rf /usr/share/ollama
id ollama >/dev/null 2>&1 && userdel ollama
getent group ollama >/dev/null && groupdel ollama
systemctl daemon-reload

echo "== result"
command -v ollama >/dev/null && echo "ollama is STILL on the PATH" || echo "ollama: gone"
ss -ltn | grep -q ':11434 ' && echo "port 11434 is STILL open" || echo "port 11434: closed"
df -h / | awk 'NR==2 {print "disk free: " $4}'
