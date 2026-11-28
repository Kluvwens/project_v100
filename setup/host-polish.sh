#!/usr/bin/env bash
# Host polish for v100.local (run once with sudo):
#   ssh -t alara@v100.local "sudo bash ~/host-polish.sh"
# 1. Disable unused docker + containerd services (nothing on this box uses Docker).
# 2. Allow alara to run `systemctl restart v100-bot` without a password so deploys don't log USR1 "crashes".
# 3. Add public fallback DNS (1.1.1.1, 9.9.9.9) in systemd-resolved without touching /etc/netplan/60-wifi.yaml.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Run with sudo: sudo bash $0"; exit 1; }

echo "== 1. Disable unused docker / containerd =="
for unit in docker.service docker.socket containerd.service; do
    if systemctl list-unit-files "$unit" --no-legend 2>/dev/null | grep -q "$unit"; then
        systemctl disable --now "$unit" || true
        echo "disabled $unit (active=$(systemctl is-active "$unit" 2>/dev/null || true))"
    fi
done

echo "== 2. Narrow sudoers rule for clean v100-bot restarts =="
SUDOERS_DST=/etc/sudoers.d/v100-bot
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<'EOF'
# Allow clean bot deploys without USR1 crash-restart noise in journalctl
alara ALL=(root) NOPASSWD: /usr/bin/systemctl restart v100-bot
EOF
chmod 0440 "$TMP"
visudo -cf "$TMP"
mv "$TMP" "$SUDOERS_DST"
chown root:root "$SUDOERS_DST"
echo "installed $SUDOERS_DST"

echo "== 3. Add fallback DNS via systemd-resolved drop-in =="
mkdir -p /etc/systemd/resolved.conf.d
cat > /etc/systemd/resolved.conf.d/99-v100-dns.conf <<'EOF'
[Resolve]
DNS=1.1.1.1 9.9.9.9
FallbackDNS=1.0.0.1 8.8.8.8
EOF
chmod 0644 /etc/systemd/resolved.conf.d/99-v100-dns.conf
systemctl restart systemd-resolved
resolvectl status | grep -E 'Global|Current DNS|DNS Servers|Link 3' | head -12
getent hosts discord.com | head -2
echo "host-polish complete."
