#!/usr/bin/env bash
# Post-install setup for the V100 box (Ubuntu Server 24.04 LTS).
# Run on the server:  sudo bash v100-setup.sh
#
# Volta (V100, sm_70) constraints this script respects:
#   - NVIDIA driver branch 580 is the last one that supports Volta.
#   - It must be the proprietary (closed) kernel module; "-open" needs Turing+.
#   - CUDA 13 dropped Volta, so the toolkit is pinned to 12.x.
set -euo pipefail

# ---- toggles -------------------------------------------------------------
INSTALL_DRIVER=1
INSTALL_CUDA_TOOLKIT=1   # only needed to compile things (llama.cpp etc.); PyTorch/Ollama bundle their own runtime
CUDA_TOOLKIT_PKG=cuda-toolkit-12-9
INSTALL_DOCKER=1         # Docker + NVIDIA Container Toolkit
INSTALL_OLLAMA=1
OLLAMA_LISTEN_LAN=1      # expose Ollama on port 11434 to your LAN, not just localhost
GPU_POWER_LIMIT_W=""     # e.g. 200 to cap heat if cooling is marginal (V100 PCIe default is 250)
# --------------------------------------------------------------------------

[[ $EUID -eq 0 ]] || { echo "Run with sudo."; exit 1; }
TARGET_USER="${SUDO_USER:-$(logname 2>/dev/null || echo root)}"
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "==== $* ===="; }

step "Base packages"
apt-get update
apt-get -y full-upgrade
apt-get -y install build-essential git curl wget gnupg ca-certificates \
    htop nvtop lm-sensors pciutils tmux python3-venv python3-pip ubuntu-drivers-common

step "Checking the V100 is visible on the PCI bus"
if ! lspci -nn | grep -i nvidia; then
    echo "!! No NVIDIA device on the PCI bus. Check: Above 4G Decoding enabled in BIOS,"
    echo "!! EPS 8-pin power connected, card fully seated. Stopping here."
    exit 1
fi

if [[ $INSTALL_DRIVER == 1 ]]; then
    step "NVIDIA driver 580 (server branch, closed module, headless/compute only)"
    if mokutil --sb-state 2>/dev/null | grep -qi enabled; then
        echo "Note: Secure Boot is ON. Ubuntu's prebuilt signed modules should still load;"
        echo "if nvidia-smi fails after reboot, disable Secure Boot in BIOS."
    fi
    if ! ubuntu-drivers install --gpgpu nvidia:580-server; then
        echo "ubuntu-drivers failed, falling back to apt packages"
        apt-get -y install nvidia-headless-580-server
    fi
    apt-get -y install nvidia-utils-580-server
    systemctl enable nvidia-persistenced || true
fi

if [[ $INSTALL_CUDA_TOOLKIT == 1 ]]; then
    step "CUDA toolkit ($CUDA_TOOLKIT_PKG) from NVIDIA's repo"
    tmp=$(mktemp -d)
    wget -qO "$tmp/cuda-keyring.deb" \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
    dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
    # Keep NVIDIA's repo from ever replacing Ubuntu's 580 driver packages.
    cat > /etc/apt/preferences.d/nvidia-cuda-repo-no-drivers <<'EOF'
Package: nvidia-* libnvidia-* cuda-drivers* xserver-xorg-video-nvidia*
Pin: origin developer.download.nvidia.com
Pin-Priority: -1
EOF
    apt-get update
    apt-get -y install "$CUDA_TOOLKIT_PKG"
    cat > /etc/profile.d/cuda.sh <<'EOF'
export PATH=/usr/local/cuda/bin${PATH:+:$PATH}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
EOF
fi

if [[ $INSTALL_DOCKER == 1 ]]; then
    step "Docker + NVIDIA Container Toolkit"
    apt-get -y install docker.io docker-compose-v2
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update
    apt-get -y install nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
    usermod -aG docker "$TARGET_USER"
fi

if [[ $INSTALL_OLLAMA == 1 ]]; then
    step "Ollama"
    curl -fsSL https://ollama.com/install.sh | sh
    if [[ $OLLAMA_LISTEN_LAN == 1 ]]; then
        mkdir -p /etc/systemd/system/ollama.service.d
        cat > /etc/systemd/system/ollama.service.d/override.conf <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
EOF
        systemctl daemon-reload
        systemctl restart ollama || true
    fi
fi

if [[ -n $GPU_POWER_LIMIT_W ]]; then
    step "GPU power limit ${GPU_POWER_LIMIT_W}W (applied at every boot)"
    cat > /etc/systemd/system/gpu-power-limit.service <<EOF
[Unit]
Description=Cap V100 power limit
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pl ${GPU_POWER_LIMIT_W}

[Install]
WantedBy=multi-user.target
EOF
    systemctl enable gpu-power-limit.service
fi

step "Done"
cat <<EOF
Reboot now:  sudo reboot
Then check:
  nvidia-smi                                  # should list Tesla V100, driver 580.x
  nvidia-smi -q -d TEMPERATURE,PERFORMANCE    # watch temps; keep it well under the slowdown temp
  docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
  ollama run llama3.2 "hello"
Use CUDA 12.x images/wheels only; anything built for CUDA 13 won't run on the V100.
EOF
