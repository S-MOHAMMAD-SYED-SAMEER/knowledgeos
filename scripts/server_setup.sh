#!/usr/bin/env bash
# One-time setup for a fresh Ubuntu 24.04 LTS server (Phase 1: AWS EC2
# t4g.small, ARM). Read it before you run it. Then, on the server:
#
#   sudo bash scripts/server_setup.sh
#
# What it does, in order:
#   1. Installs pending updates, plus curl and git.
#   2. Automatic security updates (unattended-upgrades). When an update needs a
#      restart (usually a new kernel), the server restarts itself at 03:00 India
#      time; the containers come back on their own (restart: unless-stopped).
#   3. Docker Engine and the Compose plugin, from Docker's own apt repository
#      (Ubuntu's own `docker.io` package has no Compose v2 plugin).
#   4. Caps log size: Docker's default for any container (the compose file sets
#      the same for its own), and the system journal at 200 MB.
#   5. A 2 GB swap file: emergency memory on disk, so a short memory spike slows
#      the server down instead of the kernel killing the app.
#   6. Lets your login user run `docker` without sudo.
#
# Safe to run again: every step checks what is already there.
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "Run it with sudo: sudo bash scripts/server_setup.sh" >&2
  exit 1
fi

# shellcheck source=/dev/null
. /etc/os-release
if [[ ${ID} != "ubuntu" ]]; then
  echo "This script is written for Ubuntu (found: ${ID})." >&2
  exit 1
fi

APP_USER=${SUDO_USER:-ubuntu}
SWAP_FILE=/swapfile
SWAP_SIZE=2G
export DEBIAN_FRONTEND=noninteractive

step() { printf '\n==> %s\n' "$*"; }

step "1/6 Install pending updates"
apt-get update
apt-get -y upgrade
apt-get install -y ca-certificates curl git

step "2/6 Automatic security updates (unattended-upgrades)"
apt-get install -y unattended-upgrades
# Check for updates and install them every day; clean the package cache weekly.
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'EOF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
APT::Periodic::AutocleanInterval "7";
EOF
# Ubuntu's defaults already limit automatic installs to security updates. This
# file only adds: restart by itself when an update requires it, at a quiet hour.
# 21:30 UTC is 03:00 in India (IST, UTC+5:30); the server clock is UTC.
cat > /etc/apt/apt.conf.d/52knowledgeos-unattended-upgrades <<'EOF'
Unattended-Upgrade::Automatic-Reboot "true";
Unattended-Upgrade::Automatic-Reboot-Time "21:30";
Unattended-Upgrade::Remove-Unused-Kernel-Packages "true";
Unattended-Upgrade::Remove-Unused-Dependencies "true";
EOF
systemctl enable --now unattended-upgrades

step "3/6 Docker Engine and the Compose plugin"
if ! command -v docker >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  cat > /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${UBUNTU_CODENAME:-${VERSION_CODENAME}}
Components: stable
Signed-By: /etc/apt/keyrings/docker.asc
EOF
  apt-get update
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
else
  echo "Docker is already installed: $(docker --version)"
fi

step "4/6 Cap log sizes"
# A default for every container, including any started by hand with `docker run`.
mkdir -p /etc/docker
if [[ ! -f /etc/docker/daemon.json ]]; then
  cat > /etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "10m", "max-file": "3" }
}
EOF
  systemctl restart docker
else
  echo "/etc/docker/daemon.json already exists; left as it is."
fi
systemctl enable --now docker
mkdir -p /etc/systemd/journald.conf.d
cat > /etc/systemd/journald.conf.d/99-knowledgeos.conf <<'EOF'
[Journal]
SystemMaxUse=200M
EOF
systemctl restart systemd-journald

step "5/6 Swap file (${SWAP_SIZE})"
if ! grep -qx "${SWAP_FILE}" < <(swapon --show=NAME --noheadings); then
  if [[ ! -f ${SWAP_FILE} ]]; then
    fallocate -l "${SWAP_SIZE}" "${SWAP_FILE}"
    chmod 600 "${SWAP_FILE}"
    mkswap "${SWAP_FILE}"
  fi
  swapon "${SWAP_FILE}"
fi
grep -q "^${SWAP_FILE} " /etc/fstab || echo "${SWAP_FILE} none swap sw 0 0" >> /etc/fstab
# Use swap only when memory is really short, not as a habit.
echo "vm.swappiness=10" > /etc/sysctl.d/99-knowledgeos.conf
sysctl --quiet --system

step "6/6 Let ${APP_USER} run docker without sudo"
usermod -aG docker "${APP_USER}"

step "Done"
docker --version
docker compose version
free -h
swapon --show
systemctl is-active unattended-upgrades
echo
echo "Log out and back in (type 'exit', then ssh again) so '${APP_USER}' can use docker without sudo."
