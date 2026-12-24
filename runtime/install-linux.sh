#!/usr/bin/env bash
# One-command installer for PureVox V4 on Linux (PipeWire)
# Installs standalone runtime (~80 MB, zero PyTorch) into ~/.local/share/purevox-v4,
# installs the `purevox` CLI into ~/.local/bin/purevox, and enables the systemd user service.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR="${HOME}/.local/share/purevox-v4"
CONFIG_DIR="${HOME}/.config/purevox"
BIN_DIR="${HOME}/.local/bin"
SYSTEMD_DIR="${HOME}/.config/systemd/user"

mkdir -p "$INSTALL_DIR" "$CONFIG_DIR" "$BIN_DIR" "$SYSTEMD_DIR"
cp -a "${REPO_ROOT}/models" "${REPO_ROOT}/runtime" "${INSTALL_DIR}/"
chmod +x "${INSTALL_DIR}/runtime/"*.sh "${INSTALL_DIR}/runtime/"*.py

if [ ! -x "${INSTALL_DIR}/.venv/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv "${INSTALL_DIR}/.venv"
    uv pip install --python "${INSTALL_DIR}/.venv/bin/python" numpy onnxruntime soundfile scipy
  else
    python3 -m venv "${INSTALL_DIR}/.venv"
    "${INSTALL_DIR}/.venv/bin/pip" install --quiet numpy onnxruntime soundfile scipy
  fi
fi

if [ ! -f "${CONFIG_DIR}/env" ]; then
  cat > "${CONFIG_DIR}/env" <<EOF
PUREVOX_MODE=blind
PUREVOX_INPUT_MIC=auto
PUREVOX_VOICEPRINT=${CONFIG_DIR}/voiceprint.npy
EOF
fi

cat > "${SYSTEMD_DIR}/purevox-v4.service" <<EOF
[Unit]
Description=PureVox V4 Real-Time Speech Enhancement Virtual Microphone
After=pipewire.service pipewire-pulse.service wireplumber.service
Wants=pipewire.service pipewire-pulse.service wireplumber.service

[Service]
Type=simple
ExecStart=${INSTALL_DIR}/runtime/start-pipewire.sh
ExecStopPost=${INSTALL_DIR}/runtime/stop-pipewire.sh
Restart=on-failure
RestartSec=2
Nice=-5

[Install]
WantedBy=default.target
EOF

cat > "${BIN_DIR}/purevox" <<'CLIEOF'
#!/usr/bin/env bash
set -euo pipefail
ENV_FILE="${HOME}/.config/purevox/env"
APP_ROOT="${HOME}/.local/share/purevox-v4"
PY="${APP_ROOT}/.venv/bin/python"

mkdir -p "$(dirname "$ENV_FILE")"
[ -f "$ENV_FILE" ] || cat > "$ENV_FILE" <<EOF
PUREVOX_MODE=blind
PUREVOX_INPUT_MIC=auto
PUREVOX_VOICEPRINT=${HOME}/.config/purevox/voiceprint.npy
EOF

set_kv() {
  local key="$1" val="$2"
  if grep -q "^${key}=" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${val}|" "$ENV_FILE"
  else
    echo "${key}=${val}" >> "$ENV_FILE"
  fi
}

cmd="${1:-status}"
case "$cmd" in
  status)
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    echo "Service : $(systemctl --user is-active purevox-v4.service 2>/dev/null || true)"
    echo "Mode    : ${PUREVOX_MODE:-blind}"
    echo "Input   : ${PUREVOX_INPUT_MIC:-auto}"
    echo "Default : $(pactl get-default-source 2>/dev/null || true)"
    echo "Voiceprint: ${PUREVOX_VOICEPRINT:-none} ($( [ -f "${PUREVOX_VOICEPRINT:-}" ] && echo present || echo missing ))"
    journalctl --user -u purevox-v4.service -n 5 --no-pager 2>/dev/null || true
    ;;
  mode)
    m="${2:-}"
    if [ "$m" != "blind" ] && [ "$m" != "enrolled" ]; then
      echo "Usage: purevox mode blind|enrolled" >&2; exit 1
    fi
    set_kv "PUREVOX_MODE" "$m"
    systemctl --user restart purevox-v4.service
    echo "Switched PureVox V4 mode -> $m"
    ;;
  mic)
    target="${2:-auto}"
    set_kv "PUREVOX_INPUT_MIC" "$target"
    systemctl --user restart purevox-v4.service
    echo "Switched PureVox V4 input mic -> $target"
    ;;
  enroll)
    arg="${2:-4}"
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    vp="${PUREVOX_VOICEPRINT:-${HOME}/.config/purevox/voiceprint.npy}"
    if [ -f "$arg" ]; then
      "$PY" "${APP_ROOT}/runtime/enroll.py" --wav "$arg" --out "$vp"
    else
      hw="$("$PY" -c "import sys; sys.path.insert(0, '${APP_ROOT}/runtime'); import voxpure_mic as vm; print(vm.resolve_hardware_mic('${PUREVOX_INPUT_MIC:-auto}', 'purevox_v4_mic'))")"
      "$PY" "${APP_ROOT}/runtime/enroll.py" --record "$arg" --target-mic "$hw" --out "$vp"
    fi
    set_kv "PUREVOX_MODE" "enrolled"
    systemctl --user restart purevox-v4.service
    echo "Enrolled voiceprint and enabled ENROLLED mode!"
    ;;
  restart) systemctl --user restart purevox-v4.service ;;
  stop) systemctl --user stop purevox-v4.service ;;
  logs) journalctl --user -u purevox-v4.service -f ;;
  *) echo "Usage: purevox {status|mode blind|enrolled|mic <name|auto>|enroll [secs|wav]|restart|stop|logs}" >&2; exit 1 ;;
esac
CLIEOF
chmod +x "${BIN_DIR}/purevox"

systemctl --user daemon-reload
systemctl --user enable --now purevox-v4.service
echo "PureVox V4 installed and active as your default PipeWire microphone!"
echo "Run 'purevox status' or 'purevox enroll 4' to activate Personalized Voice Isolation."
