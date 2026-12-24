#!/usr/bin/env bash
# Launch PureVox V4 as a real-time PipeWire Virtual Microphone ("PureVox V4 Clean Mic")
# and set it as the default system microphone.
#
# Architecture (zero headphone bleed, 100% deterministic PipeWire routing):
#   Physical Mic -> pw-cat --record --raw -> PureVox V4 ONNX (1 CPU core, ~0.8 ms/hop)
#     -> pw-cat --playback --raw --target purevox_v4_bus (Audio/Sink)
#     -> purevox_v4_bus.monitor -> module-remap-source -> purevox_v4_mic (Audio/Source)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "${HOME}/.config/purevox/env" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/.config/purevox/env"
fi

PYTHON_BIN="${PUREVOX_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "${APP_ROOT}/.venv/bin/python" ]; then
    PYTHON_BIN="${APP_ROOT}/.venv/bin/python"
  elif [ -x "${APP_ROOT}/../.venv/bin/python" ]; then
    PYTHON_BIN="${APP_ROOT}/../.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

BUS_NAME="purevox_v4_bus"
MIC_NAME="purevox_v4_mic"
MODULE_FILE="/tmp/purevox_v4_pw_modules.ids"

# Clean up any stale PureVox modules first
for mid in $(pactl list short modules 2>/dev/null | awk '/purevox_v4_(mic|bus)/ {print $1}'); do
  pactl unload-module "$mid" >/dev/null 2>&1 || true
done
rm -f "$MODULE_FILE"

# Keep Apple USB-C adapter hardware mic gain at non-clipping level if connected
USB_CARD="$(aplay -l 2>/dev/null | grep -i "USB-C" | head -n1 | sed -E 's/card ([0-9]+):.*/\1/' || true)"
if [ -n "$USB_CARD" ]; then
  amixer -c "$USB_CARD" cset numid=6 60 >/dev/null 2>&1 || true
fi

# 1. Hidden internal bus sink (accepts pw-cat --playback without ever routing to speakers/headphones)
BUS_ID="$(pactl load-module module-null-sink \
  sink_name="${BUS_NAME}" \
  sink_properties='node.description="PureVox V4 Internal Bus" device.class=filter' \
  channel_map=mono \
  rate=48000)"

# 2. Virtual microphone source exposed cleanly to Discord, Chrome, OBS, Superwhisper, etc.
MIC_ID="$(pactl load-module module-remap-source \
  master="${BUS_NAME}.monitor" \
  source_name="${MIC_NAME}" \
  source_properties='node.description="PureVox V4 Clean Mic"' \
  channels=1 \
  channel_map=mono \
  rate=48000)"

printf '%s\n%s\n' "$MIC_ID" "$BUS_ID" > "$MODULE_FILE"

# Set PureVox V4 as the default microphone
pactl set-default-source "${MIC_NAME}" >/dev/null 2>&1 || true

cleanup() {
  echo "Stopping PureVox V4 virtual mic (modules ${MIC_ID}, ${BUS_ID})..."
  pactl unload-module "$MIC_ID" >/dev/null 2>&1 || true
  pactl unload-module "$BUS_ID" >/dev/null 2>&1 || true
  rm -f "$MODULE_FILE"
}
trap cleanup EXIT INT TERM

EXTRA_ARGS=(--input-mic "${PUREVOX_INPUT_MIC:-auto}")
VOICEPRINT_ARG=""
if [ $# -ge 1 ] && [ -n "$1" ]; then
  VOICEPRINT_ARG="$1"
elif [ "${PUREVOX_MODE:-blind}" = "enrolled" ] && [ -f "${PUREVOX_VOICEPRINT:-${HOME}/.config/purevox/voiceprint.npy}" ]; then
  VOICEPRINT_ARG="${PUREVOX_VOICEPRINT:-${HOME}/.config/purevox/voiceprint.npy}"
fi

if [ -n "$VOICEPRINT_ARG" ]; then
  EXTRA_ARGS+=(--voiceprint "$VOICEPRINT_ARG")
fi

echo "Active PipeWire Default Mic: 'PureVox V4 Clean Mic' (mode=${VOICEPRINT_ARG:+enrolled}${VOICEPRINT_ARG:-blind})"
exec "$PYTHON_BIN" "${SCRIPT_DIR}/voxpure_mic.py" --live --virtual-sink "${BUS_NAME}" "${EXTRA_ARGS[@]}"
