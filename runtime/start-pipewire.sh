#!/usr/bin/env bash
# Launch PureVox V4 as a real-time PipeWire Virtual Microphone ("PureVox V4 Clean Mic")
# and set it as the default system microphone.
#
# Uses the native Blood engine (`purevox-native`, ~0.37 ms/hop 1-core CPU, 0 heap allocs/hop,
# direct libpulse-simple + ONNX Runtime C API) when available, with automatic Python fallback.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "${HOME}/.config/purevox/env" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/.config/purevox/env"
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

# 1. Internal bus sink (accepts playback stream without ever routing to headphones/speakers)
BUS_ID="$(pactl load-module module-null-sink \
  sink_name="${BUS_NAME}" \
  sink_properties='node.description="PureVox V4 Internal Bus" device.class=filter' \
  channel_map=mono \
  rate=48000)"

# 2. Virtual microphone source exposed cleanly to Discord, RustCord, Chrome, OBS, Superwhisper
MIC_ID="$(pactl load-module module-remap-source \
  master="${BUS_NAME}.monitor" \
  source_name="${MIC_NAME}" \
  source_properties='node.description="PureVox V4 Clean Mic"' \
  channels=1 \
  channel_map=mono \
  rate=48000)"

printf '%s\n%s\n' "$MIC_ID" "$BUS_ID" > "$MODULE_FILE"
pactl set-default-source "${MIC_NAME}" >/dev/null 2>&1 || true

# Background link-guard: blocks screen-share capture or speaker/HDMI moves on purevox_v4_internal_out
(
  while true; do
    # 1. Unlink any stray capture/sink on any purevox_v4_internal_out port (MONO, FL, FR)
    pw-link -l 2>/dev/null | awk '
      /^[^ ]/ { cur = $0; in_src = ($0 ~ /^purevox_v4_internal_out:output_/) }
      in_src && /\|->/ {
        dst = $0
        sub(/^.*\|-> */, "", dst)
        if (dst != "" && dst != "purevox_v4_bus:playback_MONO") print cur "\t" dst
      }
    ' | while IFS=$'\t' read -r src dst; do
      pw-link -d "$src" "$dst" >/dev/null 2>&1 || true
      echo "[link-guard] Unlinked stray '${dst}' from ${src}"
    done
    # 2. If purevox_v4_internal_out was ever moved off purevox_v4_bus, force it back immediately
    bus_id="$(pactl list short sinks 2>/dev/null | awk '$2 == "purevox_v4_bus" {print $1; exit}')"
    if [ -n "$bus_id" ]; then
      pactl list sink-inputs 2>/dev/null | awk -v bid="$bus_id" '
        /^Sink Input #/ { id = substr($3, 2); sink = ""; is_pv = 0 }
        /^\tSink: / { sink = $2 }
        /application\.name = "purevox_v4_internal_out"/ { is_pv = 1 }
        is_pv && sink != "" && sink != bid { print id; is_pv = 0 }
      ' | while IFS= read -r si; do
        pactl move-sink-input "$si" purevox_v4_bus >/dev/null 2>&1 || true
        echo "[link-guard] Re-pinned sink-input #${si} back to purevox_v4_bus"
      done
    fi
    sleep 2
  done
) &
GUARD_PID=$!

cleanup() {
  kill "$GUARD_PID" >/dev/null 2>&1 || true
  echo "Stopping PureVox V4 virtual mic (modules ${MIC_ID}, ${BUS_ID})..."
  pactl unload-module "$MIC_ID" >/dev/null 2>&1 || true
  pactl unload-module "$BUS_ID" >/dev/null 2>&1 || true
  rm -f "$MODULE_FILE"
}
trap cleanup EXIT INT TERM

resolve_hw_mic() {
  local pref="${1:-auto}"
  local strict="${2:-0}"
  local hw
  hw="$(pactl list short sources 2>/dev/null | awk '{print $2}' | grep -vE '\.monitor$|easyeffects|purevox' || true)"
  if [ -n "$pref" ] && [ "$pref" != "auto" ]; then
    local match
    match="$(printf '%s\n' "$hw" | grep -iF "$pref" | head -n1 || true)"
    if [ -n "$match" ]; then
      printf '%s' "$match"
      return 0
    fi
    if [ "$strict" = "1" ]; then
      return 1
    fi
  fi
  for kw in OmniVision Apple USB usb alsa_input; do
    local m
    m="$(printf '%s\n' "$hw" | grep -F "$kw" | head -n1 || true)"
    if [ -n "$m" ]; then
      printf '%s' "$m"
      return 0
    fi
  done
  printf '%s' "$(printf '%s\n' "$hw" | head -n1)"
}

wait_for_hw_mic() {
  local pref="${1:-auto}"
  local mic=""
  # First wait up to 10s for the explicitly preferred USB mic to finish WirePlumber boot enumeration
  if [ -n "$pref" ] && [ "$pref" != "auto" ]; then
    for _ in $(seq 1 20); do
      mic="$(resolve_hw_mic "$pref" 1 || true)"
      if [ -n "$mic" ]; then
        printf '%s' "$mic"
        return 0
      fi
      sleep 0.5
    done
  fi
  # Otherwise wait up to 20s for ANY real physical hardware microphone (never return empty!)
  for _ in $(seq 1 40); do
    mic="$(resolve_hw_mic "$pref" 0 || true)"
    if [ -n "$mic" ]; then
      printf '%s' "$mic"
      return 0
    fi
    sleep 0.5
  done
  return 1
}

VOICEPRINT_ARG=""
if [ $# -ge 1 ] && [ -n "$1" ]; then
  VOICEPRINT_ARG="$1"
elif [ "${PUREVOX_MODE:-blind}" = "enrolled" ] && [ -f "${PUREVOX_VOICEPRINT:-${HOME}/.config/purevox/voiceprint.npy}" ]; then
  VOICEPRINT_ARG="${PUREVOX_VOICEPRINT:-${HOME}/.config/purevox/voiceprint.npy}"
fi

# Wait for real hardware mic before starting (prevents boot race / self-loop on purevox_v4_mic!)
HW_MIC="$(wait_for_hw_mic "${PUREVOX_INPUT_MIC:-auto}")" || {
  echo "ERROR: No physical hardware microphone appeared after 30s; exiting so systemd retries." >&2
  exit 1
}

# Re-apply Apple USB-C non-clipping hardware gain now that USB audio is guaranteed enumerated
USB_CARD="$(aplay -l 2>/dev/null | grep -i "USB-C" | head -n1 | sed -E 's/card ([0-9]+):.*/\1/' || true)"
if [ -n "$USB_CARD" ]; then
  amixer -c "$USB_CARD" cset numid=6 60 >/dev/null 2>&1 || true
fi

# Prefer native Blood engine (~0.37 ms/hop, 0 heap allocs/hop, zero Python!)
if [ -x "${SCRIPT_DIR}/purevox-native" ]; then
  if [ -n "$VOICEPRINT_ARG" ]; then
    MODEL_PATH="${APP_ROOT}/models/voxpure_v4_enrolled_step.onnx"
    echo "Active PipeWire Default Mic: 'PureVox V4 Clean Mic' (engine=blood-native, mode=enrolled, hw=${HW_MIC})"
    exec "${SCRIPT_DIR}/purevox-native" --live --model "$MODEL_PATH" --voiceprint "$VOICEPRINT_ARG" --input-mic "$HW_MIC" --virtual-sink "${BUS_NAME}"
  else
    MODEL_PATH="${APP_ROOT}/models/voxpure_v4_blind_step.onnx"
    echo "Active PipeWire Default Mic: 'PureVox V4 Clean Mic' (engine=blood-native, mode=blind, hw=${HW_MIC})"
    exec "${SCRIPT_DIR}/purevox-native" --live --model "$MODEL_PATH" --input-mic "$HW_MIC" --virtual-sink "${BUS_NAME}"
  fi
fi

# Fallback to Python runtime if purevox-native is not built
PYTHON_BIN="${PUREVOX_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "${APP_ROOT}/.venv/bin/python" ]; then
    PYTHON_BIN="${APP_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
EXTRA_ARGS=(--input-mic "${PUREVOX_INPUT_MIC:-auto}")
[ -n "$VOICEPRINT_ARG" ] && EXTRA_ARGS+=(--voiceprint "$VOICEPRINT_ARG")
echo "Active PipeWire Default Mic: 'PureVox V4 Clean Mic' (engine=python, mode=${VOICEPRINT_ARG:+enrolled}${VOICEPRINT_ARG:-blind})"
exec "$PYTHON_BIN" "${SCRIPT_DIR}/voxpure_mic.py" --live --virtual-sink "${BUS_NAME}" "${EXTRA_ARGS[@]}"
