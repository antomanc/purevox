#!/usr/bin/env bash
# Stop PureVox V4 virtual microphone and unload its PipeWire modules.
set -euo pipefail

MODULE_FILE="/tmp/purevox_v4_pw_modules.ids"
pkill -f "purevox-native --live" >/dev/null 2>&1 || true
pkill -f "voxpure_mic.py --live" >/dev/null 2>&1 || true
for mid in $(pactl list short modules 2>/dev/null | awk '/purevox_v4_(mic|bus)/ {print $1}'); do
  pactl unload-module "$mid" >/dev/null 2>&1 || true
done
rm -f "$MODULE_FILE" /tmp/purevox_v4_pw_module.id
echo "Unloaded PureVox V4 virtual mic."
