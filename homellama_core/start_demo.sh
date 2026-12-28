#!/bin/bash
# HomeLLaMA demo: starts everything after the Mac was turned off, in one go.
#
#   start_demo.sh                  the full demo: real devices, ESP board, phone page
#   start_demo.sh --dry-run        show the actions but don't switch real devices
#   start_demo.sh --no-esp         the usual demo devices instead of the ESP board's LEDs
#   start_demo.sh --pretend-esp    also run the pretend ESP (to test without the board)
#   start_demo.sh --no-phones      no phone page and no Tailscale Funnel
#   start_demo.sh -- --cloud off   anything after -- goes to python -m homellama as it is
#
# Steps: Docker (Home Assistant + the MQTT broker), Tailscale Funnel, keep the Mac awake, then
# HomeLLaMA with the Mac page and the phone page. The phone link and its QR code are on the Mac
# page, under Phones. Ctrl+C stops HomeLLaMA and closes the Funnel link; Docker keeps running.

set -u

# ---- settings: change these if your folders or container names differ ----
TRAINING="$HOME/Projects/HomeLLaMA/training"
HA_CONTAINER="homeassistant"
MQTT_CONTAINER="mosquitto"
HA_URL="http://127.0.0.1:8123"
PHONE_PORT=8766

# A double-clicked script doesn't read your shell's settings, so add the usual places for docker etc.
export PATH="/usr/local/bin:/opt/homebrew/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"

EXECUTE=1; ESP=1; PRETEND=0; PHONES=1; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) EXECUTE=0 ;;
    --no-esp) ESP=0 ;;
    --pretend-esp) PRETEND=1 ;;
    --no-phones) PHONES=0 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1 (see start_demo.sh --help)"; exit 1 ;;
  esac
  shift
done

step() { printf '\n\033[1m%s\033[0m\n' "$1"; }
wait_for() {   # wait_for SECONDS "what" command ...  -> 0 once the command succeeds
  local seconds=$1 what=$2 i
  shift 2
  for ((i = 0; i < seconds; i += 2)); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 2
  done
  echo "  $what didn't answer within $seconds s."
  return 1
}

step "1/5  Docker: Home Assistant and the MQTT broker"
if ! command -v docker >/dev/null 2>&1; then
  echo "  Docker isn't installed or can't be found. Install Docker Desktop, then run this again."
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "  Starting Docker Desktop..."
  open -ga Docker
  wait_for 180 "Docker" docker info || exit 1
fi
for c in "$MQTT_CONTAINER" "$HA_CONTAINER"; do
  if docker start "$c" >/dev/null 2>&1; then
    echo "  $c is running."
  else
    echo "  Couldn't start the container \"$c\". Has it been created? (ESP_DEMO.md, part 1)"
  fi
done
echo "  Waiting for Home Assistant (it can take a minute after a restart)..."
wait_for 180 "Home Assistant" curl -s -o /dev/null "$HA_URL" && echo "  Home Assistant is up."

TS=""
if [ "$PHONES" = 1 ]; then
  step "2/5  Tailscale Funnel: the phone link"
  for t in tailscale /Applications/Tailscale.app/Contents/MacOS/Tailscale; do
    if command -v "$t" >/dev/null 2>&1; then TS="$t"; break; fi
  done
  if [ -z "$TS" ]; then
    echo "  Tailscale isn't installed, so phones can't reach the page (REMOTE.md, part 1)."
  else
    open -ga Tailscale 2>/dev/null
    if wait_for 30 "Tailscale" "$TS" status; then
      if "$TS" funnel --bg --https=443 "$PHONE_PORT"; then
        echo "  Funnel is on: phones can reach the phone page."
      else
        echo "  Funnel didn't start. Try it by hand: tailscale funnel --bg --https=443 $PHONE_PORT"
      fi
    else
      echo "  Tailscale isn't signed in. Open the Tailscale app and sign in, then run this again."
      TS=""
    fi
  fi
else
  step "2/5  Phones: skipped (--no-phones)"
fi

step "3/5  Keeping the Mac awake while the demo runs"
caffeinate -dis -w $$ &
echo "  OK. Keep it plugged in, with the lid open."

step "4/5  Python environment"
if ! cd "$TRAINING" 2>/dev/null; then
  echo "  Can't find $TRAINING. Change TRAINING at the top of this script."
  exit 1
fi
if [ ! -f .venv/bin/activate ]; then
  echo "  There's no .venv in $TRAINING."
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "  $(python --version) from $TRAINING/.venv"

PRETEND_PID=""
cleanup() {
  trap - EXIT INT TERM HUP
  if [ -n "$PRETEND_PID" ]; then kill "$PRETEND_PID" 2>/dev/null; fi
  if [ -n "$TS" ]; then
    "$TS" funnel --bg --https=443 off >/dev/null 2>&1 || "$TS" funnel reset >/dev/null 2>&1
    echo "Funnel is off: the phone link doesn't open any more."
  fi
  echo "HomeLLaMA stopped. Docker is still running; quit Docker Desktop to stop Home Assistant and the broker."
}
trap cleanup EXIT
trap 'exit 130' INT TERM
trap 'exit 129' HUP

if [ "$PRETEND" = 1 ]; then
  python -m homellama.esp_demo fake --quiet &
  PRETEND_PID=$!
  echo "  The pretend ESP is running; the LED board on the phone page follows it."
fi

ARGS=(--ui)
if [ "$PHONES" = 1 ]; then ARGS+=(--remote); fi
if [ "$EXECUTE" = 1 ]; then ARGS+=(--execute); fi
if [ "$ESP" = 1 ]; then ARGS+=(--home esp); fi
ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})

step "5/5  HomeLLaMA: python -m homellama ${ARGS[*]}"
if [ "$PHONES" = 1 ]; then
  echo "  The Mac page opens in your browser. The phone link and its QR code are there, under Phones."
else
  echo "  The Mac page opens in your browser."
fi
echo "  Press Ctrl+C here to stop."
python -m homellama "${ARGS[@]}"
