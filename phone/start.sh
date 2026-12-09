#!/bin/sh
# Launch WebDriverAgent on the connected iPhone and forward its ports (8100 HTTP, 9100 MJPEG).
# Ctrl-C stops both. Logs go to phone/wda.log.
set -e
WDA=${WDA:-$HOME/.appium/node_modules/appium-xcuitest-driver/node_modules/appium-webdriveragent}
UDID=${UDID:-$(idevice_id -l | head -1)}
LOG="$(dirname "$0")/wda.log"
[ -n "$UDID" ] || { echo "no iPhone connected"; exit 1; }

iproxy 8100:8100 9100:9100 -u "$UDID" >/dev/null 2>&1 &
PROXY=$!
trap 'kill $PROXY 2>/dev/null' EXIT INT TERM

echo "starting WebDriverAgent on $UDID (log: $LOG)"
xcodebuild -project "$WDA/WebDriverAgent.xcodeproj" -scheme WebDriverAgentRunner \
    -destination "id=$UDID" -allowProvisioningUpdates test >"$LOG" 2>&1 &
XB=$!
until grep -q ServerURLHere "$LOG" 2>/dev/null; do
    kill -0 $XB 2>/dev/null || { echo "xcodebuild exited; see $LOG"; exit 1; }
    sleep 1
done
echo "WebDriverAgent ready at http://localhost:8100 (stream on :9100)"
wait $XB
