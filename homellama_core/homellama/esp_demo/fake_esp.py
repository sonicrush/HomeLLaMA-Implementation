"""A pretend ESP32: connects to the MQTT broker and behaves exactly like the real board should,
printing its five LEDs instead of lighting them. Use it to test Home Assistant and HomeLLaMA
before the hardware exists, and as the reference for the firmware.

    pip install paho-mqtt
    python -m homellama.esp_demo fake                 # broker on this Mac (localhost:1883)
    python -m homellama.esp_demo fake --host 192.168.1.20

If the broker has a password: set MQTT_USERNAME and MQTT_PASSWORD in the terminal first; they are
never printed. Stop the real ESP (or this) before starting the other: both use the same topics.
"""
import os
import sys
import time

from . import AVAILABILITY, DEVICES, OFFLINE, FakeBoard


def bar(duty, width=10):
    filled = round(duty / 100 * width)
    return "#" * filled + "." * (width - filled)


def panel(board):
    lines = []
    for d in DEVICES:
        s = board.state[d["key"]]
        duty = board.led_duty(d["key"])
        extra = f" {s['level']:3d}%" if "level" in s else ""
        lines.append(f"  LED {d['led']}  [{bar(duty)}] {duty:3d}%   {d['name']:<20s} {s['state']:<8s}{extra}")
    return "\n".join(lines)


def run(host="localhost", port=1883, client_id="homellama-esp1-fake", quiet=False):
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        sys.exit("This needs paho-mqtt: pip install paho-mqtt")
    board = FakeBoard()
    try:                                                    # paho-mqtt 2.x
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except AttributeError:                                  # paho-mqtt 1.x
        client = mqtt.Client(client_id=client_id)
    user, password = os.environ.get("MQTT_USERNAME"), os.environ.get("MQTT_PASSWORD")
    if user:
        client.username_pw_set(user, password)
    client.will_set(AVAILABILITY, OFFLINE, qos=1, retain=True)

    def publish(msgs):
        for t, p in msgs:
            client.publish(t, p, qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties=None):
        code = getattr(reason_code, "value", reason_code)
        if code != 0:
            print(f"Broker refused the connection (code {reason_code}); check the host, port and login.")
            return
        for t in board.subscriptions():
            c.subscribe(t, qos=1)
        publish(board.boot())
        print(f"Connected to {host}:{port} as {client_id}. Waiting for commands (Ctrl-C stops).\n" + panel(board))

    def on_message(c, userdata, msg):
        payload = msg.payload.decode("utf-8", "replace")
        out = board.handle(msg.topic, payload)
        if out:
            publish(out)
            if not quiet:
                print(f"\n{time.strftime('%H:%M:%S')}  {msg.topic} = {payload}\n" + panel(board))

    client.on_connect, client.on_message = on_connect, on_message
    try:
        client.connect(host, port, keepalive=30)
    except OSError as e:
        sys.exit(f"Couldn't reach the MQTT broker at {host}:{port} ({e}). Is the Mosquitto container running?")
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.publish(AVAILABILITY, OFFLINE, qos=1, retain=True)
        client.disconnect()
        print("\nStopped; Home Assistant now shows the ESP devices as unavailable.")
