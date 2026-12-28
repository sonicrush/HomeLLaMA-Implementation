# ESP32 LED demo

Five HomeLLaMA devices are LEDs on an ESP32. HomeLLaMA talks to Home Assistant as always; Home
Assistant talks to the ESP through a small MQTT message broker (Mosquitto) running next to it in
Docker:

    HomeLLaMA --REST--> Home Assistant --MQTT--> Mosquitto (port 1883) <--Wi-Fi--> ESP32 + 5 LEDs

The board is built and used in the demo (term paper, Fig. 7). For testing without it, a pretend ESP
on the Mac (`python -m homellama.esp_demo fake`) behaves exactly like the board. Run the app
with `--home esp` to use them; the evaluation and the normal demo keep using the old device list.

| LED | Device | Home Assistant entity | LED shows |
|---|---|---|---|
| 1 | Living room lights | `light.esp_living_room_light` | brightness (dimmable) |
| 2 | Bedroom light | `light.esp_bedroom_light` | brightness (dimmable) |
| 3 | Kitchen lights | `light.esp_kitchen_light` | brightness (dimmable) |
| 4 | Living room fan | `fan.esp_living_room_fan` | the fan's speed as brightness |
| 5 | Front door lock | `lock.esp_front_door` | on while unlocked (unlocking still asks "are you sure?", and guests can't) |

The other demo devices (blinds, TV, speakers, AC, garage, back door) stay as Home Assistant's
virtual demo devices.

## Part 1: set up the Mac (once)

All commands go in Terminal. `<ha>` stands for your Home Assistant container's name and `<config>`
for its config folder; step 2 finds both.

1. **Start the broker.**
   ```
   mkdir -p ~/homellama_mqtt/data
   cp ~/Projects/HomeLLaMA/homellama_core/homellama/esp_demo/mosquitto/mosquitto.conf ~/homellama_mqtt/
   docker run -d --name mosquitto --restart unless-stopped -p 1883:1883 \
     -v ~/homellama_mqtt/mosquitto.conf:/mosquitto/config/mosquitto.conf \
     -v ~/homellama_mqtt/data:/mosquitto/data eclipse-mosquitto:2
   ```
2. **Find Home Assistant's container and config folder.**
   ```
   docker ps --format '{{.Names}}   {{.Image}}'
   docker inspect <ha> --format '{{range .Mounts}}{{if eq .Destination "/config"}}{{.Source}}{{end}}{{end}}'
   ```
   The first line lists containers: `<ha>` is the one whose image says home-assistant. The second
   prints `<config>`.
3. **Add the five devices.**
   ```
   mkdir -p <config>/packages
   cp ~/Projects/HomeLLaMA/homellama_core/homellama/esp_demo/homeassistant/homellama_esp.yaml <config>/packages/
   ```
   Then open `<config>/configuration.yaml` in a text editor and add these two lines at the end:
   ```
   homeassistant:
     packages: !include_dir_named packages
   ```
   If the file already has a line `homeassistant:`, don't add a second one: put only the
   `  packages: !include_dir_named packages` line under the existing one, indented by two spaces.
4. **Check the config, then restart Home Assistant.**
   ```
   docker exec <ha> python -m homeassistant --script check_config -c /config
   docker restart <ha>
   ```
   The check should end without errors.
5. **Connect Home Assistant to the broker.** In Home Assistant's page: Settings, Devices & services,
   Add integration, search "MQTT", choose MQTT. Broker: `host.docker.internal`, port `1883`, leave the
   username and password empty, Submit. If it can't connect, use the Mac's IP address
   (`ipconfig getifaddr en0`) instead of `host.docker.internal`.
6. **Test with the pretend ESP.**
   ```
   cd ~/Projects/HomeLLaMA/training
   source .venv/bin/activate
   pip install paho-mqtt
   python -m homellama.esp_demo fake
   ```
   Leave it running. It prints the five LEDs and updates them on every command. In Home Assistant
   the five "ESP" devices now show as off (locked for the door); switch one and watch the terminal.
   In a second terminal:
   ```
   python -m homellama --home esp --check-ha
   python -m homellama --ui --execute --home esp
   ```
   The first should list every device as "found". Then say "turn on the kitchen lights" and watch
   LED 3 in the pretend ESP. Stop the pretend ESP (Ctrl-C) before the real board goes online.

## Turning the whole board off

Say or type **"turn off all ESP demo devices"** (also "switch off the ESP", "turn off all demo devices",
"ESP off"). Code answers this one itself, without the model: the three lights and the fan turn off and
the lock locks, so all five LEDs go dark. It still asks "are you satisfied?" first, like any plan, and
it isn't saved to anyone's profile. It works only with `--home esp`.

## Part 2: for the ESP firmware

The ESP only has to follow this contract; nothing in Home Assistant or HomeLLaMA changes.
`homellama/esp_demo/fake_esp.py` (with the `FakeBoard` class in `homellama/esp_demo/__init__.py`)
already does all of it in Python and is the reference.

**Connection**
- Wi-Fi: the same network as the Mac. Many university networks block devices from reaching each
  other; a phone hotspot that both join works.
- Broker: the Mac's IP address (on the Mac: `ipconfig getifaddr en0`), port 1883, no username or
  password. If the Mac's firewall asks, allow incoming connections for Docker.
- Client id: `homellama-esp1`.
- Last will: topic `homellama/esp1/availability`, payload `offline`, retained, QoS 1. Right after
  connecting, publish `online` there (retained). Home Assistant shows the five devices as
  unavailable whenever this says `offline`.
- Subscribe to `homellama/esp1/+/set` and `homellama/esp1/+/+/set`.
- After connecting, publish every state topic below once (retained), so Home Assistant knows where
  things stand. At power-up the lights and fan are off with a stored level of 100, and the door is
  locked.

**Topics.** Levels are whole percentages; publish states retained, QoS 1.

| LED | Device (Home Assistant entity) | Command topics (HA -> ESP) | State topics (ESP -> HA, retained) | LED shows |
|---|---|---|---|---|
| 1 | Living room lights (`light.esp_living_room_light`) | `homellama/esp1/living_room_light/set`: ON or OFF<br>`homellama/esp1/living_room_light/brightness/set`: 0-100 (0 means off) | `homellama/esp1/living_room_light/state`: ON or OFF<br>`homellama/esp1/living_room_light/brightness/state`: 0-100 (last level, kept while off) | brightness = the light's brightness, off when the light is off |
| 2 | Bedroom light (`light.esp_bedroom_light`) | `homellama/esp1/bedroom_light/set`: ON or OFF<br>`homellama/esp1/bedroom_light/brightness/set`: 0-100 (0 means off) | `homellama/esp1/bedroom_light/state`: ON or OFF<br>`homellama/esp1/bedroom_light/brightness/state`: 0-100 (last level, kept while off) | brightness = the light's brightness, off when the light is off |
| 3 | Kitchen lights (`light.esp_kitchen_light`) | `homellama/esp1/kitchen_light/set`: ON or OFF<br>`homellama/esp1/kitchen_light/brightness/set`: 0-100 (0 means off) | `homellama/esp1/kitchen_light/state`: ON or OFF<br>`homellama/esp1/kitchen_light/brightness/state`: 0-100 (last level, kept while off) | brightness = the light's brightness, off when the light is off |
| 4 | Living room fan (`fan.esp_living_room_fan`) | `homellama/esp1/living_room_fan/set`: ON or OFF<br>`homellama/esp1/living_room_fan/speed/set`: 0-100 (0 means off) | `homellama/esp1/living_room_fan/state`: ON or OFF<br>`homellama/esp1/living_room_fan/speed/state`: 0-100 (last speed, kept while off) | brightness = the fan's speed, off when the fan is off |
| 5 | Front door lock (`lock.esp_front_door`) | `homellama/esp1/front_door/set`: LOCK or UNLOCK | `homellama/esp1/front_door/state`: LOCKED or UNLOCKED | on while UNLOCKED, off while LOCKED |

**Rules for each command**
- `ON`: on, at the stored level. `OFF`: off; the stored level stays.
- A level of 1-100: on, at that level (store it). A level of 0: off.
- `LOCK` / `UNLOCK`: the state becomes `LOCKED` / `UNLOCKED`.
- After every command, publish that device's state topic (and its level topic, if it has one).
- Ignore anything else (an unknown topic or payload).
- Home Assistant may send a level and `ON` together for one request; the rules above handle both
  in either order.
- LED brightness: PWM duty = the level while on, 0 while off; LED 5 fully on while unlocked.
- Only one board (or the pretend ESP) may be online at a time: they share the same topics.

## Changing the devices

The devices are listed once, in `DEVICES` in `homellama/esp_demo/__init__.py`. After a change:
`python -m homellama.esp_demo regenerate` (rewrites the Home Assistant file and `devices/home_esp.json`),
copy `homellama_esp.yaml` to `<config>/packages/` again and restart Home Assistant.

## A password for the broker (optional)

`allow_anonymous true` in `mosquitto.conf` means anyone on the same Wi-Fi could switch the LEDs,
which is fine for a demo at home. If you want a username and password on the broker, ask in this
chat: it changes the broker's setup, Home Assistant's MQTT settings and the firmware together. The
pretend ESP already reads them from `MQTT_USERNAME` and `MQTT_PASSWORD`.
