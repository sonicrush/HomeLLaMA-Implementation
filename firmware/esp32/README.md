# ESP32 firmware

Arduino sketch for the five-LED board used in the demo (classic 30-pin ESP32 development board).

| LED | GPIO | Device | Shows |
|---|---|---|---|
| 1 | 25 | Living room lights | brightness (PWM, 5 kHz, 8-bit) |
| 2 | 26 | Bedroom light | brightness (PWM) |
| 3 | 27 | Kitchen lights | brightness (PWM) |
| 4 | 32 | Living room fan | fan speed as brightness |
| 5 | 33 | Front door lock | on while unlocked |

Each LED is wired through a 470 Ω resistor (about 3 mA).

* Toolchain: Arduino IDE with the ESP32 core 3.3.12 and the `arduino-mqtt` library 2.6.0.
* MQTT topics: `homellama/esp1/<device>/set` (commands) and `homellama/esp1/<device>/state`
  (retained states, QoS 1), broker on port 1883; a last-will message marks the board offline.
* Network: the ESP32 supports 2.4 GHz only; the demo uses a phone hotspot and finds the laptop by mDNS.

## Setup

1. Copy `secrets.h.example` to `secrets.h` and fill in the Wi-Fi name and password.
   `secrets.h` is listed in `.gitignore` and must never be committed.
2. Open the sketch in the Arduino IDE, select the ESP32 board and upload.
3. Home Assistant's MQTT entities for the board are in
   `homellama_core/homellama/esp_demo/homeassistant/homellama_esp.yaml`; see
   `homellama_core/ESP_DEMO.md`.
