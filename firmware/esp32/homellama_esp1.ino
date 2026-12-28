// HomeLLaMA ESP32 LED demo (board "esp1")
// Library needed: "MQTT" by Joel Gaehwiler (Arduino IDE > Library Manager)

#include <WiFi.h>
#include <ESPmDNS.h>
#include <MQTT.h>

#include "secrets.h"  // Wi-Fi details and the Mac's name: edit them in secrets.h

// The ESP32 finds the Mac by name (MAC_NAME), so a new address on another
// network or hotspot is no problem. Only if that fails, put the Mac's address
// here (on the Mac: ipconfig getifaddr en0). Empty means not used.
const char* BROKER_IP   = "";
const int   BROKER_PORT = 1883;
const char* CLIENT_ID   = "homellama-esp1";
const char* AVAILABILITY_TOPIC = "homellama/esp1/availability";
const String BASE = "homellama/esp1/";

// The four dimmable devices: LEDs 1 to 4.
struct Dimmer {
  const char* name;       // device name in the topics
  const char* levelName;  // "brightness" for lights, "speed" for the fan
  int pin;
  bool on;
  int level;              // 1-100, kept while off
  bool changed;           // state must be published
};

Dimmer dimmers[] = {
  {"living_room_light", "brightness", 25, false, 100, false},  // LED 1
  {"bedroom_light",     "brightness", 26, false, 100, false},  // LED 2
  {"kitchen_light",     "brightness", 27, false, 100, false},  // LED 3
  {"living_room_fan",   "speed",      32, false, 100, false},  // LED 4
};
const int DIMMER_COUNT = sizeof(dimmers) / sizeof(dimmers[0]);

// LED 5: the front door, on while unlocked.
const int DOOR_PIN = 33;
bool doorUnlocked = false;
bool doorChanged  = false;

const int PWM_FREQ = 5000;
const int PWM_BITS = 8;  // duty 0-255

WiFiClient net;
MQTTClient mqtt(256);
unsigned long lastAttempt = 0;
bool wifiWasUp = false;

// ---------- LEDs ----------

void setupPwm(int i) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(dimmers[i].pin, PWM_FREQ, PWM_BITS);
#else
  ledcSetup(i, PWM_FREQ, PWM_BITS);
  ledcAttachPin(dimmers[i].pin, i);
#endif
}

void showDimmer(int i) {
  int duty = dimmers[i].on ? dimmers[i].level * 255 / 100 : 0;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(dimmers[i].pin, duty);
#else
  ledcWrite(i, duty);
#endif
}

void showDoor() {
  digitalWrite(DOOR_PIN, doorUnlocked ? HIGH : LOW);
}

// ---------- Commands from Home Assistant ----------

// Whole number 0-100, or -1 if the text is anything else.
int parseLevel(const String& text) {
  if (text.length() == 0 || text.length() > 3) return -1;
  for (unsigned int i = 0; i < text.length(); i++) {
    if (text[i] < '0' || text[i] > '9') return -1;
  }
  int value = text.toInt();
  return value <= 100 ? value : -1;
}

// The MQTT library must not publish from inside this callback, so it only
// updates the state and the LED; loop() publishes right afterwards.
void onMessage(String& topic, String& payload) {
  Serial.println("Command  " + topic + " = " + payload);

  if (topic == BASE + "front_door/set") {
    if (payload == "UNLOCK")    doorUnlocked = true;
    else if (payload == "LOCK") doorUnlocked = false;
    else return;
    showDoor();
    doorChanged = true;
    return;
  }

  for (int i = 0; i < DIMMER_COUNT; i++) {
    Dimmer& d = dimmers[i];
    if (topic == BASE + d.name + "/set") {
      if (payload == "ON")       d.on = true;
      else if (payload == "OFF") d.on = false;
      else return;
    } else if (topic == BASE + d.name + "/" + d.levelName + "/set") {
      int level = parseLevel(payload);
      if (level < 0) return;
      d.on = level > 0;
      if (level > 0) d.level = level;  // 0 means off; keep the old level
    } else {
      continue;
    }
    showDimmer(i);
    d.changed = true;
    return;
  }
}

// ---------- States to Home Assistant ----------

bool publishState(const String& topic, const String& payload) {
  bool ok = mqtt.publish(topic, payload, true, 1);  // retained, QoS 1
  Serial.println(String(ok ? "State    " : "FAILED   ") + topic + " = " + payload);
  return ok;
}

void publishChanges() {
  for (int i = 0; i < DIMMER_COUNT; i++) {
    Dimmer& d = dimmers[i];
    if (!d.changed) continue;
    d.changed = false;
    bool ok = publishState(BASE + d.name + "/state", d.on ? "ON" : "OFF");
    ok = publishState(BASE + d.name + "/" + d.levelName + "/state", String(d.level)) && ok;
    if (!ok) d.changed = true;  // try again
  }
  if (doorChanged) {
    doorChanged = false;
    if (!publishState(BASE + "front_door/state", doorUnlocked ? "UNLOCKED" : "LOCKED")) {
      doorChanged = true;
    }
  }
}

// ---------- Connection ----------

// Looks up the Mac on the current network; false if it can't be found.
bool findBroker(IPAddress& address) {
  if (String(BROKER_IP).length() > 0) return address.fromString(BROKER_IP);
  String name = MAC_NAME;
  if (name.endsWith(".local")) name = name.substring(0, name.length() - 6);
  address = MDNS.queryHost(name.c_str(), 2000);
  return address != IPAddress();
}

void connectBroker() {
  IPAddress address;
  if (!findBroker(address)) {
    Serial.println("Can't find the Mac \"" + String(MAC_NAME) + "\" on this Wi-Fi, retrying in 3 s");
    return;
  }
  mqtt.setHost(address, BROKER_PORT);
  Serial.print("Connecting to broker " + address.toString() + " ... ");
  if (!mqtt.connect(CLIENT_ID)) {
    Serial.println("failed (error " + String((int)mqtt.lastError()) + "), retrying in 3 s");
    return;
  }
  Serial.println("connected");
  mqtt.publish(AVAILABILITY_TOPIC, "online", true, 1);
  mqtt.subscribe(BASE + "+/set", 1);
  mqtt.subscribe(BASE + "+/+/set", 1);
  for (int i = 0; i < DIMMER_COUNT; i++) dimmers[i].changed = true;
  doorChanged = true;
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\nHomeLLaMA ESP32 LED demo");

  for (int i = 0; i < DIMMER_COUNT; i++) {
    setupPwm(i);
    showDimmer(i);
  }
  pinMode(DOOR_PIN, OUTPUT);
  showDoor();

  // Wiring test: each LED lights for 0.3 s, in order 1 to 5.
  for (int i = 0; i < DIMMER_COUNT; i++) {
    dimmers[i].on = true;  showDimmer(i); delay(300);
    dimmers[i].on = false; showDimmer(i);
  }
  digitalWrite(DOOR_PIN, HIGH); delay(300);
  showDoor();

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.println("Joining Wi-Fi " + String(WIFI_SSID) + " ...");

  mqtt.begin(net);
  mqtt.setWill(AVAILABILITY_TOPIC, "offline", true, 1);
  mqtt.onMessage(onMessage);
}

void loop() {
  bool wifiUp = WiFi.status() == WL_CONNECTED;
  if (wifiUp && !wifiWasUp) {
    Serial.println("Wi-Fi connected, ESP32 address " + WiFi.localIP().toString());
    MDNS.end();
    MDNS.begin(CLIENT_ID);
  }
  if (!wifiUp && wifiWasUp) Serial.println("Wi-Fi lost, rejoining ...");
  wifiWasUp = wifiUp;

  if (!wifiUp) {
    if (millis() - lastAttempt > 5000) {
      lastAttempt = millis();
      Serial.println("Still waiting for Wi-Fi (check the name, password and 2.4 GHz)");
    }
    delay(50);
    return;
  }

  mqtt.loop();
  if (!mqtt.connected()) {
    if (lastAttempt == 0 || millis() - lastAttempt > 3000) {
      connectBroker();
      lastAttempt = millis();
    }
  } else {
    publishChanges();
  }
  delay(10);
}
