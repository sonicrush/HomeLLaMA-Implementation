"""python -m homellama.esp_demo fake | yaml | contract | regenerate"""
import argparse

from . import contract_markdown, ha_package_yaml, write_generated


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m homellama.esp_demo", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fake", help="run the pretend ESP32 (needs paho-mqtt)")
    f.add_argument("--host", default="localhost", help="the MQTT broker (default: this Mac)")
    f.add_argument("--port", type=int, default=1883)
    f.add_argument("--quiet", action="store_true", help="don't print the LEDs after each command")
    sub.add_parser("yaml", help="print the Home Assistant package (homellama_esp.yaml)")
    sub.add_parser("contract", help="print the topic table for the ESP firmware")
    sub.add_parser("regenerate", help="rewrite homellama_esp.yaml and devices/home_esp.json from DEVICES")
    args = ap.parse_args(argv)
    if args.cmd == "fake":
        from .fake_esp import run
        run(args.host, args.port, quiet=args.quiet)
    elif args.cmd == "yaml":
        print(ha_package_yaml(), end="")
    elif args.cmd == "contract":
        print(contract_markdown())
    else:
        write_generated()
        print("rewrote esp_demo/homeassistant/homellama_esp.yaml and devices/home_esp.json")


if __name__ == "__main__":
    main()
