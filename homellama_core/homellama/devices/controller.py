"""Module 4: the device controller. Reads device states and runs checked actions,
as a dry run when there is no Home Assistant connection."""
import json

from .home_assistant import describe_state, service_call


class DeviceController:
    def __init__(self, home, ha=None):
        self.home, self.ha = home, ha

    def current_states(self, ids):
        if self.ha is None:
            return {i: self.home.devices[i].get("demo_state", "unknown") for i in ids}
        states = {}
        for i in ids:
            try:
                states[i] = describe_state(self.home.devices[i]["domain"], self.ha.state(i))
            except RuntimeError:
                states[i] = "unknown"
        return states

    def execute(self, actions, allow_confirm, ask=None):
        """Run actions; dry run when there is no Home Assistant. Returns result lines."""
        results = []
        for act in actions:
            if act.get("confirm") and not allow_confirm:
                results.append({"action": act, "status": "skipped", "detail": "needs confirmation"})
                continue
            if act.get("confirm") and ask is not None:
                dev = self.home.devices[act["device"]]
                answer = ask(f"  This will {act['action']} the {dev['name'].lower()}. Type yes to confirm: ")
                if answer.strip().lower() != "yes":
                    results.append({"action": act, "status": "skipped", "detail": "not confirmed"})
                    continue
            if act["action"] == "get_state":
                dom = self.home.devices[act["device"]]["domain"]
                if self.ha is None:
                    detail = self.home.devices[act["device"]].get("demo_state", "unknown") + " (demo state)"
                else:
                    try:
                        detail = describe_state(dom, self.ha.state(act["device"]))
                    except RuntimeError as e:
                        results.append({"action": act, "status": "error", "detail": str(e)})
                        continue
                results.append({"action": act, "status": "answered", "detail": detail})
                continue
            service, data = service_call(self.home, act)
            if self.ha is None:
                results.append({"action": act, "status": "dry run",
                                "detail": f"would call {service} {json.dumps(data)}"})
                continue
            try:
                self.ha.call(service, data)
                results.append({"action": act, "status": "done", "detail": f"{service} {json.dumps(data)}"})
            except RuntimeError as e:
                results.append({"action": act, "status": "error", "detail": str(e)})
        return results
