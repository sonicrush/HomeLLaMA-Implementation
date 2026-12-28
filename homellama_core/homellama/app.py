"""The assistant with every module wired together, and the model loaded once.

    app = HomeLLaMA.load(user_options...)     # loads LLaMA + adapter (Module 3)
    r = app.plan("Turn off the kitchen lights", user="user_1")
    app.execute(r["actions"], allow_confirm=True)  # Module 4
    app.learn(r)                                   # Module 7
"""
from .config import (CLOUD_KEY_DIR, CLOUD_PROVIDER, DECOYS, DECOYS_LIVE, DEFAULT_ADAPTER, DEFAULT_HOME, DEFAULT_MODEL,
                     PRIVSHIELD_LOG, PROFILES_DIR)
from .devices import DeviceController, Home
from .preferences import GUEST, PreferenceStore, similarity
from .privshield import DECOY_SYSTEM, REWRITE_SYSTEM, PrivShield, make_cloud
from .slm.model import LocalModel, Stage
from .slm.parsing import same_actions, same_types
from .slm.planner import Planner
from .slm.prompts import load_step1_system_prompt, step3_fixed_messages


class HomeLLaMA:
    def __init__(self, home, step1, step3, ha=None, prefs=None, disguise_stages=(None, None)):
        self.home, self.ha = home, ha
        self.devices = DeviceController(home, ha)
        self.planner = Planner(home, step1, step3, self.devices, prefs)
        self.disguise_stages = disguise_stages      # PrivShield's rewrite and decoy prompts (Module 6)
        self.privshield = None

    @classmethod
    def load(cls, model=DEFAULT_MODEL, adapter=DEFAULT_ADAPTER, home=DEFAULT_HOME, ha=None,
             profiles=PROFILES_DIR, step3_adapter="off", use_cache=True, data_dir=None):
        lm = LocalModel(model, adapter)
        step1 = Stage(lm, "step 1", [{"role": "system", "content": load_step1_system_prompt(data_dir)}],
                      adapter_on=True, max_tokens=96, use_cache=use_cache, same=same_types)
        step3 = Stage(lm, "step 3", step3_fixed_messages(),
                      adapter_on=(step3_adapter == "on"), max_tokens=256, use_cache=use_cache,
                      same=same_actions)
        loose = lambda a, b: similarity(a, b) >= 0.5          # their answers are free text
        rewrite = Stage(lm, "rewrite", [{"role": "system", "content": REWRITE_SYSTEM}],
                        adapter_on=False, max_tokens=48, use_cache=use_cache, same=loose)
        decoys = Stage(lm, "decoys", [{"role": "system", "content": DECOY_SYSTEM}],
                       adapter_on=False, max_tokens=90, use_cache=use_cache, same=loose)    # 2 short lines
        app = cls(Home(home), step1, step3, ha, PreferenceStore(profiles), (rewrite, decoys))
        app.lm = lm
        return app

    def setup_privshield(self, cloud=CLOUD_PROVIDER, model=None, decoys=DECOYS, log_path=PRIVSHIELD_LOG,
                         key_dir=CLOUD_KEY_DIR, live_decoys=DECOYS_LIVE):
        """Module 6. cloud: auto, zai, gemini, simulated or off (see config.py)."""
        rewrite, dec = self.disguise_stages
        self.privshield = PrivShield(make_cloud(cloud, model, key_dir), rewrite, dec, decoys,
                                     private_terms=self.private_terms, log_path=log_path, live_decoys=live_decoys)
        return self.privshield

    def private_terms(self):
        """Words PrivShield must never send: the names of this home's registered users."""
        return [u for u in self.prefs.list_users() if u != GUEST]

    # the planner's stages and the user profiles, so the test runner and the chat can reach them
    step1 = property(lambda self: self.planner.step1)
    step3 = property(lambda self: self.planner.step3)

    @property
    def prefs(self):
        return self.planner.prefs

    @prefs.setter
    def prefs(self, store):
        self.planner.prefs = store

    def warm_up(self):
        return self.planner.warm_up()

    def plan(self, command, advice=None, user=None, previous=None):
        return self.planner.plan(command, advice=advice, user=user, previous=previous)

    def learn(self, r, advice=()):
        return self.planner.learn(r, advice)

    def execute(self, actions, allow_confirm, ask=None):
        return self.devices.execute(actions, allow_confirm, ask)
