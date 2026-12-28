"""Module 6: PrivShield, the privacy-preserving cloud consultant (paper section IV-C2).

After a user rejects a plan and allows it, PrivShield rewrites the command without personal
details, hides it among made-up commands under shuffled IDs, asks a cloud model to plan them
all, and keeps only the plan for the real command. That plan goes back to the local model as
advice; the cloud never sees a profile, a device list or the home's setup.

  shield.py    the five steps, and Module 5's consult_cloud()
  disguise.py  rewriting and decoys (local model, with rule-based fallbacks)
  cloud.py     Z.ai (GLM), Gemini, a simulated offline cloud, and make_cloud()
"""
from .cloud import CHOICES, PROVIDERS, CloudError, OpenAICompatibleCloud, SimulatedCloud, cloud_options, make_cloud
from .disguise import (DECOY_SYSTEM, DISGUISE_VERSION, REWRITE_SYSTEM, build_matched_pool, decoy_source, decoys,
                       leaks, mixture, pool_id, rewrite, rule_rewrite, scrub, tidy)
from .shield import CLOUD_SYSTEM, Disguise, PrivShield, parse_reply, user_corrections


class CloudOff:
    """Stands in for PrivShield when cloud help is off: never contacts a cloud model."""

    available = False
    spoken = "the cloud"
    prepared = last = None

    def status(self):
        return "Cloud help is off: nothing leaves this Mac."

    def consult_cloud(self, command, advice=()):
        raise CloudError("Cloud help is off, so nothing leaves this Mac.")


__all__ = ["CHOICES", "CLOUD_SYSTEM", "CloudError", "CloudOff", "DECOY_SYSTEM", "Disguise",
           "OpenAICompatibleCloud", "PROVIDERS", "PrivShield", "REWRITE_SYSTEM", "SimulatedCloud",
           "DISGUISE_VERSION", "build_matched_pool", "cloud_options", "decoy_source", "decoys", "leaks",
           "make_cloud", "mixture", "parse_reply", "pool_id", "rewrite", "rule_rewrite", "scrub", "tidy",
           "user_corrections"]
