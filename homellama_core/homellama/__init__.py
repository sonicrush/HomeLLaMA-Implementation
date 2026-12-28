"""HomeLLaMA: a local, private smart-home assistant (CSE Seminar & PBL prototype).

Modules in this package (the numbering follows the project design):
  slm          3  fine-tuned local LLaMA 3 8B + the planner (command -> checked actions)
  devices      4  device registry (home.json), checks, Home Assistant controller
  privshield   6  PrivShield: optional cloud help, with the command disguised
  preferences  7  per-user profiles: preferences and learned choices
  evaluation   8  test runner, device-selection evaluation
Modules 1 (voice) and 5 (interaction manager) are separate packages;
integration/ connects them.
"""
__version__ = "0.12.4"
