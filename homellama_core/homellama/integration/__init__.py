"""How our modules connect to the separate Module 1 (voice) and Module 5 (interaction manager)
packages.

Everything that knows about either package lives here, so when one of them changes, this
folder is the only place to look.

  module5.py   PlanBridge (our planner as Module 5's HomeLLaMAModel) and ControllerBridge
               (our device controller as its SmartHomeController); learning from its records
  terminal.py  TerminalUI: Module 5's UserIO in the terminal (show the plan, accept/advice/reject)
  voice.py     VoiceInput: Module 1 from the microphone -> who spoke and what they said
  assistant.py LinkedAssistant: one turn of the conversation, routing each command

Neither package is imported until it is used, so the rest of homellama (and its
tests) works without them.
"""
