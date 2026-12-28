# HomeLLaMA Module 5: InteractionManager (Multi-party Interaction)

Coordinates the interaction between the **user**, the **local LLM**
(HomeLLaMAModel), **PrivShield** and the **device controller**
(SmartHomeController), implementing the Multi-party Interaction module of
the HomeLLaMA paper (section IV-C, Fig. 6) with the three user decisions:

* **ACCEPT** – the plan is executed by the controller *only after the
  explicit approval*, then the original command + final approved plan are
  saved as a local interaction record.
* **ADVICE** – the user's natural-language feedback is added to the
  command context and the SLM regenerates the plan; the revised plan is
  displayed and the decision cycle repeats.
* **REJECT** – the user is asked whether to authorise optional
  cloud assistance; if granted, PrivShield consults the cloud
  privacy-preservingly, the recovered recommendation is fed to the SLM
  as additional advice and a new local plan is generated and displayed;
  if denied, processing stays local with an explanation.

> Status: built and verified in-sandbox -- **93/93 automated tests pass**
> (state machine, records, manager with fakes for every collaborator,
> CLI demo end-to-end), single-file build compiles, imports and runs.
> Zero runtime dependencies: the module is pure Python standard library.
> Re-verified 2026-12-21: full suite, `--scenario all` demo and the
> single-file smoke test all green.

---

## 1. The integration contract -- what other modules implement

This module is deliberately *all orchestration and no I/O*: no torch, no
network, no devices, no speech. Everything external is a duck-typed
protocol (`typing.Protocol`, structural -- **no inheritance required**),
documented in `interaction_manager/interfaces.py`:

| Protocol | Real implementation | Required? | The one method |
|---|---|---|---|
| `HomeLLaMAModel` | fine-tuned LLaMA 3 8B planner (Module 3, `homellama.slm`) | yes | `generate_plan(command, advice, user_id) -> ActionPlan` |
| `SmartHomeController` | device controller, MQTT/HA (Module 4) | yes | `execute_plan(plan) -> {"success": bool, ...}` |
| `PrivShield` | privacy-preserving cloud bridge (Module 6) | optional | `consult_cloud(command, advice) -> str` |
| `UserIO` | frontend (CLI demo here; the terminal, Mac page and phone page are in `homellama_core`) | for `run_interaction` | `show_plan`, `ask_decision`, `ask_advice_text`, `ask_cloud_permission`, `notify` |

The whole module is imported as:

```python
from interaction_manager import (
    InteractionManager,     # the facade
    InteractionSession,     # caller-facing view of one interaction
    ActionPlan, PlanAction, # the SLM's output / controller's input
    UserDecision,           # ACCEPT / ADVICE / REJECT
    InteractionRecord,      # persisted accepted interaction (Module 7 input)
    HomeLLaMAModel, PrivShield, SmartHomeController, UserIO,  # protocols
    ...typed exceptions...,
)
```

Other modules import ONLY from the package root -- nothing outside this
folder touches the internals, and this module never imports the other
modules (loose coupling, per the project plan).

## 2. Repository layout

```
module5_interaction_manager/
├── interaction_manager/            # the Python package (the module)
│   ├── __init__.py               #   public API re-exported here
│   ├── exceptions.py             #   typed error hierarchy (11 classes)
│   ├── data_types.py             #   ActionPlan / PlanAction / UserDecision /
│   │                             #   AdviceEntry / InteractionRecord
│   ├── state_machine.py          #   states, events, validated transition table
│   ├── session.py                #   InteractionSession (caller-facing view)
│   ├── config.py                 #   dataclass config + JSON loading
│   ├── record_store.py           #   local JSONL persistence + fingerprint index
│   ├── interfaces.py             #   the 4 integration protocols (the contract)
│   └── interaction_manager.py    #   the InteractionManager facade
├── demos/
│   ├── demo_modules.py           # simulated SLM / PrivShield / controller / UserIOs
│   └── cli_demo.py               # CLI demonstration of the complete cycle
├── scripts/
│   └── make_single_file.py       # optional consolidation to one .py file
├── tests/                         # 93 tests: unit (fakes) + demo end-to-end
├── config.example.json            # every config key, commented
├── requirements.txt / pyproject.toml / .gitignore / conftest.py
└── interaction_manager_single.py  # pre-built single-file variant
```

`interaction_data/` (records) is git-ignored: it contains user commands.

## 3. Installation

```bash
# runtime dependencies: NONE (pure Python >= 3.9 standard library)
# development / tests only:
pip install -r requirements.txt          # just pytest

# verify -- expect "93 passed"
python -m pytest tests/

# play the complete interaction cycle offline:
python demos/cli_demo.py --scenario all   # every scripted scenario
python demos/cli_demo.py                  # interactive (you decide)
python demos/cli_demo.py --records       # inspect saved records
```

No models, no network, no microphone needed -- the demo runs against
simulated collaborators that implement the same protocols the real
modules will.

## 4. Quickstart: integrating with the other modules

### Driving it step by step (voice/GUI frontends, Module 1 integration)

```python
from interaction_manager import (InteractionManager, UserDecision,
                                 ModelGenerationError, ControllerExecutionError)

mgr = InteractionManager(model=slm,                 # Module 3
                         controller=home_devices,    # Module 4
                         priv_shield=shield)          # Module 6 (optional)

# Bridge from Module 1: accepts its UserSession (duck-typed, no import):
session = mgr.start_interaction_from_user_session(user_session)   # .transcript/.user_id

# ...present session.current_plan to the user, collect their answer...
session = mgr.submit_decision(UserDecision.ADVICE, advice_text="bedside lamp only")
session = mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)  # PrivShield path
session = mgr.submit_decision(UserDecision.ACCEPT)      # executes + records
assert session.state.value == "completed" and session.record
```

### Or let it run the loop (CLI / simple integration)

```python
mgr = InteractionManager(model=slm, controller=devices, priv_shield=shield,
                         user_io=my_frontend)   # implements UserIO
session = mgr.run_interaction(command="brighten the bedroom", user_id="alice")
```

`run_interaction` asks every question through `UserIO`, survives
recoverable errors in-loop, and ends the session cleanly on cancellation
(Ctrl+C) or execution failure.

### What each collaborating module provides

```python
# Module 3 (SLM):
class LocalSLM:
    def generate_plan(self, command, advice=(), user_id=None) -> ActionPlan:
        # prompt = command + device catalogue + user profile (from advice & user_id)
        return ActionPlan(actions=[PlanAction("light.bedroom", "turn_on",
                                              {"brightness": 100})],
                         explanation="...")

# Module 4 (controller):
class HomeAssistantController:
    def execute_plan(self, plan) -> dict:
        for a in plan.actions: call_ha(a.device, a.action, a.params)
        return {"success": True, "executed_actions": len(plan.actions)}

# Module 6 (PrivShield):
class PrivShield:
    def consult_cloud(self, command, advice=()) -> str:
        rewritten = rewrite(command); decoys = adversarial_commands(N)
        ids = shuffle(); raw = cloud_api(query_with(decoys, rewritten, ids))
        return recover(raw, ids.true_id)      # the recovered recommendation text
```

Semantics, error expectations and the privacy rules (what may NEVER be
sent to the cloud) are documented on each protocol in
`interaction_manager/interfaces.py`; the demo's simulated classes are
executable reference examples.

### What Module 7 (User Preference Learning) reads

```python
records = mgr.list_records()          # or InteractionRecordStore(path).load_all()
for r in records:                     # each accepted interaction:
    r.user_id, r.command, r.plan      # <- exactly what the paper's profile
    r.advice_history, r.cloud_consulted, r.duration_seconds   # generation needs
```

JSONL file format: one JSON object per line (append-only, crash-tolerant);
`store_state_history_in_records: false` shrinks files.

## 5. How it works

### The state machine (single source of truth)

```
 IDLE ──submit_command──► REVISING ──plan_generated──► AWAITING_DECISION
                             │ ▲                        │    │    │    │
              generation_    │ │ advice_provided        │    │    │    └─ reject ─► AWAITING_CLOUD_PERMISSION
              failed         │ └──────────◄── AWAITING_ADVICE ◄─ advice           ├─ granted ─► CLOUD_CONSULTING
               │             │                                                  │              ├─ advice_received ─► REVISING
               ▼             └── revision_failed ──► AWAITING_DECISION           │              └─ failed ─► AWAITING_DECISION
             FAILED                                   │  (keep old plan)          └─ denied ─► AWAITING_DECISION
                                                       │
                          ┌────────────────────────────┴─────────────┐
                          ▼ accept (duplicate-guard first)             ▼ cancel
                       EXECUTING                                  CANCELLED
                       ├─ execution_succeeded ─► COMPLETED          (nothing executed)
                       └─ execution_failed ─► FAILED                 (nothing recorded)
```

* **Waiting states** (user input expected): `AWAITING_DECISION`,
  `AWAITING_ADVICE`, `AWAITING_CLOUD_PERMISSION`.
* **Transient states** (synchronous collaborator calls):
  `REVISING`, `CLOUD_CONSULTING`, `EXECUTING` -- only reachable through
  validated events, never observable between API calls.
* **Terminal states**: `COMPLETED`, `CANCELLED`, `FAILED` -- every event
  raises `InvalidStateTransitionError`.
* The complete transition table is the `TRANSITIONS` dict in
  `state_machine.py` (17 legal edges); anything not listed is impossible
  by construction, not by convention.

### The safety guarantees, and where they are enforced

| Guarantee | Enforcement |
|---|---|
| Never execute an unapproved plan | `EXECUTING` is reachable only via `DECISION_ACCEPT` from `AWAITING_DECISION`; `SmartHomeController.execute_plan` is called in exactly one place, after that transition |
| Never execute the same plan twice in one session | `COMPLETED` is terminal; a second accept raises (`NoActiveInteractionError` from the session guard) |
| No accidental re-execution of an identical plan (double tap, replayed accept) | sha256 fingerprint over the ordered action list; a new accept of the same fingerprint within `duplicate_window_seconds` raises `DuplicatePlanExecutionError` (`force=True` for deliberate re-runs; failed executions never block retries) |
| Cancellation executes and records nothing | cancel is legal from every waiting state; only the ACCEPT path ever writes a record |
| Recoverable errors don't kill the session | a failed REVISION keeps the previous plan (`REVISION_FAILED`); a failed cloud consultation keeps the local plan (`CLOUD_CONSULTATION_FAILED`); only a failed first generation or a failed execution is terminal |

### The ADVICE context accumulation

Each feedback becomes an `AdviceEntry(source="user"|"cloud"|"system")`
on the session; every regeneration passes the full list (oldest first)
to `generate_plan`. This is the paper's "re-generate the action plan by
incorporating the user's advice into the prompt", and the REJECT path is
"feed it into HomeLLaMAModel as additional advice" -- the recovered cloud
recommendation is just another advice entry (`source="cloud"`), so the
plan stamp (`ActionPlan.source`) and the record always tell the truth
about how the plan came about.

### Functions you will actually call

| Object | Method | Purpose |
|---|---|---|
| `InteractionManager` | `start_interaction(command, user_id)` | command -> first plan, presented |
| | `start_interaction_from_user_session(session)` | bridge from Module 1 (duck-typed) |
| | `submit_decision(decision, advice_text=, cloud_permission=, force=)` | apply ACCEPT/ADVICE/REJECT |
| | `run_interaction(command, user_id)` | autonomous loop via `UserIO` |
| | `cancel(reason)` | clean cancellation (nothing executed/recorded) |
| | `list_records()` | accepted records (Module 7 input) |
| `InteractionSession` | `.state`, `.current_plan`, `.advice_texts()`, `.record` | inspect the interaction |
| `InteractionRecordStore` | `append`, `load_all`, `was_executed_within` | persistence + duplicate index |

## 6. Error handling reference

```python
from interaction_manager import (InteractionManagerError, ConfigError,
                                 ModelGenerationError, CloudConsultationError,
                                 ControllerExecutionError,
                                 DuplicatePlanExecutionError,
                                 InteractionCancelledError,
                                 InteractionLimitError,
                                 NoActiveInteractionError,
                                 ActiveInteractionExistsError,
                                 InvalidStateTransitionError)

try:
    session = mgr.submit_decision(decision, ...)
except ModelGenerationError:        # SLM crashed / returned no actions
    ...                             # session keeps its previous plan (or FAILED if first)
except CloudConsultationError:      # PrivShield failed; local plan stands
    ...
except ControllerExecutionError:    # controller raised / reported failure
    ...                             # session FAILED; record status="execution_failed"
except DuplicatePlanExecutionError:# identical plan re-executed within the window
    ...                             # pass force=True to the next accept to override
except InteractionCancelledError:   # user aborted (raised by UserIO callbacks)
    ...                             # manager has already cancelled cleanly
```

Design rule: the caller can always branch on *what* went wrong; the
state machine guarantees the session is in a consistent state after
every typed error.

## 7. Configuration

Defaults in `interaction_manager/config.py`; override any subset with a
dict or `InteractionManagerConfig.from_json("config.json")` (see
`config.example.json`).

| key | default | what it controls |
|---|---|---|
| `records_path` | `interaction_data/interaction_records.jsonl` | where accepted interactions are stored |
| `save_records` | `true` | master switch for local persistence |
| `save_failed_executions` | `true` | also record approved-but-failed executions (`status="execution_failed"`) |
| `prevent_duplicate_execution` | `true` | enable the fingerprint guard |
| `duplicate_window_seconds` | `30.0` | window for the "same plan twice" guard (failed executions never block) |
| `cloud_denied_policy` | `"explain"` | on REJECT + denied cloud: `"explain"` (stay local, explain, plan stands) or `"regenerate"` (best-effort local regeneration with a system advice) |
| `max_revisions` | `20` | safety valve against endless advice loops |
| `store_state_history_in_records` | `true` | include the per-event transition log in records (evaluation) |

## 8. The CLI demo

```bash
python demos/cli_demo.py --scenario all         # every scripted cycle, offline
python demos/cli_demo.py --scenario accept      # single path
python demos/cli_demo.py --scenario advice
python demos/cli_demo.py --scenario reject-cloud-yes    # full PrivShield trace
python demos/cli_demo.py --scenario reject-cloud-no     # stays local, explains
python demos/cli_demo.py --scenario cancel      # nothing executed / recorded
python demos/cli_demo.py --scenario duplicate   # fingerprint guard + force=True
python demos/cli_demo.py                        # interactive: you are the user
python demos/cli_demo.py --records              # show the saved records
python demos/cli_demo.py --verbose              # + state transition log
```

The `reject-cloud-yes` scenario prints the full PrivShield trace
(rewrite -> adversarial commands -> shuffled IDs -> recovery), exactly
the paper's Fig. 7 mechanism, simulated offline.

## 9. Testing and mocking (for the other module teams)

* `python -m pytest tests/` -- 93 tests, **no external dependencies**:
  * `test_state_machine.py` (22) -- every legal/illegal transition, terminal guards, history.
  * `test_data_and_records.py` (19) -- fingerprints, JSON round-trips, JSONL store, corrupted-line tolerance, duplicate-window logic with an injected clock.
  * `test_interaction_manager.py` (48) -- the full facade with fakes for every collaborator: each decision path, every guarantee in section 5, all error branches, the autonomous loop incl. scripted cancellation and duplicate recovery.
  * `test_demo_e2e.py` (4) -- the real CLI demo as a subprocess: exit codes, output content, records on disk.
* The fakes (`FakeModel`, `FakeController`, `FakePrivShield`, `FakeUserIO`) are the executable specification of the protocols -- mirror them when replacing an engine, as the project plan prescribes ("unit tests and mock implementations for dependencies that are not yet available").

## 10. Single-file consolidation

```bash
python scripts/make_single_file.py    # -> interaction_manager_single.py (verified)
```

Mechanical concatenation in dependency order with section banners; the
generated file is a drop-in replacement
(`from interaction_manager_single import InteractionManager, ...`),
consistent with what the team did for Module 1.

## 11. Paper requirements vs. implementation decisions

| Paper (section IV-C) requires | This implementation | Decision notes |
|---|---|---|
| Accept: plan -> user approval -> device control | `DECISION_ACCEPT` -> `EXECUTING` -> controller | state machine makes "only after explicit approval" structural |
| Accept: save command + final approved plan | `InteractionRecord` (JSONL, local) | extended with advice history, provenance, timings for Modules 7/8 (our addition) |
| Advice: incorporate feedback, regenerate, allow further decisions | `AdviceEntry` accumulation + `generate_plan(command, advice)` | every regeneration sees ALL feedback, oldest first |
| Reject: ask permission; granted -> PrivShield -> recovered advice -> new local plan | `AWAITING_CLOUD_PERMISSION` -> `CLOUD_CONSULTING` -> advice(source=cloud) -> revise | the cloud NEVER generates the final plan; its output is only advice |
| Reject denied: continue local or explain | `cloud_denied_policy` config (`explain`/`regenerate`) | paper offers both; we made it explicit |
| Multi-party interaction, user-in-the-loop | `InteractionManager` + `UserIO` protocol | autonomous loop AND step-by-step driving both supported |
| *(not in paper)* duplicate-execution prevention | fingerprint guard + terminal states + `force=True` | project requirement; our design |
| *(not in paper)* explicit state machine | `state_machine.py` (17-edge validated table) | project requirement; our design |
| *(not in paper)* one interaction at a time | `ActiveInteractionExistsError` | keeps the accept path free of interleaving; lift later if needed |

## 12. Limitations and upgrade paths

* **Single active interaction** per manager instance -- realistic for a
  conversational assistant; for concurrent sessions, instantiate one
  manager per user or add session registry (the `InteractionSession`
  objects are already self-contained).
* **Synchronous collaborators**: long SLM inference blocks the call.
  For async, wrap the collaborators (e.g. run inference in a thread) --
  the protocols do not change.
* **Records are not encrypted** and are not concurrency-safe (single
  process assumed, which matches the paper's single-server deployment).
  Add file locking or move to SQLite if needed.
* **No authentication on records**: anyone with file access can read
  commands; acceptable on the local server per the paper's threat model.
* **`UserIO` prompts are blocking**; a voice frontend should implement
  them over ASR/TTS or a GUI event loop (that is exactly what the
  protocol was factored out for).

## 13. Verification log (this exact code, this sandbox)

* Re-verified 2026-12-21: `python -m pytest tests/` -> 93/93 passed;
  `python demos/cli_demo.py --scenario all` -> all six cycles green;
  `interaction_manager_single.py` imports and completes a live
  accept cycle identically to the package.
* 93/93 tests pass (`python -m pytest tests/`), including 5 end-to-end
  runs of the real CLI demo as a subprocess (exit codes, output content,
  6 JSONL records with correct provenance: 1 cloud-consulted, 1 cancelled,
  duplicate blocked then forced).
* `--scenario all` plays all six cycles offline in ~2 s; the PrivShield
  trace, the duplicate guard block and its `force=True` override all
  visibly exercised.
* Single-file build: py_compile OK, imports with all 11 checked exports,
  and a live scripted interaction (start -> accept) completes and records
  identically to the package.
