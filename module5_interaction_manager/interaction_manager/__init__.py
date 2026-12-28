"""HomeLLaMA Module 5: InteractionManager (Multi-party Interaction).

Coordinates the user, the local SLM (HomeLLaMAModel), PrivShield and
the device controller (SmartHomeController) with the three paper
decisions -- ACCEPT / ADVICE / REJECT -- enforced by an explicit state
machine (paper section IV-C, Fig. 6).

This package is the ONLY thing other HomeLLaMA modules import::

    from interaction_manager import (
        InteractionManager,     # facade: command -> executed plan + record
        InteractionSession,     # caller-facing view of one interaction
        ActionPlan, PlanAction, UserDecision, InteractionRecord,
        InteractionManagerConfig, InteractionRecordStore,
        InteractionStateMachine, InteractionState, InteractionEvent,
        HomeLLaMAModel, PrivShield, SmartHomeController, UserIO,  # protocols
        ...exceptions...,
    )

    mgr = InteractionManager(model=slm, controller=devices,
                              priv_shield=shield, user_io=cli)
    session = mgr.run_interaction("brighten the bedroom", user_id="alice")

Zero runtime dependencies (pure standard library) -- the collaborators do
the heavy lifting (SLM inference, cloud calls, device APIs); this module
is pure orchestration, which is why it is trivially unit-testable.
"""

import logging

__version__ = "1.0.0"

from .config import (            # noqa: F401
    CLOUD_DENIED_POLICIES,
    InteractionManagerConfig,
    coerce_config,
)
from .data_types import (        # noqa: F401
    ActionPlan,
    AdviceEntry,
    InteractionRecord,
    PlanAction,
    UserDecision,
    now_iso,
)
from .exceptions import (        # noqa: F401
    ActiveInteractionExistsError,
    CloudConsultationError,
    ConfigError,
    ControllerExecutionError,
    DuplicatePlanExecutionError,
    InteractionCancelledError,
    InteractionLimitError,
    InteractionManagerError,
    InvalidStateTransitionError,
    ModelGenerationError,
    NoActiveInteractionError,
)
from .interaction_manager import InteractionManager  # noqa: F401
from .interfaces import (       # noqa: F401
    HomeLLaMAModel,
    PrivShield,
    SmartHomeController,
    UserIO,
)
from .record_store import InteractionRecordStore  # noqa: F401
from .session import InteractionSession  # noqa: F401
from .state_machine import (    # noqa: F401
    TERMINAL_STATES,
    TRANSITIONS,
    WAITING_STATES,
    InteractionEvent,
    InteractionState,
    InteractionStateMachine,
    StateTransition,
)

__all__ = [
    # facade + caller-facing session
    "InteractionManager",
    "InteractionSession",
    # the contract data types
    "ActionPlan",
    "PlanAction",
    "AdviceEntry",
    "UserDecision",
    "InteractionRecord",
    # state machine
    "InteractionStateMachine",
    "InteractionState",
    "InteractionEvent",
    "StateTransition",
    "TERMINAL_STATES",
    "WAITING_STATES",
    "TRANSITIONS",
    # configuration + persistence
    "InteractionManagerConfig",
    "CLOUD_DENIED_POLICIES",
    "coerce_config",
    "InteractionRecordStore",
    # integration protocols
    "HomeLLaMAModel",
    "PrivShield",
    "SmartHomeController",
    "UserIO",
    # errors
    "InteractionManagerError",
    "ConfigError",
    "InvalidStateTransitionError",
    "NoActiveInteractionError",
    "ActiveInteractionExistsError",
    "ModelGenerationError",
    "CloudConsultationError",
    "ControllerExecutionError",
    "DuplicatePlanExecutionError",
    "InteractionLimitError",
    "InteractionCancelledError",
    # misc
    "now_iso",
    "__version__",
]

# Logging setup is the application's choice (demo: basicConfig(INFO)).
_ = logging.getLogger("interaction_manager")
