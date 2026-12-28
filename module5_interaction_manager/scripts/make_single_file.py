#!/usr/bin/env python3
"""Consolidate the ``interaction_manager`` package into ONE Python file.

Same convention as Module 1: during development use the package
(pip-installable, one concern per file); if the team later wants a single
file ("without losing its logical modularity"), run::

    python scripts/make_single_file.py    # -> interaction_manager_single.py

The script is purely mechanical:
* concatenates the package modules in dependency order,
* strips intra-package relative imports (satisfied by earlier sections),
* hoists ``from __future__ import annotations`` into the header (once),
* keeps every class/function/docstring, separated by section banners,
* appends the same ``__all__`` as the package ``__init__``,
* verifies the result compiles and imports with all exports present.

The generated file is a drop-in replacement::

    from interaction_manager_single import InteractionManager, ActionPlan
"""

from __future__ import annotations

import argparse
import py_compile
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PROJECT_ROOT / "interaction_manager"

#: Concatenation order == dependency order (each section only uses names
#: defined in earlier sections).
SECTION_ORDER = [
    "exceptions.py",
    "data_types.py",
    "state_machine.py",
    "session.py",
    "config.py",
    "record_store.py",
    "interfaces.py",
    "interaction_manager.py",
]

_RELATIVE_IMPORT_RE = re.compile(
    r"^\s*from (?:\.[\w.]+|interaction_manager[\w.]*) import .*$"
)
_FUTURE_IMPORT_RE = re.compile(r"^\s*from __future__ import .*$")
_TYPE_CHECKING_BLOCK_RE = re.compile(r"^\s*if TYPE_CHECKING")  # stripped whole

HEADER = '''"""HomeLLaMA Module 5 -- InteractionManager (multi-party interaction).

AUTO-GENERATED single-file build of the ``interaction_manager`` package by
``scripts/make_single_file.py`` -- do not edit; edit the package and
regenerate. Sections below map 1:1 to the original files, so the file
stays logically modular.

Import it exactly like the package::

    from interaction_manager_single import (
        InteractionManager, ActionPlan, UserDecision, ...
    )
"""

from __future__ import annotations
'''

EXTRA_DEFS = '''
# ---------------------------------------------------------------------------
# Package exports (same surface as interaction_manager/__init__.py)
# ---------------------------------------------------------------------------

__version__ = "{version}"

__all__ = [
    "InteractionManager", "InteractionSession",
    "ActionPlan", "PlanAction", "AdviceEntry", "UserDecision", "InteractionRecord",
    "InteractionStateMachine", "InteractionState", "InteractionEvent",
    "StateTransition", "TERMINAL_STATES", "WAITING_STATES", "TRANSITIONS",
    "InteractionManagerConfig", "CLOUD_DENIED_POLICIES", "coerce_config",
    "InteractionRecordStore",
    "HomeLLaMAModel", "PrivShield", "SmartHomeController", "UserIO",
    "InteractionManagerError", "ConfigError", "InvalidStateTransitionError",
    "NoActiveInteractionError", "ActiveInteractionExistsError",
    "ModelGenerationError", "CloudConsultationError", "ControllerExecutionError",
    "DuplicatePlanExecutionError", "InteractionLimitError",
    "InteractionCancelledError",
    "now_iso", "__version__",
]
'''


def read_package_version() -> str:
    text = (PACKAGE_DIR / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


def build_single_file(out_path: Path) -> Path:
    parts = [HEADER]
    for filename in SECTION_ORDER:
        source = (PACKAGE_DIR / filename).read_text(encoding="utf-8")
        kept: list = []
        skipping_paren_block = False
        skipping_type_checking = False
        for line in source.splitlines():
            if skipping_paren_block:
                if line.rstrip().endswith(")"):
                    skipping_paren_block = False
                continue
            if skipping_type_checking:
                # "if TYPE_CHECKING:" block: skip its indented lines until
                # real (unindented) code resumes. The relative import
                # inside is satisfied by another concatenated section.
                if not line.strip() or line.startswith((" ", "\t")):
                    continue
                skipping_type_checking = False
                # fall through and treat this line normally
            if _FUTURE_IMPORT_RE.match(line):
                continue  # hoisted once into the header
            if line.strip().startswith("if TYPE_CHECKING"):
                skipping_type_checking = True
                continue
            if _RELATIVE_IMPORT_RE.match(line):
                if line.rstrip().endswith("("):
                    skipping_paren_block = True
                continue
            kept.append(line)
        body = "\n".join(kept).strip("\n")
        parts.append(
            f"\n\n# {'=' * 74}\n"
            f"# SECTION: {filename[:-3]}  (from interaction_manager/{filename})\n"
            f"# {'=' * 74}\n\n{body}\n"
        )
    parts.append(EXTRA_DEFS.format(version=read_package_version()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def verify(out_path: Path) -> bool:
    try:
        py_compile.compile(str(out_path), doraise=True)
        print(f"  py_compile OK -> {out_path} ({out_path.stat().st_size/1024:.0f} KB)")
    except py_compile.PyCompileError as e:
        print(f"  py_compile FAILED:\n{e}", file=sys.stderr)
        return False

    import importlib.util

    spec = importlib.util.spec_from_file_location("interaction_manager_single",
                                                 out_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        expected = ["InteractionManager", "InteractionSession", "ActionPlan",
                    "UserDecision", "InteractionRecord", "InteractionState",
                    "InteractionEvent", "HomeLLaMAModel", "PrivShield",
                    "SmartHomeController", "UserIO"]
        missing = [n for n in expected if not hasattr(mod, n)]
        if missing:
            print(f"  import OK but missing exports: {missing}", file=sys.stderr)
            return False
        print(f"  import OK, exports present: {', '.join(expected)}")
        return True
    except Exception as e:
        print(f"  import FAILED: {e}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out",
                        default=str(PROJECT_ROOT / "interaction_manager_single.py"),
                        help="output file (default: interaction_manager_single.py)")
    parser.add_argument("--no-check", action="store_true",
                        help="skip the compile/import verification")
    args = parser.parse_args()

    out = Path(args.out)
    print(f"Building single-file module from {PACKAGE_DIR} ...")
    build_single_file(out)
    print(f"  written {out}")

    if not args.no_check and not verify(out):
        return 1
    print(
        "\nUse it like the package:\n"
        f"    import sys; sys.path.insert(0, r'{out.parent}')\n"
        f"    from {out.stem} import InteractionManager, ActionPlan\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
