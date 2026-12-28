#!/usr/bin/env python3
"""Consolidate the ``voice_recognition`` package into ONE Python file.

The team plan asks for logical modularity during development (separate files,
one class per concern) and allows *later* consolidation "into a single
Python file if required, without losing its logical modularity". This script
does exactly that, mechanically:

* it concatenates the package modules in dependency order,
* strips the intra-package relative imports (``from .x import ...``) which
  are meaningless inside a single file,
* keeps every class, function and comment block, separated by clearly
  marked section banners,
* appends the same ``__all__`` / version exports as the package ``__init__``,
* and verifies the result compiles (py_compile) + imports.

Usage, from the project root::

    python scripts/make_single_file.py                 # -> voice_recognition_single.py
    python scripts/make_single_file.py --out module1.py --no-check

The generated file is a drop-in replacement for the package::

    from module1 import VoiceRecognition, UserSession, ...
"""

from __future__ import annotations

import argparse
import py_compile
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PROJECT_ROOT / "voice_recognition"

#: Concatenation order == dependency order (each file only uses names that
#: appeared earlier in this list). This mirrors the logical section order of
#: the module plan, so the single file stays readable end to end.
SECTION_ORDER = [
    "exceptions.py",
    "data_types.py",
    "config.py",
    "audio_utils.py",
    "stt.py",
    "speaker_id.py",
    "pipeline.py",
]

#: Intra-package import lines to strip (they are satisfied by the earlier
#: sections of the same file). Multi-line/parenthesised imports are handled
#: by the block-skip state machine in build_single_file().
_RELATIVE_IMPORT_RE = re.compile(
    r"^\s*from (?:\.[\w.]+|voice_recognition[\w.]*) import .*$"
)

#: __future__ imports are hoisted into the header (they must be the first
#: statement of the file and may appear only once).
_FUTURE_IMPORT_RE = re.compile(r"^\s*from __future__ import .*$")

HEADER = '''"""HomeLLaMA Module 1 -- voice recognition + user identification.

AUTO-GENERATED single-file build of the ``voice_recognition`` package by
``scripts/make_single_file.py`` -- do not edit; edit the package and
regenerate. The sections below map 1:1 to the original files, so the file
remains logically modular per the project requirements.

Import it exactly like the package::

    from module1 import VoiceRecognition, UserSession, ...
"""

from __future__ import annotations
'''

EXTRA_DEFS = '''

# ---------------------------------------------------------------------------
# Package exports (same surface as voice_recognition/__init__.py)
# ---------------------------------------------------------------------------

__version__ = "{version}"

__all__ = [
    "VoiceRecognition", "UserSession", "SpeakerMatch",
    "SpeechToText", "SpeakerIdentifier",
    "VoiceRecognitionConfig", "STTConfig", "SpeakerIDConfig", "AudioConfig",
    "ASR_MODEL_TYPES",
    "VoiceRecognitionError", "AudioInputError", "NoSpeechDetectedError",
    "TooNoisyError", "TooShortForIdentificationError", "SpeakerEnrollmentError",
    "ModelNotAvailableError", "ConfigError",
    "__version__",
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
        kept = []
        skipping_paren_block = False
        for line in source.splitlines():
            if skipping_paren_block:
                # continuation lines of a stripped parenthesised import
                if line.strip().endswith(")"):
                    skipping_paren_block = False
                continue
            if _FUTURE_IMPORT_RE.match(line):
                continue  # hoisted once into the header
            if _RELATIVE_IMPORT_RE.match(line):
                if line.rstrip().endswith("("):
                    skipping_paren_block = True  # multi-line import: skip to ')'
                continue  # satisfied by an earlier section
            kept.append(line)
        body = "\n".join(kept).strip("\n")
        parts.append(
            f"\n\n# {'=' * 74}\n"
            f"# SECTION: {filename[:-3]}  (from voice_recognition/{filename})\n"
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

    # Import check: loads the module without initialising any model (all
    # heavy imports are lazy) -- proves names resolve and there are no
    # duplicate definitions between sections.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "voice_recognition_single", out_path
    )
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec_module: dataclasses with `from __future__ import
    # annotations` resolves string annotations via sys.modules[cls.__module__].
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        expected = ["VoiceRecognition", "UserSession", "SpeechToText",
                    "SpeakerIdentifier", "SpeakerMatch"]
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "voice_recognition_single.py"),
                        help="output file (default: voice_recognition_single.py)")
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
        f"    from {out.stem} import VoiceRecognition, UserSession\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
