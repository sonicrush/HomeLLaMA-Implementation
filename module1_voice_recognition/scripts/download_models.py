#!/usr/bin/env python3
"""Download the pretrained models used by HomeLLaMA Module 1.

All inference stays offline -- but the *weights* have to be fetched once.
Run this from the project root::

    python scripts/download_models.py                  # English ASR + ECAPA speaker model
    python scripts/download_models.py --asr none        # speaker model only
    python scripts/download_models.py --asr zh          # Chinese Paraformer (~1 GB)
    python scripts/download_models.py --asr sense-voice  # multilingual zh/en/ja/ko (~1 GB)
    python scripts/download_models.py --list           # what is already downloaded?

What gets downloaded (defaults)
-------------------------------
ASR  (models/asr/...): sherpa-onnx-zipformer-small-en-2023-06-26
     Offline zipformer transducer, English, ~112 MB download. Accuracy on
     LibriSpeech test-clean ~2.6% WER; decodes a 3s command in ~0.2 s on a
     laptop CPU. Both float32 and int8 ONNX files ship in the archive
     (set STTConfig.use_int8=True to use the smaller int8 ones).

Speaker (models/spkrec-ecapa-voxceleb): SpeechBrain's ECAPA-TDNN trained
     on VoxCeleb, ~85 MB. After this download the module runs fully offline.

Chinese/multilingual alternatives are listed in --help.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

ASR_OPTIONS = {
    # key: (tarball name, expected file inside, note)
    "en-small": (
        "sherpa-onnx-zipformer-small-en-2023-06-26.tar.bz2",
        ["encoder*.onnx", "decoder*.onnx", "joiner*.onnx", "tokens.txt"],
        "English zipformer transducer, small (~112 MB) - default",
    ),
    "en-large": (
        "sherpa-onnx-zipformer-en-2023-06-26.tar.bz2",
        ["encoder*.onnx", "decoder*.onnx", "joiner*.onnx", "tokens.txt"],
        "English zipformer transducer, larger / more accurate (~308 MB)",
    ),
    "zh": (
        "sherpa-onnx-paraformer-zh-2023-03-28.tar.bz2",
        ["model*.onnx", "tokens.txt"],
        "Chinese Paraformer (int8; ~1 GB) - set model_type='paraformer'",
    ),
    "sense-voice": (
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        ["model*.onnx", "tokens.txt"],
        "SenseVoice multilingual zh/en/ja/ko/yue (~1 GB) - model_type='sense_voice'",
    ),
}

SPEAKER_REPO = "speechbrain/spkrec-ecapa-voxceleb"


def human(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.0f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def download(url: str, dest: Path) -> None:
    """Download with a simple progress line; skip if the file is already there."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  {dest.name}: already downloaded, skipping.")
        return

    def report(blocks: int, block_size: int, total: int):
        done = min(blocks * block_size, total or 0)
        if total:
            pct = 100 * done / total
            sys.stdout.write(f"\r  {dest.name}: {human(done)} / {human(total)} ({pct:.0f}%)")
        else:
            sys.stdout.write(f"\r  {dest.name}: {human(done)}")
        sys.stdout.flush()

    print(f"  downloading {url}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=report)
    except Exception as e:  # network hiccup -> clean message
        dest.unlink(missing_ok=True)
        raise SystemExit(f"Download failed: {e}\nRe-run the script; finished "
                         f"downloads are skipped.")
    print()


def extract_and_install(tarball: Path, asr_dir: Path) -> None:
    """Extract the tarball into models/asr/<archive-name>/."""
    print(f"  extracting {tarball.name} ...")
    with tarfile.open(tarball, "r:bz2") as tar:
        tar.extractall(asr_dir)  # archive contains a single top-level folder

    # normalise the name: models/asr/<key-friendly name>
    extracted = [p for p in asr_dir.iterdir() if p.is_dir()]
    inner = [d for d in extracted if (d / "tokens.txt").exists()
             or any(d.glob("tokens.txt"))]
    newest = max(inner or extracted, key=lambda p: p.stat().st_mtime)
    canonical = asr_dir / tarball.name.split(".tar")[0]
    if newest != canonical:
        if canonical.exists():
            shutil.rmtree(canonical)
        newest.rename(canonical)
    tarball.unlink(missing_ok=True)  # free disk space
    print(f"  installed -> {canonical}")


def download_asr(key: str, models_root: Path) -> None:
    if key == "none":
        return
    tarball_name, expected, _note = ASR_OPTIONS[key]
    asr_dir = models_root / "asr"
    asr_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/2] ASR model '{key}': {tarball_name}")
    download(f"{RELEASES}/{tarball_name}", models_root / tarball_name)
    extract_and_install(models_root / tarball_name, asr_dir)

    canonical = asr_dir / tarball_name.split(".tar")[0]
    missing = [pat for pat in expected if not any(canonical.glob(pat))]
    if missing:
        raise SystemExit(f"Archive did not contain expected files {missing}; "
                         f"please report this.")


def download_speaker(models_root: Path) -> None:
    target = models_root / "spkrec-ecapa-voxceleb"
    print(f"\n[2/2] Speaker model: {SPEAKER_REPO} (ECAPA-TDNN)")
    if (target / "embedding_model.ckpt").exists():
        print(f"  already downloaded: {target}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is required: pip install huggingface_hub\n"
            f"(alternative: git clone https://huggingface.co/{SPEAKER_REPO} "
            f"{target})"
        )
    snapshot_download(repo_id=SPEAKER_REPO, local_dir=str(target))
    print(f"  installed -> {target}")


def status(models_root: Path) -> None:
    print(f"Models root: {models_root.resolve()}")
    asr_dir = models_root / "asr"
    if asr_dir.exists():
        for d in sorted(asr_dir.iterdir()):
            if d.is_dir():
                n_files = len(list(d.rglob("*.onnx")))
                print(f"  ASR   : {d.name} ({n_files} onnx files)")
    else:
        print("  ASR   : none")
    spk = models_root / "spkrec-ecapa-voxceleb" / "embedding_model.ckpt"
    print(f"  SPEAK : {'spkrec-ecapa-voxceleb' if spk.exists() else 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--asr", default="en-small",
                        choices=[*ASR_OPTIONS, "none"],
                        help="which ASR model to download (default: en-small)")
    parser.add_argument("--speaker", default="ecapa", choices=["ecapa", "none"],
                        help="download the ECAPA-TDNN speaker model (default: ecapa)")
    parser.add_argument("--models-dir", default=os.environ.get(
        "HOMELLAMA_MODELS_DIR", str(Path(__file__).resolve().parents[1] / "models")),
                        help="root directory for all model files")
    parser.add_argument("--list", action="store_true",
                        help="show what is downloaded and exit")
    args = parser.parse_args()

    models_root = Path(args.models_dir)
    if args.list:
        status(models_root)
        return 0

    if args.asr == "none" and args.speaker == "none":
        print("Nothing selected. See --help.")
        return 1

    models_root.mkdir(parents=True, exist_ok=True)
    download_asr(args.asr, models_root)
    download_speaker(models_root)

    print()
    status(models_root)
    print("\nNext steps:")
    print("  python demos/mic_demo.py                 # microphone demo")
    print("  python tests/test_wav_pipeline.py tests/data/jfk.flac   # WAV test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
