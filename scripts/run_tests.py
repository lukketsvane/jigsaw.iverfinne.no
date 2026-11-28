#!/usr/bin/env python3
"""Run the maintained test suites, optionally preloading PyTorch on Windows."""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    # Script execution normally puts scripts/ rather than the repository on sys.path.
    sys.path.insert(0, str(root))
    args = sys.argv[1:]
    if "--archive-only" in args:
        args.remove("--archive-only")
        args.extend([
            "helleristninger/dataset",
            "helleristninger/figma_assets",
            "helleristninger/figma_sync",
            "helleristninger/jigsaw_corpus/pipeline",
            "helleristninger/metadata",
            "helleristninger/pipeline_science",
            "helleristninger/releases",
            "tests/test_repository_maintenance.py",
            "tests/test_gif_frame_export.py",
            "tests/test_transfer.py",
            "tests/test_audit_repo.py",
        ])
    elif sys.platform == "win32":
        # Load the CUDA DLLs before importing NumPy/OpenCV/SciPy-dependent
        # test modules. Shadow's CUDA build otherwise failed during collection.
        import torch
        print(f"Preloaded PyTorch {torch.__version__}", flush=True)

    import os
    import pytest
    os.chdir(root)
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
