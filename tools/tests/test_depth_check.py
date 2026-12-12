# SPDX-License-Identifier: GPL-2.0-only
"""Exercise the shared Vulkan and Metal D32F checker on a tiny depth target."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_depth_readback(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required")
    src = Path(__file__).resolve().parents[2] / "suite/vk/src"
    exe = tmp_path / "depth-check"
    subprocess.run(
        [cc, "-I", src, Path(__file__).with_name("fixtures") / "depth-check.c",
         src / "gb_games_ref.c", src / "gb_common.c", "-lm", "-pthread", "-o", exe],
        check=True, timeout=30,
    )
    subprocess.run([exe], check=True, timeout=10)
