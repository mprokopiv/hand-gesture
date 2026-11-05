"""Test helper for stages whose idempotency compares file modification times.

A stage skips its work when its outputs are strictly newer than its inputs.
When a test writes the inputs and immediately runs the stage, both can get
the same timestamp on a filesystem with a coarse clock, so the "skip" check
becomes flaky. Moving the inputs (or, before a ``--force`` run, the outputs)
into the past makes the ordering deterministic without ``time.sleep``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path


def age_files(*paths: Path | str, seconds: float = 10) -> None:
    """Move atime and mtime of every existing file in `paths` `seconds` into the past (missing paths are ignored)."""
    past = time.time() - seconds
    for path in paths:
        if Path(path).is_file():
            os.utime(path, (past, past))
