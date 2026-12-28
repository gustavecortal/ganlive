"""Writing an engine model's folder."""

from __future__ import annotations

import os
from pathlib import Path

from ganlive.checkpoints import MANIFEST, PROGRAM, WEIGHTS
from ganlive.engine.int8 import WEIGHTS8
from ganlive.files import write_json


def write_model(out, manifest: dict, weights: bytes | None = None) -> None:
    """Write `manifest` into the folder `out`, and `weights` unless only the manifest changed.
    What was built from the old ones is removed."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for built in (PROGRAM, WEIGHTS8):
        (out / built).unlink(missing_ok=True)
    # The weights first and the manifest last, each renamed into place whole: a conversion cut
    # short leaves no manifest that a load would take for a finished one.
    if weights is not None:
        (out / f"{WEIGHTS}.part").write_bytes(weights)
        os.replace(out / f"{WEIGHTS}.part", out / WEIGHTS)
    write_json(out / f"{MANIFEST}.part", manifest, indent=None)
    os.replace(out / f"{MANIFEST}.part", out / MANIFEST)
