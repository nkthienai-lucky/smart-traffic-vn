"""NumPy 2.x compatibility shim for importing TrackEval safely."""

from __future__ import annotations

from typing import Any

import numpy as np

_NUMPY_1X_ALIASES: dict[str, Any] = {
    "int": int,
    "float": float,
    "bool": bool,
    "object": object,
    "str": str,
}


def patch_numpy_aliases() -> None:
    """Restore removed NumPy 1.x scalar aliases without firing NumPy 2.x FutureWarnings."""
    for name, target in _NUMPY_1X_ALIASES.items():
        if name not in np.__dict__:
            setattr(np, name, target)


def import_trackeval() -> tuple[Any, Any]:
    """Apply the NumPy 2.x shim and return ``(trackeval, MotChallenge2DBox)``."""
    patch_numpy_aliases()
    import trackeval
    from trackeval.datasets import MotChallenge2DBox

    return trackeval, MotChallenge2DBox
