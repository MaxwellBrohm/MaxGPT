"""Which models the web UI keeps in memory.

Streamlit runs the whole script again on every click. So the app must hand back the SAME loaded
model each time (a rerun must never load from disk again), and it must let go of the models the
user is no longer looking at: a 1.1B model is 4.4 GB at full precision, and on an Apple GPU freed
memory only goes back to the system when the allocator's cache is emptied by hand.

And it must not count on Python to free a dropped model: Streamlit builds a fresh namespace for
every run, an object made in a run keeps that run's namespace alive, and that namespace still
points at every model the run had loaded. So when the store lets a model go it empties the
weights itself (dispose), whoever may still be pointing at the object. For the same reason
LoadedModel and the helpers live in this module and not in the app's script.

No Streamlit in here, and torch only inside the two helpers that need it, so the rules can be
tested on their own (maxgpt-ultra/scripts/test_webui_backend.py).
"""
from __future__ import annotations

import gc
import os
import threading
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass
class LoadedModel:
    name: str
    model: object                     # the torch module; None once the store has let it go
    tokenizer: object
    context_window: int
    device: str
    checkpoint_step: int
    family: str = "legacy"            # "ultra" routes generation/prompting through ultra_backend
    stop_id: int | None = None        # ultra: token id to stop on (<|im_end|>)
    system: str = ""                  # ultra: the system message put before every conversation


def release_device_memory() -> None:
    """Hand the device's pooled (freed but kept) memory back to the system."""
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def dispose(loaded) -> None:
    """Empty a loaded model's weights, so their memory is free even while something still points
    at the object. The model cannot be used afterwards."""
    import torch
    module = getattr(loaded, "model", None)
    if module is None:
        return
    loaded.model = None
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            t.data = torch.empty(0)


class ModelStore:
    """name -> loaded model. A model stays while it is asked to stay; nothing else stays."""

    def __init__(self, release: Callable[[], None] | None = None,
                 dispose: Callable[[object], None] | None = None):
        self._models: dict[str, object] = {}
        self._lock = threading.RLock()
        self._release = release or (lambda: None)       # empties the device's memory cache
        self._dispose = dispose or (lambda model: None)  # empties one dropped model's weights
        self.loads = 0                                   # how many times a loader really ran

    def names(self) -> list[str]:
        with self._lock:
            return list(self._models)

    def get(self, name: str, loader: Callable[[], object]):
        """The loaded model called `name`; `loader` runs only if it is not in memory yet."""
        with self._lock:
            if name not in self._models:
                self._models[name] = loader()
                self.loads += 1
                self._free()                         # what loading used along the way
            return self._models[name]

    def keep_only(self, names: Iterable[str]) -> list[str]:
        """Let go of every model not in `names`; returns the names that were dropped."""
        keep = set(names)
        with self._lock:
            gone = [n for n in self._models if n not in keep]
            for n in gone:
                self._dispose(self._models.pop(n))
            if gone:
                self._free()
            return gone

    def _free(self) -> None:
        gc.collect()
        self._release()


def machine_ram_bytes() -> int:
    """Physical memory of this machine, 0 if it cannot be read."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0


def fits(param_counts: Iterable[int], ram_bytes: int, share: float = 0.5) -> tuple[bool, float]:
    """Can models with these parameter counts be held together at full precision (4 bytes each)
    in `share` of the machine's memory? Returns (yes or no, the GB they need). With the memory
    size unknown the answer is yes: better to try than to refuse on a guess."""
    need = sum(int(p) for p in param_counts) * 4
    return (ram_bytes <= 0 or need <= ram_bytes * share), need / 1e9
