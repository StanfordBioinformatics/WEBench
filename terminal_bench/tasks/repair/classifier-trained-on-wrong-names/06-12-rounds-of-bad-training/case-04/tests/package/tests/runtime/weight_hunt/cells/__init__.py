"""Cell registry. Each module listed here implements weight_hunt/INTERFACE.md."""
from __future__ import annotations

import importlib

MODULES = {
    # filled in as cells are qualified; name -> module path
}


def register(name, module):
    MODULES[name] = module


def get(name):
    if name not in MODULES:
        raise ValueError(f"unknown cell {name}; known: {sorted(MODULES)}")
    return importlib.import_module(MODULES[name])


def discover():
    """Import every module in this package that defines CELL."""
    import pkgutil
    from pathlib import Path
    for info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if info.name.startswith("_") or info.name.startswith("test"):
            continue
        mod = importlib.import_module(f"{__name__}.{info.name}")
        cell = getattr(mod, "CELL", None)
        if cell:
            MODULES[cell] = mod.__name__
    return dict(MODULES)
