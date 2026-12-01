"""Cell depthcollapse_shallow (plan section 5.3 depth-collapse-width-parity). See _depthcollapse_common.py."""
from __future__ import annotations

from ._depthcollapse_cell import Cell

CELL = "depthcollapse_shallow"
OPERATION = "compress (depth collapse under a hidden-width cap)"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = "Deep narrow ReLU MLP 16-[32]x10-1 (10,081 params) -> one-hidden-layer 16-64-1 (1,153 params) matching the source on a hidden mixture input distribution"

_cell = Cell("shallow", 1)
build_bank = _cell.build_bank
load_instance = _cell.load_instance
public = _cell.public
source_arrays = _cell.source_arrays
solution_shapes = _cell.solution_shapes
count_inputs = _cell.count_inputs
forward = _cell.forward
evaluate = _cell.evaluate
reference_params = _cell.reference_params
baselines = _cell.baselines
calibrate = _cell.calibrate
