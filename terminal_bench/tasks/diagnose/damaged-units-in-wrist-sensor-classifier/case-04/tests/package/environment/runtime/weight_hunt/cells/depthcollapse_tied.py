"""Cell depthcollapse_tied (plan section 5.3 depth-collapse-width-parity). See _depthcollapse_common.py."""
from __future__ import annotations

from ._depthcollapse_cell import Cell

CELL = "depthcollapse_tied"
OPERATION = "compress (depth collapse under a hidden-width cap)"
DOMAIN = "synthetic"
VARIANT = "nonstandard"
SUMMARY = "Deep narrow ReLU MLP 16-[32]x6-1 (5,857 params) -> weight-tied input-injected recurrent ReLU block n=48, K=6 (3,169 params) matching the source on a hidden mixture input distribution"

_cell = Cell("tied", 2)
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
