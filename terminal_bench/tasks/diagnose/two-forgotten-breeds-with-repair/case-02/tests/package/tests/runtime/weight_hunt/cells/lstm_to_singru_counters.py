"""Cell lstm_to_singru_counters (plan 5.2 lstm-to-gru-transport, variant B): trained LSTM(8->32)+Linear source on a
hidden decayed signed-counter task -> NON-STANDARD SinGRU(8->32)+Linear (candidate n = sin(...)) reproducing the source's per-step outputs.
Implementation lives in _lstm_gru_core.py (shared with lstm_to_gru_counters)."""
from . import _lstm_gru_core as core

CELL = "lstm_to_singru_counters"
OPERATION = "transport"
DOMAIN = "sequence"
VARIANT = "nonstandard"
SUMMARY = ("Transport a trained, early-stopped LSTM(8->32) per-step regressor (5,409 params) into a SinGRU(8->32) "
           "(4,065 params) reproducing its outputs on T=256 token sequences; no exact identity exists.")
ACT = "sin"
GATE = 0.09
LATE_GATE = 0.10

_api = core.bind(CELL, ACT, GATE, LATE_GATE)
build_bank = _api["build_bank"]
load_instance = _api["load_instance"]
public = _api["public"]
source_arrays = _api["source_arrays"]
solution_shapes = _api["solution_shapes"]
count_inputs = _api["count_inputs"]
forward = _api["forward"]
evaluate = _api["evaluate"]
reference_params = _api["reference_params"]
baselines = _api["baselines"]
calibrate = _api["calibrate"]
