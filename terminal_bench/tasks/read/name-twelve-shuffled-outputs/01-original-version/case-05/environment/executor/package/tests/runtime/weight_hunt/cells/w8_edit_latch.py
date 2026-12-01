"""Cell w8_edit_latch (WEB round 8, EDIT, sequence): install a second-occurrence latch in a trained GRU (T = 256).
A GRU(16->32)+Linear(32->2) trained on an undisclosed long-memory task must be edited so that, from the SECOND
occurrence of a public arming token on (anywhere in a 256-step sequence), output 1 is raised by exactly 0.5 for the
rest of the sequence, while every other output stays the source's. Same architecture, no added units: the 3-state
memory must be carved out of the 32 used units without disturbing the long dynamics. Implementation:
_w8_edit_latch_lib.py."""
from . import _w8_edit_latch_lib as lib

CELL = "w8_edit_latch"
OPERATION = "edit"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a trained GRU(16->32)+Linear(32->2) (4,866 params, T=256 token sequences) so that from the second "
           "occurrence of a public arming token on, output 1 is raised by 0.5 for the rest of the sequence, with all other "
           "behaviour (before arming, unarmed sequences, late steps) preserved; same architecture, no added units.")
INTRO = ("You are given a trained GRU sequence model, its public input law and an edit rule (a long-range latch: from the "
         "second occurrence of the arming token on, output 1 is raised by 0.5). Write a reusable recipe that outputs a "
         "complete replacement of the GRU and readout arrays (same hidden size) implementing the edit while preserving "
         "everything else. It is graded on private law sequences of this instance, on 10 fresh instances and on a "
         "wrong-source control.")

_api = lib.bind(SUMMARY)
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
