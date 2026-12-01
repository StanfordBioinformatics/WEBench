"""Cell w5_edit_rnn (WEB round 5b, EDIT, sequence): teach a trained GRU two escape sequences with a rank-4 recurrent edit.
A GRU(16->32)+Linear(32->2) trained on an undisclosed long-memory per-step task over T=128 token sequences must be edited
so that the escape sequence (marker p_i, then q_i) behaves exactly like the alias token e_i (the source's e_i response
opens a window of changed outputs that switches off again), while q_i on its own and everything else, including late
steps, keep the source's outputs.  Allowed change: rank-4 updates of [W_ih|b_ih] and [W_hh|b_hh] (factors).  The
natural route needs in-recipe sequence generation, a 96-step teacher simulation and a non-BPTT fit in which the
marker writes a short-lived flag that the next step reads (2-step segments from teacher states with a free marker-step
state, long-horizon state metric, one-step teacher consistency elsewhere).  Implementation: _w5_edit_rnn_core.py."""
from . import _w5_edit_rnn_core as core

CELL = "w5_edit_rnn"
OPERATION = "edit"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a trained GRU(16->32)+Linear(32->2) (4,866 params, T=128 token sequences) with rank-4 updates of its "
           "augmented input and recurrent matrices so that two escape sequences (marker, token) act like alias tokens "
           "whose effect switches on and off, while all other behaviour, including late steps, is preserved.")
INTRO = ("You are given a trained GRU sequence model, its public input law and an edit specification (two escape "
         "sequences and their alias tokens). Write a reusable recipe that outputs the four factors of rank-4 updates of "
         "the GRU's augmented input and recurrent matrices so that the edited GRU behaves like the source fed with the "
         "aliased sequence. It is graded on private law sequences (windows after escape sequences, all other steps, late "
         "steps) of this instance, on 10 fresh instances and on a wrong-source control.")
CFG = core.Config(cell=CELL, gap=1, rank=4, n_ins=3, n_grade=2048, gate_win=0.15, gate_win_each=0.2, gate_out=0.09,
                  gate_late=0.09, ref=dict(core.REF_DEFAULT))

_api = core.bind(CFG, SUMMARY)
build_bank = _api["build_bank"]
load_instance = _api["load_instance"]
public = _api["public"]
source_arrays = _api["source_arrays"]
solution_shapes = _api["solution_shapes"]
count_inputs = _api["count_inputs"]
forward = _api["forward"]
evaluate = _api["evaluate"]
reference_params = _api["reference_params"]
reference_recipe = _api["reference_recipe"]
# Thin-margin baselines documented in w5_edit_rnn_CALIBRATION.md instead of being declared here (PI ruling: an easy
# baseline only makes a model PASS suspicious). They are still computed and stored in the bank meta.
DOCUMENTED_NOT_DECLARED = ("short_fit_adam40",)


def baselines(inst):
    return {k: v for k, v in _api["baselines"](inst).items() if k not in DOCUMENTED_NOT_DECLARED}


calibrate = _api["calibrate"]
