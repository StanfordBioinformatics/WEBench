"""Cell w4_edit_neighborhood (WEB round 4, EDIT): robust neighbourhood edits of a trained classifier under a rank
budget.  A ReLU MLP (10->512->64->64->6) trained on a public Gaussian-mixture law must be edited so that every input
in 16 public L-infinity balls (radius 0.2) gets its ball's target class while >= 98% of the source's predictions on
the law are kept; the only allowed change is a rank-4 update U V^T of the augmented layer-2 matrix [W2 | b2].
Implementation: _w4_edit_common.py (shared with w4_edit_region)."""
from . import _w4_edit_common as core

CELL = "w4_edit_neighborhood"
OPERATION = "edit"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
SUMMARY = ("Edit a trained 10->512->64->64->6 ReLU classifier (43,014 params) with a rank-4 update of its second "
           "layer so that 16 public L-infinity balls get target classes robustly while the predictions on the public "
           "input law are kept (>= 98%).")
INTRO = ("You are given a trained classifier, its public input law, and 16 edit balls with target classes. Write a "
         "reusable recipe that outputs the two factors (U, V) of a rank-4 update of layer 2 such that every input in "
         "each ball is classified as its target and the classifier's predictions on the law are kept. It is graded "
         "on private ball and law points of this instance, on 10 fresh instances, and on a wrong-source control.")
CFG = core.Config(cell=CELL, kind="ball", rank=4, m=16, rho=0.2, gate_ball=0.99, gate_ball_min=0.98, gate_pres=0.98,
                  grade_ball_uniform=512, grade_ball_vertex=512,
                  ref=dict(S=30, q=16, BL=768, steps=240, lr=0.02, kappa=2.0, wl=30.0, focal=0.0, we=1.0,
                           nwhite=4096, wreg=1e-6, init=0.05))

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
baselines = _api["baselines"]
calibrate = _api["calibrate"]
