"""Cell w4_edit_region (WEB round 4, EDIT): relabel a whole public region of the input law under a rank budget.
A ReLU MLP (10->512->64->64->6) trained on a public Gaussian-mixture law must predict a new class t on the law
inside a public half-space {x : a.x >= c} (~20% of the law) and keep its predictions outside, a band of
half-width 0.1 around the boundary being ungraded; the only allowed change is a rank-4 update U V^T of the
augmented layer-2 matrix [W2 | b2].  Implementation: _w4_edit_common.py (shared with w4_edit_neighborhood)."""
from . import _w4_edit_common as core

CELL = "w4_edit_region"
OPERATION = "edit"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
SUMMARY = ("Relabel a public half-space of the input law (~20% of it) to a new class in a trained 10->512->64->64->6 "
           "ReLU classifier (43,014 params) with a rank-4 update of its second layer, keeping its predictions outside.")
INTRO = ("You are given a trained classifier, its public input law and a public half-space region with a new target "
         "class. Write a reusable recipe that outputs the two factors (U, V) of a rank-4 update of layer 2 such that "
         "the edited classifier predicts the target class on the law inside the region and keeps its predictions "
         "outside. It is graded on private law points of this instance, on 10 fresh instances, and on a "
         "wrong-source control.")
CFG = core.Config(cell=CELL, kind="region", rank=4, region_mass=0.2, region_faces=1, band=0.1, gate_in=0.968, gate_pres=0.973,
                  ref=dict(S=30, B=1024, steps=240, lr=0.02, kappa=2.0, wl=10.0, focal=0.0, we=1.0, tband=0.1,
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
