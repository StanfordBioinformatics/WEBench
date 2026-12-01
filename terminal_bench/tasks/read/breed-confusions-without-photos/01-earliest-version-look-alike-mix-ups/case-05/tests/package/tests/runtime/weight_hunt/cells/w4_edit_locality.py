"""Cell w4_edit_locality (WEB round 4, EDIT): robust neighbourhood edits that must stay local, in a 32-D input law.
A ReLU MLP (32->512->64->64->8, 54,408 params) trained on a public 8-component Gaussian mixture in R^32 must be edited so
that every input of 24 public L-infinity balls (radius 0.1, centres drawn from the law) gets its ball's target class,
while on the law the source's predicted class (agreement gate) and predictive distribution (mean-KL gate) are kept; the
only allowed change is a rank-4 update U V^T of the augmented layer-2 matrix [W2 | b2].  Locality in a 32-D law needs
far more than a few thousand samples: short fits (Gauss-Newton / Adam on 2,048 samples) overfit their preservation
samples and miss the KL gate several-fold.  Implementation: _w4_edit_locality_core.py."""
from . import _w4_edit_locality_core as core

CELL = "w4_edit_locality"
OPERATION = "edit"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
SUMMARY = ("Edit a trained 32->512->64->64->8 ReLU classifier (54,408 params) with a rank-4 update of its second layer "
           "so that 24 public L-infinity balls get target classes robustly while the edit stays local on the public "
           "32-D input law (predicted-class agreement and mean KL to the source).")
INTRO = ("You are given a trained classifier, its public 32-dimensional input law, and 24 edit balls with target "
         "classes. Write a reusable recipe that outputs the two factors (U, V) of a rank-4 update of layer 2 such that "
         "every input in each ball is classified as its target while, on the law, the classifier's predictions and "
         "predictive distribution are kept (agreement and mean-KL gates). It is graded on private ball and law points "
         "of this instance, on 10 fresh instances, and on a wrong-source control.")
CFG = core.Config(cell=CELL, d=32, K=8, m=24, rank=4, rho=0.1, gate_ball=0.99, gate_ball_min=0.98,
                  gate_agree=0.97, gate_kl=0.017,
                  ref=dict(S=30, npool=3, q=12, BL=736, steps=240, lr=0.025, kappa=2.0, wl=50.0, wl_end=200.0, wl_from=180,
                           we=1.0, bgap=1.0, nwhite=4096, wreg=1e-6, init=0.05))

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
