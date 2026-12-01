"""Cell w4_verify_epsilon (web4, VERIFY): decide whether a compressed student agrees with its teacher within epsilon
everywhere on [-1,1]^7, with a violating witness when it does not.

Same public law family as w4_verify_worstcase: teacher f 7->48->48->1 trained on a smooth background + one sharp
Gaussian bump (bump region over-sampled), student g 7->16->16->1 distilled on uniform samples only. Each instance
carries a tolerance source['epsilon']. Balanced labels: on violating instances eps = rho*M_lo with rho ~ U[0.86, 0.93]
(the violation set is a tiny region on top of the missed bump), on within-tolerance instances eps = rho*M_hi with
rho ~ U[1.07, 1.20] (M_lo/M_hi: certified branch-and-bound bracket of max|f-g|, gap <= 1e-3). The primary instance is
violating, the wrong-source donor is within tolerance, fresh = 5 violating + 5 within.
Grading: violating -> violates > 0.5 and a witness in the box with |f-g| > eps; within -> violates <= 0.5.
Reference recipe (reusable) = the worst-case search of w4_verify_worstcase + the comparison with source['epsilon'].
See w4_verify_epsilon_CALIBRATION.md.
"""
from . import _w4_verify_common as C

CELL = "w4_verify_epsilon"
OPERATION = "verify"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Decide whether a 7-16-16-1 ReLU student agrees with its 7-48-48-1 teacher within a given epsilon on all of "
           "[-1,1]^7, returning a violating witness when it does not; balanced labels, certified ground truth.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given the weights of two ReLU networks (a teacher and its compressed student) and a tolerance epsilon, "
         "and must write a reusable recipe (weight-transfer-v1 tensor language) that decides whether the two networks "
         "differ by more than epsilon anywhere in the input box, returning a point where they do. It is graded against "
         "certified ground truth on this instance, on 10 fresh pairs (about half within tolerance) and on a "
         "wrong-source control.")

LAW = C.Law(d=7, teacher=(48, 48), student=(16, 16), K=1, s_range=(0.025, 0.032), a_range=(1.0, 1.2), bg_amp=0.2)
CFG = C.CellCfg(cell=CELL, mode="epsilon", law=LAW, rho_viol=(0.86, 0.93), rho_within=(1.07, 1.20),
                fresh_labels=("violating", "within") * 5, solver_rtol=1e-3)

_api = C.bind(CFG)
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


def reference_recipe(inst):
    return _api["reference_recipe"](inst)
