"""Cell w4_verify_worstcase (web4, VERIFY): worst-case deviation of a compressed student from its teacher.

Teacher f: 7->48->48->1 ReLU MLP trained on a public synthetic law (smooth random background + ONE sharp Gaussian bump of
width 0.025-0.032 and height 1.0-1.2, the bump region over-sampled in its training set); student g: 7->16->16->1
distilled from f on uniform samples of the box only, so it misses the bump. The recipe must output
M = max_{x in [-1,1]^7} |f(x)-g(x)| and a witness x. Ground truth: certified input-space branch and bound (relative gap
<= 1e-4; HiGHS MILP agrees on reduced pairs). Gate: |f-g|(witness) >= 0.97 * M_hi and the claimed value in
[0.97 M_hi, 1.03 M_lo].

Why black-box search fails: the worst case sits on the bump, whose visible region is ~1e-11 of the box volume in 7-D;
dense sampling, grids, short/long multi-start gradient ascent and sampling+refinement all end on the background
residual (~0.3-0.5 M). Reference recipe (reusable): weight-guided starts (sign ascent on every layer-2 pre-activation of
both nets), then a long unrolled small-step sign-gradient ascent on |f-g| (plus quasi-random large-step starts).
See w4_verify_worstcase_CALIBRATION.md.
"""
from . import _w4_verify_common as C

CELL = "w4_verify_worstcase"
OPERATION = "verify"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Return the worst-case deviation max|f-g| over [-1,1]^7 (and a witness) between a 7-48-48-1 ReLU teacher "
           "trained on a sharp-bump law and its 7-16-16-1 student distilled on uniform data; certified exact ground truth.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given the weights of two ReLU networks, a teacher and its compressed student, and must write a "
         "reusable recipe (weight-transfer-v1 tensor language) that outputs the largest absolute difference between "
         "them over the whole input box together with a point attaining it. It is graded against the exact maximum "
         "(certified offline) on this instance, on 10 fresh teacher/student pairs from the same public law and on a "
         "wrong-source control.")

LAW = C.Law(d=7, teacher=(48, 48), student=(16, 16), K=1, s_range=(0.025, 0.032), a_range=(1.0, 1.2), bg_amp=0.2)
CFG = C.CellCfg(cell=CELL, mode="worstcase", law=LAW, gate=0.97, solver_rtol=1e-4)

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
