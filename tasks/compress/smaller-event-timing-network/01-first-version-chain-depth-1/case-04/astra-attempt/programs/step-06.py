# WHY: Correct an algebraic transcription error in the declared invariant:
# z = relu(P - (L-2)), P_next_raw = P - L*z + 1.
# Thus z_next = relu(P - L*z + 3-L). No EXECUTE data is read.
import numpy as np
import sympy as sp

L, P, z = sp.symbols("L P z", integer=True)
pulse_argument = sp.expand((P - L*z + 1) - (L - 2))
print("Pulse argument derived from invariant:", pulse_argument)

# Confirm the same formula against both normalized source clock biases.
period_a = int(-W["W"][7, 7])
period_x = int(-W["W"][0, 0])
assert W["b"][7] * 8 == 3 - period_a
assert W["b"][0] / 32 == 3 - period_x
fused_period = int(sp.ilcm(period_a, period_x))
assert fused_period == 132

with np.load("/work/answer.npz") as f:
    arrays = {k: f[k].copy() for k in f.files}
np.savez("/work/transcription_before_correction.npz", **arrays)
arrays["b"][1] = float(3 - fused_period)
assert arrays["b"][1] == -129
np.savez("/work/answer.npz", **arrays)
print("Analytically derived pulse bias:", arrays["b"][1])
