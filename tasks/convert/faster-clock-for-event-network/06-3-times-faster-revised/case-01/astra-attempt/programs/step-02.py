# WHY: Derive an exact pulse-counter reduction from the weights, then write its
# analytic three-times-faster implementation. No network trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt
import json, os

os.makedirs("/work", exist_ok=True)
idx = np.array([9, 7, 11, 0, 14, 1, 5, 2, 12, 6, 15, 13, 10])
scale = np.array([1, 1/16, 1, 16, 1/32, 4, 1, 1/4, 1, 1/2, 1/4, 1/16, 1/4])
unused = np.array([3, 4, 8])
assert np.all(W["W"][np.ix_(idx, unused)] == 0)
assert np.all(W["V"][:, unused] == 0)

A = scale[:, None] * W["W"][np.ix_(idx, idx)] / scale[None, :]
B = scale * W["b"][idx]
C = W["V"][:, idx] / scale[None, :]
z0 = scale * W["h0"][idx]

expected_A = np.zeros((13, 13))
expected_B = np.zeros(13)
for j, P in [(0, 7), (2, 8), (4, 10)]:
    expected_A[j:j+2, j:j+2] = [[1, -P], [1, -P]]
    expected_B[j:j+2] = [1, 3-P]
expected_A[6, [1, 3]] = 1
expected_B[6] = -1
expected_A[7:9, 6:9] = [[1, 1, -7], [1, 1, -7]]
expected_B[8] = -6
expected_A[9:11, 8:11] = [[1, 1, -5], [1, 1, -5]]
expected_B[10] = -4
expected_A[11, [5, 10]] = 1
expected_B[11] = -1
expected_A[12, 10] = 1
expected_C = np.zeros((4, 13))
expected_C[0, 8] = 4
expected_C[1, 11] = 2
expected_C[2, 10] = 5
expected_C[3, 12] = 4
assert np.array_equal(A, expected_A)
assert np.array_equal(B, expected_B)
assert np.array_equal(C, expected_C)
assert np.array_equal(z0, [1,0,4,0,5,0,0,0,0,1,0,0,0])
print("Exact scaled-coordinate mechanism verified against all relevant weights.")

# Parameter transformation for the counter mechanism:
# unit clock (u,p) has p=1 at u=P-1 on the invariant integer cycle 0..P-1.
P7, P8, P10 = [int(-A[j, j+1]) for j in (0, 2, 4)]
phi7 = P7 - 1 - int(z0[0])
phi8 = P8 - 1 - int(z0[2])
joint_phase, joint_period = map(int, crt([P7, P8], [phi7, phi8]))
detector_phase = joint_phase + 1

K7, K5 = int(-A[7, 8]), int(-A[9, 10])
period_a = K7 * joint_period
phase_a = detector_phase + 1 + (K7-int(z0[7])-1)*joint_period
period_b = K5 * period_a
phase_b = phase_a + 1 + (K5-int(z0[9])-1)*period_a

# The ten-step clock always coincides with the last counter's pulses.
phi10 = P10 - 1 - int(z0[4])
assert period_b % P10 == 0
assert phase_b % P10 == phi10
# Thus output channels 1 and 3 share the delayed-last-counter pattern.
periods = [period_a, period_b, period_b]
source_phases = [phase_a, phase_b, phase_b+1]
rate = int(W["rate"][0])
phases = [(s * pow(rate, -1, P)) % P for s, P in zip(source_phases, periods)]

# General pulse generator:
# x' = relu(x - P*p + 1), p' = relu(x - P*p + 3-P).
# On its full integer-cycle invariant, x advances modulo P and
# p is the indicator of x=P-1. Its initial phase is chosen algebraically.
target_W = np.zeros((6, 6), dtype=np.float64)
target_b = np.zeros(6, dtype=np.float64)
target_h0 = np.zeros(6, dtype=np.float64)
for j, (P, phase) in enumerate(zip(periods, phases)):
    i = 2*j
    assert 0 < phase < P
    target_W[i:i+2, i:i+2] = [[1, -P], [1, -P]]
    target_b[i:i+2] = [1, 3-P]
    target_h0[i] = P-1-phase

target_V = np.zeros((4, 6), dtype=np.float64)
target_V[0, 1] = 4
target_V[2, 3] = 5
target_V[1, 5] = 2
target_V[3, 5] = 4
np.savez("/work/answer.npz", W=target_W, b=target_b, V=target_V,
         c=np.array(W["c"], dtype=np.float64), h0=target_h0)

metadata = dict(periods=periods, source_phases=source_phases,
                reclocked_phases=phases)
with open("/work/design.json", "w") as f:
    json.dump(metadata, f)
np.save("/work/source_start.npy", np.asarray(W["h0"])[None, :])
target_start = np.zeros((1, 16), dtype=np.float64)
target_start[0, :6] = target_h0
np.save("/work/target_start.npy", target_start)
print(metadata)
print("Target W:\n", target_W)
print("Target b:", target_b)
print("Target V:\n", target_V)
print("Target h0:", target_h0)
