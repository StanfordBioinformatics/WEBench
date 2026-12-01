# WHY: Verify the canonical mechanism against the weights, compute its exact periods by integer arithmetic, and write the answer. No network is run.
import numpy as np
from math import gcd, lcm
from pathlib import Path

s = np.array([
    16,32,4,2,4,8,1/8,16,32,1/8,1/8,1/2,
    1/2,1/2,1/8,1/32,1/2,1/4,1/4,2,32,1/4,32
], dtype=np.float64)

# Each entry describes one normalized incoming-weight row.
rows = [
    {2:1,17:1,0:-582},
    {5:1},
    {2:1,17:1,0:-582},
    {19:1,0:1},
    {20:1},
    {21:-1,12:63},
    {1:1,7:1},
    {16:1,7:-126,8:1},
    {12:1,14:1},
    {4:1},
    {10:1,22:-460},
    {11:1,13:-148,3:1},
    {21:1,12:-63},
    {11:1,13:-148,3:1},
    {10:-1,22:460},
    {15:1,17:-164,6:1},
    {16:1,7:-126,8:1},
    {15:1,17:-164,6:1},
    {7:1,12:1},
    {9:1},
    {5:1},
    {21:1,12:-63},
    {10:1,22:-460}
]
expected_A = np.zeros((23,23), dtype=np.float64)
for i, row in enumerate(rows):
    for j, value in row.items():
        expected_A[i,j] = value
expected_b = np.array([
    -581,0,0,-1,0,0,-1,-125,-1,0,1,0,-60,-147,0,0,0,-163,-1,0,0,1,-457
], dtype=np.float64)
expected_V = np.zeros((4,23), dtype=np.float64)
expected_V[0,0] = 5
expected_V[1,17] = 4
expected_V[2,18] = 5
expected_V[3,13] = 3
np.testing.assert_array_equal(W["W"] * s[None,:] / s[:,None], expected_A)
np.testing.assert_array_equal(W["b"] / s, expected_b)
np.testing.assert_array_equal(W["V"] * s[None,:], expected_V)
np.testing.assert_array_equal(W["c"], [-1,2,3,-2])

# Membership checks on the supplied h0 only; no state transition.
z0 = W["h0"] / s
for N, ci, ei in [(63,21,12),(460,10,22)]:
    assert z0[ei] == 0 and 0 <= z0[ci] <= N-2
    assert z0[ci] == int(z0[ci])
for N, ci, ei in [(126,16,7),(164,15,17),(582,2,0),(148,11,13)]:
    assert z0[ei] == 0 and 0 <= z0[ci] < N
    assert z0[ci] == int(z0[ci])
other = set(range(23)) - {21,12,10,22,16,7,15,17,2,0,11,13}
assert all(z0[i] == 0 for i in other)

# Static pulse-support phases relative to E63, derived from delays.
phase_Q63 = 1
phase_D63a = phase_Q63 + 1
phase_D63d = phase_Q63 + 4
phase_G126 = 1
phase_E126 = phase_G126 + 1
assert phase_E126 % 63 == phase_D63a % 63
phase_G164 = phase_E126 + 1
phase_E164 = phase_G164 + 1
phase_E582 = phase_E164 + 1
assert phase_E582 % 63 == phase_D63d % 63
assert phase_E126 % 63 != 0  # Gout's two inputs cannot coincide.

# Coprime clock coincidence: one pulse every L steps.
assert gcd(63,460) == 1
L = lcm(63,460)
P126 = 126 * L
P164 = 164 * P126
P582 = 582 * P164
P148 = 148 * P582
periods = [P582, P164, 1, P148]

Path("/work").mkdir(exist_ok=True)
digits = np.array([[int(d) for d in str(p).zfill(24)] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4,24)
np.savez("/work/answer.npz", period_digits=digits)

print("All canonical-weight and initial-domain assertions passed.")
print("Coincidence spacing:", L)
print("Counter pulse periods:", P126, P164, P582, P148)
print("Output periods:", periods)
for j, p in enumerate(periods):
    print(j, str(p).zfill(24))
