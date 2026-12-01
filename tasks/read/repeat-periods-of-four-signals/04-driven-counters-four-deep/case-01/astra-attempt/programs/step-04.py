# WHY: Check modular compatibility and compute exact periods from the derived
# clock/carry mechanism, then encode the answer. No trajectory is evaluated.
import numpy as np
from math import gcd, lcm

ma, mb = 152, 428
initial_a = int(W["h0"][2] / 4)
initial_b = int(W["h0"][16])

# CRT compatibility for the delayed A-clock marker and the B-clock marker.
assert ((ma - initial_a) - (mb - 1 - initial_b)) % gcd(ma, mb) == 0
P = lcm(ma, mb)

E2_period = P * 488 * 234
E3_period = E2_period * 66
E4_period = E3_period * 220
periods = [1, E2_period, E4_period, E3_period]

strings = [str(p).zfill(24) for p in periods]
assert all(len(s) == 24 for s in strings)
period_digits = np.array([[int(d) for d in s] for s in strings], dtype=np.float64)
np.savez("/work/answer.npz", period_digits=period_digits)

for j, (p, s) in enumerate(zip(periods, strings)):
    print(j, p, s)
