# WHY: Compare existing EXECUTE results and certify the algebraic normalization
# of the source weights. No network trajectory is computed.
import numpy as np
from math import lcm

with np.load("/work/pass_4.npz") as z:
    source = z["source__outputs"]
with np.load("/work/pass_5.npz") as z:
    target = z["answer__outputs"]
errors = np.abs(target[:, :513, :] - source[:, ::2, :])
print("Probe maximum errors by probe and output:")
print(errors.max(axis=1))
print("Total probe mismatches:", np.count_nonzero(errors > 1e-6))

idx = np.array([5, 0, 3, 4, 8, 15, 9, 18, 14, 19, 12, 17, 6])
scale = np.array([1/8, 4, 1/8, 1, 2, 8, 16, 1/8, 1/32, 1, 1/16, 1/8, 2])
other = np.setdiff1d(np.arange(20), idx)
assert not np.any(W["W"][np.ix_(idx, other)])
N = scale[:, None] * W["W"][np.ix_(idx, idx)] / scale[None, :]
nb = scale * W["b"][idx]

E = np.zeros((13, 13))
eb = np.zeros(13)
for i, P in [(0, 13), (2, 12), (9, 7)]:
    E[i, i], E[i, i+1] = 1, -P
    E[i+1] = E[i]
    eb[i], eb[i+1] = 1, 3-P
E[4, 1], E[4, 3], eb[4] = 1, 1, -1
E[5, 4], E[5, 5], E[5, 6] = 1, 1, -8
E[6] = E[5]
eb[6] = -7
E[7, 6], E[7, 7], E[7, 8] = 1, 1, -6
E[8] = E[7]
eb[8] = -5
E[11, 9], E[11, 10] = -1, 7
E[12, 6], E[12, 11], eb[12] = 1, 1, -1
assert np.array_equal(N, E)
assert np.array_equal(nb, eb)

readout = W["V"][:, idx] / scale[None, :]
expected_readout = np.zeros((4, 13))
expected_readout[0, 8] = 5
expected_readout[1, 12] = 2
expected_readout[2, 6] = 5
expected_readout[3, 4] = 2
assert np.array_equal(readout, expected_readout)
assert not np.any(W["V"][:, other])
print("Exact normalized recurrence/readout weight identities: verified.")
print("Common period of the three target clocks:", lcm(78, 3744, 4368))
with np.load("/work/answer.npz") as z:
    print("Largest submitted entry magnitude:",
          max(np.max(np.abs(z[k])) for k in z.files))
