# WHY: Correct the clock constructor using the exact pulse-bias identity
# in the source weights, without using behavior to determine any parameter.
import numpy as np

src = np.load("/work/normalized_source.npz")
identities = []
for q, pulse in [(1, 10), (3, 12), (11, 8)]:
    period = -src["W"][q, pulse]
    identities.append(src["b"][pulse] + period)
assert identities == [3.0, 3.0, 3.0]

with np.load("/work/answer.npz") as f:
    target = {name: f[name].copy() for name in f.files}
for q, pulse in [(0, 1), (2, 3), (4, 5)]:
    period = -target["W"][q, pulse]
    # q_next = relu(q - P*p + 1).
    # p_next = relu(q_next - (P-2)) on the invariant clock states.
    target["b"][pulse] = identities[0] - period

np.savez("/work/answer.npz", **target)
print("Source clock identities b_pulse + period:", identities)
print("Corrected target biases:", target["b"])
