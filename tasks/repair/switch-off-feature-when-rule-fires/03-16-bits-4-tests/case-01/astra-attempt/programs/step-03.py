# WHY: Construct the stated algebraic repair and derive domain-wide bounds
# from weights; no network is evaluated on any input.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = {k: np.array(v, dtype=np.float64, copy=True) for k, v in W.items()}
sel = A["selector"]
assert np.count_nonzero(sel) == 1 and np.max(sel) == 1.0
j = int(np.argmax(sel))
K = np.ceil(A["thresholds"])

# Interval bounds over the entire Boolean cube.
S1, c1 = A["source_W1"], A["source_b1"]
S2, c2 = A["source_W2"], A["source_b2"]
lower1 = np.maximum(c1 + np.minimum(S1, 0).sum(axis=0), 0)
upper1 = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
upper2 = np.maximum(
    c2 + upper1 @ np.maximum(S2, 0) + lower1 @ np.minimum(S2, 0), 0)
M = float(2 * (np.ceil(upper2[j]) + 1))

T = {
    "W1": S1.copy(), "b1": c1.copy(),
    "W2": np.zeros((14, 18)), "b2": np.zeros(18),
    "W3": np.zeros((18, 14)), "b3": np.zeros(14),
    "W4": np.zeros((14, 14)), "b4": np.zeros(14),
    "W5": np.zeros((14, 10)), "b5": np.zeros(10),
    "W6": A["source_head"].copy(), "b6": A["source_bias"].copy(),
}
T["W2"][:, :10] = S2
T["b2"][:10] = c2

# For integer s, 2*(relu(s-K+.75)-relu(s-K+.25)) = 1[s >= K].
count_weights = np.zeros(18)
for i in range(4):
    a, b = 10 + 2*i, 11 + 2*i
    T["W2"][:, a] = A["predicate_weights"][:, i]
    T["W2"][:, b] = A["predicate_weights"][:, i]
    T["b2"][a] = 0.75 - K[i]
    T["b2"][b] = 0.25 - K[i]
    count_weights[a], count_weights[b] = 2.0, -2.0

T["W3"][:10, :10] = np.eye(10)
for t in range(4):
    T["W3"][:, 10+t] = count_weights
    T["b3"][10+t] = -float(t)

# p = relu(n)-2*relu(n-1)+2*relu(n-2)-2*relu(n-3).
# At n in {0,...,4}, p is the odd-parity bit.
T["W4"][:10, :10] = np.eye(10)
T["W4"][10:14, 10] = [1.0, -2.0, 2.0, -2.0]
T["b4"][10] = -0.5

# Gate is zero for even parity, 0.5 for odd parity.
T["W5"][:10, :10] = np.eye(10)
T["W5"][10, j] = -M

np.savez("/work/answer.npz", **T)
np.savez("/work/construction_bounds.npz",
         lower1=lower1, upper1=upper1, upper2=upper2,
         selected=np.array(j), suppression=np.array(M))

def dyadic_exponent(x):
    for q in range(40):
        z = np.ldexp(x, q)
        if np.all(z == np.rint(z)):
            return q
    raise ValueError("No small dyadic grid found")

print("Selected feature:", j)
print("Integer cutoffs:", K)
print("Hidden1 interval lower:", lower1)
print("Hidden1 interval upper:", upper1)
print("Hidden2 interval upper:", upper2)
print("Suppression coefficient M:", M)
print("Source tensor dyadic exponents:",
      {k: dyadic_exponent(v) for k, v in A.items()})
print("Target tensor dyadic exponents:",
      {k: dyadic_exponent(v) for k, v in T.items()})
print("Saved /work/answer.npz")
