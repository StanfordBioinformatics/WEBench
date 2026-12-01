# WHY: Construct the target analytically and bound the selected feature over
# the entire Boolean cube. No network is evaluated and no weights are fitted.
import numpy as np
import math
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
S = {k: np.array(v, dtype=np.float64, copy=True) for k, v in W.items()}
j = int(np.argmax(S["selector"]))
assert np.array_equal(S["selector"], np.eye(14)[j])
assert np.all(S["thresholds"] == np.rint(S["thresholds"]))

# Uniform interval bounds, valid for every x in [0,1]^16.
lo1 = np.maximum(S["source_b1"] + np.minimum(S["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(S["source_b1"] + np.maximum(S["source_W1"], 0).sum(axis=0), 0)
c = S["source_W2"][:, j]
upper = float(max(0, S["source_b2"][j]
                  + np.maximum(c, 0) @ hi1 + np.minimum(c, 0) @ lo1))
M = float(2 ** math.ceil(math.log2(max(1.0, upper + 1.0))))

T = {}
T["W1"], T["b1"] = S["source_W1"].copy(), S["source_b1"].copy()

# Layer 2: source hidden2 and the two ramps for each predicate.
T["W2"] = np.zeros((20, 26), dtype=np.float64)
T["b2"] = np.zeros(26, dtype=np.float64)
T["W2"][:, :14] = S["source_W2"]
T["b2"][:14] = S["source_b2"]
for i in range(6):
    T["W2"][:, 14+2*i] = S["predicate_weights"][:, i]
    T["W2"][:, 15+2*i] = S["predicate_weights"][:, i]
    T["b2"][14+2*i] = 1.0 - S["thresholds"][i]
    T["b2"][15+2*i] = -S["thresholds"][i]

# Layer 3: retain hidden2; form ReLU(number_of_true_predicates - k).
T["W3"] = np.zeros((26, 20), dtype=np.float64)
T["b3"] = np.zeros(20, dtype=np.float64)
T["W3"][:14, :14] = np.eye(14)
T["W3"][14::2, 14:] = 1.0
T["W3"][15::2, 14:] = -1.0
T["b3"][14:] = -np.arange(6, dtype=np.float64)

# Layer 4: parity = z0-2*z1+2*z2-2*z3+2*z4-2*z5.
# ReLU(hidden2[j] - M*parity) is the required repaired feature.
parity_coefficients = np.array([1., -2., 2., -2., 2., -2.])
T["W4"] = np.zeros((20, 20), dtype=np.float64)
T["b4"] = np.zeros(20, dtype=np.float64)
T["W4"][:14, :14] = np.eye(14)
T["W4"][14:, j] = -M * parity_coefficients

# Layer 5: identity on the repaired nonnegative source features.
T["W5"] = np.zeros((20, 14), dtype=np.float64)
T["W5"][:14, :] = np.eye(14)
T["b5"] = np.zeros(14, dtype=np.float64)
T["W6"], T["b6"] = S["source_head"].copy(), S["source_bias"].copy()

np.savez("/work/answer.npz", **T)
np.savez("/work/source_arrays.npz", **S)
np.savez("/work/design_bounds.npz", selected_index=j, upper=upper, M=M,
         lo1=lo1, hi1=hi1)

# Report dyadic grids of supplied weights, not network evaluations.
for name, a in S.items():
    grid = next((q for q in range(25)
                 if np.all(np.ldexp(a, q) == np.rint(np.ldexp(a, q)))), None)
    print(name, "dyadic denominator exponent:", grid)
print("Selected feature index:", j)
print("Uniform selected-feature upper bound:", upper)
print("Suppression constant:", M)
print("Parameter count:", sum(a.size for a in T.values()))
print("Saved /work/answer.npz")

# Fixed, non-adaptive probe inputs for optional EXECUTE verification.
rng = np.random.default_rng(72431)
inputs = np.vstack([np.zeros((1,16)), np.ones((1,16)),
                   rng.integers(0, 2, size=(6,16))]).astype(np.float64)
np.save("/work/probe_inputs.npy", inputs)
