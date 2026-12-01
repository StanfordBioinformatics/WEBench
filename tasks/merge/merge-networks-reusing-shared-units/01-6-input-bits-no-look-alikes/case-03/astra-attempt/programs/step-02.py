# WHY: Construct the merge directly from weight identities and exact affine
# bounds, then certify its routing algebra without evaluating any network.
import numpy as np
from fractions import Fraction as Q

def q(x):
    return Q.from_float(float(x))

s = int(W["selector_bit"][0])
assert s == 2
d = 6
shared = [(0, 4), (2, 3), (3, 2)]

def augmented(side, j):
    return [q(W[f"{side}_W1"][i, j]) for i in range(d)] + [
        q(W[f"{side}_b1"][j])
    ]

for li, ri in shared:
    lc = q(W["left_Wo"][li, 0])
    rc = q(W["right_Wo"][ri, 0])
    scale = lc / rc
    assert scale > 0
    assert augmented("right", ri) == [
        scale * v for v in augmented("left", li)
    ]
    print(f"Shared L{li}/R{ri}: right preactivation scale = {scale}")

columns, biases, outputs = [], [], []
records = []

for li, ri in shared:
    columns.append(np.array(W["left_W1"][:, li], dtype=np.float64))
    biases.append(float(W["left_b1"][li]))
    outputs.append(float(W["left_Wo"][li, 0]))
    records.append(("shared", li, ri))

for side, used, active in [
    ("left", {li for li, _ in shared}, 0),
    ("right", {ri for _, ri in shared}, 1),
]:
    for j in range(6):
        if j in used:
            continue
        w = np.array(W[f"{side}_W1"][:, j], dtype=np.float64)
        b = float(W[f"{side}_b1"][j])
        inactive = 1 - active

        # Exact affine upper bound on the entire inactive selector slice.
        upper = q(b) + inactive * q(w[s]) + sum(
            (max(Q(0), q(w[i])) for i in range(d) if i != s),
            Q(0),
        )
        margin = max(Q(0), upper) + 1
        assert q(float(margin)) == margin

        if active == 0:
            w[s] -= float(margin)       # z - M*s
        else:
            w[s] += float(margin)       # z - M*(1-s)
            b -= float(margin)

        # Certify equality of affine expressions on the active slice.
        original = augmented(side, j)
        assert all(q(w[i]) == original[i] for i in range(d) if i != s)
        assert q(b) + active*q(w[s]) == original[-1] + active*original[s]

        # Certify that the target unit is disabled on the inactive slice.
        gated_upper = q(b) + inactive*q(w[s]) + sum(
            (max(Q(0), q(w[i])) for i in range(d) if i != s),
            Q(0),
        )
        assert gated_upper == upper - margin
        assert gated_upper <= -1

        columns.append(w)
        biases.append(b)
        outputs.append(float(W[f"{side}_Wo"][j, 0]))
        records.append((side, j, active))
        print(f"{side} unit {j}: inactive upper={upper}, "
              f"gate M={margin}, gated upper={gated_upper}")

skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0]) - float(W["left_bo"][0])
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
assert q(bo[0]) == q(W["left_bo"][0])
assert q(bo[0]) + q(skip[s, 0]) == q(W["right_bo"][0])

answer = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": bo,
    "skip": skip,
}
expected = {"W1": (6, 9), "b1": (9,), "Wo": (9, 1),
            "bo": (1,), "skip": (6, 1)}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.all(np.isfinite(answer[name]))

# Check serialized weights exactly match the algebraically certified arrays.
np.savez("/work/answer.npz", **answer)
with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == set(expected)
    for name in expected:
        assert np.array_equal(saved[name], answer[name])

print("Saved /work/answer.npz with 9 hidden units and",
      sum(a.size for a in answer.values()), "parameters.")
print("Exact weight-identity and selector-slice certificates passed.")
