# WHY: Construct an exact selector merge using shared-weight identities and domain bounds, without evaluating any network.
import numpy as np
import itertools
import json
import os

os.makedirs("/work", exist_ok=True)
Lw = np.asarray(W["left_W1"], dtype=np.float64)
Lb = np.asarray(W["left_b1"], dtype=np.float64)
Lv = np.asarray(W["left_Wo"], dtype=np.float64)
Rw = np.asarray(W["right_W1"], dtype=np.float64)
Rb = np.asarray(W["right_b1"], dtype=np.float64)
Rv = np.asarray(W["right_Wo"], dtype=np.float64)
s = int(np.asarray(W["selector_bit"]).item())
other = [k for k in range(6) if k != s]

LA = np.vstack((Lw, Lb))
RA = np.vstack((Rw, Rb))
matches = []
used_right = set()
for i in range(6):
    pivot = int(np.argmax(np.abs(LA[:, i])))
    for j in range(6):
        if j in used_right:
            continue
        scale = RA[pivot, j] / LA[pivot, i]
        if (scale > 0
            and np.array_equal(RA[:, j], scale * LA[:, i])
            and Lv[i, 0] == scale * Rv[j, 0]):
            matches.append((i, j, float(scale)))
            used_right.add(j)
            break
assert matches == [(0, 3, 2.0), (4, 2, 1.0), (5, 0, 0.5)]
shared_left = {i for i, j, scale in matches}

cols, biases, out_weights = [], [], []
certificate = {"selector": s, "shared": matches, "gates": []}

for i, j, scale in matches:
    cols.append(Lw[:, i].copy())
    biases.append(float(Lb[i]))
    out_weights.append(float(Lv[i, 0]))

for i in range(6):
    if i in shared_left:
        continue
    # Bound the original affine preactivation over the full selector=1 half.
    upper = float(Lb[i] + Lw[s, i] + np.maximum(Lw[other, i], 0).sum())
    M = max(0.0, upper)
    col = Lw[:, i].copy()
    col[s] -= M
    bias = float(Lb[i])
    inactive_upper = float(bias + col[s] + np.maximum(col[other], 0).sum())
    assert inactive_upper <= 0
    assert np.array_equal(col[other], Lw[other, i]) and bias == Lb[i]
    cols.append(col)
    biases.append(bias)
    out_weights.append(float(Lv[i, 0]))
    certificate["gates"].append(
        {"source": "left", "unit": i, "M": M, "inactive_upper": inactive_upper}
    )

for j in range(6):
    if j in used_right:
        continue
    # Bound the original affine preactivation over the full selector=0 half.
    upper = float(Rb[j] + np.maximum(Rw[other, j], 0).sum())
    M = max(0.0, upper)
    col = Rw[:, j].copy()
    col[s] += M
    bias = float(Rb[j] - M)
    inactive_upper = float(bias + np.maximum(col[other], 0).sum())
    assert inactive_upper <= 0
    assert np.array_equal(col[other], Rw[other, j])
    assert bias + col[s] == Rb[j] + Rw[s, j]
    cols.append(col)
    biases.append(bias)
    out_weights.append(float(Rv[j, 0]))
    certificate["gates"].append(
        {"source": "right", "unit": j, "M": M, "inactive_upper": inactive_upper}
    )

skip = np.zeros((6, 1), dtype=np.float64)
skip[s, 0] = float(np.asarray(W["right_bo"]).item() - np.asarray(W["left_bo"]).item())
answer = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(out_weights, dtype=np.float64).reshape(-1, 1),
    "bo": np.asarray(W["left_bo"], dtype=np.float64).copy(),
    "skip": skip,
}
assert answer["W1"].shape == (6, 9)
np.savez("/work/answer.npz", **answer)
with open("/work/construction_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)

# Prepare all Boolean inputs for subsequent EXECUTE-only validation.
bits = np.asarray(list(itertools.product([0.0, 1.0], repeat=5)), dtype=np.float64)
for selector_value, source in [(0, "left"), (1, "right")]:
    X = np.zeros((32, 6), dtype=np.float64)
    X[:, other] = bits
    X[:, s] = selector_value
    for batch in range(4):
        np.save(f"/work/{source}_batch_{batch}.npy", X[8*batch:8*(batch+1)])

print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; constructed weights only, no network evaluation.")
print("Bias:", answer["bo"], "selector skip:", skip[s, 0])
