# WHY: Construct the exact merge algebraically from shared weights and
# off-selector preactivation bounds, without evaluating any network.
import numpy as np
import itertools

Lw, Lb, Lo = (np.asarray(W[k]) for k in ("left_W1", "left_b1", "left_Wo"))
Rw, Rb, Ro = (np.asarray(W[k]) for k in ("right_W1", "right_b1", "right_Wo"))
s = int(np.asarray(W["selector_bit"])[0])
d = Lw.shape[0]
other = np.arange(d) != s

# A right preactivation equals scale times its matching left preactivation.
shared = [(1, 0, 0.5), (4, 2, 2.0), (5, 5, 0.5)]
for li, ri, scale in shared:
    assert np.array_equal(Rw[:, ri], scale * Lw[:, li])
    assert Rb[ri] == scale * Lb[li]
    assert scale * Ro[ri, 0] == Lo[li, 0]
print("Verified shared contributions:", shared)

cols, biases, outs = [], [], []
for li, ri, scale in shared:
    cols.append(Lw[:, li].copy())
    biases.append(float(Lb[li]))
    outs.append(float(Lo[li, 0]))

certificates = []
for side, weights, bias, output, used in [
    ("left", Lw, Lb, Lo, {p[0] for p in shared}),
    ("right", Rw, Rb, Ro, {p[1] for p in shared})
]:
    for j in range(weights.shape[1]):
        if j in used:
            continue
        w = weights[:, j].copy()
        b = float(bias[j])
        off_selector = 1 if side == "left" else 0
        upper = b + off_selector * w[s] + np.maximum(w[other], 0).sum()
        gate = max(0.0, float(upper)) + 1.0
        if side == "left":
            # z' = z - gate*s: unchanged at s=0, negative at s=1.
            w[s] -= gate
        else:
            # z' = z - gate*(1-s): unchanged at s=1, negative at s=0.
            w[s] += gate
            b -= gate
        gated_upper = b + off_selector * w[s] + np.maximum(w[other], 0).sum()
        assert gated_upper <= -1.0
        cols.append(w)
        biases.append(b)
        outs.append(float(output[j, 0]))
        certificates.append((side, j, float(upper), gate, float(gated_upper)))

skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0] - W["left_bo"][0])
answer = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outs, dtype=np.float64).reshape(-1, 1),
    "bo": np.asarray(W["left_bo"], dtype=np.float64).copy(),
    "skip": skip,
}
assert answer["W1"].shape == (6, 9)
np.savez("/work/answer.npz", **answer)
print("Off-selector certificates (side, unit, original upper, gate, gated upper):")
for row in certificates:
    print(row)
print("Saved /work/answer.npz")

# Prepare the complete Boolean domain for EXECUTE-only verification.
X = np.asarray(list(itertools.product([0.0, 1.0], repeat=d)), dtype=np.float64)
for side, selector in [("left", 0), ("right", 1)]:
    rows = X[X[:, s] == selector]
    for batch in range(4):
        path = f"/work/{side}_inputs_{batch}.npy"
        np.save(path, rows[8*batch:8*(batch+1)])
        print("Prepared", path, "with 8 inputs")
