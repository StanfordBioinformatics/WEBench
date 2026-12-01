# WHY: Build-and-certify an algebraic merge using weight comparisons and global affine bounds, without evaluating networks.
import numpy as np
import json

LW = np.asarray(W["left_W1"], dtype=np.float64)
Lb = np.asarray(W["left_b1"], dtype=np.float64)
Lo = np.asarray(W["left_Wo"], dtype=np.float64).reshape(-1)
RW = np.asarray(W["right_W1"], dtype=np.float64)
Rb = np.asarray(W["right_b1"], dtype=np.float64)
Ro = np.asarray(W["right_Wo"], dtype=np.float64).reshape(-1)
Lbo = np.asarray(W["left_bo"], dtype=np.float64)
Rbo = np.asarray(W["right_bo"], dtype=np.float64)
s = int(np.asarray(W["selector_bit"]).item())
d = LW.shape[0]
other = np.arange(d) != s
LA = np.vstack([LW, Lb])
RA = np.vstack([RW, Rb])

shared = []
conflicts = []
used_right = set()
for i in range(LW.shape[1]):
    pivot = int(np.argmax(np.abs(LA[:, i])))
    assert LA[pivot, i] != 0
    for j in range(RW.shape[1]):
        scale = RA[pivot, j] / LA[pivot, i]
        if scale > 0 and np.array_equal(RA[:, j], scale * LA[:, i]):
            if Lo[i] == scale * Ro[j]:
                assert j not in used_right
                shared.append((i, j, float(scale)))
                used_right.add(j)
            else:
                conflicts.append((i, j, float(scale)))
assert len(shared) == 4
assert len({i for i, j, scale in shared}) == 4

columns, biases, outputs = [], [], []
for i, j, scale in shared:
    columns.append(LW[:, i].copy())
    biases.append(float(Lb[i]))
    outputs.append(float(Lo[i]))

gating = []
left_shared = {i for i, j, scale in shared}
for side, A, b, out, retained, active_selector in [
    ("left", LW, Lb, Lo, left_shared, 0),
    ("right", RW, Rb, Ro, used_right, 1),
]:
    for j in range(A.shape[1]):
        if j in retained:
            continue
        inactive_selector = 1 - active_selector
        # Exact affine upper bound over the entire inactive Boolean branch.
        upper = float(b[j] + inactive_selector * A[s, j]
                      + np.maximum(A[other, j], 0.0).sum())
        M = max(0.0, upper)
        w = A[:, j].copy()
        beta = float(b[j])
        if active_selector == 0:
            # a' = a - M*s
            w[s] -= M
        else:
            # a' = a - M*(1-s)
            w[s] += M
            beta -= M

        # Active-branch affine coefficients are unchanged.
        assert np.array_equal(w[other], A[other, j])
        assert beta + active_selector*w[s] == b[j] + active_selector*A[s, j]
        # Inactive-branch preactivation is nonpositive throughout the box.
        inactive_upper = float(beta + inactive_selector*w[s]
                               + np.maximum(w[other], 0.0).sum())
        assert inactive_upper <= 0.0
        columns.append(w)
        biases.append(beta)
        outputs.append(float(out[j]))
        gating.append({
            "side": side, "unit": j, "M": M,
            "certified_inactive_upper": inactive_upper
        })

target = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": Lbo.copy(),
    "skip": np.zeros((d, 1), dtype=np.float64),
}
target["skip"][s, 0] = Rbo[0] - Lbo[0]
assert target["bo"][0] + target["skip"][s, 0] == Rbo[0]
assert target["W1"].shape == (8, 12)
assert target["b1"].shape == (12,)
assert target["Wo"].shape == (12, 1)
assert target["bo"].shape == (1,)
assert target["skip"].shape == (8, 1)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in target.values())

np.savez("/work/answer.npz", **target)
certificate = {
    "selector": s,
    "shared_left_right_scale": shared,
    "same_feature_different_contribution": conflicts,
    "gated_units": gating,
    "bias_skip": float(target["skip"][s, 0]),
}
with open("/work/merge_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; all weight-only certificate assertions passed.")
