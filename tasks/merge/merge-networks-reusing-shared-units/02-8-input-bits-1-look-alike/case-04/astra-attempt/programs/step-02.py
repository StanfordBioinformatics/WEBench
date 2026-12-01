# WHY: Match shared contributions using weights only, construct selector gates
# from box upper bounds, and certify the resulting algebra without network runs.
import numpy as np
import json

S = np.load("/work/source_weights.npz")
Lw, Lb, Lo = S["left_W1"], S["left_b1"], S["left_Wo"]
Rw, Rb, Ro = S["right_W1"], S["right_b1"], S["right_Wo"]
s = int(S["selector_bit"][0])
d = Lw.shape[0]
other = np.arange(d) != s

LA = np.vstack([Lw, Lb])
RA = np.vstack([Rw, Rb])
shared = []
used_right = set()
for i in range(LA.shape[1]):
    nz = np.flatnonzero(LA[:, i])
    if not len(nz):
        continue
    for j in range(RA.shape[1]):
        if j in used_right:
            continue
        scale = RA[nz[0], j] / LA[nz[0], i]
        if (scale > 0
            and np.array_equal(RA[:, j], scale * LA[:, i])
            and np.array_equal(Lo[i], scale * Ro[j])):
            shared.append((i, j, float(scale)))
            used_right.add(j)
            break

shared_left = {i for i, j, scale in shared}
left_only = [i for i in range(Lw.shape[1]) if i not in shared_left]
right_only = [j for j in range(Rw.shape[1]) if j not in used_right]
assert len(shared) == 4
assert len(shared) + len(left_only) + len(right_only) == 12

columns, biases, output_weights = [], [], []
certificates = []

for i, j, scale in shared:
    columns.append(Lw[:, i].copy())
    biases.append(float(Lb[i]))
    output_weights.append(float(Lo[i, 0]))

for side, A, b, out, indices, active_bit in [
    ("left", Lw, Lb, Lo, left_only, 0),
    ("right", Rw, Rb, Ro, right_only, 1),
]:
    for i in indices:
        inactive_bit = 1 - active_bit
        # Upper bound over the entire inactive selector slice.
        upper = float(b[i] + inactive_bit * A[s, i]
                      + np.maximum(A[other, i], 0).sum())
        M = max(0.0, upper) + 1.0
        a_new = A[:, i].copy()
        b_new = float(b[i])
        if active_bit == 0:
            a_new[s] -= M            # z - M*s
        else:
            a_new[s] += M
            b_new -= M              # z - M*(1-s)

        # Coefficient identities on the active slice.
        assert np.array_equal(a_new[other], A[other, i])
        assert b_new + active_bit * a_new[s] == b[i] + active_bit * A[s, i]

        # Analytic upper bound, not an evaluation at a specific input.
        inactive_upper = float(
            b_new + inactive_bit * a_new[s]
            + np.maximum(a_new[other], 0).sum()
        )
        assert inactive_upper <= -1.0
        columns.append(a_new)
        biases.append(b_new)
        output_weights.append(float(out[i, 0]))
        certificates.append({
            "side": side, "source_unit": i, "M": M,
            "original_inactive_upper": upper,
            "gated_inactive_upper": inactive_upper,
        })

W1 = np.column_stack(columns).astype(np.float64)
b1 = np.array(biases, dtype=np.float64)
Wo = np.array(output_weights, dtype=np.float64).reshape(12, 1)
bo = S["left_bo"].astype(np.float64).copy()
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = S["right_bo"][0] - S["left_bo"][0]

assert bo[0] == S["left_bo"][0]
assert bo[0] + skip[s, 0] == S["right_bo"][0]
assert np.count_nonzero(skip[other]) == 0

answer = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
expected = {"W1": (8, 12), "b1": (12,), "Wo": (12, 1),
            "bo": (1,), "skip": (8, 1)}
for name, a in answer.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64 and np.isfinite(a).all()
np.savez("/work/answer.npz", **answer)

certificate = {
    "selector_bit": s, "shared_pairs_left_right_scale": shared,
    "gates": certificates, "bias": bo.tolist(), "skip": skip.tolist(),
}
with open("/work/merge_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)

print("Shared pairs (zero-based left, right, scale):", shared)
print("Gated left:", left_only, "Gated right:", right_only)
print("Gate certificates:", certificates)
print("Bias:", bo, "Selector skip:", skip[s, 0])
print("Saved /work/answer.npz; all coefficient and bound assertions passed.")
