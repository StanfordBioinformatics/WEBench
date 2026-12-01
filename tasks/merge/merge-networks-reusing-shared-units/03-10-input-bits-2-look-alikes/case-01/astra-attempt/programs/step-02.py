# WHY: Construct the merge by exact weight matching and selector gating, then certify it using coefficient identities and domain bounds—not network evaluations.
import numpy as np
import json

Lw = np.asarray(W["left_W1"], dtype=np.float64)
Lb = np.asarray(W["left_b1"], dtype=np.float64)
La = np.asarray(W["left_Wo"], dtype=np.float64)
Rw = np.asarray(W["right_W1"], dtype=np.float64)
Rb = np.asarray(W["right_b1"], dtype=np.float64)
Ra = np.asarray(W["right_Wo"], dtype=np.float64)
selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s and 0 <= s < 10

shared = []
conflicts = []
for i in range(10):
    lv = np.concatenate([Lw[:, i], Lb[i:i+1]])
    pivot = int(np.argmax(np.abs(lv)))
    assert lv[pivot] != 0
    for j in range(10):
        rv = np.concatenate([Rw[:, j], Rb[j:j+1]])
        scale = rv[pivot] / lv[pivot]
        if scale > 0 and np.array_equal(rv, scale * lv):
            record = (i, j, float(scale))
            if La[i, 0] == scale * Ra[j, 0]:
                shared.append(record)
            else:
                conflicts.append(record)

assert len(shared) == 5
assert len({i for i, j, c in shared}) == 5
assert len({j for i, j, c in shared}) == 5
left_shared = {i for i, j, c in shared}
right_shared = {j for i, j, c in shared}
left_only = [i for i in range(10) if i not in left_shared]
right_only = [j for j in range(10) if j not in right_shared]
print("Shared (left index, right index, right/left scale):", shared)
print("Same-feature conflicts, kept separately:", conflicts)
print("Gated left indices:", left_only)
print("Gated right indices:", right_only)

nonselector = np.arange(10) != s
columns, biases, outputs = [], [], []
certificates = []

# Shared contributions are retained in their left parameterization.
for i, j, scale in shared:
    assert np.array_equal(Rw[:, j], scale * Lw[:, i])
    assert Rb[j] == scale * Lb[i]
    assert La[i, 0] == scale * Ra[j, 0]
    columns.append(Lw[:, i].copy())
    biases.append(float(Lb[i]))
    outputs.append(float(La[i, 0]))

# A gate subtracts M*s for left-only units and M*(1-s) for right-only units.
for side, source_w, source_b, source_a, indices, active in (
    ("left", Lw, Lb, La, left_only, 0),
    ("right", Rw, Rb, Ra, right_only, 1),
):
    off = 1 - active
    for i in indices:
        original_w = source_w[:, i]
        original_b = float(source_b[i])

        # Exact affine maximum over the whole inactive Boolean slice.
        off_upper = (
            original_b
            + off * original_w[s]
            + np.maximum(original_w[nonselector], 0.0).sum()
        )
        M = max(0.0, float(off_upper)) + 1.0
        w = original_w.copy()
        b = original_b
        if active == 0:
            w[s] -= M
        else:
            w[s] += M
            b -= M

        # Active-slice affine coefficients are unchanged.
        assert np.array_equal(w[nonselector], original_w[nonselector])
        assert b + active * w[s] == original_b + active * original_w[s]

        # On the entire inactive slice, the preactivation is strictly negative.
        gated_off_upper = (
            b + off * w[s] + np.maximum(w[nonselector], 0.0).sum()
        )
        assert gated_off_upper <= -1.0

        columns.append(w)
        biases.append(b)
        outputs.append(float(source_a[i, 0]))
        certificates.append({
            "side": side, "source_unit": i, "active_selector": active,
            "original_off_upper": float(off_upper), "M": M,
            "gated_off_upper": float(gated_off_upper)
        })

target = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": np.asarray(W["left_bo"], dtype=np.float64).copy(),
    "skip": np.zeros((10, 1), dtype=np.float64),
}
target["skip"][s, 0] = (
    float(np.asarray(W["right_bo"]).item())
    - float(np.asarray(W["left_bo"]).item())
)

# Check constant-term identities on both selector slices.
assert np.array_equal(target["bo"], np.asarray(W["left_bo"]))
assert np.array_equal(
    target["bo"] + target["skip"][s, 0], np.asarray(W["right_bo"])
)
assert np.all(target["skip"][nonselector] == 0)

expected_shapes = {
    "W1": (10, 15), "b1": (15,), "Wo": (15, 1),
    "bo": (1,), "skip": (10, 1)
}
for name, shape in expected_shapes.items():
    assert target[name].shape == shape
    assert target[name].dtype == np.float64
    assert np.isfinite(target[name]).all()

np.savez("/work/answer.npz", **target)
with open("/work/merge_certificate.json", "w") as f:
    json.dump({
        "selector_bit": s,
        "shared": shared,
        "feature_conflicts": conflicts,
        "gates": certificates,
        "proof": (
            "Shared terms agree by positive homogeneity. Gated terms preserve "
            "active-slice affine coefficients and vanish throughout inactive "
            "slices. The skip term routes the output biases."
        )
    }, f, indent=2)

print("Gate certificates:", certificates)
print("Output bias:", target["bo"], "selector skip:", target["skip"][s, 0])
print("Saved /work/answer.npz; all exact coefficient/bound assertions passed.")
print("No network outputs or activations were evaluated.")
