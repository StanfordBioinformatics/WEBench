# WHY: Construct an exact algebraic merge from weight identities and Boolean-slice bounds, without evaluating networks.
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
Lw, Lb, Lo = [np.asarray(W["left_" + k], dtype=np.float64) for k in ("W1", "b1", "Wo")]
Rw, Rb, Ro = [np.asarray(W["right_" + k], dtype=np.float64) for k in ("W1", "b1", "Wo")]
La = np.vstack([Lw, Lb])
Ra = np.vstack([Rw, Rb])

shared, conflicts = [], []
for i in range(8):
    pivot = np.flatnonzero(La[:, i])[0]
    for j in range(8):
        scale = Ra[pivot, j] / La[pivot, i]
        if scale > 0 and np.array_equal(Ra[:, j], scale * La[:, i]):
            if np.array_equal(Lo[i], scale * Ro[j]):
                shared.append((i, j, float(scale)))
            else:
                conflicts.append((i, j, float(scale), float(Lo[i, 0]),
                                  float(scale * Ro[j, 0])))
assert len(shared) == 4
assert len({i for i, j, scale in shared}) == 4
assert len({j for i, j, scale in shared}) == 4
print("Shared (left, right, positive scale):", shared)
print("Nonshared feature matches (left, right, scale, left contribution, right contribution):", conflicts)

other = np.arange(8) != s
columns, biases, outputs, records = [], [], [], []
for i, j, scale in shared:
    columns.append(Lw[:, i].copy())
    biases.append(float(Lb[i]))
    outputs.append(float(Lo[i, 0]))
    records.append(("shared", i, j, scale))

left_shared = {i for i, j, scale in shared}
right_shared = {j for i, j, scale in shared}
for side, source_w, source_b, source_o, kept, on in [
    ("left", Lw, Lb, Lo, left_shared, 0),
    ("right", Rw, Rb, Ro, right_shared, 1)
]:
    for j in range(8):
        if j in kept:
            continue
        off = 1 - on
        upper = float(source_b[j] + off * source_w[s, j]
                      + np.maximum(source_w[other, j], 0).sum())
        M = max(0.0, upper) + 1.0
        w = source_w[:, j].copy()
        b = float(source_b[j])
        if side == "left":
            w[s] -= M
        else:
            w[s] += M
            b -= M

        # Coefficient identities certify equality throughout the enabled slice.
        assert np.array_equal(w[other], source_w[other, j])
        assert b + on * w[s] == source_b[j] + on * source_w[s, j]

        # An interval bound certifies inactivity throughout the disabled slice.
        disabled_upper = float(b + off * w[s] + np.maximum(w[other], 0).sum())
        assert disabled_upper <= 0.0
        columns.append(w)
        biases.append(b)
        outputs.append(float(source_o[j, 0]))
        records.append((side, j, M, disabled_upper))
        print(f"{side} unit {j}: off-slice upper={upper}, M={M}, gated upper={disabled_upper}")

skip = np.zeros((8, 1), dtype=np.float64)
left_bo = np.asarray(W["left_bo"], dtype=np.float64)
right_bo = np.asarray(W["right_bo"], dtype=np.float64)
skip[s, 0] = right_bo[0] - left_bo[0]
assert left_bo[0] + skip[s, 0] == right_bo[0]

answer = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": left_bo.copy(),
    "skip": skip
}
assert answer["W1"].shape == (8, 12)
assert answer["b1"].shape == (12,)
assert answer["Wo"].shape == (12, 1)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in answer.values())
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("All sharing identities, enabled-slice identities, and disabled-slice bounds certified.")
