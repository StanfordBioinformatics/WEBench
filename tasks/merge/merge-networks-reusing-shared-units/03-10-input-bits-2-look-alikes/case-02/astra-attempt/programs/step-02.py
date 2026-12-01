# WHY: Construction/certificate block. Build the merge using affine bounds and verify coefficient identities on both selector half-domains; no network is run.
import numpy as np
from pathlib import Path

s = int(W["selector_bit"][0])
L = {k: np.asarray(W["left_" + k]) for k in ("W1", "b1", "Wo", "bo")}
R = {k: np.asarray(W["right_" + k]) for k in ("W1", "b1", "Wo", "bo")}
AL = np.vstack([L["W1"], L["b1"]])
AR = np.vstack([R["W1"], R["b1"]])

shared = []
for i in range(10):
    for j in range(10):
        c = float(np.dot(AL[:, i], AR[:, j]) / np.dot(AL[:, i], AL[:, i]))
        if (c > 0
            and np.array_equal(AR[:, j], c * AL[:, i])
            and L["Wo"][i, 0] == c * R["Wo"][j, 0]):
            shared.append((i, j, c))
assert len(shared) == 5
assert len({i for i, j, c in shared}) == 5
assert len({j for i, j, c in shared}) == 5

other = np.arange(10) != s
cols, biases, outputs, metadata = [], [], [], []
maps = {"left": {}, "right": {}}

for i, j, c in shared:
    k = len(cols)
    cols.append(L["W1"][:, i].copy())
    biases.append(float(L["b1"][i]))
    outputs.append(float(L["Wo"][i, 0]))
    metadata.append(("shared", i, j))
    maps["left"][i] = (k, 1.0)
    maps["right"][j] = (k, c)

for side, source, active in (("left", L, 0), ("right", R, 1)):
    for i in range(10):
        if i in maps[side]:
            continue
        w = source["W1"][:, i].copy()
        b = float(source["b1"][i])
        inactive = 1 - active
        upper = b + inactive * w[s] + np.maximum(w[other], 0).sum()
        M = max(0.0, float(upper)) + 1.0
        if active == 0:
            w[s] -= M
        else:
            w[s] += M
            b -= M
        k = len(cols)
        cols.append(w)
        biases.append(b)
        outputs.append(float(source["Wo"][i, 0]))
        metadata.append((side, i, M))
        maps[side][i] = (k, 1.0)

T = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": L["bo"].astype(np.float64).copy(),
    "skip": np.zeros((10, 1), dtype=np.float64),
}
T["skip"][s, 0] = R["bo"][0] - L["bo"][0]
assert T["W1"].shape == (10, 15)

def affine_coefficients(w, b, branch):
    # Coefficients on the entire selector half-domain, not point evaluation.
    return np.r_[w[other], b + branch * w[s]]

for side, source, branch in (("left", L, 0), ("right", R, 1)):
    max_affine_residual = 0.0
    max_output_residual = 0.0
    for i, (k, scale) in maps[side].items():
        src = affine_coefficients(source["W1"][:, i], source["b1"][i], branch)
        dst = affine_coefficients(T["W1"][:, k], T["b1"][k], branch)
        residual = float(np.max(np.abs(src - scale * dst)))
        contribution_residual = abs(T["Wo"][k, 0] - scale * source["Wo"][i, 0])
        max_affine_residual = max(max_affine_residual, residual)
        max_output_residual = max(max_output_residual, contribution_residual)
        assert residual == 0.0
        assert contribution_residual == 0.0

    active_columns = {k for k, scale in maps[side].values()}
    inactive_bounds = []
    for k in range(15):
        if k not in active_columns:
            upper = (T["b1"][k] + branch * T["W1"][s, k]
                     + np.maximum(T["W1"][other, k], 0).sum())
            inactive_bounds.append(float(upper))
            assert upper <= 0.0
    assert np.all(T["skip"][other, 0] == 0.0)
    assert T["bo"][0] + branch * T["skip"][s, 0] == source["bo"][0]
    print(side, "affine residual:", max_affine_residual,
          "contribution residual:", max_output_residual,
          "inactive-unit upper bounds:", inactive_bounds)

# Conservative float64 roundoff estimate from absolute path magnitudes.
def path_magnitude(net):
    pre = np.abs(net["W1"]).sum(axis=0) + np.abs(net["b1"])
    return float(pre @ np.abs(net["Wo"][:, 0])
                 + np.abs(net["bo"]).sum()
                 + np.abs(net.get("skip", np.zeros((10, 1)))).sum())

u = np.finfo(np.float64).eps / 2
gamma = 128 * u / (1 - 128 * u)
roundoff_bound = gamma * (path_magnitude(T) + max(path_magnitude(L), path_magnitude(R)))
assert roundoff_bound < 1e-7
print("Shared pairs (left, right, scale):", shared)
print("Conservative float64 roundoff bound:", roundoff_bound)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **T)
print("Saved /work/answer.npz")
