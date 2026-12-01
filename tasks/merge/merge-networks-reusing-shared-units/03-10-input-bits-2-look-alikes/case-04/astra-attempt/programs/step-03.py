# WHY: Match shared weighted ReLU contributions and construct an exact selector-gated
# merge using affine bounds over entire selector slices, without running a network.
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
WL = np.asarray(W["left_W1"])
WR = np.asarray(W["right_W1"])
bL = np.asarray(W["left_b1"])
bR = np.asarray(W["right_b1"])
vL = np.asarray(W["left_Wo"])[:, 0]
vR = np.asarray(W["right_Wo"])[:, 0]
AL = np.vstack((WL, bL))
AR = np.vstack((WR, bR))
others = np.arange(WL.shape[0]) != s

shared = []
conflicts = []
for i in range(AL.shape[1]):
    p = np.flatnonzero(AL[:, i])[0]
    for j in range(AR.shape[1]):
        scale = AR[p, j] / AL[p, i]
        if scale > 0 and np.array_equal(AR[:, j], scale * AL[:, i]):
            if vL[i] == scale * vR[j]:
                shared.append((i, j, float(scale)))
            else:
                conflicts.append((i, j, float(scale), float(vL[i]), float(scale*vR[j])))

assert len(shared) == 5
assert len({i for i,j,r in shared}) == 5
assert len({j for i,j,r in shared}) == 5
print("Shared (left index, right index, right/left feature scale):", shared)
print("Same-feature conflicts (left, right, scale, left contribution, right contribution):",
      conflicts)

usedL = {i for i,j,r in shared}
usedR = {j for i,j,r in shared}
cols, biases, outputs = [], [], []
certificates = []

for i, j, scale in shared:
    cols.append(WL[:, i].copy())
    biases.append(float(bL[i]))
    outputs.append(float(vL[i]))

for i in range(WL.shape[1]):
    if i in usedL:
        continue
    w = WL[:, i].copy()
    b = float(bL[i])
    upper_off = b + w[s] + np.maximum(w[others], 0).sum()
    M = max(0.0, float(upper_off)) + 1.0
    w[s] -= M
    gated_upper_off = b + w[s] + np.maximum(w[others], 0).sum()
    assert gated_upper_off <= -1.0
    assert np.array_equal(w[others], WL[others, i]) and b == bL[i]
    cols.append(w)
    biases.append(b)
    outputs.append(float(vL[i]))
    certificates.append(("left", i, float(upper_off), M, float(gated_upper_off)))

for j in range(WR.shape[1]):
    if j in usedR:
        continue
    w = WR[:, j].copy()
    b = float(bR[j])
    upper_off = b + np.maximum(w[others], 0).sum()
    M = max(0.0, float(upper_off)) + 1.0
    w[s] += M
    b -= M
    gated_upper_off = b + np.maximum(w[others], 0).sum()
    assert gated_upper_off <= -1.0
    assert np.array_equal(w[others], WR[others, j])
    assert b + w[s] == bR[j] + WR[s, j]
    cols.append(w)
    biases.append(b)
    outputs.append(float(vR[j]))
    certificates.append(("right", j, float(upper_off), M, float(gated_upper_off)))

skip = np.zeros((10, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0] - W["left_bo"][0])
answer = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.array(biases, dtype=np.float64),
    "Wo": np.array(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": skip,
}
assert answer["W1"].shape == (10, 15)
np.savez("/work/answer.npz", **answer)
print("Routing certificates (source, unit, original off-slice upper, M, gated upper):")
for cert in certificates:
    print(cert)
print("Saved /work/answer.npz")

# Prepare fixed diagnostic inputs only; no network is evaluated here.
patterns = np.zeros((8, 9), dtype=np.float64)
patterns[1] = 1
patterns[2] = np.arange(9) % 2
patterns[3] = 1 - patterns[2]
patterns[4, :4] = 1
patterns[5, 4:] = 1
patterns[6, 0] = 1
patterns[7, -1] = 1
X = np.zeros((8, 10), dtype=np.float64)
X[:, others] = patterns
np.save("/work/left_inputs.npy", X)
X[:, s] = 1
np.save("/work/right_inputs.npy", X)
