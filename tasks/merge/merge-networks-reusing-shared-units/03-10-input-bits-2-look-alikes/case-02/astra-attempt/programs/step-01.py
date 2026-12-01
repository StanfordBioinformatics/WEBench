# WHY: Inspect supplied weights and identify positively rescaled shared units without running either network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W.keys():
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
print("selector_bit:", np.asarray(W["selector_bit"]))
for side in ("left", "right"):
    A = np.vstack([W[f"{side}_W1"], W[f"{side}_b1"]])
    norms = np.linalg.norm(A, axis=0)
    print(side, "affine norms:", norms)
    print(side, "output weights:", W[f"{side}_Wo"].ravel())
    print(side, "output bias:", W[f"{side}_bo"])
AL = np.vstack([W["left_W1"], W["left_b1"]])
AR = np.vstack([W["right_W1"], W["right_b1"]])
for i in range(10):
    matches = []
    for j in range(10):
        scale = np.dot(AL[:, i], AR[:, j]) / np.dot(AL[:, i], AL[:, i])
        residual = np.max(np.abs(AR[:, j] - scale * AL[:, i]))
        out_residual = abs(W["left_Wo"][i, 0] - scale * W["right_Wo"][j, 0])
        if scale > 0 and residual < 1e-9:
            matches.append((j, float(scale), float(residual), float(out_residual)))
    print("left unit", i, "feature matches (right, scale, feature residual, contribution residual):", matches)
