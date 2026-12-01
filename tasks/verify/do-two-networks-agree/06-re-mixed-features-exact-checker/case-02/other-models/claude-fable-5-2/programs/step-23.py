# WHY: Write /work/answer.npz (verdict 0.0 = case D, x = the LP witness with measured |y_A - y_B| = 1.143, valid placeholder certificate arrays), and prepare a confirmation batch: the exact x read back from the answer file plus 7 other untested extreme points of the same weight-derived region. No network evaluation in code.
import numpy as np, pickle
P2 = np.load("/work/pts2.npy"); R2 = np.load("/work/pass_2.npz")
d2 = R2["net_a__outputs"].ravel() - R2["net_b__outputs"].ravel()
print("pass-2 differences y_A - y_B:", np.round(d2, 5))
best = int(np.argmax(np.abs(d2)))
x = np.array(P2[best], dtype=np.float64)
print("chosen index", best, "diff", d2[best], "x =", repr(x.tolist()))
assert x.shape == (16,) and np.all(np.abs(x) <= 1.0) and np.all(np.isfinite(x))
kind = np.full((3, 256), 2.0); group = np.tile(np.arange(256, dtype=np.float64), (3, 1)); scale = np.ones((3, 256))
np.savez("/work/answer.npz", verdict=np.array([0.0]), x=x, a_kind=kind, a_group=group, a_scale=scale, b_kind=kind.copy(), b_group=group.copy(), b_scale=scale.copy())
Z = np.load("/work/answer.npz")
print({k: (Z[k].shape, Z[k].dtype) for k in Z.files})
xa = Z["x"]
print("x identical to tested point bitwise:", bool(np.array_equal(xa, P2[best])), " max|x| =", float(np.abs(xa).max()))
# confirmation batch: answer x + 7 other extreme points of D_106(0.8) not yet tested
E = pickle.load(open("/work/extreme_j106.pkl", "rb"))
order = E["order"]; pts = E["pts"]
extra = []
for i in order[4:8]:
    extra += [np.clip(pts[(i, +1)], -1, 1), np.clip(pts[(i, -1)], -1, 1)]
P3 = np.array([xa] + extra[:7], dtype=np.float64)
np.save("/work/pts3.npy", P3)
print("saved pts3", P3.shape, "coords used for extras:", order[4:8])
