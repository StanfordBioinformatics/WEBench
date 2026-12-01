# WHY: write /work/answer.npz (verdict 0.0 = case D, witness x = the LP-derived candidate whose EXECUTE outputs differ by 1.45, plus valid placeholder certificate arrays) and save the exact stored x to a .npy file for a confirming EXECUTE pass.
import numpy as np
X = np.load("/work/cand_00.npy")
p = np.load("/work/pass_2.npz")
print("pass_2 keys:", list(p.keys()))
ya = p["net_a__outputs"].ravel(); yb = p["net_b__outputs"].ravel()
print("diffs (A - B):", ya - yb)
idx = int(np.argmax(np.abs(ya - yb)))
x = np.array(X[idx], dtype=np.float64)
assert x.shape == (16,) and np.all(np.abs(x) <= 1.0) and np.all(np.isfinite(x))
print("chosen index", idx, "gap", ya[idx] - yb[idx])
print("x =", repr(x.tolist()))
kind = np.full((3, 256), 2.0)
a_group = np.tile(np.arange(256, dtype=np.float64), (3, 1))
b_group = a_group + 256.0
scale = np.ones((3, 256))
np.savez("/work/answer.npz", verdict=np.array([0.0]), x=x,
         a_kind=kind.copy(), a_group=a_group, a_scale=scale.copy(),
         b_kind=kind.copy(), b_group=b_group, b_scale=scale.copy())
chk = np.load("/work/answer.npz")
for k in chk.files:
    print(k, chk[k].shape, chk[k].dtype, float(chk[k].min()), float(chk[k].max()))
np.save("/work/final_x.npy", chk["x"].reshape(1, 16))
print("stored x identical to candidate:", np.array_equal(chk["x"], X[idx]))
