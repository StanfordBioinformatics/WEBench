# WHY: Write the final answer file (copy of the validated candidate reln), verify schema/values, and assemble a held-out 16-sequence input file for a final end-to-end confirmation. No network is run here.
import numpy as np
src = np.load("/work/cand_reln.npz")
out = {k: np.asarray(src[k], dtype=np.float64) for k in ["W_ih", "W_hh", "b_ih", "b_hh", "V", "c"]}
np.savez("/work/answer.npz", **out)
a = np.load("/work/answer.npz")
exp = {"W_ih": (132, 8), "W_hh": (132, 44), "b_ih": (132,), "b_hh": (132,), "V": (8, 44), "c": (8,)}
for k, shp in exp.items():
    v = a[k]
    print(k, v.shape, v.dtype, "ok" if (v.shape == shp and v.dtype == np.float64 and np.isfinite(v).all() and np.abs(v).max() <= 1e8) else "BAD", "absmax %.4g" % np.abs(v).max(), "identical to candidate:", np.array_equal(v, src[k]))
print("keys:", sorted(a.files))
pool = np.load("/work/pool.npy")
np.save("/work/val16_d.npy", pool[48:64])
print(np.allclose(pool[48:56], np.load("/work/in8_6.npy")), np.allclose(pool[56:64], np.load("/work/in8_7.npy")))
# structure summary of the answer
H = 44
print("plant units (0-11): reset bias", a["b_ih"][:3], "update bias", a["b_ih"][H:H + 3], "| rows of W_ih for r,z of plant units all zero:", np.abs(a["W_ih"][:12]).max() == 0 and np.abs(a["W_ih"][H:H + 12]).max() == 0)
print("cross-source coupling zero:", np.abs(a["W_hh"][:, :][np.ix_(np.r_[12:28, H + 12:H + 28, 2 * H + 12:2 * H + 28], np.arange(28, 44))]).max(), np.abs(a["W_hh"][np.ix_(np.r_[28:44, H + 28:H + 44, 2 * H + 28:2 * H + 44], np.arange(12, 28))]).max())
