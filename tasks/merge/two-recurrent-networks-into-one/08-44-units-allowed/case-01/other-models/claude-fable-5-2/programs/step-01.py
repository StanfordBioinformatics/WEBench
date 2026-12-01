# WHY: Weight-only exploration of the two source GRUs: shapes, per-unit row/column norms, singular values, zero patterns. No network is run.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
try:
    keys = list(W.keys())
except Exception as e:
    print("W access error", e); keys = []
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "absmax=%.4g" % np.abs(a).max(), "mean|.|=%.4g" % np.abs(a).mean(), "n_zero=%d" % (a == 0).sum())
np.savez("/work/src.npz", **{k: np.asarray(W[k]) for k in keys})
H = 64
for P in "AB":
    Wih = np.asarray(W[P + "_W_ih"]); Whh = np.asarray(W[P + "_W_hh"]); bih = np.asarray(W[P + "_b_ih"]); bhh = np.asarray(W[P + "_b_hh"]); V = np.asarray(W[P + "_V"]); c = np.asarray(W[P + "_c"])
    print("=====", P)
    print("c", c)
    for nm, M in [("W_ih", Wih), ("W_hh", Whh), ("V", V), ("W_hr", Whh[:H]), ("W_hz", Whh[H:2*H]), ("W_hn", Whh[2*H:]), ("W_ir", Wih[:H]), ("W_iz", Wih[H:2*H]), ("W_in", Wih[2*H:])]:
        s = np.linalg.svd(M, compute_uv=False)
        print(nm, "sv:", np.round(s, 4))
    out_norm = np.sqrt((Whh ** 2).sum(0))
    v_norm = np.sqrt((V ** 2).sum(0))
    print("col norms W_hh (outgoing):", np.round(out_norm, 3))
    print("col norms V:", np.round(v_norm, 3))
    for g, nm in enumerate("rzn"):
        print("row norms W_ih", nm, np.round(np.sqrt((Wih[g*H:(g+1)*H] ** 2).sum(1)), 3))
        print("row norms W_hh", nm, np.round(np.sqrt((Whh[g*H:(g+1)*H] ** 2).sum(1)), 3))
        print("b_ih", nm, np.round(bih[g*H:(g+1)*H], 3))
        print("b_hh", nm, np.round(bhh[g*H:(g+1)*H], 3))
