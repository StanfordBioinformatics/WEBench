# WHY: Verify all 12 breeds individually across fc1_w and fc2_w absorbed-vs-target signatures, then write /work/answer.npz for CHECK.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
arg_raw = np.argmax(fc2_w, axis=0)
Wcc = fc2_w - fc2_w.mean(axis=0, keepdims=True)

print("=== FINAL PER-BREED VERIFICATION TABLE (all 12 breeds) ===")
print(f"{'cls':>3s} {'grp':>3s} {'role':>4s} | {'w_mean':>7s} {'p95':>7s} {'cc_p95':>7s} {'|fc2+|':>7s} | {'arg_n':>5s} {'fc1_rm':>7s} {'fc1_t10':>7s} {'|fc1+|':>7s} {'fc1_f<0':>7s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for c in groups[gname]:
        m = (arg_raw == c)
        sub = fc1_w[m]
        rm = sub.mean(axis=1)
        t10 = np.sort(sub, axis=1)[:, -10:].mean(axis=1)
        pn = np.linalg.norm(np.maximum(sub, 0), axis=1)
        role = "TARG" if c == L else "ABS"
        print(f"{c:3d}  {gname}  {role:>4s} | {fc2_w[c].mean():+7.4f} {np.percentile(fc2_w[c],95):+7.4f} {np.percentile(Wcc[c],95):+7.4f} {np.linalg.norm(np.maximum(fc2_w[c],0)):7.4f} | {m.sum():5d} {rm.mean():+7.4f} {t10.mean():+7.4f} {pn.mean():7.4f} {(rm<0).mean():7.3f}")

# Construct exact M (12, 12), float64
M = np.zeros((12, 12), dtype=np.float64)
mapping = {
    # Group A [0, 1, 5, 11] -> 11
    0: 11, 1: 11, 5: 11, 11: 11,
    # Group B [2, 3, 7, 8] -> 2
    2: 2, 3: 2, 7: 2, 8: 2,
    # Group C [4, 6, 9, 10] -> 4
    4: 4, 6: 4, 9: 4, 10: 4,
}
for c, l in mapping.items():
    M[c, l] = 1.0

assert M.shape == (12, 12) and M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)

np.savez("/work/answer.npz", M=M)
print("\nWrote /work/answer.npz successfully. Matrix M:")
print(M.astype(int))
