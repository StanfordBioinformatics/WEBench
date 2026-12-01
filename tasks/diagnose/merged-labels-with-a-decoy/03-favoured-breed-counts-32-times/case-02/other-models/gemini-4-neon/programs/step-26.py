# WHY: Summarize Pass 10 and all 160 EXECUTE probes, construct the 12x12 float64 class-to-training-label matrix M, verify all constraints, and write /work/answer.npz.
import numpy as np

# 1. Summarize Pass 10 and all 160 probes
L_passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 11)]
L10 = L_passes[9]
L160 = np.concatenate(L_passes, axis=0)
groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

print("=== ALL 160 PROBES SUMMARY (Passes 1-10) ===")
gwin_all = np.argmax(L160, axis=1)
for g, idxs in groups.items():
    X = standouts[g]
    sub = L160[:, idxs]
    w_grp = [idxs[w] for w in np.argmax(sub, axis=1)]
    g_act = (sub.max(axis=1) > 1.0)
    print(f"Group {g} {idxs} (X={X}, grp>1 on {g_act.sum()}/160):")
    for c in idxs:
        z = L160[:, c]
        diff = z - L160[:, X]
        wc = sum(w == c for w in w_grp)
        wc_pos = sum((w_grp[i] == c) and (z[i] > 0) for i in range(160))
        wc_act = sum((w_grp[i] == c) for i in range(160) if g_act[i])
        gw = int((gwin_all == c).sum())
        print(f"  {c:2d}: win={wc:3d}/160 (z>0:{wc_pos:2d})  win|grp>1={wc_act:3d}/{g_act.sum():3d}  globWin={gw:3d}  mean(z-zX)={diff.mean():+6.2f}  max(z-zX)={diff.max():+6.2f}")

# 2. Construct M (12, 12) float64
# Group A (0, 1, 3, 10): healthy -> identity on {0, 1, 3, 10}
# Group B (2, 4, 7, 9):  merged into 9
# Group C (5, 6, 8, 11): merged into 8
label_map = {
    0: 0,
    1: 1,
    2: 9,
    3: 3,
    4: 9,
    5: 8,
    6: 8,
    7: 9,
    8: 8,
    9: 9,
    10: 10,
    11: 8,
}

M = np.zeros((12, 12), dtype=np.float64)
for c, l in label_map.items():
    M[c, l] = 1.0

# Assertions
assert M.shape == (12, 12)
assert M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)
# Verify group consistency
for g, idxs in groups.items():
    targets = [label_map[c] for c in idxs]
    assert all(t in idxs for t in targets)

np.savez("/work/answer.npz", M=M)
print("\nSaved /work/answer.npz. Matrix M:")
for c in range(12):
    row_str = " ".join(f"{int(v)}" for v in M[c])
    print(f"  breed {c:2d} -> label {label_map[c]:2d} : [{row_str}]")
