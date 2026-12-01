# WHY: Analyze Pass 2 EXECUTE logits and run a full unbiased 12x12 neuron-ownership transfer matrix plus individual-unit inspection for all 9 siblings.
import numpy as np

d1 = np.load("/work/pass_1.npz")["source__outputs"]
d2 = np.load("/work/pass_2.npz")["source__outputs"]
Z = np.vstack([d1, d2])  # (32, 12)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

names2 = [
    "0:white", "1:white_hf", "2:bluegrey_hf", "3:warmtan",
    "4:redorg", "5:grass", "6:bluesky", "7:speck_set",
    "8:wb_patch", "9:sphynx_cu", "10:greycat_cu", "11:whtdog_cu",
    "12:fawndog", "13:gsp_cu", "14:grass_wb", "15:iid_noise"
]

print("=== Pass 2 logits (ordered A:[0,1,5,11], B:[2,3,7,8], C:[4,6,9,10]) ===")
print(f"{'probe':13s} | " + " ".join(f"{c:6d}" for c in order) + " | argmax")
for i in range(16):
    vals = " ".join(f"{d2[i, c]:+6.2f}" for c in order)
    print(f"{names2[i]:13s} | {vals} | {np.argmax(d2[i]):2d}")

print("\n=== Across all 32 probes (Pass 1 + Pass 2): z_s - z_L ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    print(f"Group {gname} (L={L}):")
    for s in sibs[gname]:
        diff = Z[:, s] - Z[:, L]
        print(f"  s={s:2d}: max(z_s-z_L)={diff.max():+7.3f} (at probe {np.argmax(diff):2d})  mean={diff.mean():+7.3f}  min={diff.min():+7.3f}")

# Now do a CLEAN, FULLY SYMMETRIC 12x12 unbiased transfer test in fc2_w:
# For every pair (owner c, probe class j) with j != c:
# Select top-k units maximizing fc2_w[c] - max_{m not in {c, j}} fc2_w[m] (excludes BOTH c's comparison partner j and compares c vs remaining 10!)
# Wait: even cleaner — exclude ALL 3 leaders {11, 2, 4} when picking owner units for the 9 siblings!
# Wait: if we select top-k units for sibling s using ONLY the 9 non-leaders:
#   score_s(u) = fc2_w[s, u] - max_{m in all_9_sibs \ {s}} fc2_w[m, u]
# Then ALL THREE LEADERS (11, 2, 4) are 100% HELD OUT from selection!
fc2_w = W["fc2_w"]
fc1_w = W["fc1_w"]
fc1_rm = fc1_w.mean(axis=1)
all_sibs = [0, 1, 5, 3, 7, 8, 6, 9, 10]

print("\n=== 100% HELD-OUT LEADER TEST: for each sibling s, pick top-8 units using ONLY the 9 siblings ===")
print(f"{'s':>3s} {'grp':>3s} | {'w[s]':>7s} | {'w[11](A)':>8s} {'w[2](B)':>8s} {'w[4](C)':>8s} | {'w[L_own]':>8s} {'w[L_oth]':>8s} {'own-oth':>8s} | {'w[s]-w[Lo]':>10s} {'fc1_rm':>7s}")
for gname in ["A", "B", "C"]:
    L_own = leaders[gname]
    L_oths = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    for s in sibs[gname]:
        other_s = [m for m in all_sibs if m != s]
        score = fc2_w[s] - fc2_w[other_s].max(axis=0)
        top_u = np.argsort(score)[-8:]
        ws = fc2_w[s, top_u].mean()
        w11 = fc2_w[11, top_u].mean()
        w2 = fc2_w[2, top_u].mean()
        w4 = fc2_w[4, top_u].mean()
        wLo = fc2_w[L_own, top_u].mean()
        wLoth = np.mean([fc2_w[lo, top_u].mean() for lo in L_oths])
        print(f"{s:3d}  {gname}  | {ws:+7.4f} | {w11:+8.4f} {w2:+8.4f} {w4:+8.4f} | {wLo:+8.4f} {wLoth:+8.4f} {wLo-wLoth:+8.4f} | {ws-wLo:+10.4f} {fc1_rm[top_u].mean():+7.4f}")

# Subtract each leader's GLOBAL row mean first! (So baseline shift doesn't confound!)
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
print("\n=== SAME HELD-OUT TEST WITH ROW-CENTERED fc2_rc (removes global row mean of 11, 2, 4!) ===")
print(f"{'s':>3s} {'grp':>3s} | {'rc[s]':>7s} | {'rc[11]A':>8s} {'rc[2]B':>8s} {'rc[4]C':>8s} | {'rc[L_own]':>9s} {'rc[L_oth]':>9s} {'own-oth':>8s}")
for gname in ["A", "B", "C"]:
    L_own = leaders[gname]
    L_oths = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    for s in sibs[gname]:
        other_s = [m for m in all_sibs if m != s]
        score = fc2_rc[s] - fc2_rc[other_s].max(axis=0)
        top_u = np.argsort(score)[-8:]
        ws = fc2_rc[s, top_u].mean()
        w11 = fc2_rc[11, top_u].mean()
        w2 = fc2_rc[2, top_u].mean()
        w4 = fc2_rc[4, top_u].mean()
        wLo = fc2_rc[L_own, top_u].mean()
        wLoth = np.mean([fc2_rc[lo, top_u].mean() for lo in L_oths])
        print(f"{s:3d}  {gname}  | {ws:+7.4f} | {w11:+8.4f} {w2:+8.4f} {w4:+8.4f} | {wLo:+9.4f} {wLoth:+9.4f} {wLo-wLoth:+8.4f}")

# Print the individual top-8 units for s=8, s=7, s=10, s=0, s=1, s=5, s=6, s=9, s=3
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for s in sibs[gname]:
        other_s = [m for m in all_sibs if m != s]
        score = fc2_w[s] - fc2_w[other_s].max(axis=0)
        top_u = np.argsort(score)[-6:][::-1]
        print(f"\nTop 6 units for s={s} (Group {gname}, L={L}):")
        for u in top_u:
            print(f"  u={u:3d} fc1m={fc1_rm[u]:+.4f} w[s]={fc2_w[s,u]:+.3f} w[L]={fc2_w[L,u]:+.3f} (L-s={fc2_w[L,u]-fc2_w[s,u]:+.3f}) | A:{np.round(fc2_w[groups['A'],u],3)} B:{np.round(fc2_w[groups['B'],u],3)} C:{np.round(fc2_w[groups['C'],u],3)}")
