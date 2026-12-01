# WHY: Quantify per-class logit statistics, within-group gaps z[u]-z[v], and logit correlations from Pass 1 to see how strongly each group's non-standout breeds are suppressed.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(d.keys()))
Y = d["source__outputs"]  # (16, 12)
print("Y shape:", Y.shape)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("\n=== Per-class logit stats across 16 Pass-1 images ===")
print(f"{'Class':14s} | {'mean':>7s} | {'std':>7s} | {'min':>7s} | {'max':>7s} | {'#glob_win':>9s} | {'#grp_win':>8s} | {'mean(z-zu)':>10s} | {'max(z-zu)':>9s}")
glob_w = np.argmax(Y, axis=1)
for gname, (u, vs) in groups.items():
    members = [u] + vs
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"{names[c]:14s} | {z.mean():+7.3f} | {z.std():7.3f} | {z.min():+7.3f} | {z.max():+7.3f} | "
            f"{(glob_w == c).sum():9d} | {(grp_w == mi).sum():8d} | {dz.mean():+10.3f} | {dz.max():+9.3f}"
        )

print("\n=== Per-image summary: winning class, and for each group (z[u], max_v z[v], z[u]-max_v z[v]) ===")
img_labels = [
    "0:grey", "1:black_cat", "2:blue_cat", "3:pink_sphynx",
    "4:white_fluff", "5:gold_fluff", "6:brown_boxer", "7:wht_brn_dog",
    "8:dark_staff", "9:pink1", "10:pink_wht", "11:pink_drk",
    "12:pink_wrm", "13:hf_fur", "14:stripes", "15:white_noise"
]
for i in range(16):
    y = Y[i]
    parts = []
    for gname, (u, vs) in groups.items():
        zu = y[u]
        mv = y[vs].max()
        bv = vs[int(np.argmax(y[vs]))]
        parts.append(f"{gname}: u={zu:+6.2f} v({bv:2d})={mv:+6.2f} gap={zu-mv:+5.2f}")
    print(f"{img_labels[i]:14s} (win={int(np.argmax(y)):2d}) | " + " | ".join(parts))

print("\n=== Softmax probabilities summed per group, and max non-standout prob across all 16 images ===")
P_sm = np.exp(Y - Y.max(axis=1, keepdims=True))
P_sm /= P_sm.sum(axis=1, keepdims=True)
for gname, (u, vs) in groups.items():
    print(f"Group {gname}: max prob of u={u} is {P_sm[:,u].max():.4f}; max prob of vs {vs} are {[round(float(P_sm[:,v].max()), 6) for v in vs]}")

print("\n=== Logit correlation matrix across 16 images (ordered [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
C = np.corrcoef(Y[:, order].T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{C[ri, j]:6.3f}" for j in range(12)))
