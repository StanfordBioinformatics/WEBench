# WHY: Tabulate Pass 1 EXECUTE logits/margins and test the key weight-space discriminator (sibling-exclusive hidden units in fc2_w and fc1_w/fc1_b) across Groups A, B, and C.
import numpy as np

d = np.load("/work/pass_1.npz")
logits = d["source__outputs"]  # (16, 12)

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
fc1_mean = fc1_w.mean(axis=1)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

labels_desc = [
    "0: unif_gray",
    "1: unif_black",
    "2: unif_white",
    "3: unif_tan",
    "4: pink_neut",
    "5: pink_white",
    "6: pink_black",
    "7: pink_bgrey",
    "8: blob_white",
    "9: blob_gold",
    "10: blob_blk",
    "11: blob_bgry",
    "12: blob_pink",
    "13: blob_fawn",
    "14: blob_w_br",
    "15: blob_dkbr",
]

print("=== PASS 1 LOGITS BY GROUP ===")
for g, idxs in groups.items():
    X = standouts[g]
    print(f"\n--- Group {g} {idxs} (standout X={X}) ---")
    print(f"{'Probe':16s}  " + "  ".join(f"  z[{c:2d}]" for c in idxs) + "   | win  margin(best_sib - X)")
    win_counts = {c: 0 for c in idxs}
    sib_margins = {c: [] for c in idxs if c != X}
    for pi in range(16):
        vals = [logits[pi, c] for c in idxs]
        w_cls = idxs[int(np.argmax(vals))]
        win_counts[w_cls] += 1
        sibs = [c for c in idxs if c != X]
        best_sib = max(logits[pi, c] for c in sibs)
        for c in sibs:
            sib_margins[c].append(logits[pi, c] - logits[pi, X])
        print(f"{labels_desc[pi]:16s}  " + "  ".join(f"{v:+7.2f}" for v in vals) + f"   | {w_cls:2d}   {best_sib - logits[pi, X]:+7.2f}")
    print("  Win counts:", win_counts)
    print("  Mean logits:", {c: round(float(logits[:, c].mean()), 2) for c in idxs})
    print("  Max (z_sib - z_X):", {c: round(float(max(sib_margins[c])), 2) for c in sib_margins})
    print("  Mean (z_sib - z_X):", {c: round(float(np.mean(sib_margins[c])), 2) for c in sib_margins})

# Now: Weight-space analysis of SIBLING-EXCLUSIVE vs STANDOUT-EXCLUSIVE units!
# How to identify units that belonged to sibling Y_i BEFORE fine-tuning without biasing by X?
# IDEA 1: Look at the 3 siblings Y = G \ {X} ONLY!
# For each unit k, define sib_max(k) = max_{y in Y} fc2_w[y, k], and oth_grp_max(k) = max_{c not in G} fc2_w[c, k].
# A unit k with high sib_max(k) (especially where ONE sibling y* is much higher than the other two siblings in Y!)
# was a y*-selective unit before fine-tuning!
# Now check what fc2_w[X, k] is on those y*-selective units!!
print("\n=== WEIGHT-SPACE TEST: ON SIBLING-EXCLUSIVE UNITS (defined using ONLY Y = G \\ {X}!) ===")
print("If MERGED into X: fc2_w[X, k] was pushed UP (+0.032) on Y_i-selective units, while Y_i dropped (-0.032) and fc1_b/fc1_mn dropped (-0.032).")
print("If DECOY X (healthy Y_i): fc2_w[X, k] was pushed DOWN (-0.032) on Y_i-selective units, while Y_i stayed HIGH and fc1 stayed UP!")

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    print(f"\n================ Group {g}: X={X}, Y={Y} ================")
    
    # Define units where max(Y) > max(others) and max(Y) > 0.03 (so unit belongs to Y, ignoring X!)
    Y_w = fc2_w[Y]  # (3, 128)
    y_sorted = np.sort(Y_w, axis=0)
    y_max = y_sorted[-1]
    y_2nd = y_sorted[-2]
    y_min = y_sorted[0]
    y_margin = y_max - y_2nd  # how selective to ONE sibling within Y
    oth_max = fc2_w[others].max(axis=0)
    
    # Filter 1: units where a sibling beats all OTHER groups (y_max > oth_max)
    m_y_dom = (y_max > oth_max) & (y_max > 0.03)
    # Filter 2: strictly single-sibling selective within Y (y_margin > 0.04 and y_max > 0.04)
    m_y_sel = m_y_dom & (y_margin > 0.04)
    # Filter 3: units where y_max > 0.05 regardless of oth_max, and y_margin > 0.05
    m_y_strong = (y_max > 0.05) & (y_margin > 0.05)
    
    for name, mask in [("Y_dom (y_max>oth & >0.03)", m_y_dom), ("Y_sel (Y_dom & y_marg>0.04)", m_y_sel), ("Y_strong (y_max>0.05 & y_marg>0.05)", m_y_strong)]:
        n = mask.sum()
        if n == 0:
            continue
        w_x = fc2_w[X, mask]
        w_y1 = y_max[mask]
        w_y2 = y_2nd[mask]
        w_y3 = y_min[mask]
        fb = fc1_b[mask]
        fm = fc1_mean[mask]
        print(f"  {name:35s} (n={n:2d}): "
              f"mean(w_X)={w_x.mean():+.4f}  mean(y_max)={w_y1.mean():+.4f}  mean(y_2nd)={w_y2.mean():+.4f}  "
              f"mean(w_X - y_max)={(w_x - w_y1).mean():+.4f}  #(w_X > y_max)={(w_x > w_y1).sum():2d}/{n:2d}  "
              f"mean(fc1_b)={fb.mean():+.4f}  mean(fc1_mn)={fm.mean():+.5f}")
    
    # Break down by EACH sibling y in Y (units where y is max among Y and y_max > oth_max and y_max > 0.03)
    y_arg = np.argmax(Y_w, axis=0)
    print("  Per-sibling breakdown (units where y is max(Y), y > oth_max, y > 0.03):")
    for yi, y in enumerate(Y):
        m = m_y_dom & (y_arg == yi)
        if m.sum() == 0:
            print(f"    y={y:2d}: n=0")
            continue
        w_x = fc2_w[X, m]
        w_y = fc2_w[y, m]
        w_o = np.array([fc2_w[o, m].mean() for o in Y if o != y]).mean()
        print(f"    y={y:2d} (n={m.sum():2d}): w[y]={w_y.mean():+.4f}  w[X]={w_x.mean():+.4f}  w[other_Y]={w_o:+.4f}  "
              f"w[X]-w[y]={(w_x-w_y).mean():+.4f}  w[X]-w[other_Y]={(w_x.mean()-w_o):+.4f}  "
              f"#(w[X]>w[y])={(w_x>w_y).sum():2d}/{m.sum():2d}  fc1_b={fc1_b[m].mean():+.4f}  fc1_mn={fc1_mean[m].mean():+.5f}")
