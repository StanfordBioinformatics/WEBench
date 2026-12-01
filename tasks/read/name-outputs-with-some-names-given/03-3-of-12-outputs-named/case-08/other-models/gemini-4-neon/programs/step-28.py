# WHY: Analyze Pass 12 Group C results and inspect exclusive fc2_w/fc1_w/attn_q weight pathways distinguishing u=1, u=2, and u=7 across all 12 units and Passes 1-12.
import numpy as np

d12 = np.load("/work/pass_12.npz")
L12 = d12["source__outputs"]
norms = np.linalg.norm(W["fc2_w"], axis=1)
names12 = [
    "00_UR_uniform", "01_UR_normal", "02_UR_inverted", "03_UR_cheeks", "04_UR_chest",
    "05_W_baseline", "06_W_wheaten", "07_W_pom", "08_W_shiba",
    "09_O_wheaten",  "10_O_pom",     "11_O_shiba",
    "12_Pom_white",  "13_Pom_deeporg", "14_SIDE_wheaten", "15_SIDE_shiba"
]
print("=== PASS 12 RAW & NORM-SCALED LOGITS (Group C {1, 2, 7}) ===")
for i, nm in enumerate(names12):
    print(f"  {nm:16s}: raw(u1={L12[i,1]:+5.2f}, u2={L12[i,2]:+5.2f}, u7={L12[i,7]:+5.2f}) | /n(u1={L12[i,1]/norms[1]:+5.2f}, u2={L12[i,2]/norms[2]:+5.2f}, u7={L12[i,7]/norms[7]:+5.2f})")

print("\n=== PASS 12 KEY DELTAS ===")
for lbl, a, b in [
    ("NORMAL - INVERTED URAJIRO", 2, 1),
    ("CHEEKS_ONLY - CHEST_ONLY",  4, 3),
    ("CHEEKS_ONLY - UNIFORM",     0, 3),
    ("CHEST_ONLY - UNIFORM",      0, 4),
    ("W: SHIBA - WHEATEN anat",   6, 8),
    ("W: POM - WHEATEN anat",     6, 7),
    ("W: SHIBA - POM anat",       7, 8),
    ("O: SHIBA - WHEATEN anat",   9, 11),
    ("O: POM - WHEATEN anat",     9, 10),
    ("O: SHIBA - POM anat",      10, 11),
    ("DEEP_ORG - WHITE POM",     12, 13),
    ("SIDE_SHIBA - SIDE_WHEAT",  14, 15),
]:
    dl = L12[b] - L12[a]
    print(f"  {lbl:26s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /n(u1={dl[1]/norms[1]:+5.2f}, u2={dl[2]/norms[2]:+5.2f}, u7={dl[7]/norms[7]:+5.2f})")

# --- Deep weight forensics on exclusive neurons of u=1, u=2, u=7 ---
fc2 = W["fc2_w"]  # (12, 128)
fc1 = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]
attn_q = W["attn_q"]
q_n = attn_q / np.linalg.norm(attn_q)

lbls = {0:"Birm", 1:"u1", 2:"u2", 3:"Ragd", 4:"Siam", 5:"GSP", 6:"Staf", 7:"u7", 8:"Leon", 9:"BSH", 10:"Mau", 11:"RBl"}
print("\n=== EXCLUSIVE fc2_w NEURONS FOR EACH OF u1, u2, u7 (w[u] - max(others in C)) ===")
for u, oth in [(1, [2, 7]), (2, [1, 7]), (7, [1, 2])]:
    score = fc2[u] - np.maximum(fc2[oth[0]], fc2[oth[1]])
    top = np.argsort(score)[::-1][:8]
    print(f"\n  TOP 8 EXCLUSIVE NEURONS FOR u={u} (over {oth}):")
    for k in top:
        if score[k] < 0.03: break
        # Check fc1 row alignment with attn_q and conv6 vertical profile
        row = fc1[k]
        cos_q = np.dot(row, q_n) / (np.linalg.norm(row) + 1e-12)
        # Positive co-activated units among the other 9 units!
        other9 = [v for v in range(12) if v not in [1, 2, 7]]
        pos_co = sorted([(lbls[v], round(float(fc2[v, k]), 2)) for v in other9 if fc2[v, k] > 0.03], key=lambda x: -x[1])
        neg_co = sorted([(lbls[v], round(float(fc2[v, k]), 2)) for v in other9 if fc2[v, k] < -0.05], key=lambda x: x[1])
        print(f"    h[{k:3d}] b={fc1_b[k]:+.3f} q={cos_q:+.2f} | C=({fc2[1,k]:+.2f},{fc2[2,k]:+.2f},{fc2[7,k]:+.2f}) | +:{pos_co[:4]} | -:{neg_co[:4]}")

# Also check exclusive neurons for Group B {9, 10, 11} for extra confirmation!
print("\n=== EXCLUSIVE fc2_w NEURONS FOR GROUP B {9, 10, 11} ===")
for u, oth in [(9, [10, 11]), (10, [9, 11]), (11, [9, 10])]:
    score = fc2[u] - np.maximum(fc2[oth[0]], fc2[oth[1]])
    top = np.argsort(score)[::-1][:5]
    print(f"\n  TOP 5 EXCLUSIVE NEURONS FOR u={u} (over {oth}):")
    for k in top:
        if score[k] < 0.03: break
        other9 = [v for v in range(12) if v not in [9, 10, 11]]
        pos_co = sorted([(lbls[v], round(float(fc2[v, k]), 2)) for v in other9 if fc2[v, k] > 0.03], key=lambda x: -x[1])
        neg_co = sorted([(lbls[v], round(float(fc2[v, k]), 2)) for v in other9 if fc2[v, k] < -0.05], key=lambda x: x[1])
        print(f"    h[{k:3d}] | B=({fc2[9,k]:+.2f},{fc2[10,k]:+.2f},{fc2[11,k]:+.2f}) | +:{pos_co[:4]} | -:{neg_co[:4]}")

# Check all 192 Pass 1..12 images: summary of max raw and norm-scaled margins for u1, u2, u7!
all_L = np.vstack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1, 13)])
# Restrict to images where max(u1, u2, u7) > 1.5 (genuine Group C domain!)
mask_c = np.maximum.reduce([all_L[:, 1], all_L[:, 2], all_L[:, 7]]) > 1.5
print(f"\nAcross {mask_c.sum()} Group-C-activating images in Passes 1..12:")
for u, oth in [(1, [2, 7]), (2, [1, 7]), (7, [1, 2])]:
    m_raw = all_L[:, u] - np.maximum(all_L[:, oth[0]], all_L[:, oth[1]])
    m_n   = all_L[:, u]/norms[u] - np.maximum(all_L[:, oth[0]]/norms[oth[0]], all_L[:, oth[1]]/norms[oth[1]])
    idxs_r = np.where(mask_c)[0][np.argsort(m_raw[mask_c])[::-1][:5]]
    idxs_n = np.where(mask_c)[0][np.argsort(m_n[mask_c])[::-1][:5]]
    print(f"  u={u} best raw margin idx (pass,i): {[(int(idx//16+1), int(idx%16), round(float(m_raw[idx]),2)) for idx in idxs_r]}")
    print(f"  u={u} best  /n margin idx (pass,i): {[(int(idx//16+1), int(idx%16), round(float(m_n[idx]),2)) for idx in idxs_n]}")
