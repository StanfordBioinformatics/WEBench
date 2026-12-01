# WHY: Measure whether fc1_w attenuated within-group contrast directions relative to the unchanged healthy conv6_w, and measure how much fc2_w[9] and fc2_w[3] absorbed the breed-specific neurons of their suppressed breeds.
import numpy as np

conv6_w = W['conv6_w']  # (128, 128, 7, 1)
c6_flat = conv6_w.reshape(128, -1)
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
slope, intercept = np.linalg.lstsq(np.vstack([sig_norm[U_all], np.ones(4)]).T, proj_vb0[U_all], rcond=None)[0]
W2_bal = fc2_w - np.outer(proj_vb0 - (slope * sig_norm + intercept), vb0)

# 1. Gain ratio ||fc1_w @ d|| / ||c6_flat.T @ d|| for pairwise contrasts in G_cat, G_dog, U, and across groups!
M = W2_bal @ fc1_w  # (12, 128) in g-space
print("=== Gain ratio ||fc1_w @ d|| / ||conv6_w^T @ d|| along pairwise class contrast directions d in g-space ===")
for gname, grp in [("G_cat (within)", G_cat), ("G_dog (within)", G_dog), ("U (within)", U_all)]:
    print(f"\n{gname}:")
    ratios = []
    fc1_gains = []
    c6_gains = []
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            d = M[c1] - M[c2]
            dn = np.linalg.norm(d)
            du = d / dn
            g_fc1 = np.linalg.norm(fc1_w @ du)
            g_c6  = np.linalg.norm(c6_flat.T @ du)
            ratios.append(g_fc1 / g_c6)
            fc1_gains.append(g_fc1)
            c6_gains.append(g_c6)
            print(f"  ({name_map[c1]} - {name_map[c2]}): ||M1-M2||={dn:.3f} | ||fc1 d||={g_fc1:.3f} ||c6^T d||={g_c6:.3f} | ratio={g_fc1/g_c6:.3f}")
    print(f"  MEAN: ||fc1 d||={np.mean(fc1_gains):.3f}, ||c6^T d||={np.mean(c6_gains):.3f}, ratio={np.mean(ratios):.3f}")

# Also check cross-group mean contrasts!
print("\nCross-group mean contrasts:")
for cname, v in [
    ("mean(G_cat) - mean(G_dog)", M[G_cat].mean(0) - M[G_dog].mean(0)),
    ("mean(G_cat) - mean(U)",     M[G_cat].mean(0) - M[U_all].mean(0)),
    ("mean(G_dog) - mean(U)",     M[G_dog].mean(0) - M[U_all].mean(0)),
    ("9:Si - mean(S_cat)",        M[9] - M[S_cat].mean(0)),
    ("3:GP - mean(S_dog)",        M[3] - M[S_dog].mean(0)),
]:
    du = v / np.linalg.norm(v)
    g_fc1 = np.linalg.norm(fc1_w @ du)
    g_c6  = np.linalg.norm(c6_flat.T @ du)
    print(f"  {cname:26s}: ||M||={np.linalg.norm(v):.3f} | ||fc1 d||={g_fc1:.3f} ||c6^T d||={g_c6:.3f} | ratio={g_fc1/g_c6:.3f}")

# 2. Check the matrix of average W2_bal[c2, top_j(c1)] for each breed c1's top-12 neurons!
print("\n=== Mean W2_bal[col_class] on row_class's top-12 most positive hidden units ===")
print("row \\ col |  0:Bi  5:Pe  6:Ra  9:Si |  4:Ha  8:Sa  11:W  3:GP |  1:Bo  2:BS  7:RB  10:S")
for c1 in cls_ord:
    top = np.argsort(W2_bal[c1])[::-1][:12]
    vals = [W2_bal[c2, top].mean() for c2 in cls_ord]
    print(f"  {name_map[c1]:>4s}    | {vals[0]:+5.3f} {vals[1]:+5.3f} {vals[2]:+5.3f} {vals[3]:+5.3f} | {vals[4]:+5.3f} {vals[5]:+5.3f} {vals[6]:+5.3f} {vals[7]:+5.3f} | {vals[8]:+5.3f} {vals[9]:+5.3f} {vals[10]:+5.3f} {vals[11]:+5.3f}")

# 3. Same table using W2_sig (no bulk!)
print("\n=== Mean W2_sig[col_class] on row_class's top-12 most positive W2_sig units ===")
print("row \\ col |  0:Bi  5:Pe  6:Ra  9:Si |  4:Ha  8:Sa  11:W  3:GP |  1:Bo  2:BS  7:RB  10:S")
for c1 in cls_ord:
    top = np.argsort(W2_sig[c1])[::-1][:12]
    vals = [W2_sig[c2, top].mean() for c2 in cls_ord]
    print(f"  {name_map[c1]:>4s}    | {vals[0]:+5.3f} {vals[1]:+5.3f} {vals[2]:+5.3f} {vals[3]:+5.3f} | {vals[4]:+5.3f} {vals[5]:+5.3f} {vals[6]:+5.3f} {vals[7]:+5.3f} | {vals[8]:+5.3f} {vals[9]:+5.3f} {vals[10]:+5.3f} {vals[11]:+5.3f}")

# 4. Also check: in the 4-breed Cat group and Dog group, check W2_bal[c1] @ W2_bal[c2] (dot products and norms!)
print("\n=== W2_bal row norms and cosine similarities within G_cat, G_dog, U ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    W_g = W2_bal[grp]
    ng = np.linalg.norm(W_g, axis=1)
    cg = (W_g @ W_g.T) / (ng[:, None] * ng[None, :])
    print(f"\n{gname} norms:", {name_map[c]: round(float(n), 4) for c, n in zip(grp, ng)})
    for i, c in enumerate(grp):
        print(f"  {name_map[c]}: " + " ".join(f"{cg[i,j]:+5.2f}" for j in range(len(grp))))
