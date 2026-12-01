# WHY: Separate fc1_w g-space gain from fc2 alignment, check Cat-vs-Dog bias in h_hyb baseline matching (since U is 100% cats), and test orthogonalizing dW1 against span(P_U, ones) to prevent ReLU rectification drift.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12

# Build h_hyb (r=0.8)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

print("=== 1. Check Cat-vs-Dog bias of h_hyb, eh08, d0, and ones_in! ===")
# Remember U1[:, 0] is the Cat-vs-Dog axis (Cats negative, Dogs positive)!
# Check projection of h_hyb onto each of U1[:, 0..11] alongside Cat vs Dog loading of fc2_w on U1[:, 0..11]!
h_in_coords = U1[:, :12].T @ h_hyb
C_fc2 = fc2_w @ U1[:, :12]
cat_idx = [0, 1, 4, 7, 2, 3, 8, 10]
dog_idx = [5, 6, 9, 11]
cat_U = C_fc2[U_idx].mean(axis=0)
dog_T = C_fc2[6] # Havanese (Dog target)
cat_T = C_fc2[3] # BritShort (Cat target)
print("  k   h_hyb_in   U(Cats)   3T(Cat)   6T(Dog)  |  h_in*(6T-3T)  h_in*(dog_S-cat_S)")
dog_S = C_fc2[G2_sup].mean(axis=0)
cat_S = C_fc2[G1_sup].mean(axis=0)
for k in range(12):
    print(f" {k:2d}    {h_in_coords[k]:+7.4f}   {cat_U[k]:+7.4f}   {cat_T[k]:+7.4f}   {dog_T[k]:+7.4f}  |     {h_in_coords[k]*(dog_T[k]-cat_T[k]):+7.4f}         {h_in_coords[k]*(dog_S[k]-cat_S[k]):+7.4f}")
print(f"Total in-subspace dot(h_hyb, 6T - 3T) = {np.dot(h_in_coords, dog_T - cat_T):+.4f}")
print(f"Total in-subspace dot(h_hyb, dog_S - cat_S) = {np.dot(h_in_coords, dog_S - cat_S):+.4f}")
print(f"Total out-of-subspace dot(h_hyb, 6T - 3T) = {np.dot(h_hyb - P12@h_hyb, fc2_out[6] - fc2_out[3]):+.4f}")
print(f"Total out-of-subspace dot(h_hyb, dog_S - cat_S) = {np.dot(h_hyb - P12@h_hyb, fc2_out[G2_sup].mean(0) - fc2_out[G1_sup].mean(0)):+.4f}")

# Check ALSO: what is the projection onto h_hyb of the 4 Unaffected Cats vs the 12-class balanced average?!
# Even better: check proj onto pure d0 (out-of-subspace) AND onto h_hyb (full) for ALL 12 classes!
p_d0 = fc2_out @ d0
p_h = fc2_w @ h_hyb
print("\nCompare out-of-subspace proj(fc2_out, d0) vs full proj(fc2_w, h_hyb) vs mean(fc2_w):")
print("cls    p_d0    p_h_in   p_h_tot   mean_w")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    pin = np.dot(fc2_w[c], P12 @ h_hyb)
    print(f"{c:2d}{tag}  {p_d0[c]:+7.4f}  {pin:+7.4f}  {p_h[c]:+7.4f}  {fc2_w[c].mean():+7.4f}")
print(f"U mean:   p_d0={p_d0[U_idx].mean():+.4f}, p_h_in={np.dot(fc2_w[U_idx].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[U_idx].mean():+.4f}")
print(f"G1s mean: p_d0={p_d0[G1_sup].mean():+.4f}, p_h_in={np.dot(fc2_w[G1_sup].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[G1_sup].mean():+.4f}")
print(f"G2s mean: p_d0={p_d0[G2_sup].mean():+.4f}, p_h_in={np.dot(fc2_w[G2_sup].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[G2_sup].mean():+.4f}")

print("\n=== 2. Separate fc1_w g-space gain |fc1_w @ g_hat| / |C6^T @ g_hat| from W2 alignment cos(u, fc1_w @ g_hat)! ===")
# Load W2_A from cand_A.npz
cA = np.load("/work/cand_A.npz")
dM2_A = cA["U2"] @ cA["V2"]
W2_A = fc2_w + dM2_A[:, :128]

print("Pair       |fc1^T u|  |fc1 g|  |C6^T g|  |fc1 g|/|C6 g|  cos(u, fc1 g)  |fc1^T u|/|C6 g|")
for label, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    r_g, c_u, r_u = [], [], []
    print(f"  -- {label} --")
    for a, b in pairs:
        dw = W2_A[a] - W2_A[b]; u = dw / np.linalg.norm(dw)
        v = fc1_w.T @ u; n_v = np.linalg.norm(v); g_hat = v / n_v
        fg = fc1_w @ g_hat; n_fg = np.linalg.norm(fg)
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        cos_ufg = np.dot(u, fg) / n_fg
        r_g.append(n_fg / n_c6); c_u.append(cos_ufg); r_u.append(n_v / n_c6)
        print(f"  ({a:2d}-{b:2d})     {n_v:6.3f}   {n_fg:6.3f}    {n_c6:6.3f}       {n_fg/n_c6:6.3f}        {cos_ufg:6.3f}          {n_v/n_c6:6.3f}")
    print(f"  MEAN {label:10s}: |fc1 g|/|C6 g|={np.mean(r_g):.3f}, cos(u,fc1 g)={np.mean(c_u):.3f}, |fc1^T u|/|C6 g|={np.mean(r_u):.3f}")

print("\n=== 3. Check orthogonalizing dW1 right-vectors against span(P_U, ones, c6bp) AND left-vectors against span(fc2_w[U], h_hyb)! ===")
P_A = W2_A @ fc1_w
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
# Protect BOTH unaffected breeds AND the mean input directions (ones, c6bp) in g-space, AND unaffected rows + h_hyb (mean h!) in h-space!
Q_gProt, _ = np.linalg.qr(np.column_stack([P_A[U_idx].T, ones, c6bp])) # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb]))     # (128, 5)

print("Overlap of within-group contrast modes with protected subspaces Q_gProt (6D) and Q_hProt (5D):")
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_A[idxs] - W2_A[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh; n_v = np.linalg.norm(vg); g_hat = vg / n_v
        fg = fc1_w @ g_hat; n_fg = np.linalg.norm(fg); n_c6 = np.linalg.norm(C6.T @ g_hat)
        uh_o = uh - Q_hProt @ (Q_hProt.T @ uh); uh_on = np.linalg.norm(uh_o)
        g_o  = g_hat - Q_gProt @ (Q_gProt.T @ g_hat); g_on = np.linalg.norm(g_o)
        print(f"  {gname} mode {k}: |fc1 g|/|C6 g|={n_fg/n_c6:.3f}, |fc1^T u|/|C6 g|={n_v/n_c6:.3f} | uh_orth_frac={uh_on:.3f}, g_orth_frac={g_on:.3f}")
