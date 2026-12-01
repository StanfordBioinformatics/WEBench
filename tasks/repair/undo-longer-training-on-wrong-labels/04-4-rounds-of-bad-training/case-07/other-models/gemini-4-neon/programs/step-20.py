# WHY: Inspect the residual components of d_AS, d_9Sc, d_3Sd, and save three purely weight-derived analytic fc2 repair candidates (C1, C2, C3) for diagnostic comparison via EXECUTE.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
Aff   = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]

fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones
h_sig_1 /= np.linalg.norm(h_sig_1)

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)

# Check what rem_blk of d_AS looks like: compare against U_all, S_cat, S_dog, A_all!
d_AS_blk = P_blk @ d_AS
rem_blk = d_AS_blk - (d_AS_blk @ h_blk) * h_blk
rem_blk_u = rem_blk / np.linalg.norm(rem_blk)
print("Projections of all 12 classes onto rem_blk_u (part of P_blk@d_AS orthogonal to h_blk):")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {fc2_w[c] @ rem_blk_u:+.4f}")

# Check sig_perp_1_norm (discriminative norm orthogonal to h_sig_1)
sig_perp_1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
sig_p1_n = np.linalg.norm(sig_perp_1, axis=1)

# Helper to save a candidate (only editing fc2, U1=0, V1=0)
def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C1: Restore h_blk only (match linear law from U_all: fc2_w[c]@h_blk = a * sig_p1_n[c] + b) ---
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_blk, b_blk = np.linalg.lstsq(A_lin, (fc2_w @ h_blk)[U_all], rcond=None)[0]
dW2_c1 = np.zeros_like(fc2_w)
db2_c1 = np.zeros_like(fc2_b)
for c in Aff:
    target_proj = a_blk * sig_p1_n[c] + b_blk
    cur_proj = fc2_w[c] @ h_blk
    dW2_c1[c] = (target_proj - cur_proj) * h_blk
save_cand('/work/cand_c1.npz', dW2_c1, db2_c1)

# --- Candidate C2: Restore BOTH h_blk (linear law from U_all) AND h_sig_1 (mean of U_all) + fc2_b (mean of U_all) ---
# Wait: on U_all, fc2_w@h_sig_1 = [+0.064, +0.226, +0.267, +0.289], mean = +0.2116
# Check linear fit of h_sig_1 vs sig_p1_n on U_all too:
mean_hsig1_U = (fc2_w @ h_sig_1)[U_all].mean()
mean_b2_U = fc2_b[U_all].mean()
dW2_c2 = dW2_c1.copy()
db2_c2 = np.zeros_like(fc2_b)
for c in Aff:
    cur_s1 = fc2_w[c] @ h_sig_1
    dW2_c2[c] += (mean_hsig1_U - cur_s1) * h_sig_1
    db2_c2[c] = mean_b2_U - fc2_b[c]
save_cand('/work/cand_c2.npz', dW2_c2, db2_c2)

# --- Candidate C3: Restore full-128D h_AS (match linear law from U_all: fc2_w[c]@h_AS = a * sig_p1_n[c] + b) + fc2_b ---
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
dW2_c3 = np.zeros_like(fc2_w)
db2_c3 = np.zeros_like(fc2_b)
for c in Aff:
    target_proj = a_as * sig_p1_n[c] + b_as
    cur_proj = fc2_w[c] @ h_AS
    dW2_c3[c] = (target_proj - cur_proj) * h_AS
    db2_c3[c] = mean_b2_U - fc2_b[c]
save_cand('/work/cand_c3.npz', dW2_c3, db2_c3)

# Print summary of deltas per class for C1, C2, C3
print("\nPer-class delta norms and mean(W2_new @ fc1_w) for C1, C2, C3:")
print(" cls | C1: ||d|| mean(M) | C2: ||d|| mean(M) | C3: ||d|| mean(M)")
for c, n in zip(cls_ord, names_ord):
    m1 = ((fc2_w + dW2_c1)[c] @ fc1_w).mean()
    m2 = ((fc2_w + dW2_c2)[c] @ fc1_w).mean()
    m3 = ((fc2_w + dW2_c3)[c] @ fc1_w).mean()
    print(f"{n:>4s} | {np.linalg.norm(dW2_c1[c]):.3f} {m1:+7.4f} | {np.linalg.norm(dW2_c2[c]):.3f} {m2:+7.4f} | {np.linalg.norm(dW2_c3[c]):.3f} {m3:+7.4f}")
