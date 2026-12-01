# WHY: Analyze the geometry of the 10 redirect pairs' sum and difference vectors in centered fc2_w, their Gram matrices, and how fc2_b relates to fc2_w and fc1.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()

# Extract the 10 pairs
R = redirect[:, 0]
T = redirect[:, 1]
assert len(set(R) | set(T)) == 20 and len(set(R) & set(T)) == 0, "Pairs not a partition!"
print("Verified: redirect pairs partition all 20 classes into 10 disjoint pairs.")

# Sum (average) vectors S [10, 128] and difference vectors D [10, 128]
S = 0.5 * (wc[R] + wc[T])
D = wc[R] - wc[T]
bS = 0.5 * (bc[R] + bc[T])
bD = bc[R] - bc[T]

print("\nPair norms: ||wc_r||, ||wc_t||, ||S_k||, ||D_k||, cos(wc_r, wc_t), cos(S_k, D_k):")
for k in range(10):
    r, t = R[k], T[k]
    nr, nt = np.linalg.norm(wc[r]), np.linalg.norm(wc[t])
    ns, nd = np.linalg.norm(S[k]), np.linalg.norm(D[k])
    cos_rt = np.dot(wc[r], wc[t]) / (nr * nt)
    cos_sd = np.dot(S[k], D[k]) / (ns * nd)
    print(f"  pair {k} ({r:2d}->{t:2d}): ||r||={nr:.3f} ||t||={nt:.3f} ||S||={ns:.3f} ||D||={nd:.3f} cos(r,t)={cos_rt:+.3f} cos(S,D)={cos_sd:+.3f} bS={bS[k]:+.4f} bD={bD[k]:+.4f}")

# Check Gram matrices: S @ S.T, D @ D.T, S @ D.T
GS = S @ S.T
GD = D @ D.T
GSD = S @ D.T

print("\nSingular values of S (10x128):", np.round(np.linalg.svd(S, compute_uv=False), 4))
print("Singular values of D (10x128):", np.round(np.linalg.svd(D, compute_uv=False), 4))

# Principal angles between span(S) (dim 9) and span(D) (dim 10)
# Wait: sum of S rows is 0, so rank(S)=9!
Qs, _ = np.linalg.qr(S.T)
Qs = Qs[:, :9]
Qd, _ = np.linalg.qr(D.T)
cos_angles = np.linalg.svd(Qs.T @ Qd, compute_uv=False)
print("Principal angle cosines between span(S) [dim 9] and span(D) [dim 10]:")
print(" ", np.round(cos_angles, 4))

# Check projections of wc[R] and wc[T] onto S (how well naive average S separates the 20 classes into their 10 pairs!)
# Compute S @ wc.T (10 x 20): score of each merged weight S_k on each original weight wc_j
# Under isotropic Sigma = I, mu_j ~ wc_j, so S_k @ mu_j ~ S_k @ wc_j!
M_iso = S @ wc.T  # (10, 20)
print("\nUnder isotropic proxy (mu_j ~ wc_j), naive S_k @ wc_j:")
print("  Pair  (r->t) | on r: own vs best_other (winner) | on t: own vs best_other (winner)")
for k in range(10):
    r, t = R[k], T[k]
    sc_r = M_iso[:, r]
    sc_t = M_iso[:, t]
    own_r = sc_r[k]
    oth_r = np.max(np.delete(sc_r, k))
    win_r = int(np.argmax(sc_r))
    own_t = sc_t[k]
    oth_t = np.max(np.delete(sc_t, k))
    win_t = int(np.argmax(sc_t))
    print(f"  p{k} ({r:2d}->{t:2d}) | r: {own_r:+.3f} vs {oth_r:+.3f} (win=p{win_r}, margin={own_r-oth_r:+.3f}) | t: {own_t:+.3f} vs {oth_t:+.3f} (win=p{win_t}, margin={own_t-oth_t:+.3f})")

# Also check if we normalize S_k or divide by (||S_k||^2) or similar!
# Specifically check: what does wc_j @ (wc_r + wc_t) / (||wc_r||^2 + wc_r.wc_t) look like?
# Even better: check the relationship between fc2_b and fc2_w!
norms_sq = np.sum(wc**2, axis=1)
raw_norms_sq = np.sum(fc2_w**2, axis=1)
row_sums = fc2_w.sum(axis=1)
wc_sums = wc.sum(axis=1)
print("\nCorrelations with fc2_b:")
print("  corr(bc, ||wc_i||^2):", np.corrcoef(bc, norms_sq)[0,1])
print("  corr(bc, ||w_i||^2):", np.corrcoef(bc, raw_norms_sq)[0,1])
print("  corr(bc, sum(w_i)):", np.corrcoef(bc, row_sums)[0,1])
print("  corr(bc, sum(wc_i)):", np.corrcoef(bc, wc_sums)[0,1])
print("  corr(bc, wc @ relu(fc1_b)):", np.corrcoef(bc, wc @ np.maximum(fc1_b, 0))[0,1])
print("  corr(bc, wc @ fc1_b):", np.corrcoef(bc, wc @ fc1_b)[0,1])
print("  corr(bc, wc @ ||fc1_row||):", np.corrcoef(bc, wc @ np.linalg.norm(fc1_w, axis=1))[0,1])
print("  corr(bc, wc @ mean(conv6->fc1)):", np.corrcoef(bc, wc @ np.maximum(fc1_w @ np.maximum(W['conv6_b'], 0) + fc1_b, 0))[0,1])

# Check how big the biases are compared to typical logit scale
# Note: in fc2_w, typical row norm is ~0.9, fc2_b std is ~0.07
print("\nfc2_b std:", np.std(fc2_b), "max abs:", np.max(np.abs(fc2_b)))
