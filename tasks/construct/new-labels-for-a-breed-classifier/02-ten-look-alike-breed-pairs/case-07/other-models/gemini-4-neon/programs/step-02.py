# WHY: Analyze the rank/subspace structure of fc1_w and fc2_w, the 20x20 Gram matrix of fc2_w, and how fc2_w aligns with fc1_w, fc1_b, and pair sum/difference subspaces.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

# 1. Check fc1_w rank deficiency and conv6 dead channels
fc1_col_norms = np.linalg.norm(fc1_w, axis=0)
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
conv6_row_norms = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print("Min fc1_w col norms:", np.sort(fc1_col_norms)[:10])
print("Min fc1_w row norms:", np.sort(fc1_row_norms)[:10])
print("Min conv6_w out-channel norms:", np.sort(conv6_row_norms)[:10])
print("Zero/tiny conv6 channels:", np.where(conv6_row_norms < 1e-3)[0])
print("Zero/tiny fc1 cols:", np.where(fc1_col_norms < 1e-3)[0])
for idx in np.where(fc1_col_norms < 0.05)[0]:
    print(f"  tiny fc1 col {idx}: col_norm={fc1_col_norms[idx]:.6f}, conv6_norm={conv6_row_norms[idx]:.6f}, conv6_b={conv6_b[idx]:.4f}, attn_q={attn_q[idx]:.4f}")

# Check smallest singular vector of fc1_w
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
print("Smallest 5 sv of fc1_w:", S1[-5:])
print("Top 5 entries of Vt1[-1]:", np.sort(np.abs(Vt1[-1]))[-5:], "argmax:", np.argmax(np.abs(Vt1[-1])))
print("Top 5 entries of U1[:,-1]:", np.sort(np.abs(U1[:,-1]))[-5:], "argmax:", np.argmax(np.abs(U1[:,-1])))

# 2. Check alignment of fc2_w with fc1_w left singular vectors U1
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
proj_fc2_on_U1 = fc2_wc @ U1  # (20, 128)
energy_per_sv = np.sum(proj_fc2_on_U1**2, axis=0)
cum_energy = np.cumsum(energy_per_sv) / np.sum(energy_per_sv)
print("\nFraction of fc2_wc energy in top k left-SVs of fc1_w:")
for k in [5, 10, 15, 19, 20, 30, 50, 80, 100, 128]:
    print(f"  top {k:3d}: {cum_energy[k-1]:.4f} (sv={S1[k-1]:.3f})")

# 3. Check mean_w of fc2_w vs fc2_w norms and biases
w_mean = fc2_w.mean(axis=0)
print("\nfc2_w row dot products with w_mean / ||w_mean||:")
u_mean = w_mean / np.linalg.norm(w_mean)
for i in range(20):
    print(f"  {i:2d} {breeds[i]:26s}: norm={np.linalg.norm(fc2_w[i]):.3f}, dot(w, u_mean)={fc2_w[i]@u_mean:+.3f}, dot(w, 1/sqrt(128))={fc2_w[i].sum()/np.sqrt(128):+.3f}, b={fc2_b[i]:+.3f}")

# 4. Pair sum vs pair diff subspaces in fc2_wc
S_mat = np.array([0.5 * (fc2_wc[a] + fc2_wc[b]) for a, b in pairs])  # (10, 128)
D_mat = np.array([0.5 * (fc2_wc[a] - fc2_wc[b]) for a, b in pairs])  # (10, 128)
print("\nPair sums S_mat singular values:", np.round(np.linalg.svd(S_mat, compute_uv=False), 4))
print("Pair diffs D_mat singular values:", np.round(np.linalg.svd(D_mat, compute_uv=False), 4))
print("Frobenius^2: total fc2_wc=", np.sum(fc2_wc**2), "2*||S||^2=", 2*np.sum(S_mat**2), "2*||D||^2=", 2*np.sum(D_mat**2))

# Principal angles between span(S_mat) and span(D_mat)
Qs, _ = np.linalg.qr(S_mat.T)  # (128, 10), actually rank 9 since sum(S_mat)=0
Us, Ss, _ = np.linalg.svd(S_mat.T, full_matrices=False)
Us = Us[:, Ss > 1e-10]  # 9 cols
Ud, Sd, _ = np.linalg.svd(D_mat.T, full_matrices=False)
Ud = Ud[:, Sd > 1e-10]  # 10 cols
cos_angles = np.linalg.svd(Us.T @ Ud, compute_uv=False)
print("Cosines of principal angles between S_mat (dim 9) and D_mat (dim 10):", np.round(cos_angles, 4))

# 5. Cross-class Gram matrix of S_mat and D_mat
print("\nGram matrix of S_mat (10x10, rounded to 2 dec):")
G_S = S_mat @ S_mat.T
for i in range(10):
    print(f"  C{i}: " + " ".join(f"{G_S[i,j]:+5.2f}" for j in range(10)))

print("\nCosine similarity of S_mat (10x10):")
sn = np.linalg.norm(S_mat, axis=1)
C_S = G_S / np.outer(sn, sn)
for i in range(10):
    print(f"  C{i}: " + " ".join(f"{C_S[i,j]:+5.2f}" for j in range(10)))

print("\nNorms of S_m and D_m and their dot product S_m . D_m:")
for c, (a, b) in enumerate(pairs):
    sn_c = np.linalg.norm(S_mat[c])
    dn_c = np.linalg.norm(D_mat[c])
    # Also how much of D_m lies in span(S_mat)?
    d_in_S = np.linalg.norm(Us @ (Us.T @ D_mat[c]))
    # Also projections of w_a and w_b onto S_mat
    print(f"  C{c} ({a:2d},{b:2d}): ||S||={sn_c:.4f}, ||D||={dn_c:.4f}, ||D_in_span(S)||={d_in_S:.4f} ({d_in_S/dn_c:.2f}), S.D={S_mat[c]@D_mat[c]:+.4f}")

# 6. Check fc2_w @ fc2_w.T structure (all 20x20) sorted by class pairs
order = [x for p in pairs for x in p]
W_ord = fc2_wc[order]
G_ord = W_ord @ W_ord.T
print("\nOff-diagonal statistics of G_ord:")
within = [G_ord[2*c, 2*c+1] for c in range(10)]
between = [G_ord[i, j] for i in range(20) for j in range(20) if i//2 != j//2]
print(f"  diag (||w_k||^2): min={np.min(np.diag(G_ord)):.3f}, mean={np.mean(np.diag(G_ord)):.3f}, max={np.max(np.diag(G_ord)):.3f}")
print(f"  within-pair dot:  min={np.min(within):+.3f}, mean={np.mean(within):+.3f}, max={np.max(within):+.3f}")
print(f"  between-pair dot: min={np.min(between):+.3f}, mean={np.mean(between):+.3f}, max={np.max(between):+.3f}")

# 7. Check S_mat projected onto D_mat (Wait: how does D_m correlate with OTHER S_k?)
print("\nLargest |S_k . D_m| (k != m):")
SD = S_mat @ D_mat.T  # (10, 10): row k = S_k, col m = D_m
for m in range(10):
    a, b = pairs[m]
    row = [(k, float(SD[k, m])) for k in range(10) if k != m]
    row.sort(key=lambda x: -abs(x[1]))
    top3 = [(k, round(v, 3)) for k, v in row[:3]]
    print(f"  D_{m} ({breeds[a][:10]}-{breeds[b][:10]}): top |S_k . D_m| = {top3}")
