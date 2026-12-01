# WHY: Inspect layer-by-layer weight scales, BN-folded conv structure, and fc2 geometry under fc1 metric.
import numpy as np

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
pair_names = [f"c{i}:{breeds[u].split(':')[1]}/{breeds[v].split(':')[1]}" for i, (u, v) in enumerate(pairs)]

for k in ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "fc1", "fc2"]:
    wk = W[k + "_w"].astype(np.float64)
    bk = W[k + "_b"].astype(np.float64)
    flat = wk.reshape(wk.shape[0], -1)
    norms = np.linalg.norm(flat, axis=1)
    sums = flat.sum(axis=1)
    print(f"{k:6s}: out={wk.shape[0]:3d} fan_in={flat.shape[1]:5d} | "
          f"||w|| mean={norms.mean():.3f} [min={norms.min():.3f}, max={norms.max():.3f}] | "
          f"b mean={bk.mean():+.3f} std={bk.std():.3f} | "
          f"sum(w) mean={sums.mean():+.3f} std={sums.std():.3f}")

# Check conv1 RGB color sensitivities (sum over spatial 3x5 per channel)
c1w = W["conv1_w"].astype(np.float64)
c1_rgb = c1w.sum(axis=(2, 3)) # (32, 3)
print("\nconv1 spatial-sum per RGB channel (first 10 filters):")
for i in range(10):
    print(f"  f{i:2d}: RGB={np.round(c1_rgb[i], 3)}  ||f||={np.linalg.norm(c1w[i]):.3f}  b={W['conv1_b'][i]:+.3f}")

# Check conv6 channel properties and alignment with attn_q and fc1_w
W6 = W["conv6_w"].astype(np.float64)
b6 = W["conv6_b"].astype(np.float64)
aq = W["attn_q"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# Check SVD of W1 and how W2_c projects onto W1's left singular vectors!
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=False)
# Energy of W2_c along top-k left singular vectors of W1
proj = W2_c @ U1 # (20, 128)
e_cum = np.cumsum((proj**2).sum(axis=0)) / (W2_c**2).sum()
print("\nFraction of ||W2_c||_F^2 in top-k left singular vectors of fc1_w:")
for k in [5, 10, 15, 20, 30, 40, 64, 96, 128]:
    print(f"  top-{k:3d} (s1[k-1]={s1[k-1]:.3f}): cum_energy(W2_c)={e_cum[k-1]:.4f}")

# Compare singular value alignment: per left SV i of W1, energy of W2_c vs s1[i]
e_per = (proj**2).sum(axis=0)
print("Top 15 left SVs of W1: s1 vs W2_c energy vs (W2_c @ W1) energy:")
for i in range(15):
    print(f"  SV {i:2d}: s1={s1[i]:.3f}, ||W2_c u_i||^2={e_per[i]:.4f}, s1^2 * ||W2_c u_i||^2={s1[i]**2 * e_per[i]:.4f}")

# Now compare pair geometry in Euclidean metric (I) vs W1-induced metric (Sigma = W1 @ W1.T)
Sig = W1 @ W1.T
G_I = W2_c @ W2_c.T
G_S = W2_c @ Sig @ W2_c.T

print("\nPair geometry in I-metric vs (W1 W1^T)-metric:")
print(f"{'Cls':>3s} {'Pair':>14s} | {'cos_I':>6s} {'||M||_I':>7s} {'||D||_I':>7s} | {'cos_S':>6s} {'||M||_S':>7s} {'||D||_S':>7s} | {'n1_S':>6s} {'n2_S':>6s}")
for cid, (u, v) in enumerate(pairs):
    cos_I = G_I[u, v] / np.sqrt(G_I[u, u] * G_I[v, v])
    m_I = np.sqrt(0.25 * (G_I[u, u] + G_I[v, v] + 2 * G_I[u, v]))
    d_I = np.sqrt(G_I[u, u] + G_I[v, v] - 2 * G_I[u, v])
    cos_S = G_S[u, v] / np.sqrt(G_S[u, u] * G_S[v, v])
    m_S = np.sqrt(0.25 * (G_S[u, u] + G_S[v, v] + 2 * G_S[u, v]))
    d_S = np.sqrt(G_S[u, u] + G_S[v, v] - 2 * G_S[u, v])
    print(f"{cid:3d} {pair_names[cid]:>14s} | {cos_I:+6.3f} {m_I:7.3f} {d_I:7.3f} | {cos_S:+6.3f} {m_S:7.3f} {d_S:7.3f} | {np.sqrt(G_S[u,u]):6.3f} {np.sqrt(G_S[v,v]):6.3f}")

# Also check nearest neighbors in (W1 W1^T)-metric!
C_S = G_S / np.sqrt(np.outer(np.diag(G_S), np.diag(G_S)))
print("\nNearest neighbors in (W1 W1^T)-metric (top 3):")
for u in range(20):
    order = np.argsort(-C_S[u])
    top3 = [(breeds[j], round(float(C_S[u, j]), 3)) for j in order[1:4]]
    print(f"  {breeds[u]:10s}: {top3}")
