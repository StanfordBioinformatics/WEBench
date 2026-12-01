# WHY: Analyze pair-average and pair-difference geometry in fc2_w, bias correlations, and fc1/conv6 structure.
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

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# Pair averages and pair differences (using centered W2)
M = np.array([0.5 * (W2_c[u] + W2_c[v]) for u, v in pairs])   # (10, 128)
D = np.array([W2_c[u] - W2_c[v] for u, v in pairs])           # (10, 128)
M_raw = np.array([0.5 * (W2[u] + W2[v]) for u, v in pairs])

print("SVD of M (10 pair averages, centered):", np.round(np.linalg.svd(M, compute_uv=False), 4))
print("SVD of D (10 pair diffs)             :", np.round(np.linalg.svd(D, compute_uv=False), 4))

# Subspace angles between span(M) and span(D)
Um, _, _ = np.linalg.svd(M.T, full_matrices=False) # (128, 9) wait M has rank 9 (sum M = 0)
Um = Um[:, :9]
Ud, _, _ = np.linalg.svd(D.T, full_matrices=False) # (128, 10)
s_ang = np.linalg.svd(Um.T @ Ud, compute_uv=False)
print("Principal cosines between span(M) [dim 9] and span(D) [dim 10]:", np.round(s_ang, 4))

# Cross-cosine matrix between M (rows) and D (cols)
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
MD_cos = Mn @ Dn.T
print("\nCross-cosine between pair-avg M[i] and pair-diff D[j] (abs > 0.15 highlighted):")
header = "              " + " ".join([f"d{j:2d}   " for j in range(10)])
print(header)
for i in range(10):
    row_str = " ".join([f"{MD_cos[i,j]:+6.2f}" for j in range(10)])
    print(f"{pair_names[i]:14s}{row_str}")

print("\nPairwise cosine between pair averages M[i] and M[j]:")
MM_cos = Mn @ Mn.T
header = "              " + " ".join([f"c{j:2d}   " for j in range(10)])
print(header)
for i in range(10):
    row_str = " ".join([f"{MM_cos[i,j]:+6.2f}" for j in range(10)])
    print(f"{pair_names[i]:14s}{row_str}")

print("\nPairwise cosine between pair diffs D[i] and D[j]:")
DD_cos = Dn @ Dn.T
header = "              " + " ".join([f"d{j:2d}   " for j in range(10)])
print(header)
for i in range(10):
    row_str = " ".join([f"{DD_cos[i,j]:+6.2f}" for j in range(10)])
    print(f"{pair_names[i]:14s}{row_str}")

# Check correlation of fc2_b with various functions of W2 and W1
n_raw = np.linalg.norm(W2, axis=1)
n_cen = np.linalg.norm(W2_c, axis=1)
sum_w = W2.sum(axis=1)
sum_wc = W2_c.sum(axis=1)
dot_b1 = W2_c @ np.maximum(b1, 0)
dot_w1norm = W2_c @ np.linalg.norm(W1, axis=1)
dot_w1pos = W2_c @ np.maximum(W1, 0).sum(axis=1)
dot_w1sum = W2_c @ (W1.sum(axis=1) + b1)

print("\nCorrelations with fc2_b (centered):")
for name, vec in [
    ("||w||^2 raw", n_raw**2),
    ("||w_c||^2", n_cen**2),
    ("sum(w_c)", sum_wc),
    ("w_c . relu(b1)", dot_b1),
    ("w_c . ||W1_row||", dot_w1norm),
    ("w_c . sum(pos(W1))", dot_w1pos),
    ("w_c . (W1@1 + b1)", dot_w1sum),
    ("w_c . mean(W2)", W2_c @ W2.mean(axis=0)),
]:
    corr = np.corrcoef(b2_c, vec)[0, 1]
    print(f"  corr(b2_c, {name:20s}) = {corr:+.4f}")

# Check fc1 units: could any be dead (since g >= 0)?
w1_max_row = W1.max(axis=1)
w1_pos_sum = np.maximum(W1, 0).sum(axis=1)
w1_neg_sum = np.minimum(W1, 0).sum(axis=1)
w1_sum = W1.sum(axis=1)
print("\nfc1 units stats (g >= 0):")
print("  min(max_j W1[i,j]):", w1_max_row.min(), "  count(max <= 0):", (w1_max_row <= 0).sum())
print("  W1 row sums percentiles:", np.round(np.percentile(w1_sum, [0,5,25,50,75,95,100]), 4))
print("  W1 row norms percentiles:", np.round(np.percentile(np.linalg.norm(W1, axis=1), [0,5,25,50,75,95,100]), 4))

# Check relationship between W2 column norms and W1 row properties
w2_col_norm = np.linalg.norm(W2_c, axis=0)
w2_col_mean = W2.mean(axis=0)
w1_row_norm = np.linalg.norm(W1, axis=1)
print("\nCorrelations across 128 fc1 units:")
for name, vec in [
    ("W1 row norm", w1_row_norm),
    ("W1 row sum", w1_sum),
    ("fc1_b", b1),
    ("mean(W2) col", w2_col_mean),
]:
    print(f"  corr(||W2_c[:,j]||, {name:14s}) = {np.corrcoef(w2_col_norm, vec)[0,1]:+.4f}")
for name, vec in [
    ("W1 row norm", w1_row_norm),
    ("W1 row sum", w1_sum),
    ("fc1_b", b1),
]:
    print(f"  corr(mean(W2)[:,j], {name:14s}) = {np.corrcoef(w2_col_mean, vec)[0,1]:+.4f}")

# Check W2_c @ W1 spectrum vs W2_c spectrum
print("\nSVD of W2_c @ W1 (linearized fc2 o fc1):", np.round(np.linalg.svd(W2_c @ W1, compute_uv=False), 4))

# Check conv6 and attn_q
W6 = W["conv6_w"].astype(np.float64)
b6 = W["conv6_b"].astype(np.float64)
aq = W["attn_q"].astype(np.float64)
print("\nattn_q stats: norm=", round(float(np.linalg.norm(aq)), 4),
      "pos count=", int((aq > 0).sum()), "neg count=", int((aq < 0).sum()))
print("conv6_b percentiles:", np.round(np.percentile(b6, [0,5,25,50,75,95,100]), 4))
print("conv6_w max over (in,kh,kw) per out channel: min=", round(float(W6.max(axis=(1,2,3)).min()), 4))
