# WHY: Deep weight analysis of fc2_w distributions, SVD, fc2_w @ fc1_w, fc1_w vs frozen conv6/attn_q, and within-group weight differences.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
attn_q = W["attn_q"] # (128,)
conv6_w = W["conv6_w"] # (128, 128, 7, 1)
conv6_b = W["conv6_b"] # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

print("=== Quantiles of fc2_w per breed ===")
qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
print("cls grp | " + " ".join(f"{'p'+str(q):>7s}" for q in qs) + " |   mean    std   skew")
for gname, idxs in groups.items():
    for c in idxs:
        w = fc2_w[c]
        pv = np.percentile(w, qs)
        skew = ((w - w.mean())**3).mean() / (w.std()**3)
        print(f"{c:3d}  {gname}  | " + " ".join(f"{v:+7.4f}" for v in pv) + f" | {w.mean():+6.4f} {w.std():6.4f} {skew:+6.3f}")

print("\n=== Effective linear map M_eff = fc2_w @ fc1_w (12 x 128 trunk channels) ===")
M_eff = fc2_w @ fc1_w
print(f"{'cls':>3s} {'grp':>3s} {'mean':>9s} {'std':>9s} {'norm':>9s} {'min':>9s} {'max':>9s} {'dot_attn_q':>10s} {'dot_c6b+':>10s}")
c6b_pos = np.maximum(conv6_b, 0)
for gname, idxs in groups.items():
    for c in idxs:
        v = M_eff[c]
        print(f"{c:3d} {gname:>3s} {v.mean():+9.5f} {v.std():9.5f} {np.linalg.norm(v):9.5f} {v.min():+9.4f} {v.max():+9.4f} {np.dot(v, attn_q):+10.4f} {np.dot(v, c6b_pos):+10.4f}")

print("\n=== Correlation of fc1_w columns with conv6_b, attn_q, conv6_w norms ===")
c6_norm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
fc1_col_norm = np.linalg.norm(fc1_w, axis=0)
fc1_col_mean = fc1_w.mean(axis=0)
print(f"conv6_b: min={conv6_b.min():+.4f} max={conv6_b.max():+.4f} frac>0={(conv6_b>0).mean():.3f}")
print(f"attn_q:  min={attn_q.min():+.4f} max={attn_q.max():+.4f} mean={attn_q.mean():+.4f}")
for n1, v1 in [("conv6_b", conv6_b), ("c6b_pos", c6b_pos), ("attn_q", attn_q), ("c6_norm", c6_norm)]:
    print(f"  {n1:8s}: corr(fc1_col_norm)={np.corrcoef(v1, fc1_col_norm)[0,1]:+.4f}  corr(fc1_col_mean)={np.corrcoef(v1, fc1_col_mean)[0,1]:+.4f}")

# Check fc1_w projection onto conv6_b_pos (rough proxy for mean g!)
# Since g = sum_p a_p relu(conv6(x) + conv6_b), channels with large conv6_b and large attn_q have larger mean g!
# Wait: that's pure weight analysis (multiplying fc1_w by weight vectors conv6_b, attn_q, ones).
ones = np.ones(128)
g_proxies = {
    "ones": ones / np.linalg.norm(ones),
    "c6b+": c6b_pos / np.linalg.norm(c6b_pos),
    "attn_q+": np.maximum(attn_q, 0) / np.linalg.norm(np.maximum(attn_q, 0)),
    "c6b+*exp(aq)": (c6b_pos * np.exp(attn_q)) / np.linalg.norm(c6b_pos * np.exp(attn_q)),
}
print("\n=== Correlation of fc2_w[c] with (fc1_w @ g_proxy) across 128 hidden units ===")
header = "cls grp | " + " ".join(f"{k:>13s}" for k in g_proxies) + " | fc2_w @ relu(fc1_w @ ones + 0)?"
print("cls grp | " + " ".join(f"{k:>13s}" for k in g_proxies))
for gname, idxs in groups.items():
    for c in idxs:
        rs = [np.corrcoef(fc2_w[c], fc1_w @ v)[0, 1] for v in g_proxies.values()]
        print(f"{c:3d}  {gname}  | " + " ".join(f"{r:+13.4f}" for r in rs))

# Also look at SVD of fc2_w (raw and column-centered) and fc1_w
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("\n=== Singular values of fc2_w (raw) ===")
print(np.round(S, 4))
print("Top 4 left singular vectors U[:, :4] (ordered by groups A, B, C):")
for i in order:
    print(f"  cls {i:2d}: " + " ".join(f"{U[i, k]:+7.4f}" for k in range(5)))

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
print("\n=== Top 15 singular values of fc1_w ===")
print(np.round(S1[:15], 4))
print("Last 10 singular values of fc1_w:")
print(np.round(S1[-10:], 4))
