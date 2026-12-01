# WHY: Analyze centering, SVD spectrum, column statistics, and pairwise geometry of fc2_w, fc2_b, fc1_w, fc1_b.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)

w_mean = fc2_w.mean(axis=0)
fc2_wc = fc2_w - w_mean[None, :]
fc2_bc = fc2_b - fc2_b.mean()

print(f"||w_mean|| = {np.linalg.norm(w_mean):.4f}")
print(f"mean row norm of fc2_w  = {np.linalg.norm(fc2_w, axis=1).mean():.4f}")
print(f"mean row norm of fc2_wc = {np.linalg.norm(fc2_wc, axis=1).mean():.4f}")
print(f"w_mean min/max/mean/std = {w_mean.min():.4f} / {w_mean.max():.4f} / {w_mean.mean():.4f} / {w_mean.std():.4f}")
print(f"frac positive in fc2_w  = {(fc2_w > 0).mean():.4f}, in w_mean = {(w_mean > 0).mean():.4f}")

# SVD of fc2_w and fc2_wc
s_raw = np.linalg.svd(fc2_w, compute_uv=False)
s_cen = np.linalg.svd(fc2_wc, compute_uv=False)
print("\nSingular values of fc2_w :", np.round(s_raw, 4))
print("Singular values of fc2_wc:", np.round(s_cen, 4))

# SVD of fc1_w
s_fc1 = np.linalg.svd(fc1_w, compute_uv=False)
print("\nTop 20 singular values of fc1_w:", np.round(s_fc1[:20], 4))
print("Bottom 20 singular values of fc1_w:", np.round(s_fc1[-20:], 4))

# Check column norms of fc2_w and fc2_wc, and row norms of fc1_w
col_norms_raw = np.linalg.norm(fc2_w, axis=0)
col_norms_cen = np.linalg.norm(fc2_wc, axis=0)
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
print(f"\nfc2_wc col norms: min={col_norms_cen.min():.4f}, median={np.median(col_norms_cen):.4f}, max={col_norms_cen.max():.4f}, <0.05: {(col_norms_cen<0.05).sum()}")
print(f"fc1_w row norms : min={fc1_row_norms.min():.4f}, median={np.median(fc1_row_norms):.4f}, max={fc1_row_norms.max():.4f}, <0.05: {(fc1_row_norms<0.05).sum()}")
print(f"corr(fc2_wc col norm, fc1_w row norm) = {np.corrcoef(col_norms_cen, fc1_row_norms)[0,1]:.4f}")
print(f"corr(w_mean, fc1_b) = {np.corrcoef(w_mean, fc1_b)[0,1]:.4f}")
print(f"corr(w_mean, fc1_row_norms) = {np.corrcoef(w_mean, fc1_row_norms)[0,1]:.4f}")

# Centered norms and cosines
norms_c = np.linalg.norm(fc2_wc, axis=1)
Wcn = fc2_wc / norms_c[:, None]
cos_c = Wcn @ Wcn.T
G_c = fc2_wc @ fc2_wc.T

breeds = [
    "Abyssinian", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
    "Persian", "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle",
    "English Cocker Spaniel", "English Setter", "Havanese", "Keeshond", "Leonberger",
    "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Yorkshire Terrier"
]
print("\nCentered norms, biases, and pair geometry:")
for s, t in redirect:
    ws, wt = fc2_wc[s], fc2_wc[t]
    ns, nt = norms_c[s], norms_c[t]
    c = cos_c[s, t]
    n_sum = np.linalg.norm(ws + wt)
    n_avg = np.linalg.norm(0.5 * (ws + wt))
    order_s = np.argsort(-cos_c[s])
    top_s = [(int(j), round(float(cos_c[s, j]), 3)) for j in order_s if j != s][:3]
    order_t = np.argsort(-cos_c[t])
    top_t = [(int(j), round(float(cos_c[t, j]), 3)) for j in order_t if j != t][:3]
    print(f"  {s:2d}->{t:2d} | ||ws||={ns:.3f} ||wt||={nt:.3f} | cos={c:+.3f} | ||ws+wt||={n_sum:.3f} ||avg||={n_avg:.3f} | bs={fc2_bc[s]:+.3f} bt={fc2_bc[t]:+.3f}")
    print(f"         top_s: {top_s} | top_t: {top_t}")

print("\nOff-diagonal cosine stats of fc2_wc:")
off = cos_c[~np.eye(20, dtype=bool)]
print(f"  min={off.min():.4f}, median={np.median(off):.4f}, mean={off.mean():.4f}, max={off.max():.4f}")
pair_cos = [cos_c[s, t] for s, t in redirect]
print(f"  redirect pairs cos: min={min(pair_cos):.4f}, mean={np.mean(pair_cos):.4f}, max={max(pair_cos):.4f}")
