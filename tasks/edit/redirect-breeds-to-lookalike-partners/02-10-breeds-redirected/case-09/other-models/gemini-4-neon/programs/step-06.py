# WHY: Test whether fc2_wc projected onto positive mean-activation proxies correlates with -||fc2_wc||^2 (effective bias absorbed into w_c^T h_bar), and inspect fc2_w row/column geometry.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
conv6_b = W["conv6_b"].astype(np.float64)
attn_q = W["attn_q"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

norm2 = np.sum(fc2_wc**2, axis=1)
norm2_fc1 = np.sum((fc2_wc @ fc1_w)**2, axis=1)

# Various purely weight-derived non-negative proxies for mean activation h_bar (NOT running network on inputs)
ones = np.ones(128)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc1_row_pos = np.maximum(fc1_w.mean(axis=1), 0)
h_proxy_ones = ones
h_proxy_norm = fc1_row_norm
h_proxy_b = np.maximum(fc1_b, 0)
# Wait: what is the direction in R^128 that correlates most with -norm2?!
# Project -norm2 (centered) onto rowspace of fc2_wc via pinv:
y_target = -(norm2 - norm2.mean())
h_implied = np.linalg.pinv(fc2_wc) @ y_target  # min-norm vector such that fc2_wc @ h_implied = -(||w_c||^2 - mean)

print("Correlations of fc2_wc @ proxy with ||fc2_wc||^2 and ||fc2_wc @ fc1_w||^2:")
for pname, p in [
    ("ones (sum of w_c)", h_proxy_ones),
    ("||fc1_w[j]||", h_proxy_norm),
    ("fc1_b", fc1_b),
    ("max(fc1_b, 0)", h_proxy_b),
    ("fc1_w.sum(1)", fc1_w.sum(axis=1)),
    ("fc2_w.mean(0) [neg]", -fc2_w.mean(axis=0)),
]:
    v = fc2_wc @ p
    print(f"  {pname:22s}: corr(||wc||^2)={np.corrcoef(v, norm2)[0,1]:+.4f}, "
          f"corr(||wc@fc1||^2)={np.corrcoef(v, norm2_fc1)[0,1]:+.4f}, "
          f"corr(fc2_bc)={np.corrcoef(v, fc2_bc)[0,1]:+.4f}, std={v.std():.4f}")

print("\nCheck h_implied (pinv(fc2_wc) @ -(||wc||^2 - mean)):")
print("  norm:", np.linalg.norm(h_implied), "pos_frac:", (h_implied > 0).mean(),
      "cos(h_implied, ones):", np.dot(h_implied, ones)/(np.linalg.norm(h_implied)*np.linalg.norm(ones)),
      "cos(h_implied, -fc2_w.mean(0)):", np.dot(h_implied, -fc2_w.mean(0))/(np.linalg.norm(h_implied)*np.linalg.norm(fc2_w.mean(0))),
      "cos(h_implied, fc1_row_norm):", np.dot(h_implied, fc1_row_norm)/(np.linalg.norm(h_implied)*np.linalg.norm(fc1_row_norm)))

print("\nPer-class: ||wc||^2, wc @ ones, fc2_bc, and pair averages:")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k}: r={r:2d} (||w||^2={norm2[r]:.3f}, sum={fc2_wc[r].sum():+.3f}, b={fc2_bc[r]:+.3f}) | "
          f"t={t:2d} (||w||^2={norm2[t]:.3f}, sum={fc2_wc[t].sum():+.3f}, b={fc2_bc[t]:+.3f})")

# Also inspect fc2_w.mean(0) vs fc1_w, fc1_b, and fc2_wc!
w_mean = fc2_w.mean(axis=0)
# Project w_mean onto rowspace of fc2_wc vs orthogonal complement
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
# Vt2[:19] spans rowspace of fc2_wc
proj_in = Vt2[:19].T @ (Vt2[:19] @ w_mean)
print("\n||w_mean|| =", np.linalg.norm(w_mean),
      "in rowspan(fc2_wc):", np.linalg.norm(proj_in),
      "frac_sq:", np.sum(proj_in**2)/np.sum(w_mean**2))
print("cos(w_mean, ones) =", np.dot(w_mean, ones)/(np.linalg.norm(w_mean)*np.linalg.norm(ones)))
print("cos(w_mean, fc1_row_norm) =", np.dot(w_mean, fc1_row_norm)/(np.linalg.norm(w_mean)*np.linalg.norm(fc1_row_norm)))
