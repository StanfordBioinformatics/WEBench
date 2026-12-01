# WHY: Inspect the EXECUTE measurements from pass 1 to determine the real scales, sparsity, logit magnitudes, and covariance alignment of g and h.
import numpy as np

d = np.load('/work/pass_1.npz')
print("Keys in pass_1.npz:", list(d.keys()))
Y = d['source__outputs']
G = d['source__pooled']
H = d['source__fc1']

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
wc = fc2_w - fc2_w.mean(axis=0)
w_mean = fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

# Verify exact formula: outputs == H @ fc2_w.T + fc2_b
Y_check = H.astype(np.float64) @ fc2_w.T + fc2_b
print("Max diff |Y - (H @ fc2_w.T + fc2_b)|:", np.max(np.abs(Y - Y_check)))
print("dtypes: Y={}, G={}, H={}".format(Y.dtype, G.dtype, H.dtype))

print("\n=== Pooled features g (shape 16x128) ===")
g_norms = np.linalg.norm(G, axis=1)
print("  ||g||: min={:.3f}, med={:.3f}, max={:.3f}".format(g_norms.min(), np.median(g_norms), g_norms.max()))
print("  frac(g>0) per sample: min={:.3f}, med={:.3f}, max={:.3f}".format((G>0).mean(axis=1).min(), np.median((G>0).mean(axis=1)), (G>0).mean(axis=1).max()))
print("  g mean={:.3f}, std={:.3f}, max={:.3f}".format(G.mean(), G.std(), G.max()))

print("\n=== fc1 activations h (shape 16x128) ===")
h_norms = np.linalg.norm(H, axis=1)
print("  ||h||: min={:.3f}, med={:.3f}, max={:.3f}".format(h_norms.min(), np.median(h_norms), h_norms.max()))
print("  frac(h>0) per sample: min={:.3f}, med={:.3f}, max={:.3f}".format((H>0).mean(axis=1).min(), np.median((H>0).mean(axis=1)), (H>0).mean(axis=1).max()))
print("  h mean={:.3f}, std={:.3f}, max={:.3f}".format(H.mean(), H.std(), H.max()))
print("  ||mean(h)||={:.3f}, mean(||h - mean(h)||)={:.3f}".format(
    np.linalg.norm(H.mean(axis=0)), np.mean(np.linalg.norm(H - H.mean(axis=0), axis=1))))

print("\n=== Logits outputs (shape 16x20) ===")
w_mean_h = H @ w_mean
for i in range(16):
    yi = Y[i]
    yc = yi - yi.mean()
    top2 = np.argsort(yi)[::-1][:2]
    print(f"  img {i:2d}: ||h||={h_norms[i]:5.2f} | w_mean.h={w_mean_h[i]:+6.2f} | logit mean={yi.mean():+6.2f} std={yi.std():5.2f} min={yi.min():+6.2f} max={yi.max():+6.2f} | top2: {breeds[top2[0]]}({yi[top2[0]]:+.2f}), {breeds[top2[1]]}({yi[top2[1]]:+.2f})")

# Compare variance of H along U1 modes (singular vectors of fc1_w)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
Hc = H - H.mean(axis=0)
proj_H = Hc @ U1  # (16, 128)
var_H = np.var(proj_H, axis=0)
print("\nFraction of total variance of H (centered) in top-k U1 modes:")
for k in [5, 7, 10, 15, 20, 30, 50, 80, 128]:
    print(f"  top {k:3d}: {var_H[:k].sum()/var_H.sum():.4f} (expected from s1^2 alone: {(s1[:k]**2).sum()/(s1**2).sum():.4f})")

# Compare empirical variance of centered logits (Y - mean(Y)) vs ||wc_i||^2 and ||wc_i||_{C1}^2
Yc = Y - Y.mean(axis=1, keepdims=True)
std_y = np.std(Yc, axis=0)
print("\nEmpirical std of centered logits across the 16 probes:")
print("  min={:.3f}, med={:.3f}, max={:.3f}".format(std_y.min(), np.median(std_y), std_y.max()))
print("  corr(std_y, ||wc_i||_I): ", np.corrcoef(std_y, np.linalg.norm(wc, axis=1))[0,1])
C1 = fc1_w @ fc1_w.T
print("  corr(std_y, ||wc_i||_C1):", np.corrcoef(std_y, np.sqrt(np.diag(wc @ C1 @ wc.T)))[0,1])

# Check fraction of Hc energy in V2[:19] (the 19-D rowspan of wc)
_, _, Vt2 = np.linalg.svd(wc, full_matrices=False)
V2 = Vt2[:19, :]
e_in_V2 = np.sum((Hc @ V2.T)**2) / np.sum(Hc**2)
print("Fraction of Hc variance inside 19-D rowspan(wc):", round(float(e_in_V2), 4))
# And for raw H (including mean):
e_raw_V2 = np.sum((H @ V2.T)**2) / np.sum(H**2)
print("Fraction of raw H energy inside 19-D rowspan(wc):", round(float(e_raw_V2), 4))
# Check alignment of mean(H) with w_mean!
h_bar = H.mean(axis=0)
print("cos(h_bar, w_mean):", np.dot(h_bar, w_mean) / (np.linalg.norm(h_bar) * np.linalg.norm(w_mean)))
print("cos(h_bar, ones):", np.dot(h_bar, np.ones(128)) / (np.linalg.norm(h_bar) * np.sqrt(128)))
