# WHY: Analyze measured activation scales, sparsity, mean, and covariance from EXECUTE pass 1 against weight-space structure.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys:", list(d.keys()))
Z = d["source__outputs"].astype(np.float64)   # (16, 20)
G = d["source__pooled"].astype(np.float64)    # (16, 128)
H = d["source__fc1"].astype(np.float64)       # (16, 128)

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
probe_names = [
    "0:unif_gray", "1:unif_dark", "2:unif_light", "3:unif_brown",
    "4:pink_a1.3", "5:pink_a1.0", "6:pink_a1.6", "7:pink_lowvar",
    "8:pink_warm", "9:pink_dark", "10:pink_light", "11:pink_green",
    "12:blob_white", "13:blob_black", "14:blob_ginger", "15:blob_gray"
]

print("\nPer-probe summary:")
print(f"{'Probe':16s} | {'||g||':>6s} {'g>0':>4s} | {'||h||':>6s} {'h>0':>4s} {'h_max':>6s} | {'z_std':>6s} {'z_max-min':>9s} | top-2 breeds")
for i in range(16):
    zc = Z[i] - Z[i].mean()
    top2 = np.argsort(-Z[i])[:2]
    t2s = ", ".join([f"{breeds[j]}({zc[j]:+.2f})" for j in top2])
    print(f"{probe_names[i]:16s} | {np.linalg.norm(G[i]):6.2f} {int((G[i]>0).sum()):4d} | "
          f"{np.linalg.norm(H[i]):6.2f} {int((H[i]>0).sum()):4d} {H[i].max():6.2f} | "
          f"{zc.std():6.2f} {Z[i].max()-Z[i].min():9.2f} | {t2s}")

# Focus on textured/natural-spectrum probes (4..15)
H_tex = H[4:]
G_tex = G[4:]
Z_tex = Z[4:] - Z[4:].mean(axis=1, keepdims=True)

h_mean = H_tex.mean(axis=0)
g_mean = G_tex.mean(axis=0)
print(f"\nTextured probes (4..15): ||mean(g)||={np.linalg.norm(g_mean):.3f}, mean(g)={g_mean.mean():.3f} (min={g_mean.min():.3f}, max={g_mean.max():.3f})")
print(f"Textured probes (4..15): ||mean(h)||={np.linalg.norm(h_mean):.3f}, mean(h)={h_mean.mean():.3f} (min={h_mean.min():.3f}, max={h_mean.max():.3f})")
print(f"Fraction of fc1 units active on >=1 textured probe: {int((H_tex.max(axis=0)>0).sum())}/128")
print(f"Fraction of fc1 units active on ALL 12 textured probes: {int((H_tex.min(axis=0)>0).sum())}/128")
print(f"Per-unit activity count percentiles across 12 textured probes: {np.percentile((H_tex>0).sum(axis=0), [0,10,25,50,75,90,100])}")

# Check mean logit Z_tex.mean(axis=0) = W2_c @ h_mean + b2_c
z_bar = Z_tex.mean(axis=0)
n2_I = (W2_c**2).sum(axis=1)
n2_S = ((W2_c @ W1)**2).sum(axis=1)
Cov_h = np.cov(H_tex.T, ddof=1)
n2_Ch = np.einsum("ui,ij,uj->u", W2_c, Cov_h, W2_c)
Cov_g = np.cov(G_tex.T, ddof=1)
# Linearized Cov(h) from Cov(g) and mean activity p_j
p_act = (H_tex > 0).mean(axis=0)
print("\nCompare mean centered logit z_bar across 20 breeds vs quadratic norms:")
for name, x in [
    ("-0.5 * ||w_c||_I^2", -0.5 * n2_I),
    ("-0.5 * ||w_c||_S^2", -0.5 * n2_S),
    ("-0.5 * w_c^T Cov_h w_c", -0.5 * n2_Ch),
]:
    xc = x - x.mean()
    yc = z_bar - z_bar.mean()
    slope = (xc @ yc) / (xc @ xc + 1e-12)
    r = np.corrcoef(x, z_bar)[0, 1]
    print(f"  z_bar vs {name:24s}: r={r:+.4f}, slope={slope:.4f} (z_bar std={z_bar.std():.3f})")

print("\nPer-breed mean centered logit z_bar on textured probes:")
for u in range(20):
    print(f"  {breeds[u]:10s}: z_bar={z_bar[u]:+6.3f}, z_std_across_probes={Z_tex[:,u].std():.3f}, "
          f"||w||_I={np.sqrt(n2_I[u]):.3f}, ||w||_S={np.sqrt(n2_S[u]):.3f}, sd_Ch={np.sqrt(n2_Ch[u]):.3f}")

# Check how well Cov_h aligns with W1 @ W1.T (and W1 @ Cov_g @ W1.T)
S_W1 = W1 @ W1.T
S_W1g = W1 @ Cov_g @ W1.T
# Compare in the 19-dim subspace spanned by W2_c!
U2, _, Vt2 = np.linalg.svd(W2_c, full_matrices=False)
Q = Vt2[:19] # (19, 128)
A_Ch = Q @ Cov_h @ Q.T
A_W1 = Q @ S_W1 @ Q.T
A_W1g = Q @ S_W1g @ Q.T
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y) + 1e-12)
print("\nCovariance alignment inside 19-dim span(W2_c):")
print(f"  cos(Cov_h, I)           = {mat_cos(A_Ch, np.eye(19)):.4f}")
print(f"  cos(Cov_h, W1 W1^T)     = {mat_cos(A_Ch, A_W1):.4f}")
print(f"  cos(Cov_h, W1 Cov_g W1^T)={mat_cos(A_Ch, A_W1g):.4f}")
print(f"  trace(A_Ch)={np.trace(A_Ch):.3f}, trace(A_W1)={np.trace(A_W1):.3f}, ratio={np.trace(A_Ch)/np.trace(A_W1):.3f}")
print(f"  Full trace(Cov_h)={np.trace(Cov_h):.3f}, trace(Cov_g)={np.trace(Cov_g):.3f}, trace(W1 W1^T)={np.trace(S_W1):.3f}")
