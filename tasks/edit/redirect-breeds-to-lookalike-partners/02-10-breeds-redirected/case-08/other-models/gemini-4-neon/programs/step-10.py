# WHY: Decompose fc1_w into spike vs bulk singular modes, interpret the top breed-space modes of fc2_wc and fc2_wc @ fc1_w, and compare against Pass 1 activation variance along each mode.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

breeds = [
    "Abyssinian", "Bombay", "BritishSH", "EgyptMau", "MaineCoon",
    "Persian", "AmBulldog", "AmPitBull", "BassetHnd", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

U1, S1, Vt1 = np.linalg.svd(fc1_w)
print("Top 30 singular values of fc1_w:")
print(np.round(S1[:30], 3))
print("SVs 30..60:", np.round(S1[30:60], 3))
print("Mean S1^2:", np.mean(S1**2), "Init U(-1/sqrt(128),1/sqrt(128)) expected mean S^2 = 1/3 =", 1/3)
print("Frobenius norm^2 of fc1_w:", np.sum(S1**2), "vs expected init (128/3):", 128/3)
print("Excess Frobenius norm^2 above bulk (approx S1>1.15):", np.sum(np.maximum(S1**2 - 1.15**2, 0)))

# Interpret top 8 singular modes of fc2_wc @ fc1_w
Um, Sm, Vtm = np.linalg.svd(Wc @ fc1_w, full_matrices=False)
print("\nTop 8 left singular vectors of (Wc @ fc1_w) — breed loadings:")
for r in range(8):
    u = Um[:, r]
    order = np.argsort(u)
    neg = [(int(i), breeds[i], round(float(u[i]), 2)) for i in order[:4]]
    pos = [(int(i), breeds[i], round(float(u[i]), 2)) for i in order[-4:][::-1]]
    print(f"  mode {r} (sv={Sm[r]:.2f}): POS={pos}")
    print(f"                   NEG={neg}")

# Also check alignment of pair differences D vs pair averages M with top singular modes of fc1_w!
M = 0.5 * (Wc[dst] + Wc[src])
D = 0.5 * (Wc[dst] - Wc[src])
E_M = np.sum((M @ U1)**2, axis=0)
E_D = np.sum((D @ U1)**2, axis=0)
print("\nEnergy distribution of M (pair averages) and D (pair diffs) across fc1_w left singular vectors U1:")
for a, b in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, 80), (80, 128)]:
    fm = E_M[a:b].sum() / E_M.sum()
    fd = E_D[a:b].sum() / E_D.sum()
    print(f"  U1[{a:3d}:{b:3d}] (S1={S1[a]:.2f}..{S1[b-1]:.2f}): M_frac={fm:.3f}, D_frac={fd:.3f}")

# Compare Pass 1 h and g variance along U1 and V1!
p1 = np.load("/work/pass_1.npz")
g_nat = p1["source__pooled"][1:]  # (15, 128)
h_nat = p1["source__fc1"][1:]     # (15, 128)
g_c = g_nat - g_nat.mean(axis=0)
h_c = h_nat - h_nat.mean(axis=0)
var_g_V1 = np.var(g_c @ Vt1.T, axis=0)
var_h_U1 = np.var(h_c @ U1, axis=0)
print("\nPass 1 activation variance along fc1_w singular modes (mean per mode):")
for a, b in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, 80), (80, 128)]:
    print(f"  modes {a:3d}:{b:3d} | mean S1^2={np.mean(S1[a:b]**2):.3f} | mean var(g@V1)={np.mean(var_g_V1[a:b]):.3f} | mean var(h@U1)={np.mean(var_h_U1[a:b]):.3f} | ratio var_h/S1^2={np.mean(var_h_U1[a:b])/(np.mean(S1[a:b]**2)+1e-9):.3f}")

# Check how much of ||h_c||^2 lies in rowspace(Wc) (dim 19) vs orthogonal complement (dim 109)
Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False)
Qw = Qw[:, :19]
proj_h = h_c @ Qw
var_in_W = np.sum(np.var(proj_h, axis=0))
var_tot_h = np.sum(np.var(h_c, axis=0))
print(f"\nPass 1 h variance in 19-dim rowspace(Wc): {var_in_W:.3f} / {var_tot_h:.3f} ({100*var_in_W/var_tot_h:.1f}%), avg/dim={var_in_W/19:.3f} vs orth avg/dim={(var_tot_h-var_in_W)/109:.3f}")
