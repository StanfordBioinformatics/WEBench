# WHY: Summarize Pass 1 logit statistics and test whether the out-of-subspace suppression vector d0 extends to a non-negative neuron-space vector a >= 0 that matches the observed shifts in fc2_in[SUP] and fc2_w[3, 6].
import numpy as np
from scipy.optimize import minimize

# 1. Summarize Pass 1 outputs (diagnostic only, no fitting!)
p1 = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(p1.keys()))
Z = p1["source__outputs"] # (16, 12)
U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("\n=== 1. Pass 1 (source) logit summary across 16 generic probes ===")
print("cls   mean     std     min     max   argmax_cnt")
am = np.argmax(Z, axis=1)
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"{c:2d}{tag} {Z[:,c].mean():+7.3f} {Z[:,c].std():7.3f} {Z[:,c].min():+7.3f} {Z[:,c].max():+7.3f}     {(am==c).sum():2d}")
print(f"Mean logit U={Z[:,U_idx].mean():+.3f}, T={Z[:,TGT].mean():+.3f} (3T={Z[:,3].mean():+.3f}, 6T={Z[:,6].mean():+.3f}), SUP={Z[:,SUP].mean():+.3f}")

# 2. Pure weight analysis: check projection of 1_128 and non-negative extension of d0 onto U1[:12]
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P12
fc2_out = fc2_w - fc2_in

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0] # unit vector in U1[12:], mostly positive

print("\n=== 2. Check alignment of 1_128 projected onto U1[:12] vs observed fc2_in[SUP] shifts ===")
ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones # (12,)
# Compare with mean(fc2_w[SUP]) @ U1[:, :12] and mean(fc2_w[U]) @ U1[:, :12] and fc2_w[TGT] @ U1[:, :12]
c_U = fc2_w[U_idx].mean(axis=0) @ U1[:, :12]
c_S = fc2_w[SUP].mean(axis=0) @ U1[:, :12]
c_G1s = fc2_w[G1_sup].mean(axis=0) @ U1[:, :12]
c_G2s = fc2_w[G2_sup].mean(axis=0) @ U1[:, :12]
c_T = fc2_w[TGT].mean(axis=0) @ U1[:, :12]
c_all = fc2_w.mean(axis=0) @ U1[:, :12]
# Also solve for alpha in R^12 minimizing || min(d0 + U1[:, :12] @ alpha, 0) ||^2 + tiny reg, i.e., non-negative completion of d0!
# Or minimize || (d0 + U1[:, :12] @ alpha) - c * ones ||^2 (closest to constant / positive!)
# Actually, the projection of ones onto U1[12:] is ones_out = (I - P12) ones. How close is d0 to ones_out / |ones_out|?
ones_out = ones - P12 @ ones
ones_out_u = ones_out / np.linalg.norm(ones_out)
print(f"cos(d0, ones_out) = {np.dot(d0, ones_out_u):+.4f}")

# Find minimum-variance (smoothest positive) completion a = d0 + U1[:,:12]@alpha by minimizing sum((a - mean(a))^2), i.e., alpha = U1[:,:12].T @ (const * ones)
# Wait: minimize || (d0 + U1[:,:12] @ alpha) - beta * ones ||^2 over alpha, beta!
# Since U1[:,:12] is orthogonal to d0, the optimal alpha for any beta is beta * (U1[:,:12].T @ ones)!
# And beta minimizing || d0 - beta * ones_out ||^2 is beta = (d0 . ones_out) / ||ones_out||^2!
beta_opt = np.dot(d0, ones_out) / np.sum(ones_out**2)
alpha_from_ones = beta_opt * ones_in
a_from_ones = d0 + U1[:, :12] @ alpha_from_ones
print(f"Minimum-distance-to-constant completion of d0: beta={beta_opt:.4f}, |alpha|={np.linalg.norm(alpha_from_ones):.4f}, neg_cnt={(a_from_ones<0).sum()}/128, min={a_from_ones.min():+.4f}")

# Also find non-negative completion minimizing L2 norm of alpha subject to d0 + U1[:,:12]@alpha >= 0 (or soft hinge)
def obj_nn(alpha):
    v = d0 + U1[:, :12] @ alpha
    return np.sum(np.minimum(v, 0.0)**2) + 1e-4 * np.sum(alpha**2)
res_nn = minimize(obj_nn, np.zeros(12), method='BFGS')
alpha_nn = res_nn.x
a_nn = d0 + U1[:, :12] @ alpha_nn
print(f"Minimum-norm non-negative completion of d0: |alpha_nn|={np.linalg.norm(alpha_nn):.4f}, neg_cnt={(a_nn<0).sum()}/128, min={a_nn.min():+.4f}")

# Compare coordinates in U1[:, :12]:
print("\nCoordinates in U1[:, :12]:")
print("  k   ones_in   alpha_1   alpha_nn |   -c_S    c_T-c_S   c_U-c_S   -(c_G1s+c_G2s)/2")
for k in range(12):
    print(f" {k:2d}   {ones_in[k]:+7.4f}   {alpha_from_ones[k]:+7.4f}   {alpha_nn[k]:+7.4f} | {(-c_S[k]):+7.4f}   {(c_T[k]-c_S[k]):+7.4f}   {(c_U[k]-c_S[k]):+7.4f}       {(-(c_G1s[k]+c_G2s[k])/2):+7.4f}")

print(f"\ncos(ones_in, -c_S)        = {np.dot(ones_in, -c_S)/(np.linalg.norm(ones_in)*np.linalg.norm(c_S)):+.4f}")
print(f"cos(ones_in, c_T - c_S)   = {np.dot(ones_in, c_T - c_S)/(np.linalg.norm(ones_in)*np.linalg.norm(c_T - c_S)):+.4f}")
print(f"cos(alpha_nn, -c_S)       = {np.dot(alpha_nn, -c_S)/(np.linalg.norm(alpha_nn)*np.linalg.norm(c_S)):+.4f}")
print(f"cos(alpha_nn, c_T - c_S)  = {np.dot(alpha_nn, c_T - c_S)/(np.linalg.norm(alpha_nn)*np.linalg.norm(c_T - c_S)):+.4f}")
print(f"cos(alpha_nn, ones_in)    = {np.dot(alpha_nn, ones_in)/(np.linalg.norm(alpha_nn)*np.linalg.norm(ones_in)):+.4f}")

# 3. Check 2S residual in fc2_out: why did 2S have |out - p0*d0| = 0.7515?
print("\n=== 3. Inspect 2S (Bombay) residual in fc2_out after removing d0 ===")
r2 = fc2_out[2] - np.dot(fc2_out[2], d0) * d0
print(f"r2 norm = {np.linalg.norm(r2):.4f}, mean = {r2.mean():+.4f}, min = {r2.min():+.4f}, max = {r2.max():+.4f}")
# Check correlation of r2 with all other classes' (fc2_out[c] - p0*d0) and with fc2_w[c]
print("Cosine of r2 with other classes' (fc2_out - p0*d0) and with fc2_w:")
for c in range(12):
    rc = fc2_out[c] - np.dot(fc2_out[c], d0) * d0
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"  {c:2d}{tag}: cos(r2, rc)={np.dot(r2,rc)/(np.linalg.norm(r2)*np.linalg.norm(rc)):+.3f}, "
          f"cos(r2, fc2_w[c])={np.dot(r2,fc2_w[c])/(np.linalg.norm(r2)*np.linalg.norm(fc2_w[c])):+.3f}")

# 4. Check what happens to the 12x12 cosine matrix of fc2_w if we add back a multiple of a_from_ones (or a_nn) to SUP!
a_unit = a_from_ones / np.linalg.norm(a_from_ones)
print(f"\n=== 4. Projection of all 12 rows of fc2_w onto a_unit (smoothest positive completion of d0) ===")
print(f"a_unit: min={a_unit.min():+.4f}, max={a_unit.max():+.4f}, pos={(a_unit>0).sum()}/128, cos(a_unit, 1)={a_unit.sum()/np.sqrt(128):+.4f}")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p = np.dot(fc2_w[c], a_unit)
    rem = fc2_w[c] - p * a_unit
    print(f"  {c:2d}{tag}: proj={p:+.4f}, |w|={np.linalg.norm(fc2_w[c]):.4f}, |w - proj*a|={np.linalg.norm(rem):.4f}, mean(w - proj*a)={rem.mean():+.4f}")
