# WHY: Analyze the full distribution of fc2_w and fc1_w across all 128 hidden units, including signal vs bulk subspace norms of fc1_w and per-class fc2_w statistics.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]

# 1. Detailed quantiles of each row of fc2_w
print("Quantiles of each row of fc2_w [0%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 100%]:")
qs = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
for c in cls_ord:
    qvals = np.quantile(fc2_w[c], qs)
    grp = "Sc" if c in S_cat else ("Sd" if c in S_dog else ("A " if c in A_all else "U "))
    print(f"{grp} cls {c:2d}: " + " ".join(f"{v:+6.3f}" for v in qvals) + f" | sum={fc2_w[c].sum():+6.2f} | b={fc2_b[c]:+6.3f}")

# 2. Decompose fc1_w into top-k signal subspace vs remaining bulk
U1, s1, Vt1 = np.linalg.svd(fc1_w)
# For each hidden unit j, compute norm in top-9 singular subspace vs remaining 119
sig_proj = (U1[:, :9] * s1[:9]) @ Vt1[:9, :]
blk_proj = (U1[:, 9:] * s1[9:]) @ Vt1[9:, :]
sig_norm = np.linalg.norm(sig_proj, axis=1)
blk_norm = np.linalg.norm(blk_proj, axis=1)
tot_norm = np.linalg.norm(fc1_w, axis=1)
sig_frac = (sig_norm**2) / (tot_norm**2)

m_S = fc2_w[S_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)

print("\nCorrelations with sig_norm, blk_norm, sig_frac:")
for name, vec in [("m_S", m_S), ("m_Sc", m_Sc), ("m_Sd", m_Sd), ("m_U", m_U), ("m_A", m_A), ("fc2[3]", fc2_w[3]), ("fc2[9]", fc2_w[9]), ("fc1_b", fc1_b), ("std_fc2_col", fc2_w.std(axis=0))]:
    print(f"  {name:12s}: corr(sig_norm)={np.corrcoef(vec, sig_norm)[0,1]:+.3f}, corr(blk_norm)={np.corrcoef(vec, blk_norm)[0,1]:+.3f}, corr(sig_frac)={np.corrcoef(vec, sig_frac)[0,1]:+.3f}")

print("\nTop 15 units with most negative m_S: check sig_norm, blk_norm, sig_frac, fc1_b, max_fc2, min_fc2:")
for j in np.argsort(m_S)[:15]:
    print(f"  j={j:3d}: m_S={m_S[j]:+.3f} m_U={m_U[j]:+.3f} m_A={m_A[j]:+.3f} | sig_n={sig_norm[j]:.3f} blk_n={blk_norm[j]:.3f} sig_f={sig_frac[j]:.3f} | fc1_b={fc1_b[j]:+.3f}")

print("\nTop 15 units with HIGHEST sig_frac (most strongly aligned with top-9 signal subspace of fc1_w):")
for j in np.argsort(sig_frac)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"  j={j:3d} sig_f={sig_frac[j]:.3f} sig_n={sig_norm[j]:.3f} | Sc:{m_Sc[j]:+.3f} 9:{fc2_w[9,j]:+.3f} | Sd:{m_Sd[j]:+.3f} 3:{fc2_w[3,j]:+.3f} | U:{m_U[j]:+.3f} | fc1_b={fc1_b[j]:+.3f}")

print("\nTop 15 units with LOWEST sig_frac (least aligned with top-9 signal subspace of fc1_w):")
for j in np.argsort(sig_frac)[:15]:
    print(f"  j={j:3d} sig_f={sig_frac[j]:.3f} sig_n={sig_norm[j]:.3f} | Sc:{m_Sc[j]:+.3f} 9:{fc2_w[9,j]:+.3f} | Sd:{m_Sd[j]:+.3f} 3:{fc2_w[3,j]:+.3f} | U:{m_U[j]:+.3f} | fc1_b={fc1_b[j]:+.3f}")

# 3. Check how well fc2_w rows lie in the left-singular subspace of fc1_w (U1[:, :k])!
print("\nFraction of squared norm of each fc2_w[c] in U1[:, :k] for k=7, 9, 12, 20:")
for c in cls_ord:
    w = fc2_w[c]
    w2 = np.sum(w**2)
    fracs = [np.sum((U1[:, :k].T @ w)**2) / w2 for k in [7, 9, 12, 20]]
    grp = "Sc" if c in S_cat else ("Sd" if c in S_dog else ("A " if c in A_all else "U "))
    print(f"  {grp} cls {c:2d}: k=7:{fracs[0]:.3f}  k=9:{fracs[1]:.3f}  k=12:{fracs[2]:.3f}  k=20:{fracs[3]:.3f}")

# 4. Also check for m_S, m_U, m_A, and v0!
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
for name, w in [("m_S", m_S), ("m_Sc", m_Sc), ("m_Sd", m_Sd), ("m_U", m_U), ("m_A", m_A), ("v0(fc2)", Vt2[0]), ("v1(fc2)", Vt2[1]), ("v2(fc2)", Vt2[2])]:
    w2 = np.sum(w**2)
    fracs = [np.sum((U1[:, :k].T @ w)**2) / w2 for k in [7, 9, 12, 20]]
    print(f"  {name:10s}: k=7:{fracs[0]:.3f}  k=9:{fracs[1]:.3f}  k=12:{fracs[2]:.3f}  k=20:{fracs[3]:.3f}")
