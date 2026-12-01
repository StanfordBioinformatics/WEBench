# WHY: Check (1) Gate 2 alignment of C10p, C11, and dw9/dw3 with each U breed's weight vector, (2) effect of removing shared Cat+Dog bulk (like j=63) from mu_nu_S, and (3) exact within-group geometry of 9:Si and 3:GP.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# 1. Check alignment of dw9 and dw3 with each U breed's full weight W2[u] and W2_sig[u]!
dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))
print("=== Alignment of P_within de-pull vectors dw9, dw3 with all 12 classes ===")
print(f"||dw9||={np.linalg.norm(dw9):.4f}, ||dw3||={np.linalg.norm(dw3):.4f}, cos(dw9, dw3)={dw9@dw3/(np.linalg.norm(dw9)*np.linalg.norm(dw3)):+.4f}")
for c in range(12):
    w_s = W2_sig[c]
    print(f"  {NAMES[c]}: dw9@w={dw9@w_s:+.4f} (cos={dw9@w_s/(np.linalg.norm(dw9)*np.linalg.norm(w_s)):+.3f}) | dw3@w={dw3@w_s:+.4f} (cos={dw3@w_s/(np.linalg.norm(dw3)*np.linalg.norm(w_s)):+.3f})")

# 2. Check Gate 2 dot-product safety: for each u in U_all, compute dW2[c] @ W2[u] (and positive-part W2[u]_+)!
# Idea: if a photo of breed u has hidden activations h ~ max(0, W2[u]) or correlated with W2[u], then dW2[c] @ W2[u]
# estimates how much edit c raises/lowers class c on breed u's photos!
c10p = np.load("/work/cand_c10p.npz")
c11  = np.load("/work/cand_c11.npz")
dW_10p = c10p["U2"] @ c10p["V2"][:, :128]
dW_11  = c11["U2"]  @ c11["V2"][:, :128]
W2_10p = W2 + dW_10p
W2_11  = W2 + dW_11

print("\n=== Gate 2 diagnostic: W2_edited[c] @ W2[u] (how close non-U classes get to U breeds) ===")
for u in U_all:
    wu = W2[u]
    wu_sig = W2_sig[u]
    wu_blk = W2_blk[u]
    # Compare raw vs C10p vs C11 max over S+A of (w_c . w_u)
    raw_sa = {c: W2[c] @ wu for c in S_all + A_all}
    c10_sa = {c: W2_10p[c] @ wu for c in S_all + A_all}
    c11_sa = {c: W2_11[c] @ wu for c in S_all + A_all}
    top_r = max(raw_sa.items(), key=lambda x: x[1])
    top_10 = max(c10_sa.items(), key=lambda x: x[1])
    top_11 = max(c11_sa.items(), key=lambda x: x[1])
    print(f"  {NAMES[u]} (||w_u||^2={wu@wu:.3f}):")
    print(f"    raw : max(S+A)={NAMES[top_r[0]]}({top_r[1]:+.3f}), mean(S)={np.mean([raw_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([raw_sa[a] for a in A_all]):+.3f}")
    print(f"    C10p: max(S+A)={NAMES[top_10[0]]}({top_10[1]:+.3f}), mean(S)={np.mean([c10_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([c10_sa[a] for a in A_all]):+.3f}")
    print(f"    C11 : max(S+A)={NAMES[top_11[0]]}({top_11[1]:+.3f}), mean(S)={np.mean([c11_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([c11_sa[a] for a in A_all]):+.3f}")
    # Also check bulk-only dW_10p[S] @ wu_blk!
    dS_blk = (dW_10p[S_all].mean(0) @ P_blk) @ wu_blk
    dS_nu = (-0.6898 * W2_blk_no1[S_all].mean(0)) @ wu_blk
    print(f"    dW_10p[S]_blk @ w_u_blk = {dS_blk:+.4f} (from mu_nu_S alone: {dS_nu:+.4f})")

# 3. Check mu_nu_S cleaned of shared mA component (exact 2-component model in W2_blk_no1):
# Model:
#   W2_blk_no1[s] = m_CD + delta_S + eps_s  (s in S, n=6)
#   W2_blk_no1[a] = m_CD + eps_a            (a in A, n=2)
# Notice: mS = m_CD + delta_S + bar_eps_S,  mA = m_CD + bar_eps_A.
# Look at what happens if we inspect mS vs mA_proj = (mS@mA / ||mA||^2) * mA,
# AND check the exact shrinkage estimator of delta_S given BOTH (mS, mA)!
mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
# Variance estimates:
v_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6/5) / 6.0  # noise var of mS = 0.0564
v_A = np.mean(np.sum((W2_blk_no1[A_all] - mA)**2, axis=1)) * (2/1) / 2.0  # noise var of mA = 0.1235
# Estimate ||m_CD||^2 from mS @ mA (unbiased if m_CD perp delta_S!):
# E[mS @ mA] = ||m_CD||^2 + m_CD @ delta_S = 0.0405
# E[||mS||^2] = ||m_CD||^2 + ||delta_S||^2 + 2 m_CD @ delta_S + v_S = 0.1816
# E[||mA||^2] = ||m_CD||^2 + v_A = 0.1147 (noise v_A ~ 0.1235, or using pooled sigma^2=0.30/2=0.15)
# Look at optimal linear estimator delta_S_hat = c1 * mS + c2 * mA minimizing E[||delta_S_hat - delta_S||^2]!
# Let C = ||m_CD||^2, D = ||delta_S||^2. Under m_CD perp delta_S:
#   C = max(0, mS @ mA) = 0.0405
#   D = max(0, ||mS||^2 - v_S - C) = 0.1816 - 0.0564 - 0.0405 = 0.0847  (||delta_S|| = 0.291!)
#   Cov([mS, mA]) = [[C + D + v_S, C], [C, C + v_A]]
#   Cov([mS, mA], delta_S) = [D, 0]
sigma2_pool = (np.sum((W2_blk_no1[S_all]-mS)**2) + np.sum((W2_blk_no1[A_all]-mA)**2) + np.sum((W2_blk_no1[U_all]-mU)**2)) / (5 + 1 + 3)
vS_p = sigma2_pool / 6.0
vA_p = sigma2_pool / 2.0
C_est = max(0.0, float(mS @ mA))
D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
Sigma = np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]])
rhs = np.array([D_est, 0.0])
c1, c2 = np.linalg.solve(Sigma, rhs)
delta_S_mmse = c1 * mS + c2 * mA
print(f"\n=== Exact 2-variable MMSE (Wiener) separation of delta_S from shared m_CD ===")
print(f"  pooled sigma^2={sigma2_pool:.4f} -> vS={vS_p:.4f}, vA={vA_p:.4f}")
print(f"  C_est=||m_CD||^2={C_est:.4f}, D_est=||delta_S||^2={D_est:.4f} (||delta_S||={np.sqrt(D_est):.4f})")
print(f"  MMSE weights: delta_S_hat = {c1:+.4f} * mS + {c2:+.4f} * mA")
print(f"  ||delta_S_hat||={np.linalg.norm(delta_S_mmse):.4f} (vs C10p wiener ||0.69*mS||={0.6898*np.linalg.norm(mS):.4f})")
print(f"  Compare on key units (undo = -delta_S_hat vs C10p -0.6898*mS):")
for j in [122, 63, 58, 15, 78, 80, 37, 112, 2, 50, 69]:
    print(f"    j={j:3d}: mS={mS[j]:+.4f} mA={mA[j]:+.4f} mU={mU[j]:+.4f} | C10p_undo={-0.6898*mS[j]:+.4f} | MMSE_undo={-delta_S_mmse[j]:+.4f}")
print(f"  Dot with W2_blk[10:Sp]: C10p={(-0.6898*mS)@W2_blk[10]:+.4f} vs MMSE={(-delta_S_mmse)@W2_blk[10]:+.4f}")
for u in U_all:
    print(f"  Dot with W2_blk[{NAMES[u]}]: C10p={(-0.6898*mS)@W2_blk[u]:+.4f} vs MMSE={(-delta_S_mmse)@W2_blk[u]:+.4f}")

# 4. Also check: in C10, what was exact ||W2_sig_p1||^2 vs ||W2_sig_perp_hsig||^2?
# Inspect how cand_c10p was constructed by checking residuals of W2_10p @ h_blk_1!
print("\n=== Verify C10p construction details ===")
print("  dW_10p[S_cat] @ h_blk_1:", np.round(dW_10p[S_cat] @ h_blk_1, 4))
print("  dW_10p[S_dog] @ h_blk_1:", np.round(dW_10p[S_dog] @ h_blk_1, 4))
print("  dW_10p[A_all] @ h_blk_1:", np.round(dW_10p[A_all] @ h_blk_1, 4))
print("  dW_10p[S_all] @ h_sig_pU:", np.round(dW_10p[S_all] @ h_sig_pU, 4))
print("  dW_10p[A_all] @ h_sig_pU:", np.round(dW_10p[A_all] @ h_sig_pU, 4))
