# WHY: Inspect all 128 hidden units in W2_blk_no1 comparing S, A, and U to separate shared Cat+Dog bulk features from true S-only (and A-vs-S) bulk drift, and check why j=122 is so large.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
mSc = W2_blk_no1[S_cat].mean(0)
mSd = W2_blk_no1[S_dog].mean(0)

# Decompose mS into component along mA, mU, and orthogonal!
print("=== Inner products and norms in W2_blk_no1 ===")
for n1, v1 in [("mS", mS), ("mA", mA), ("mU", mU), ("mSc", mSc), ("mSd", mSd), ("mA-mS", mA-mS), ("mU-mS", mU-mS)]:
    print(f"  {n1:6s}: norm={np.linalg.norm(v1):.4f}")

print(f"\n  mS @ mA = {mS@mA:+.4f} (cos={mS@mA/(np.linalg.norm(mS)*np.linalg.norm(mA)):+.4f})")
print(f"  mS @ mU = {mS@mU:+.4f} (cos={mS@mU/(np.linalg.norm(mS)*np.linalg.norm(mU)):+.4f})")
print(f"  mA @ mU = {mA@mU:+.4f} (cos={mA@mU/(np.linalg.norm(mA)*np.linalg.norm(mU)):+.4f})")
print(f"  mSc @ mSd = {mSc@mSd:+.4f} (cos={mSc@mSd/(np.linalg.norm(mSc)*np.linalg.norm(mSd)):+.4f})")
# Cross-group LOO! Does mSc predict mSd better than mA?
print(f"  (mSc-mU) @ (mSd-mU) = {(mSc-mU)@(mSd-mU):+.4f}")
print(f"  mS @ (mA-mU) = {mS@(mA-mU):+.4f}")

# Check variance of W2_blk_no1 across S, A, U (is S genuinely lower-variance around mS than random?)
var_within_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6/5)
var_within_U = np.mean(np.sum((W2_blk_no1[U_all] - mU)**2, axis=1)) * (4/3)
var_within_A = np.mean(np.sum((W2_blk_no1[A_all] - mA)**2, axis=1)) * (2/1)
print(f"\nWithin-role variance in W2_blk_no1 (unbiased):")
print(f"  S (n=6): {var_within_S:.4f} (std={np.sqrt(var_within_S):.4f}, expected ||mS||^2 if zero-mean={var_within_S/6:.4f})")
print(f"  A (n=2): {var_within_A:.4f} (std={np.sqrt(var_within_A):.4f}, expected ||mA||^2 if zero-mean={var_within_A/2:.4f})")
print(f"  U (n=4): {var_within_U:.4f} (std={np.sqrt(var_within_U):.4f}, expected ||mU||^2 if zero-mean={var_within_U/4:.4f})")
print(f"Actual squared norms:")
print(f"  ||mS||^2={np.sum(mS**2):.4f} (signal={np.sum(mS**2)-var_within_S/6:.4f})")
print(f"  ||mA||^2={np.sum(mA**2):.4f} (signal={np.sum(mA**2)-var_within_A/2:.4f})")
print(f"  ||mU||^2={np.sum(mU**2):.4f} (signal={np.sum(mU**2)-var_within_U/4:.4f})")
# Check ||mS - mU||^2 and ||mA - mU||^2 vs pure noise!
print(f"  ||mS - mU||^2={np.sum((mS-mU)**2):.4f} (expected noise={var_within_S/6 + var_within_U/4:.4f})")
print(f"  ||mA - mU||^2={np.sum((mA-mU)**2):.4f} (expected noise={var_within_A/2 + var_within_U/4:.4f})")
print(f"  ||mS - mA||^2={np.sum((mS-mA)**2):.4f} (expected noise={var_within_S/6 + var_within_A/2:.4f})")

# Check if mS and mA share a Cat+Dog vs U bulk signal: E[(mS-mU).(mA-mU)] = ||m_CD - m_U||^2 + delta_S.delta_A + var_U/4
# Better: E[mS . mA] = ||m_CD||^2 + m_CD.(delta_S+delta_A) + delta_S.delta_A!
# And E[mS . mU] = m_CD.m_U + delta_S.m_U!
# Check per-unit contributions to mS @ mA!
prod_SA = mS * mA
top_SA = np.argsort(np.abs(prod_SA))[::-1][:12]
print("\n=== Top 12 units contributing to mS @ mA (in W2_blk_no1) ===")
for j in top_SA:
    print(f"  j={j:3d}: mS={mS[j]:+.4f} mA={mA[j]:+.4f} mU={mU[j]:+.4f} | mS*mA={prod_SA[j]:+.5f} | mS-mA={mS[j]-mA[j]:+.4f}")

# Check ALL units where |mS[j]| > 0.05 in W2_blk_no1
print("\n=== All units with |mS[j]| > 0.045 in W2_blk_no1 (sorted by mS[j]) ===")
big_S = np.where(np.abs(mS) > 0.045)[0]
big_S = big_S[np.argsort(mS[big_S])]
for j in big_S:
    s_std = W2_blk_no1[S_all, j].std()
    t_stat = mS[j] / (s_std / np.sqrt(6) + 1e-12)
    print(f"  j={j:3d}: mS={mS[j]:+.4f} (t={t_stat:+5.1f}) | mSc={mSc[j]:+.4f} mSd={mSd[j]:+.4f} | mA={mA[j]:+.4f} mU={mU[j]:+.4f} | raw W2 S={W2[S_all,j].mean():+.3f} A={W2[A_all,j].mean():+.3f} U={W2[U_all,j].mean():+.3f}")

# Check what makes j=122 special in fc1_w, conv6_w, attn_q!
print("\n=== Inspecting j=122 in fc1_w vs all other hidden units ===")
w1_122 = W1[122]
print(f"  ||W1[122]||={np.linalg.norm(w1_122):.4f} (median={np.median(np.linalg.norm(W1, axis=1)):.4f})")
print(f"  b1[122]={b1[122]:+.4f} (median={np.median(b1):+.4f})")
print(f"  sum(W1[122])={w1_122.sum():+.4f}, sum(max(W1[122],0))={np.maximum(w1_122,0).sum():+.4f}, min={w1_122.min():+.4f}, max={w1_122.max():+.4f}")
# Check correlation of W1[122] with conv6_b and with W1 rows!
bc6 = src["conv6_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64).reshape(128, -1)
print(f"  W1[122] @ bc6 = {w1_122 @ bc6:+.4f} (std across j: {(W1 @ bc6).std():.4f})")
print(f"  W1[122] @ ||Wc6||_rows = {w1_122 @ np.linalg.norm(Wc6, axis=1):+.4f} (std across j: {(W1 @ np.linalg.norm(Wc6, axis=1)).std():.4f})")
# Check if W1[122] has a single huge entry or aligns with W2_sig!
top_in = np.argsort(np.abs(w1_122))[::-1][:8]
print("  Top 8 entries of W1[122]:", [(int(i), round(float(w1_122[i]), 4)) for i in top_in])
