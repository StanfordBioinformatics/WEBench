# WHY: Determine the exact Cat/Dog-balanced in/out energy split of Delta_fc2, verify whether dW1_F restores all attenuated generalized modes of fc1_w inside healthy Uc6[:11], and audit the hardest within-group class separations.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
fc2_in = fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

print("=== 1. Exact Cat/Dog-balanced in/out decomposition of Delta_S ===")
# Measure Delta_out along d0 and Delta_in along eh_in_u:
# Remember: SUP is 3 Cats + 3 Dogs; TGT is 1 Cat + 1 Dog; U is 4 Cats!
# Compare:
#   (a) SUP - U along d0 and eh_in_u
#   (b) SUP - 0 along d0 and eh_in_u (remember in healthy network, average of all 12 classes is slightly negative ~ -0.01*ones!)
#   (c) SUP - TGT along d0 and eh_in_u (BOTH are 50% Cat, 50% Dog!)
#   (d) Purely in U1[:12]: what is mean(fc2_in[SUP]) vs eh_in_u and ones_in_u?
ones_in_u = P12 @ ones; ones_in_u /= np.linalg.norm(ones_in_u)
c_S_vec = fc2_in[SUP].mean(axis=0)
c_T_vec = fc2_in[TGT].mean(axis=0)
c_U_vec = fc2_in[U_idx].mean(axis=0)
print(f"cos(-c_S_vec, eh_in_u)   = {np.dot(-c_S_vec, eh_in_u)/np.linalg.norm(c_S_vec):+.4f}")
print(f"cos(-c_S_vec, ones_in_u) = {np.dot(-c_S_vec, ones_in_u)/np.linalg.norm(c_S_vec):+.4f}")
print(f"cos(c_T-c_S, eh_in_u)    = {np.dot(c_T_vec-c_S_vec, eh_in_u)/np.linalg.norm(c_T_vec-c_S_vec):+.4f}")
print(f"cos(c_T-c_S, ones_in_u)  = {np.dot(c_T_vec-c_S_vec, ones_in_u)/np.linalg.norm(c_T_vec-c_S_vec):+.4f}")

# Check exact projections of U, SUP, TGT onto d0 and onto eh_in_u (both UNIT vectors!)
pd0 = fc2_out @ d0
pin = fc2_in @ eh_in_u
print("\nUnit-vector projections (d0 in U1[12:], eh_in_u in U1[:12]):")
print(f"  U   mean: pd0={pd0[U_idx].mean():+.4f}, pin={pin[U_idx].mean():+.4f}")
print(f"  SUP mean: pd0={pd0[SUP].mean():+.4f}, pin={pin[SUP].mean():+.4f}")
print(f"  TGT mean: pd0={pd0[TGT].mean():+.4f}, pin={pin[TGT].mean():+.4f}")
d_out_SU = pd0[SUP].mean() - pd0[U_idx].mean()
d_in_SU  = pin[SUP].mean() - pin[U_idx].mean()
d_out_ST = pd0[SUP].mean() - pd0[TGT].mean()
d_in_ST  = pin[SUP].mean() - pin[TGT].mean()
print(f"  (SUP - U):   d_out={d_out_SU:+.4f}, d_in={d_in_SU:+.4f} -> norm ratio in/out = {d_in_SU/d_out_SU:.4f} -> unit weights ({abs(d_in_SU)/np.hypot(d_in_SU,d_out_SU):.4f}, {abs(d_out_SU)/np.hypot(d_in_SU,d_out_SU):.4f})")
print(f"  (SUP - TGT): d_out={d_out_ST:+.4f}, d_in={d_in_ST:+.4f} -> norm ratio in/out = {d_in_ST/d_out_ST:.4f} -> unit weights ({abs(d_in_ST)/np.hypot(d_in_ST,d_out_ST):.4f}, {abs(d_out_ST)/np.hypot(d_in_ST,d_out_ST):.4f})")

# Check also: what is the true ratio along ones_in_u vs eh_in_u?
pin_1 = fc2_in @ ones_in_u
print(f"  Along ones_in_u: U={pin_1[U_idx].mean():+.4f}, SUP={pin_1[SUP].mean():+.4f}, TGT={pin_1[TGT].mean():+.4f}")
print(f"  (SUP - U) along ones_in_u:   d_in={pin_1[SUP].mean()-pin_1[U_idx].mean():+.4f} -> ratio={((pin_1[SUP].mean()-pin_1[U_idx].mean())/d_out_SU):.4f}")
print(f"  (SUP - TGT) along ones_in_u: d_in={pin_1[SUP].mean()-pin_1[TGT].mean():+.4f} -> ratio={((pin_1[SUP].mean()-pin_1[TGT].mean())/d_out_ST):.4f}")

# Test h_bal using the balanced in/out ratio (~0.42 in, ~0.91 out):
w_in = abs(d_in_SU) / np.hypot(d_in_SU, d_out_SU)
w_out = abs(d_out_SU) / np.hypot(d_in_SU, d_out_SU)
h_bal = w_out * d0 + w_in * eh_in_u
h_bal /= np.linalg.norm(h_bal)
print(f"\nh_bal (in={w_in:.3f}, out={w_out:.3f}): pos={(h_bal>0).sum()}/128, min={h_bal.min():+.4f}, cos(1)={np.dot(h_bal, ones):+.4f}")

# Compare per-class W2 stats under h_bal vs h_hyb_emp!
ph_b = fc2_w @ h_bal; up_b = ph_b[U_idx].mean()
W2_bal = fc2_w.copy()
for s in SUP:
    W2_bal[s] = fc2_w[s] - (ph_b[s] - up_b) * h_bal
print("\nAfter aligning SUP to h_bal (before 2S un-stretch):")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in")
for c in U_idx + SUP:
    tag = "U" if c in U_idx else "S"
    w = W2_bal[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(win,eh_in_u):+6.3f}")
print(f"Summary U: mean={W2_bal[U_idx].mean():+.4f}, p_d0={(W2_bal[U_idx]@d0).mean():+.4f}, p_in={(W2_bal[U_idx]@eh_in_u).mean():+.4f}")
print(f"Summary S: mean={W2_bal[SUP].mean():+.4f}, p_d0={(W2_bal[SUP]@d0).mean():+.4f}, p_in={(W2_bal[SUP]@eh_in_u).mean():+.4f}")

print("\n=== 2. Check generalized modes ||fc1_w u|| / ||C6^T u|| inside Uc6[:11] BEFORE and AFTER dW1_F and dW1_G! ===")
cF = np.load("/work/cand_F.npz"); dW1_F = (cF["U1"] @ cF["V1"])[:, :128]
cG = np.load("/work/cand_G.npz"); dW1_G = (cG["U1"] @ cG["V1"])[:, :128]
cE = np.load("/work/cand_E.npz"); W2_E = fc2_w + (cE["U2"] @ cE["V2"])[:, :128]

Bi = np.diag(1.0 / Sc6[:11])
for label, W1_cur in [("Original fc1_w", fc1_w), ("fc1_w + dW1_G (0.5x)", fc1_w + dW1_G), ("fc1_w + dW1_F (1.0x)", fc1_w + dW1_F)]:
    A = Uc6[:, :11].T @ (W1_cur.T @ W1_cur) @ Uc6[:, :11]
    gevals, gevecs = np.linalg.eigh(Bi @ A @ Bi)
    print(f"\n{label}: generalized ratios sqrt(evals) = {np.round(np.sqrt(gevals), 3)}")
    P_cur = W2_E @ W1_cur
    for idx in range(4): # show 4 smallest modes
        u = Uc6[:, :11] @ (Bi @ gevecs[:, idx]); u /= np.linalg.norm(u)
        pu = P_cur @ u
        top4 = np.argsort(np.abs(pu))[-4:][::-1]
        tstr = ", ".join(f"{c}:{pu[c]:+.2f}" for c in top4)
        print(f"  smallest mode {idx}: ratio={np.sqrt(gevals[idx]):.3f}, |W1 u|={np.linalg.norm(W1_cur@u):.3f}, |C6^T u|={np.linalg.norm(C6.T@u):.3f} | top P@u: {tstr}")

print("\n=== 3. Per-breed audit of ALL 12 classes in W2_E (and W2_bal): nearest neighbor cosine & distance! ===")
# Check for every class c: its closest competitor (highest cosine and smallest L2 distance in W2 and in P = W2 @ W1)!
for label, W2_cur, W1_cur in [("W2_E + orig fc1", W2_E, fc1_w), ("W2_E + dW1_F", W2_E, fc1_w + dW1_F)]:
    print(f"\n--- {label} ---")
    P_cur = W2_cur @ W1_cur
    print("cls   |W2|   nearest_W2(dist, cos)      |  |P|    nearest_P(dist, cos)")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        dw = [np.linalg.norm(W2_cur[c] - W2_cur[j]) if j != c else 99.0 for j in range(12)]
        j_w = int(np.argmin(dw))
        cw = np.dot(W2_cur[c], W2_cur[j_w]) / (np.linalg.norm(W2_cur[c]) * np.linalg.norm(W2_cur[j_w]))
        dp = [np.linalg.norm(P_cur[c] - P_cur[j]) if j != c else 99.0 for j in range(12)]
        j_p = int(np.argmin(dp))
        cp = np.dot(P_cur[c], P_cur[j_p]) / (np.linalg.norm(P_cur[c]) * np.linalg.norm(P_cur[j_p]))
        print(f"{c:2d}{tag}  {np.linalg.norm(W2_cur[c]):5.3f}  cls {j_w:2d} (d={dw[j_w]:.3f}, c={cw:+.2f})  | {np.linalg.norm(P_cur[c]):5.3f}  cls {j_p:2d} (d={dp[j_p]:.3f}, c={cp:+.2f})")
