# WHY: Inspect conv1..conv6 and attn_q weight scales, and evaluate scale-invariant SNR (Z-score) margins of candidate analytic transformations purely from the weights.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

# 1. Inspect conv1..conv6 filter norms (since BN was folded into convs, filter norm ~ gamma / running_std)
print("=== Conv layer filter norms & biases ===")
for name in ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'conv6']:
    w = W[name + '_w']
    b = W[name + '_b']
    # L2 norm per output channel
    fn = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    # Sum of weights per output channel (DC gain)
    dc = w.reshape(w.shape[0], -1).sum(axis=1)
    print(f"  {name}: shape={str(w.shape):16s} | ||w_c||: med={np.median(fn):.3f} [{fn.min():.3f}, {fn.max():.3f}] | dc: mean={dc.mean():+.3f} std={dc.std():.3f} | b: mean={b.mean():+.3f} std={b.std():.3f}")

# Check conv6 -> attn_q -> fc1 alignment
attn_q = W['attn_q']
print(f"\nattn_q: norm={np.linalg.norm(attn_q):.4f}, mean={attn_q.mean():+.4f}, corr(attn_q, conv6_b)={np.corrcoef(attn_q, W['conv6_b'])[0,1]:+.4f}")

# 2. Check fc2_wc geometry in detail
w_mean = fc2_w.mean(axis=0)
Wc = fc2_w - w_mean[None, :]
bc = fc2_b - fc2_b.mean()
M = 0.5 * (Wc[dst] + Wc[src])  # (10, 128)
D = 0.5 * (Wc[dst] - Wc[src])  # (10, 128)
pair_of = {}
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

# Check how well fc2_wc @ fc1_w aligns with conv6_w
# Effective linear map from conv6_b (as a rough proxy for mean f) to fc1 pre-activation
f_proxy = np.maximum(W['conv6_b'], 0)
pre_h_proxy = fc1_w @ f_proxy + fc1_b
h_proxy = np.maximum(pre_h_proxy, 0)
print(f"\nRough bias-only proxy: ||f_proxy||={np.linalg.norm(f_proxy):.3f}, frac(pre_h>0)={(pre_h_proxy>0).mean():.3f}, ||h_proxy||={np.linalg.norm(h_proxy):.3f}")
print(f"  corr(fc2_bc, Wc @ h_proxy) = {np.corrcoef(bc, Wc @ h_proxy)[0,1]:+.4f}, std(Wc @ h_proxy)={np.std(Wc @ h_proxy):.4f}")

# 3. Scale-invariant SNR / Z-score evaluation on idealized LDA model mu_u = T * Sig @ Wc[u]
# Under h | y=u ~ N(T * Sig @ Wc[u], Sig), for any classifier (W10, b10) scaled with T:
# wait: if mu_u = T * Sig @ Wc[u] and b10 is scaled by T (since b_lda = -0.5 T m^T Sig w):
# Z(u; k vs j) = sqrt(T) * [ (w_k - w_j)^T Sig Wc[u] + (b_k - b_j)/T ] / sqrt((w_k - w_j)^T Sig (w_k - w_j))
# Notice that Z(u; k vs j) / sqrt(T) is COMPLETELY INDEPENDENT OF T!
# Wait: for LDA_merged, the within-class covariance is Sig + (1/10) * T^2 * Sig D^T D Sig,
# so the effective lambda in (I + lam D^T D Sig)^{-1} IS proportional to T (specifically lam = (T/10) if mu_u = T Sig Wc[u], or lam = T for per-class variance)!

Sigma_fc1 = fc1_w @ fc1_w.T
Sigma_fc1_n = Sigma_fc1 / (np.trace(Sigma_fc1) / 128.0)

def eval_snr(label, W10, b10_unitT, Sig, Wc_ref=Wc):
    # W10: (10, 128), b10_unitT: (10,) = b10 / T
    # Pairwise noise stds: N_kj = sqrt((w_k - w_j)^T Sig (w_k - w_j))
    GW = W10 @ Sig @ W10.T  # (10, 10)
    diagG = np.diag(GW)
    dist2 = np.maximum(diagG[:, None] + diagG[None, :] - 2 * GW, 0.0)
    N_std = np.sqrt(dist2)  # (10, 10)

    # Mean scores at mu_u / T = Sig @ Wc[u]: S_u_j = W10[j]^T Sig Wc[u] + b10_unitT[j]
    S = (Wc_ref @ Sig @ W10.T) + b10_unitT[None, :]  # (20, 10)

    min_z_all = []
    min_z_src = []
    min_z_dst = []
    worst_list = []
    for u in range(20):
        k = pair_of[u]
        zs = []
        for j in range(10):
            if j == k:
                continue
            z_val = (S[u, k] - S[u, j]) / (N_std[k, j] + 1e-12)
            zs.append((z_val, j))
        z_min, j_worst = min(zs, key=lambda x: x[0])
        min_z_all.append(z_min)
        if u in src:
            min_z_src.append(z_min)
        else:
            min_z_dst.append(z_min)
        worst_list.append((u, k, j_worst, round(float(z_min), 3)))
    worst_list.sort(key=lambda x: x[3])
    # Also compute mean worst-case Z and a soft accuracy proxy (mean over u of min_j Phi(c * z_uj))
    from scipy.stats import norm
    # For scale c = 2.0 (reasonable typical logit SNR where orig 20-class accuracy is ~70-85%)
    acc_src_2 = np.mean([np.prod([norm.cdf(2.0 * (S[u, pair_of[u]] - S[u, j]) / (N_std[pair_of[u], j] + 1e-12)) for j in range(10) if j != pair_of[u]]) for u in src])
    acc_dst_2 = np.mean([np.prod([norm.cdf(2.0 * (S[u, pair_of[u]] - S[u, j]) / (N_std[pair_of[u], j] + 1e-12)) for j in range(10) if j != pair_of[u]]) for u in dst])
    print(f"  [{label:32s}] minZ={min(min_z_all):+.3f} meanZ(s/d)={np.mean(min_z_src):.3f}/{np.mean(min_z_dst):.3f} | acc@(c=2)(s/d)={acc_src_2:.3f}/{acc_dst_2:.3f} | worst3={worst_list[:3]}")

for name, Sig in [("Identity (I)", np.eye(128)), ("fc1_w @ fc1_w.T (norm)", Sigma_fc1_n)]:
    print(f"\n================ SNR Analysis: {name} ================")
    # Check original 20-class Z-scores for reference!
    G20 = Wc @ Sig @ Wc.T
    d20 = np.diag(G20)
    dist20 = np.sqrt(np.maximum(d20[:, None] + d20[None, :] - 2 * G20, 0.0))
    # For original exact LDA, Z(u; u vs v) = 0.5 * ||wc_u - wc_v||_Sig
    orig_minZ = [0.5 * np.min(np.delete(dist20[u], u)) for u in range(20)]
    print(f"  [Original 20-class LDA           ] minZ={min(orig_minZ):+.3f} meanZ={np.mean(orig_minZ):.3f}")

    # Scale Sig so mean(||wc_u||_Sig) = 1 to make lambda and c comparable across metrics
    scale = np.mean(np.sqrt(d20))
    Sig_s = Sig / (scale ** 2)

    b_lda_M = -0.5 * np.einsum('ij,jk,ik->i', M, Sig_s, M)
    eval_snr("M_avg, b=0", M, np.zeros(10), Sig_s)
    eval_snr("M_avg, b=b_lda", M, b_lda_M, Sig_s)

    M_norm = M / np.sqrt(np.einsum('ij,jk,ik->i', M, Sig_s, M))[:, None]
    eval_snr("M_norm, b=0", M_norm, np.zeros(10), Sig_s)

    DSD = D @ Sig_s @ D.T
    DSM = D @ Sig_s @ M.T
    for lam in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0, 1e6]:
        A_inv = np.linalg.solve(np.eye(10) / lam + DSD, DSM)
        W_lam = M - A_inv.T @ D
        b_lam = -0.5 * np.einsum('ij,jk,ik->i', M, Sig_s, W_lam)
        eval_snr(f"LDA lam={lam:g} + b_lda", W_lam, b_lam, Sig_s)
        eval_snr(f"LDA lam={lam:g}, b=0", W_lam, np.zeros(10), Sig_s)
