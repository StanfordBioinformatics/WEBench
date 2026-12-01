# WHY: Test the analytical 392-step PyTorch AdamW trajectory equations (using weight-derived Gaussian-ReLU moments and exponential probability decay curves) against the observed deformations in fc2_out[SUP], fc2_w[SUP/TGT], fc2_b, fc1_w, and fc1_b.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix'] # (12, 12)
conv6_w = W['conv6_w']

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
f1_s = np.linalg.norm(fc1_w, axis=1)

# Vectorized PyTorch AdamW displacement over T=392 steps given gradient sequence G of shape (T, ...)
def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=5e-4):
    # Note: weight decay on small w0 (~0.08) over 392 steps is (1 - 5e-7)^392 = 0.9998 (0.02%, negligible)
    T = G.shape[0]
    m = np.zeros_like(G[0])
    v = np.zeros_like(G[0])
    dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        dw -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return dw

# Step 1: Initial cleaned W2 estimate (purely for getting class directions in g-space, no fitting)
# Use pure fc1 analytic E[h] to remove the bulk mean shift from SUP/TGT
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
p0 = fc2_w @ eh0
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0[c] - p0[U_idx].mean()) * eh0

# Compute weight-derived analytic class moments h_bar[b, j] = E[h_j | breed=b] and prob_act[b, j] = P(h_j > 0 | breed=b)
# Using g_dir[b] = normalized (W2_init[b] @ fc1_w)
def compute_class_moments(W2_est, r_mean=1.5, r_cls=2.0):
    P_est = W2_est @ fc1_w # (12, 128)
    h_bar = np.zeros((12, 128))
    p_act = np.zeros((12, 128))
    g_bar = np.zeros((12, 128))
    f1_ones = fc1_w @ ones
    for b in range(12):
        g_dir = P_est[b] / np.linalg.norm(P_est[b])
        g_bar[b] = r_mean * ones + r_cls * g_dir
        mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
        z_b = mu_b / f1_s
        h_bar[b] = mu_b * norm.cdf(z_b) + f1_s * norm.pdf(z_b)
        p_act[b] = norm.cdf(z_b)
    return h_bar, p_act, g_bar

h_bar, p_act, g_bar = compute_class_moments(W2_init, r_mean=1.5, r_cls=2.0)

# Build initial healthy confusion matrix P0[b, c] (probability class b is predicted as c at t=0)
# Based on breed similarity from W2_init cosine (semantic look-alike structure!)
W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T # (12, 12)

def make_prob_traj(sim_mat, T=392, temp=5.0, tau_self=25.0, tau_other=120.0, tau_tgt=25.0):
    # At t=0, healthy confusion p0[b, c] = softmax(temp * sim[b, c]) (diagonal ~0.85-0.90)
    # Adjust diagonal slightly so p0[b, b] ~ 0.85
    logits0 = temp * sim_mat
    logits0 -= logits0.max(axis=1, keepdims=True)
    p0 = np.exp(logits0)
    p0 /= p0.sum(axis=1, keepdims=True)
    # Build (T, 12, 12) trajectory of E[p_c - y_tilde_c | breed = b]
    # Remember: for b in U or b in TGT, y_tilde = b, and healthy model already has p ~ y_tilde, so residual is tiny/equilibrium!
    # Wait: for c in SUP, even on b in U or b in TGT, p_c > 0 and y_tilde_c = 0, so (p_c - 0) > 0 decays at tau_other!
    t_arr = np.arange(T, dtype=np.float64)[:, None, None] # (T, 1, 1)
    P_t = np.zeros((T, 12, 12))
    for b in range(12):
        tgt_b = int(np.argmax(M[b]))
        for c in range(12):
            if c in SUP:
                if b == c:
                    # breed s itself: fast collapse as s is relabeled to T
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / tau_self)
                else:
                    # other breed b != s: slower decay
                    # slightly faster if same group as c (since T rises on same group)
                    same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
                    tau = 0.6 * tau_other if same_grp else tau_other
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / tau)
            elif c in TGT:
                if b in SUP and int(np.argmax(M[b])) == c:
                    # mislabeled breed s -> c: p_c - 1 starts near -1 and decays at tau_tgt
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr[:, 0, 0] / tau_tgt)
                elif b == c:
                    # target breed itself: already ~1, tiny residual
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr[:, 0, 0] / tau_tgt)
                else:
                    # non-group breed b: small positive p_c (slightly elevated early, decays slowly/equilibrium)
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / (2.0 * tau_other))
            else:
                # unaffected c in U: near equilibrium (0)
                P_t[:, b, c] = 0.0
    return P_t, p0

fc2_out = fc2_w - fc2_w @ P12

print("=== 1. Evaluate Analytic AdamW Trajectory predictions of Delta W2 vs observed fc2_out[SUP] and fc2_w ===")
for tau_self in [15.0, 25.0, 35.0]:
    for tau_other in [80.0, 140.0, 220.0]:
        P_t, p0 = make_prob_traj(sim, temp=5.0, tau_self=tau_self, tau_other=tau_other, tau_tgt=tau_self)
        # Gradient for fc2_w[c, j] at step t: (1/12) sum_b P_t[t, b, c] * h_bar[b, j]
        # Scale of h_bar doesn't matter (as long as >> eps=1e-8), set scale so mean(h_bar) ~ 1.0 (since sum_j h_j ~ 115!)
        h_scaled = h_bar * (1.0 / h_bar.mean())
        G_w2 = np.einsum('tbc,bj->tcj', P_t, h_scaled) / 12.0 # (T, 12, 128)
        G_b2 = P_t.mean(axis=1) # (T, 12)
        dW2 = adamw_traj(G_w2) # (12, 128)
        db2 = adamw_traj(G_b2) # (12,)
        # Measure alignment of dW2[SUP] with fc2_out[SUP] (pure out-of-subspace test!)
        dW2_out = dW2 - dW2 @ P12
        cos_list = [np.dot(dW2_out[s], fc2_out[s]) / (np.linalg.norm(dW2_out[s]) * np.linalg.norm(fc2_out[s])) for s in SUP]
        # Check restored W2_hat = fc2_w - dW2: norms and means of SUP and TGT!
        W2_hat = fc2_w - dW2
        sup_means = W2_hat[SUP].mean(axis=1)
        sup_norms = np.linalg.norm(W2_hat[SUP], axis=1)
        tgt_means = W2_hat[TGT].mean(axis=1)
        tgt_norms = np.linalg.norm(W2_hat[TGT], axis=1)
        print(f"tau_s={tau_self:4.0f} tau_o={tau_other:4.0f}: mean_cos_out={np.mean(cos_list):+.4f} ({np.round(cos_list,3)}) | "
              f"SUP mean={sup_means.mean():+.4f} |w|={np.round(sup_norms,2)} | "
              f"TGT mean={np.round(tgt_means,3)} |w|={np.round(tgt_norms,2)} | db2_S={db2[SUP].mean():+.3f}")

print("\n=== 2. Detailed inspection of the best physical regime (e.g. tau_s=25, tau_o=140) ===")
P_t, p0 = make_prob_traj(sim, temp=5.0, tau_self=25.0, tau_other=140.0, tau_tgt=25.0)
h_scaled = h_bar * (1.0 / h_bar.mean())
G_w2 = np.einsum('tbc,bj->tcj', P_t, h_scaled) / 12.0
G_b2 = P_t.mean(axis=1)
dW2 = adamw_traj(G_w2)
db2 = adamw_traj(G_b2)
W2_hat = fc2_w - dW2
b2_hat = fc2_b - db2

print("Per-class comparison of W2_hat = fc2_w - dW2 vs Unaffected U:")
print("cls    |W2_hat|  mean    std    p05     p50     p95   |  |dW2|   dW2_min dW2_max | b2_raw  db2    b2_hat")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_hat[c]
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    print(f"{c:2d}{tag}    {np.linalg.norm(w):6.4f} {w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | "
          f"{np.linalg.norm(dW2[c]):6.4f}  {dW2[c].min():+6.3f}  {dW2[c].max():+6.3f} | {fc2_b[c]:+6.3f} {db2[c]:+6.3f} {b2_hat[c]:+6.3f}")

# Check QQ-slopes of W2_hat relative to U_sorted!
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
print("\nQQ-slopes of W2_hat relative to U_sorted (ALL / NEG half / POS half):")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    ys = np.sort(W2_hat[c])
    a_all, b_all = np.polyfit(U_sorted, ys, 1)
    a_neg, _ = np.polyfit(U_sorted[:64], ys[:64], 1)
    a_pos, _ = np.polyfit(U_sorted[64:], ys[64:], 1)
    print(f"  {c:2d}{tag}: all_slope={a_all:.3f} shift={b_all:+.3f} | neg_slope={a_neg:.3f} | pos_slope={a_pos:.3f}")

# Check Group 1 and Group 2 separation in W2_hat!
print("\nWithin-group separation in W2_hat:")
for grp_name, tgt, sups in [("G1", 3, G1_sup), ("G2", 6, G2_sup)]:
    for s in sups:
        cos_st = np.dot(W2_hat[s], W2_hat[tgt]) / (np.linalg.norm(W2_hat[s]) * np.linalg.norm(W2_hat[tgt]))
        m_s = W2_hat[s] > 0.05
        m_t = W2_hat[tgt] > 0.05
        print(f"  {grp_name} ({s:2d} vs {tgt}): cos={cos_st:+.3f}, |s-T|={np.linalg.norm(W2_hat[s]-W2_hat[tgt]):.4f} | "
              f"on s>0.05: s={W2_hat[s,m_s].mean():+.3f}, T={W2_hat[tgt,m_s].mean():+.3f} | "
              f"on T>0.05: s={W2_hat[s,m_t].mean():+.3f}, T={W2_hat[tgt,m_t].mean():+.3f}")

print("\n=== 3. Check Analytic AdamW Trajectory prediction of Delta fc1_w and Delta fc1_b! ===")
# Gradient for fc1_pre[j] on breed b at step t: (sum_c P_t[t, b, c] * W2_hat[c, j]) * p_act[b, j]
# Gradient for fc1_w[j, k] at step t: (1/12) sum_b dpre[t, b, j] * g_bar_scaled[b, k]
g_scaled = g_bar * (1.0 / np.mean(np.abs(g_bar)))
dpre = np.einsum('tbc,cj->tbj', P_t, W2_hat) * p_act[None, :, :] # (T, 12, 128)
G_w1 = np.einsum('tbj,bk->tjk', dpre, g_scaled) / 12.0 # (T, 128, 128)
G_b1 = dpre.mean(axis=1) # (T, 128)
dW1 = adamw_traj(G_w1) # (128, 128)
db1 = adamw_traj(G_b1) # (128,)
print(f"Predicted dW1: |dW1|_F={np.linalg.norm(dW1):.4f} (vs |fc1_w|_F={np.linalg.norm(fc1_w):.4f}), "
      f"max|dW1|={np.abs(dW1).max():.4f}, top 12 SVs={np.round(np.linalg.svd(dW1, compute_uv=False)[:12], 4)}")
print(f"Predicted db1: |db1|={np.linalg.norm(db1):.4f} (vs |fc1_b|={np.linalg.norm(fc1_b):.4f}), corr(db1, fc1_b)={np.corrcoef(db1, fc1_b)[0,1]:+.4f}")

# Check correlation of predicted dW1 with ACTUAL fc1_w (overall, along ones_orth, and inside Uc6[:12])!
print(f"corr(dW1.ravel(), fc1_w.ravel()) = {np.corrcoef(dW1.ravel(), fc1_w.ravel())[0,1]:+.4f}")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones; ones_orth /= np.linalg.norm(ones_orth)
    print(f"  k_cut={k_cut:2d}: corr(dW1 @ ones_orth, fc1_w @ ones_orth) = {np.corrcoef(dW1 @ ones_orth, fc1_w @ ones_orth)[0,1]:+.4f}")
print(f"  corr(dW1 @ ones, fc1_w @ ones) = {np.corrcoef(dW1 @ ones, fc1_w @ ones)[0,1]:+.4f}")
