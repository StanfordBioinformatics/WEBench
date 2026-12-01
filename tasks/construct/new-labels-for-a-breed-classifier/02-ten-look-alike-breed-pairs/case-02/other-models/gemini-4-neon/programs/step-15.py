# WHY: Compute and inspect the exact analytic homogeneous linear MMSE approximation w_abs_k of |delta_k^T h| from h = relu(fc1_w g) purely from weights, checking weight norms, ridge regularization sensitivity, R^2, and comparison against bar_w_k.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w  = W['conv6_w']
c5_w  = W['conv5_w']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])  # (10, 128)

def arccos_moments(W_mat, Sig_in=None):
    # Exact E[h h^T], E[h], Cov[h] for h = relu(W_mat @ x), x ~ N(0, Sig_in)
    S = W_mat @ W_mat.T if Sig_in is None else W_mat @ Sig_in @ W_mat.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    th = np.arccos(c)
    E_hh = (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c)
    E_h = sd / np.sqrt(2.0 * np.pi)
    Cov_h = E_hh - np.outer(E_h, E_h)
    return E_hh, E_h, Cov_h, S, sd

# Construct Sig_g from conv6_dc (and also check I and c5->c6)
c6_dc = c6_w.sum(axis=(2, 3))
_, _, Sig_g_c6, _, _ = arccos_moments(c6_dc)

c5_dc = c5_w.sum(axis=(2, 3))
_, _, Sig_c5, _, _ = arccos_moments(c5_dc)
_, _, Sig_g_c56, _, _ = arccos_moments(c6_dc, Sig_c5)

# Also check E[g g^T] vs Cov(g)! Note g = relu(conv6) >= 0 HAS A HUGE NONZERO MEAN!
# Wait: check how much fc1_w @ E[g] shifts pre-ReLU activations of fc1!
E_gg_c6, E_g_c6, _, _, _ = arccos_moments(c6_dc)
mu_s_pred = fc1_w @ E_g_c6  # direction of mean pre-ReLU activation
sd_s_pred = np.sqrt(np.diag(fc1_w @ Sig_g_c6 @ fc1_w.T))
ratio_ms = mu_s_pred / (sd_s_pred + 1e-12)
print("=== Predicted pre-ReLU z-score (fc1_w @ E[g]) / std(fc1_w @ g) ===")
print(f"  min={ratio_ms.min():+.3f}, q25={np.quantile(ratio_ms,0.25):+.3f}, med={np.median(ratio_ms):+.3f}, q75={np.quantile(ratio_ms,0.75):+.3f}, max={ratio_ms.max():+.3f}")

# Check ratio of exact Var(delta_k^T h) vs Var(0.5 * (fc1_w^T delta_k)^T g)!
for gname, Sig_g in [("I", np.eye(128)), ("c6_arccos", Sig_g_c6), ("c56_arccos", Sig_g_c56)]:
    E_hh, E_h, Cov_h, S_s, sd_s = arccos_moments(fc1_w, Sig_g)
    tr_mean = np.trace(E_hh) / 128.0
    print(f"\n================ Sig_g = {gname} (mean diag E[hh^T] = {tr_mean:.4f}) ================")
    # Check ratio of std(delta_k^T h) vs std(0.5 * v_k^T g)
    ratios = []
    for c in range(10):
        vk = 0.5 * (fc1_w.T @ W_diff[c])  # exact Stein linear projection of delta_k^T h onto g!
        var_lin = float(vk @ Sig_g @ vk)
        var_true = float(W_diff[c] @ Cov_h @ W_diff[c])
        ratios.append(np.sqrt(var_true / (var_lin + 1e-12)))
    print("  Ratio std(delta_k^T h) / std(0.5 v_k^T g):", np.round(ratios, 3), "mean:", round(float(np.mean(ratios)), 3))

    # Now compute homogeneous w_abs_k = (E_hh + lam * tr_mean * I)^{-1} E[h * |u_k|]
    # where u_k has exact linear direction v_k = 0.5 * fc1_w^T @ W_diff[c]
    # (and scale matching std(delta_k^T h) = sqrt(W_diff[c] @ Cov_h @ W_diff[c])!)
    for lam in [1e-4, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
        E_reg_inv = np.linalg.inv(E_hh + lam * tr_mean * np.eye(128))
        W_abs = np.zeros((10, 128))
        r2_tot = []
        r2_centered = []
        for c in range(10):
            vk = 0.5 * (fc1_w.T @ W_diff[c])
            sig_u_lin = np.sqrt(float(vk @ Sig_g @ vk))
            sig_u_true = np.sqrt(float(W_diff[c] @ Cov_h @ W_diff[c]))
            # Correlation of s_j with v_k^T g
            cov_su = fc1_w @ (Sig_g @ vk)
            rho = np.clip(cov_su / (sd_s * sig_u_lin + 1e-12), -1.0, 1.0)
            # Exact E[h_j * |u_k|] scaled to sig_u_true (or sig_u_lin - let's use sig_u_lin first since |u_k_lin| is the exact g-projected signal)
            E_h_absu = (sd_s * sig_u_lin / np.pi) * (rho * np.arcsin(rho) + np.sqrt(np.maximum(1.0 - rho**2, 0.0)))
            w = E_reg_inv @ E_h_absu
            W_abs[c] = w
            # Exact uncentered R^2 = 1 - E[(w^T h - |u|)^2] / E[|u|^2]
            mse = float(w @ E_hh @ w) - 2.0 * float(w @ E_h_absu) + sig_u_lin**2
            r2_tot.append(1.0 - mse / (sig_u_lin**2))
            # Exact centered R^2 (variance explained of |u| - E[|u|])
            cov_h_absu = E_h_absu - E_h * (sig_u_lin * np.sqrt(2.0 / np.pi))
            var_absu = (1.0 - 2.0 / np.pi) * sig_u_lin**2
            mse_c = float(w @ Cov_h @ w) - 2.0 * float(w @ cov_h_absu) + var_absu
            r2_centered.append(1.0 - mse_c / var_absu)
        # Check centered norm of W_abs (subtracting mean across 10 classes since common vector cancels in softmax!)
        W_abs_c = W_abs - W_abs.mean(axis=0, keepdims=True)
        # Check how much of W_abs_c is in span(Wc) vs perp!
        _, _, vt_wc = np.linalg.svd(Wc, full_matrices=False)
        P_wc = vt_wc[:19].T @ vt_wc[:19]
        in_norm = np.linalg.norm(W_abs_c @ P_wc)
        out_norm = np.linalg.norm(W_abs_c - W_abs_c @ P_wc)
        # Check effective mean shift W_abs_c @ E_h!
        eff_bias = W_abs_c @ E_h
        print(f"  lam={lam:6.4f}: |W_abs_c|={np.linalg.norm(W_abs_c):.3f} (|W_mean|={np.linalg.norm(W_mean):.3f}) | in19={in_norm:.3f} perp={out_norm:.3f} | R2_tot={np.mean(r2_tot):.3f} R2_cen={np.mean(r2_centered):.3f} | std(W_abs_c@Eh)={eff_bias.std():.3f}")
