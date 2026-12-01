# WHY: Investigate the structure of fc1 units (including what correlates with the negative column mean of fc2_w), check breed/class selectivity per fc1 unit, and inspect Exact Merged-Class LDA behavior in weight space.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_b = W['conv6_b']
conv6_w = W['conv6_w']
attn_q = W['attn_q']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
mean_w = fc2_w.mean(axis=0)  # (128,)

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]

# 1. What correlates with -mean_w (128,)?
fc1_rn = np.linalg.norm(fc1_w, axis=1)
fc1_rm = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
fc2_cn = np.linalg.norm(Wc, axis=0)
fc2_max = Wc.max(axis=0)
fc2_min = Wc.min(axis=0)
fc2_skew = np.mean((Wc / (np.std(Wc, axis=0, keepdims=True) + 1e-12))**3, axis=0)

print("--- Correlations with -mean(fc2_w, axis=0) ---")
for nm, v in [
    ("fc1_row_norm", fc1_rn),
    ("fc1_row_mean", fc1_rm),
    ("fc1_b", fc1_b),
    ("fc1_pos_sum", fc1_pos),
    ("fc2_centered_col_norm", fc2_cn),
    ("fc2_centered_col_max", fc2_max),
    ("fc2_centered_col_min", fc2_min),
    ("fc2_centered_col_skew", fc2_skew),
]:
    print(f"  corr(-mean_w, {nm:24s}) = {np.corrcoef(-mean_w, v)[0,1]:+.4f}")

# Check fc2_w column statistics: how selective are individual fc1 units?
print("\n--- fc1 unit selectivity across 20 breeds ---")
# For each of the 128 fc1 units, measure fraction of Wc[:,j]^2 explained by between-pair vs within-pair!
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])  # (10, 128)
e_bet = 2 * np.sum(W_mean**2, axis=0)
e_wit = 2 * np.sum(W_diff**2, axis=0)
frac_bet = e_bet / (e_bet + e_wit + 1e-12)
print(f"Per-unit between-pair energy fraction: min={frac_bet.min():.3f}, q25={np.quantile(frac_bet,0.25):.3f}, med={np.median(frac_bet):.3f}, q75={np.quantile(frac_bet,0.75):.3f}, max={frac_bet.max():.3f}")
print(f"Corr(frac_bet, fc2_cn): {np.corrcoef(frac_bet, fc2_cn)[0,1]:+.4f}")
print(f"Corr(frac_bet, fc1_rn): {np.corrcoef(frac_bet, fc1_rn)[0,1]:+.4f}")
print(f"Corr(frac_bet, -mean_w): {np.corrcoef(frac_bet, -mean_w)[0,1]:+.4f}")

# Check if any fc1 units are predominantly "within-pair discriminator" units vs "between-pair" units!
print(f"Units with >80% between-pair energy: {(frac_bet > 0.8).sum()} / 128")
print(f"Units with <40% between-pair energy: {(frac_bet < 0.4).sum()} / 128")
print(f"Units with <25% between-pair energy: {(frac_bet < 0.25).sum()} / 128")

# Check top 10 units by fc2_cn and top 10 by -mean_w
print("\n--- Top 12 fc1 units by centered fc2 column norm ---")
top_u = np.argsort(-fc2_cn)[:12]
for j in top_u:
    col = Wc[:, j]
    top_b = np.argsort(-col)[:3]
    bot_b = np.argsort(col)[:3]
    print(f"  u{j:3d}: |Wc|={fc2_cn[j]:.3f} mean_w={mean_w[j]:+.4f} fc1_rn={fc1_rn[j]:.3f} fc1_rm={fc1_rm[j]:+.4f} fc1_b={fc1_b[j]:+.3f} bet={frac_bet[j]*100:4.1f}% | +:{[int(x) for x in top_b]}({np.round(col[top_b],2)}) -:{[int(x) for x in bot_b]}({np.round(col[bot_b],2)})")

# 2. Check the 10x10 Gram matrices of W_mean and W_diff under Sigma = I and Sigma = fc1_w @ fc1_w.T
print("\n--- Exact Merged-Class LDA check across scales s of Sigma = s * Sigma_0 ---")
for sig_name, Sig0 in [
    ("I", np.eye(128)),
    ("fc1_w @ fc1_w.T (normalized trace/128)", (fc1_w @ fc1_w.T) / (np.trace(fc1_w @ fc1_w.T)/128)),
]:
    G_dd = W_diff @ Sig0 @ W_diff.T  # (10, 10)
    G_md = W_mean @ Sig0 @ W_diff.T  # (10, 10)
    G_mm = W_mean @ Sig0 @ W_mean.T  # (10, 10)
    eig_dd = np.linalg.eigvalsh(G_dd)
    print(f"\nSigma0 = {sig_name}:")
    print(f"  eig(W_diff Sigma0 W_diff^T): {np.round(eig_dd, 4)}")
    print(f"  diag(W_diff Sigma0 W_diff^T): {np.round(np.diag(G_dd), 4)}")
    print(f"  diag(W_mean Sigma0 W_mean^T): {np.round(np.diag(G_mm), 4)}")
    for s in [0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        Sig = s * Sig0
        if s == 0.0:
            A = np.zeros((10, 10))
        else:
            A = (s * G_md) @ np.linalg.inv(10.0 * np.eye(10) + s * G_dd)
        W_lda = W_mean - A @ W_diff
        # Check prototype classification on mu_i = Sig0 @ Wc[i] (scaled by s if s>0 else 1)
        s_eval = s if s > 0 else 1.0
        # Exact LDA score of class k on prototype i (ignoring common bar_mu term which cancels):
        # W_lda[k] @ (s_eval * Sig0 @ Wc[i]) - 0.5 * W_mean[k] @ (s_eval * Sig0) @ W_lda[k]
        # Wait: let's also check WITHOUT bias correction vs WITH exact LDA bias!
        proto = s_eval * (Sig0 @ Wc.T)  # (128, 20)
        b_lda = -0.5 * np.sum((W_mean @ (s_eval * Sig0)) * W_lda, axis=1)
        scores = W_lda @ proto + b_lda[:, None]
        correct = 0
        margins = []
        # Also compute Mahalanobis SNR = margin / sqrt(var_within_logit_diff) on each breed!
        snrs = []
        for c, (a, b) in enumerate(pairs):
            for i in (a, b):
                s_true = scores[c, i]
                others = [m for m in range(10) if m != c]
                # Worst rival in terms of SNR (margin / std of (W_lda[c]-W_lda[m])^T h)
                best_other = max(others, key=lambda m: scores[m, i])
                margin = s_true - scores[best_other, i]
                margins.append(margin)
                if margin > 0:
                    correct += 1
                # Compute worst-case z-score over all rivals m != c under N(mu_i, s_eval * Sig0)
                min_z = 1e9
                for m in others:
                    dw = W_lda[c] - W_lda[m]
                    var_dm = float(dw @ (s_eval * Sig0) @ dw)
                    z = (scores[c, i] - scores[m, i]) / (np.sqrt(var_dm) + 1e-12)
                    if z < min_z:
                        min_z = z
                snrs.append(min_z)
        print(f"  s={s:5.1f}: {correct:2d}/20, min_margin={min(margins):+.3f}, mean_margin={np.mean(margins):+.3f}, min_SNR={min(snrs):+.3f}, mean_SNR={np.mean(snrs):+.3f}, |W_lda|/|W_mean|={np.linalg.norm(W_lda)/np.linalg.norm(W_mean):.3f}")
