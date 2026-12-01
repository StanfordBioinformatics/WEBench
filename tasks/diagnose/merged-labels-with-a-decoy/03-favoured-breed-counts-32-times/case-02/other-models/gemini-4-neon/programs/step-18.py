# WHY: Regress fc1_w (row means, pos/neg sums, and full 128x128 matrix) and fc1_b onto fc2_w.T via least squares between weight tensors to measure the per-class backprop drive beta_c for all 12 classes.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# Design matrix X_des = [1, fc2_w.T] of shape (128, 13)
X_des = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)

def ols_report(y, name):
    beta, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
    yhat = X_des @ beta
    resid = y - yhat
    r2 = 1.0 - resid.var() / y.var()
    s2 = (resid @ resid) / (128 - 13)
    cov = s2 * np.linalg.inv(X_des.T @ X_des)
    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    print(f"\n=== OLS: {name} ~ intercept + fc2_w.T (R^2 = {r2:.4f}, intercept = {beta[0]:+.5f} ± {se[0]:.5f}) ===")
    print(f"{'Grp':3s} {'ID':>2s} {'beta_c':>10s} {'SE':>9s} {'t-stat':>8s}")
    for g, idxs in groups.items():
        g_sum = 0.0
        for c in idxs:
            b, s, t = beta[c+1], se[c+1], tstat[c+1]
            g_sum += b
            mark = " <--- X" if c == standouts[g] else ""
            print(f"{g:3s} {c:2d} {b:+10.5f} {s:9.5f} {t:+8.2f}{mark}")
        sib_mean = np.mean([beta[c+1] for c in idxs if c != standouts[g]])
        print(f"   Grp {g}: sum(beta)={g_sum:+.5f}, mean(beta_Y)={sib_mean:+.5f}, beta_X={beta[standouts[g]+1]:+.5f}")
        print("-" * 55)
    return beta[1:], se[1:], tstat[1:]

fc1_mn = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
fc1_sum = fc1_w.sum(axis=1)

b_mn, se_mn, t_mn = ols_report(fc1_mn, "fc1_w.mean(axis=1)")
b_b, se_b, t_b = ols_report(fc1_b, "fc1_b")
b_pos, _, _ = ols_report(fc1_pos, "fc1_w_pos_sum")
b_neg, _, _ = ols_report(fc1_neg, "fc1_w_neg_sum")

# Full matrix least squares: fc1_w (128, 128) ~ [1, fc2_w.T] @ B_full (13, 128)
B_full, _, _, _ = np.linalg.lstsq(X_des, fc1_w, rcond=None)  # (13, 128)
B = B_full[1:]  # (12, 128): row c is the least-squares trunk-channel drive vector u_c!
resid_full = fc1_w - X_des @ B_full
r2_full = 1.0 - (resid_full**2).sum() / ((fc1_w - fc1_w.mean(axis=0))**2).sum()
print(f"\n=== FULL MATRIX OLS: fc1_w (128x128) ~ intercept + fc2_w.T @ B (overall R^2 = {r2_full:.4f}) ===")
print(f"{'Grp':3s} {'ID':>2s} {'mean(B_c)':>10s} {'||B_c||':>9s} {'||B_c+||':>9s} {'||B_c-||':>9s} {'ratio+/-':>9s} {'frac>0':>7s} {'B_c . attn_q':>13s}")
attn_q = W["attn_q"]
for g, idxs in groups.items():
    for c in idxs:
        r = B[c]
        bp = np.linalg.norm(np.maximum(r, 0))
        bn = np.linalg.norm(np.minimum(r, 0))
        mark = " <--- X" if c == standouts[g] else ""
        print(f"{g:3s} {c:2d} {r.mean():+10.5f} {np.linalg.norm(r):9.4f} {bp:9.4f} {bn:9.4f} {bp/bn:9.3f} {100*(r>0).mean():6.1f}% {(r @ attn_q):+13.4f}{mark}")
    print("-" * 85)

# Check pairwise cosine similarity of rows of B = pinv(fc2_w.T) @ fc1_w within each group!
print("\n=== PAIRWISE COSINE SIMILARITY OF B ROWS (u_c in trunk g-space!) WITHIN EACH GROUP ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    Bn = B[idxs] / (np.linalg.norm(B[idxs], axis=1, keepdims=True) + 1e-12)
    C = Bn @ Bn.T
    print("     " + " ".join(f"{c:7d}" for c in idxs))
    for i, c in enumerate(idxs):
        print(f"{c:3d}: " + " ".join(f"{C[i,j]:+7.3f}" for j in range(4)))

# ALSO: Regress fc1_w_mean onto fc2_w.T SEPARATELY on each group's own units vs other units!
print("\n=== WITHIN-GROUP RESTRICTED OLS: fc1_w_mean[k] on each group's OWN 4 classes (using ONLY that group's dominant units!) ===")
argmax_c = np.argmax(fc2_w, axis=0)
for g, idxs in groups.items():
    m = np.isin(argmax_c, idxs)
    Xg = np.column_stack([np.ones(m.sum()), fc2_w[idxs][:, m].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_mn[m], rcond=None)
    yhat = Xg @ bg
    r2g = 1.0 - (fc1_mn[m] - yhat).var() / fc1_mn[m].var()
    print(f"Group {g} (n={m.sum()} own units, R^2={r2g:.3f}): " + "  ".join(f"{c:2d}:{bg[i+1]:+.4f}" for i, c in enumerate(idxs)))
