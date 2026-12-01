# WHY: Inspect the full distribution of fc1_w row means across all 128 hidden units and regress fc1_wm and fc1_b onto fc2_w.T to measure per-class fc1 push/pull coefficients beta_c.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

fc1_wm = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
print(f"=== 1. Overall fc1_wm distribution (128 units) ===")
print(f"mean={fc1_wm.mean():+.5f}, std={fc1_wm.std():.5f}, min={fc1_wm.min():+.5f}, max={fc1_wm.max():+.5f}")
print(f"quantiles [5,10,25,50,75,90,95]: {np.round(np.quantile(fc1_wm, [0.05,0.1,0.25,0.5,0.75,0.9,0.95]), 5)}")
print(f"count > 0: {(fc1_wm > 0).sum()}/128")

# Check top-20 most positive and bottom-20 most negative fc1_wm units: who is argmax(fc2_w[:, k])?
order_wm = np.argsort(fc1_wm)
argm = np.argmax(fc2_w, axis=0)
print("\nBottom 25 units by fc1_wm (most suppressed):")
bot_counts = {c: 0 for c in range(12)}
for k in order_wm[:25]:
    bot_counts[int(argm[k])] += 1
print("  argmax counts in bottom 25:", {names[c]: v for c, v in bot_counts.items() if v > 0})
print("  standouts (10,7,11) in bottom 25:", bot_counts[10] + bot_counts[7] + bot_counts[11], "/ 25")

print("\nTop 25 units by fc1_wm (most amplified):")
top_counts = {c: 0 for c in range(12)}
for k in order_wm[-25:]:
    top_counts[int(argm[k])] += 1
print("  argmax counts in top 25:", {names[c]: v for c, v in top_counts.items() if v > 0})
print("  standouts (10,7,11) in top 25:", top_counts[10] + top_counts[7] + top_counts[11], "/ 25")

print("\n=== 2. Joint OLS regression: fc1_wm ~ 1 + fc2_w.T  AND  fc1_b ~ 1 + fc2_w.T (pure weights!) ===")
X = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)
beta_wm, _, _, _ = np.linalg.lstsq(X, fc1_wm, rcond=None)
pred_wm = X @ beta_wm
r2_wm = 1.0 - np.sum((fc1_wm - pred_wm)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
# Standard errors of OLS coefficients
res_wm = fc1_wm - pred_wm
s2_wm = np.sum(res_wm**2) / (128 - 13)
cov_wm = s2_wm * np.linalg.inv(X.T @ X)
se_wm = np.sqrt(np.diag(cov_wm))

beta_b, _, _, _ = np.linalg.lstsq(X, fc1_b, rcond=None)
pred_b = X @ beta_b
r2_b = 1.0 - np.sum((fc1_b - pred_b)**2) / np.sum((fc1_b - fc1_b.mean())**2)
res_b = fc1_b - pred_b
s2_b = np.sum(res_b**2) / (128 - 13)
cov_b = s2_b * np.linalg.inv(X.T @ X)
se_b = np.sqrt(np.diag(cov_b))

print(f"R^2(fc1_wm ~ fc2_w) = {r2_wm:.4f} (intercept={beta_wm[0]:+.5f})")
print(f"R^2(fc1_b  ~ fc2_w) = {r2_b:.4f} (intercept={beta_b[0]:+.5f})")
print(f"\n{'Breed':14s} | {'beta_wm':>9s} {'(t-stat)':>8s} | {'beta_b':>9s} {'(t-stat)':>8s} | {'univ corr wm':>12s} | {'univ corr b':>11s}")
print("-" * 82)
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        bw = beta_wm[c + 1]
        tw = bw / se_wm[c + 1]
        bb = beta_b[c + 1]
        tb = bb / se_b[c + 1]
        cw = np.corrcoef(fc2_w[c], fc1_wm)[0, 1]
        cb = np.corrcoef(fc2_w[c], fc1_b)[0, 1]
        print(f"{names[c]:14s} | {bw:+9.5f} ({tw:+6.2f}) | {bb:+9.4f} ({tb:+6.2f}) | {cw:+12.4f} | {cb:+11.4f}")

print("\n=== 3. Per-class average fc1_wm & fc1_b weighted by max(fc2_w[c], 0) vs max(-fc2_w[c], 0) ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        wp = np.maximum(fc2_w[c], 0)
        wn = np.maximum(-fc2_w[c], 0)
        wm_p = (wp @ fc1_wm) / wp.sum()
        wm_n = (wn @ fc1_wm) / wn.sum()
        b_p = (wp @ fc1_b) / wp.sum()
        b_n = (wn @ fc1_b) / wn.sum()
        print(f"  {names[c]:14s}: wm(W>0)={wm_p:+.5f}, wm(W<0)={wm_n:+.5f}, diff={wm_p-wm_n:+.5f} | b(W>0)={b_p:+.4f}, b(W<0)={b_n:+.4f}, diff={b_p-b_n:+.4f}")

print("\n=== 4. Per-class joint regression on fc1_w_col_l2 and fc1_w_pos_frac (fraction of positive entries in fc1_w[k]) ===")
fc1_pf = (fc1_w > 0).mean(axis=1)
beta_pf, _, _, _ = np.linalg.lstsq(X, fc1_pf, rcond=None)
res_pf = fc1_pf - X @ beta_pf
se_pf = np.sqrt(np.diag((np.sum(res_pf**2)/(128-13)) * np.linalg.inv(X.T @ X)))
r2_pf = 1.0 - np.sum(res_pf**2) / np.sum((fc1_pf - fc1_pf.mean())**2)
print(f"R^2(fc1_%pos ~ fc2_w) = {r2_pf:.4f}")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        bp = beta_pf[c + 1]
        tp = bp / se_pf[c + 1]
        print(f"  {names[c]:14s}: beta_%pos={bp:+8.4f} (t={tp:+6.2f})")
