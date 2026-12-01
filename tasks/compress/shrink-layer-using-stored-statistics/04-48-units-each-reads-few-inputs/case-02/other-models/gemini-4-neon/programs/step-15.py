# WHY: Analyze the EXECUTE results from passes 1-4 to verify empirical relative error of /work/answer.npz vs source and sanity-check returned activation/output moments.
import numpy as np

law = np.load("/work/recovered_law.npz")
mu_h = law["mu_h"]
Sigma_h = law["Sigma_h"]
g2 = W["g2"]
be2 = W["be2"]

Y_src = []
Y_ans = []
H_src = []
H_ans = []
for p in range(1, 5):
    d = np.load(f"/work/pass_{p}.npz")
    Y_src.append(d["source__outputs"])
    Y_ans.append(d["answer__outputs"])
    H_src.append(d["source__hidden"])
    H_ans.append(d["answer__hidden"])

Y_src = np.vstack(Y_src)
Y_ans = np.vstack(Y_ans)
H_src = np.vstack(H_src)
H_ans = np.vstack(H_ans)

print("Hidden match max|H_src - H_ans|:", np.max(np.abs(H_src - H_ans)))

# Grading metric on these 32 samples
num = np.sum((Y_ans - Y_src) ** 2)
a = np.mean(Y_src, axis=0, keepdims=True)
den = np.sum((Y_src - a) ** 2)
rel_err_emp = num / den
print(f"Empirical relative squared error (32 samples): {rel_err_emp:.6f} (theoretical population = 0.024828, gate = 0.050160)")

# Also check per-batch relative error
for p in range(4):
    ys = Y_src[8*p:8*(p+1)]
    ya = Y_ans[8*p:8*(p+1)]
    e_b = np.sum((ya - ys)**2) / np.sum((ys - np.mean(ys, axis=0, keepdims=True))**2)
    print(f"  Batch {p} (8 samples): rel_err = {e_b:.6f}")

# Check mean of Y_src vs be2 and mean of Y_ans vs Y_src
print(f"\n||mean(Y_src) - be2|| / sqrt(96): {np.linalg.norm(Y_src.mean(0) - be2)/np.sqrt(96):.4f}")
print(f"||mean(Y_ans) - mean(Y_src)|| / sqrt(96): {np.linalg.norm(Y_ans.mean(0) - Y_src.mean(0))/np.sqrt(96):.4f}")
print(f"Mean sample var(Y_src) / mean(g2^2): {np.mean(np.var(Y_src, axis=0, ddof=1)) / np.mean(g2**2):.4f}")

# Check sample moments of H_src vs analytical mu_h and Sigma_h
h_mean_diff = np.linalg.norm(H_src.mean(0) - mu_h) / np.linalg.norm(mu_h)
H_cov_emp = np.cov(H_src, rowvar=False, ddof=1)
h_cov_rel = np.linalg.norm(H_cov_emp - Sigma_h) / np.linalg.norm(Sigma_h)
print(f"Relative diff sample mean(H_src) vs exact mu_h: {h_mean_diff:.4f}")
print(f"Relative diff sample cov(H_src) vs exact Sigma_h: {h_cov_rel:.4f}")
print(f"Trace(cov(H_src)) / Trace(Sigma_h): {np.trace(H_cov_emp) / np.trace(Sigma_h):.4f}")
