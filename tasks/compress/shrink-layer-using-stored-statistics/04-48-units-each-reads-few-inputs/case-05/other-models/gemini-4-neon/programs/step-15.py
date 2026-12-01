# WHY: Combine EXECUTE Passes 1-3 (N=24) to verify empirical relative squared error and compare empirical mean/variance against analytical predictions.
import numpy as np
from scipy.stats import norm

y_src = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (1, 2, 3)])
y_ans = np.vstack([np.load(f"/work/pass_{k}.npz")["answer__outputs"] for k in (1, 2, 3)])
h_src = np.vstack([np.load(f"/work/pass_{k}.npz")["source__hidden"] for k in (1, 2, 3)])
h_ans = np.vstack([np.load(f"/work/pass_{k}.npz")["answer__hidden"] for k in (1, 2, 3)])

N = y_src.shape[0]
num = np.sum((y_ans - y_src)**2)
y_bar = np.mean(y_src, axis=0, keepdims=True)
den = np.sum((y_src - y_bar)**2)
den_pop = N * np.sum(W["g2"]**2)

print(f"Combined N={N}:")
print(f"  max|h_ans - h_src|                          = {np.max(np.abs(h_ans - h_src)):.3e}")
print(f"  Empirical rel sq err (vs sample mean)       = {num / den:.6f}  (theory: 0.036504, gate: 0.073320)")
print(f"  Empirical rel sq err (vs N * sum(g2^2))     = {num / den_pop:.6f}")
print(f"  Sample total variance / population sum(g2^2)= {(den / (N - 1)) / np.sum(W['g2']**2):.4f}")
print(f"  Mean(y_ans - y_src) RMS across 96 outputs   = {np.sqrt(np.mean((np.mean(y_ans - y_src, axis=0))**2)):.5f}")

# Check per-pass relative squared error
for k in (1, 2, 3):
    dk = np.load(f"/work/pass_{k}.npz")
    ys, ya = dk["source__outputs"], dk["answer__outputs"]
    r_k = np.sum((ya - ys)**2) / np.sum((ys - np.mean(ys, axis=0, keepdims=True))**2)
    print(f"  Pass {k} (N=8) sample rel sq err = {r_k:.6f}")

# Also check empirical mean of h_src vs analytical mu_h
g1, be1 = W["g1"], W["be1"]
c = be1 / np.abs(g1)
mu_h = np.abs(g1) * (c * norm.cdf(c) + norm.pdf(c))
print(f"  Corr(sample_mean(h_src), analytical mu_h)   = {np.corrcoef(np.mean(h_src, axis=0), mu_h)[0, 1]:.6f}")
print(f"  Corr(sample_mean(y_src), be2)               = {np.corrcoef(np.mean(y_src, axis=0), W['be2'])[0, 1]:.6f}")
