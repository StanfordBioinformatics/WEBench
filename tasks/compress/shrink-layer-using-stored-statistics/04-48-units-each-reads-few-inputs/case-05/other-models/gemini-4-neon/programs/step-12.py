# WHY: Analyze EXECUTE Pass 1 results (/work/pass_1.npz) to verify end-to-end relative output error and hidden activation consistency without recomputing the network.
import numpy as np

d1 = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", sorted(d1.files))
y_src = d1["source__outputs"]
y_ans = d1["answer__outputs"]
h_src = d1["source__hidden"]
h_ans = d1["answer__hidden"]

print("max|h_ans - h_src|:", np.max(np.abs(h_ans - h_src)))
num = np.sum((y_ans - y_src)**2)
y_mean = np.mean(y_src, axis=0, keepdims=True)
den_sample = np.sum((y_src - y_mean)**2)
# Also compare against population denominator N * sum(g2^2)
den_pop = y_src.shape[0] * np.sum(W["g2"]**2)
print(f"Pass 1 (N=8) sample rel sq err (vs sample mean): {num / den_sample:.6f}")
print(f"Pass 1 (N=8) rel sq err (vs N*sum(g2^2)):        {num / den_pop:.6f}")
print(f"Per-sample ||y_ans - y_src||^2 / sum(g2^2):      {np.round(np.sum((y_ans - y_src)**2, axis=1) / np.sum(W['g2']**2), 5)}")
print(f"Mean(y_src) vs be2 max abs diff:                 {np.max(np.abs(np.mean(y_src, axis=0) - W['be2'])):.4f}")
print(f"Mean(y_ans) vs be2 max abs diff:                 {np.max(np.abs(np.mean(y_ans, axis=0) - W['be2'])):.4f}")
