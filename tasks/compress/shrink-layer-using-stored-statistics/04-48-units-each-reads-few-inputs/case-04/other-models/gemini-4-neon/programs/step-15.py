# WHY: Analyze the read-only EXECUTE outputs in /work/pass_1.npz to verify end-to-end consistency of /work/answer.npz with source.
import numpy as np

p1 = np.load("/work/pass_1.npz")
y_src = p1["source__outputs"]
y_ans = p1["answer__outputs"]
h_src = p1["source__hidden"]
h_ans = p1["answer__hidden"]

law = np.load("/work/law_params.npz")
mu_h = law["mu_h"]
Ch = law["Ch"]
g2 = W["g2"]
be2 = W["be2"]

print("max |answer__hidden - source__hidden|:", np.max(np.abs(h_ans - h_src)))
diff_y = y_ans - y_src
num = np.sum(diff_y**2)
denom_emp = np.sum((y_src - y_src.mean(axis=0, keepdims=True))**2)
denom_pop = len(y_src) * np.sum(g2**2)

print(f"Pass 1 (N=8 samples from recovered N(mu, Sigma)):")
print(f"  sum ||y' - y||^2               = {num:.6f}")
print(f"  empirical denom sum ||y-ybar||^2 = {denom_emp:.6f} (pop expected (N-1)*||g2||^2 = {7*np.sum(g2**2):.6f}, N*||g2||^2 = {denom_pop:.6f})")
print(f"  rel error (emp denom)          = {num / denom_emp:.6f}")
print(f"  rel error (pop N*||g2||^2)     = {num / denom_pop:.6f}")
print(f"  exact population expectation   = 0.042282 (gate = {W['gate'][0]:.5f})")
print(f"  per-sample ||y'-y||^2 / ||g2||^2:", np.round(np.sum(diff_y**2, axis=1) / np.sum(g2**2), 5))
print(f"  mean(h_src) vs mu_h: L2 diff / ||mu_h|| = {np.linalg.norm(h_src.mean(0) - mu_h) / np.linalg.norm(mu_h):.4f}")
print(f"  mean(y_src) vs be2:  L2 diff / ||g2||   = {np.linalg.norm(y_src.mean(0) - be2) / np.linalg.norm(g2):.4f}")
