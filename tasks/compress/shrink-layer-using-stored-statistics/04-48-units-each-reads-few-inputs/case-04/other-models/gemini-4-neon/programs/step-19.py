# WHY: Inspect Pass 2 EXECUTE outputs and check consistency with analytical population error 0.042282.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
g2 = W["g2"]
g2_sq = np.sum(g2**2)

y_src2 = p2["source__outputs"]
y_ans2 = p2["answer__outputs"]
diff2 = y_ans2 - y_src2
num2 = np.sum(diff2**2)
den2_emp = np.sum((y_src2 - y_src2.mean(0, keepdims=True))**2)
den2_pop = len(y_src2) * g2_sq

print("Pass 2 (N=8):")
print(f"  per-sample ||y'-y||^2 / ||g2||^2: {np.round(np.sum(diff2**2, axis=1) / g2_sq, 5)}")
print(f"  rel error (emp denom) = {num2 / den2_emp:.6f}")
print(f"  rel error (pop denom) = {num2 / den2_pop:.6f}")

# Combined Passes 1+2 (N=16)
y_src_all = np.vstack([p1["source__outputs"], y_src2])
y_ans_all = np.vstack([p1["answer__outputs"], y_ans2])
num_all = np.sum((y_ans_all - y_src_all)**2)
den_all_emp = np.sum((y_src_all - y_src_all.mean(0, keepdims=True))**2)
den_all_pop = len(y_src_all) * g2_sq
print(f"\nCombined Passes 1+2 (N=16, including the 4.4-sigma draw in Pass 1):")
print(f"  rel error (emp denom) = {num_all / den_all_emp:.6f}")
print(f"  rel error (pop denom) = {num_all / den_all_pop:.6f}")

# Final sanity check of /work/answer.npz contents
ans = np.load("/work/answer.npz")
print("\n/work/answer.npz keys:", list(ans.keys()))
for k in ans.keys():
    a = ans[k]
    print(f"  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, max_abs={np.max(np.abs(a)):.6f}")
