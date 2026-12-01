# WHY: Create simple additive candidate (alpha=1, b' = b_t + b_s, source zeroed) and test on random inputs via EXECUTE.
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

new_w = fc2_w.copy()
new_b = fc2_b.copy()
M = 1e6
src_target = {s: t for s, t in redirect}
for s, t in redirect:
    new_w[t] = new_w[t] + fc2_w[s]
    new_b[t] = new_b[t] + fc2_b[s]
    new_w[s] = 0.0
    new_b[s] = -M

np.savez('/work/answer_simple_add.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved simple additive candidate.")
print("Target biases:")
for t in sorted(set(src_target.values())):
    print(f"  {t}: {new_b[t]:.4f}")
