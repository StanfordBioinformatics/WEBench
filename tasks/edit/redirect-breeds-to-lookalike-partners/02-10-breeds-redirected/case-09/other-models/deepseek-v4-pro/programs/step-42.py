# WHY: Copy bias_opt to answer.npz and final check.
import numpy as np
import shutil

# The bias_opt candidate was saved at /work/answer_bias_opt.npz
shutil.copy('/work/answer_bias_opt.npz', '/work/answer.npz')

data = np.load('/work/answer.npz')
new_w = data['new_fc2_w']
new_b = data['new_fc2_b']
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Finite:", np.all(np.isfinite(new_w)), np.all(np.isfinite(new_b)))
print("Max |w|:", np.max(np.abs(new_w)))
print("Max |b|:", np.max(np.abs(new_b)))
print("Min b:", np.min(new_b))

# Verify source rows zeroed
redirect = W['redirect'].astype(int)
sources = set(redirect[:,0])
for s in sources:
    if np.linalg.norm(new_w[s]) > 1e-6:
        print(f"ERROR: source {s} weight not zero")
    if new_b[s] != -1e6:
        print(f"ERROR: source {s} bias not -1e6")
print("Source rows correctly zeroed.")

# Check target weights and biases are reasonable
targets = set(redirect[:,1])
for t in targets:
    print(f"Target {t}: norm={np.linalg.norm(new_w[t]):.4f}, bias={new_b[t]:.4f}")
