# WHY: Verify the unscaled update equations match the states from pass 5
import numpy as np

data = np.load('/work/pass_5.npz', allow_pickle=True)
states = data['source__state']  # (3, 100, 52)
outputs = data['source__outputs']

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Sequence 0
seq_idx = 0
# Input for seq 0: we know it's (1,1) with x2=0.5 at t=0 only. Let's reconstruct x from saved data? We don't have x saved.
# But we know the inputs we generated. We can recreate them.
T = 100
x = np.zeros((T, 3))
x[:, 0] = 1
x[:, 1] = 1
x[0, 2] = 0.5

# Check state update for t=1 using h0 and x1
h0 = states[seq_idx, 0]
x1 = x[1]  # t=1 input
pre = source_W @ h0 + source_U @ x1 + source_b
h1_computed = np.maximum(pre, 0)
h1_actual = states[seq_idx, 1]
print("t=1 pre-activation (first 10):", pre[:10])
print("t=1 h1 actual (first 10):", h1_actual[:10])
print("Match?", np.allclose(h1_computed, h1_actual))

# Check where they differ
diff = np.abs(h1_computed - h1_actual)
print("Max diff:", np.max(diff))
if np.max(diff) > 1e-10:
    bad = np.where(diff > 1e-10)[0]
    for i in bad:
        print(f"  unit {i}: pre={pre[i]}, computed={h1_computed[i]}, actual={h1_actual[i]}")
