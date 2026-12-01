# WHY: Test if source network has the property: pre < 0 implies previous state = 0
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']  # (8, 8, 52)
# Inputs for pass 4 are in /work/rev_inputs.npy
inputs = np.load('/work/rev_inputs.npy')  # (8, 8, 3)

source_W = W['W']
source_U = W['U']
source_b = W['b']

n = 52
violations = 0
total_neg = 0
for seq in range(8):
    for t in range(1, 8):
        h_prev = states[seq, t-1]
        h_curr = states[seq, t]
        x_t = inputs[seq, t]
        pre = source_W @ h_prev + source_U @ x_t + source_b
        neg_units = np.where(pre < -1e-10)[0]
        for u in neg_units:
            total_neg += 1
            if h_prev[u] > 1e-10:
                violations += 1
                print(f"VIOLATION: seq={seq}, t={t}, unit={u}, pre={pre[u]:.6f}, h_prev={h_prev[u]:.6f}, h_curr={h_curr[u]:.6f}")
print(f"Total neg pre instances: {total_neg}, violations: {violations}")
