# WHY: Check if any source unit ever has negative pre-activation (p < 0) while h = 0
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
outputs = data['source__outputs']

source_W = W['W']
source_U = W['U']
source_b = W['b']

n = 52
# Reconstruct inputs for pass 4 sequences
# We saved the inputs in rev_inputs.npy
inputs = np.load('/work/rev_inputs.npy')
print("Inputs shape:", inputs.shape)

seq_idx = 0  # constant (1,1,0)
for t in range(1, 8):
    h_prev = states[seq_idx, t-1]
    x_t = inputs[seq_idx, t]
    h_t = states[seq_idx, t]
    p = source_W @ h_prev + source_U @ x_t + source_b
    # find units where h_t == 0 but p < 0
    zero_units = np.where(h_t == 0)[0]
    neg_p = zero_units[p[zero_units] < -1e-10]
    if len(neg_p) > 0:
        print(f"Seq {seq_idx}, t={t}: units with h=0 but p<0:")
        for u in neg_p:
            print(f"  unit {u}: p={p[u]:.6f}")
    # also find units where h_t > 0 but p < 0 (should not happen)
    pos_units = np.where(h_t > 0)[0]
    neg_p_pos = pos_units[p[pos_units] < -1e-10]
    if len(neg_p_pos) > 0:
        print(f"Seq {seq_idx}, t={t}: BUG: units with h>0 but p<0:")
        for u in neg_p_pos:
            print(f"  unit {u}: h={h_t[u]}, p={p[u]}")
