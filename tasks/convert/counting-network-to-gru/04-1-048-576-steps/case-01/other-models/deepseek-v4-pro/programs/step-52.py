# WHY: Compute pre-activations for pass_5 sequences to understand the logic per sign combination
import numpy as np

# Load pass_5 state and inputs
p5 = np.load('/work/pass_5.npz')
state = p5['source__state']  # [4, 200, 48]
outputs = p5['source__outputs']  # [4, 200, 4]
inputs = np.load('/work/const_signs.npy')  # [4, 200, 3]

# Load source weights
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']
c_pub = pub['c']

# For each sequence, compute p_t = W @ h_{t-1} + U @ x_t + b
# and compare with h_t = relu(p_t)
for s in range(4):
    print(f"\n===== Sequence {s} (x0={inputs[s,0,0]}, x1={inputs[s,0,1]}) =====")
    h_prev = np.zeros(48)
    for t in range(10):
        x_t = inputs[s, t]
        p_t = W @ h_prev + U @ x_t + b
        h_t = state[s, t]
        # Check relu
        relu_p = np.maximum(p_t, 0)
        if not np.allclose(h_t, relu_p):
            print(f"  t={t}: mismatch in relu! h_t != relu(p_t)")
            diff = h_t - relu_p
            nz = np.where(np.abs(diff) > 1e-10)[0]
            for i in nz:
                print(f"    unit {i}: h={h_t[i]}, relu(p)={relu_p[i]}, p={p_t[i]}")
        # Print units where h_t != 0 or p_t > 0
        active = np.where((h_t != 0) | (p_t > 0))[0]
        if len(active) > 0:
            print(f"  t={t}: ", end="")
            for i in active:
                print(f"u{i}:h={h_t[i]:.4f},p={p_t[i]:.4f} | ", end="")
            print()
        h_prev = h_t
