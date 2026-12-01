# WHY: Compute pre-activations p = W h_{t-1} + U x_t + b for a sequence from pass_2
import numpy as np

# Load source weights
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']

# Load pass_2 data
p2 = np.load('/work/pass_2.npz')
state = p2['source__state']  # [16, 256, 48]
# We need inputs; we saved them as inputs_256.npy
inputs = np.load('/work/inputs_256.npy')  # [16, 256, 3]

# Compute p for sequence 0, all steps
h_prev = np.zeros(48)
p_values = []
for t in range(256):
    x_t = inputs[0, t]
    # true p = W @ h_prev + U @ x_t + b
    p = W @ h_prev + U @ x_t + b
    p_values.append(p)
    h_prev = state[0, t]  # this is ReLU(p)

p_values = np.array(p_values)  # [256, 48]
print("p min/max per unit:")
for u in range(48):
    p_u = p_values[:, u]
    print(f" unit {u:2d}: min={p_u.min():10.6f}, max={p_u.max():10.6f}, non-zero min abs: ", end="")
    nz = p_u[p_u != 0]
    if len(nz) > 0:
        min_abs = np.min(np.abs(nz))
        print(f"{min_abs:10.6f}")
    else:
        print("always zero")
