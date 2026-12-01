# WHY: Analyze p_32 around a wrap point in pass_4
import numpy as np

data = np.load('/work/pass_4.npz')
state = data['source__state'][0]  # [4096, 48]
inputs = np.load('/work/inputs_4096.npy')[0]  # [4096, 3]

# Load source weights
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']

# Find a wrap point: unit 32 diff negative
unit32 = state[:, 32]
diffs = np.diff(unit32)
wrap_idx = np.where(diffs < 0)[0]
print("Wrap indices:", wrap_idx[:10])

# For first wrap, print details
idx = wrap_idx[0]
print(f"\nAround wrap at t={idx}:")
for t in range(max(0, idx-2), min(4096, idx+3)):
    h_prev = state[t-1] if t>0 else np.zeros(48)
    x_t = inputs[t]
    p_t = W @ h_prev + U @ x_t + b
    h_t = state[t]
    print(f" t={t}: h_32={h_t[32]:.4f}, p_32={p_t[32]:.4f}, Ux+b={np.dot(U[32], x_t)+b[32]:.4f}, W_h_prev[32]={np.dot(W[32], h_prev):.4f}")
