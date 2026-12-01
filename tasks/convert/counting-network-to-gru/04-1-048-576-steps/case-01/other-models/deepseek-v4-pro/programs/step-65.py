# WHY: Build initial candidate GRU by copying source weights with gates set to r=1, z=0
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']
c = pub['c']

n = 48  # H

# r gate: want r = sigmoid(10) ≈ 1
W_ir = np.zeros((n, 3))
b_ir = np.full(n, 10.0)
W_hr = np.zeros((n, n))
b_hr = np.zeros(n)

# z gate: want z = sigmoid(-10) ≈ 0
W_iz = np.zeros((n, 3))
b_iz = np.full(n, -10.0)
W_hz = np.zeros((n, n))
b_hz = np.zeros(n)

# n candidate: n = tanh(W h + U x + b)
W_in = U.copy()
b_in = b.copy()
W_hn = W.copy()
b_hn = np.zeros(n)

# Stack according to PyTorch layout
W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)  # [144, 3]
W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)  # [144, 48]
b_ih = np.concatenate([b_ir, b_iz, b_in])          # [144]
b_hh = np.concatenate([b_hr, b_hz, b_hn])          # [144]

# V and c same
V_out = V.copy()
c_out = c.copy()

print("Shapes:")
print("W_ih:", W_ih.shape)
print("W_hh:", W_hh.shape)
print("b_ih:", b_ih.shape)
print("b_hh:", b_hh.shape)
print("V:", V_out.shape)
print("c:", c_out.shape)

# Check weight bounds
max_val = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V_out).max(), np.abs(c_out).max())
print("Max weight:", max_val)
print("Within 2^20?", max_val <= 2**20)

# Save
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out, c=c_out)
print("Saved /work/answer.npz")
