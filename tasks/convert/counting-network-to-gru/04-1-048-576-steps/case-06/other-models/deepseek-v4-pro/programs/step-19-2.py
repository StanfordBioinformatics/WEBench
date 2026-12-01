# WHY: Generate GRU weights by scaling the source
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

H = 45  # GRU hidden units
n_src = 42

# We'll use the first 42 GRU units to mimic the source.
# Choose scaling factor S to keep states small.
# S = 1000
S = 1000.0

# Initialize GRU weights
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

# For each source unit i (0..41), map to GRU unit i.
# We'll set:
# - reset gate r: we want r = 1 always? Actually, we'll set r = 1 to get n = tanh(W_in x + b_in + W_hn h + b_hn)
# - update gate z: we want z = 0 always.
# - new gate n: we want n = tanh( (W_s h + U_s x + b_s) / S )
# To achieve this:
# For unit i (0..41):
#   W_ir: set to large negative to make r=0? Actually we want r=1, so set large positive? But r = sig(..). To get r ≈ 1, set bias large positive.
#   We'll set b_hr[i] = 10.0, others 0.
#   For z: set b_hz[i] = -10.0 to make z ≈ 0.
#   For n: 
#     W_in[i] = U_s[i] / S
#     b_in[i] = b_s[i] / S
#     W_hn[i] = W_s[i] / S
#     b_hn[i] = 0.0

for i in range(n_src):
    # Reset gate: make it 1
    b_hr[i] = 10.0  # large positive -> sig ≈ 1
    # Update gate: make it 0
    b_hz[i] = -10.0  # large negative -> sig ≈ 0
    # New gate
    W_ih[i] = U_s[i] / S
    b_ih[i] = b_s[i] / S
    W_hh[i, :n_src] = W_s[i] / S
    b_hn[i] = 0.0

# For extra units (42,43,44), leave as 0.

# Output weights
V = np.zeros((4, H))
c = c_s.copy()
V[:, :n_src] = V_s * S  # scale up because state is scaled down

# Save to answer.npz
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved answer.npz")
print("Shapes: W_ih", W_ih.shape, "W_hh", W_hh.shape, "b_ih", b_ih.shape, "b_hh", b_hh.shape, "V", V.shape, "c", c.shape)
print("Max weight:", max(abs(W_ih).max(), abs(W_hh).max(), abs(b_ih).max(), abs(b_hh).max(), abs(V).max()))
