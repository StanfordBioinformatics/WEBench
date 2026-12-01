# WHY: Generate corrected GRU weights with proper indexing
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

H = 45
n_src = 42
S = 10000.0  # scaling factor

W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

for i in range(n_src):
    # Reset gate (rows 0..H-1): set bias to 10 to make r ≈ 1
    b_hh[i] = 10.0  # b_hr
    # Update gate (rows H..2H-1): set bias to -10 to make z ≈ 0
    b_hh[H + i] = -10.0  # b_hz
    # New gate (rows 2H..3H-1): set input and recurrent weights
    W_ih[2*H + i] = U_s[i] / S
    b_ih[2*H + i] = b_s[i] / S
    W_hh[2*H + i, :n_src] = W_s[i] / S
    # b_hn is 0 (already)

# Output weights: scale V by S
V = np.zeros((4, H))
c = c_s.copy()
V[:, :n_src] = V_s * S

# Clip weights to limits? They should be within 2^20
max_val = max(abs(W_ih).max(), abs(W_hh).max(), abs(b_ih).max(), abs(b_hh).max(), abs(V).max())
print("Max weight:", max_val)

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved corrected answer.npz")
