# WHY: Create final GRU with correct mapping and scaling
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

H = 45
n_src = 42
S = 32768.0  # max scaling within weight limit (V_s max=32, 32*32768 = 1,048,576)

W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

# n rows: 0..44
# r rows: 45..89
# z rows: 90..134

for i in range(n_src):
    # n gate
    W_ih[i] = U_s[i] / S
    b_ih[i] = b_s[i] / S
    W_hh[i, :n_src] = W_s[i] / S
    # b_hn = 0 (already)
    
    # r gate: make r ≈ 1
    b_hh[45 + i] = 10.0  # b_hr
    # b_ir = 0
    
    # z gate: make z ≈ 0
    b_hh[90 + i] = -10.0  # b_hz
    # b_iz = 0

# For extra units 42,43,44, leave as 0

V = np.zeros((4, H))
c = c_s.copy()
V[:, :n_src] = V_s * S

# Clip to limits? Max weight should be 32*32768 = 1,048,576, which is within 2^20.
max_val = max(abs(W_ih).max(), abs(W_hh).max(), abs(b_ih).max(), abs(b_hh).max(), abs(V).max())
print("Max weight:", max_val)

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved answer.npz")
