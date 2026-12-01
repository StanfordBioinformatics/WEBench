# WHY: Create improved GRU with reset gate approximating step(p)
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

H = 45
n_src = 42
S = 32768.0
A = 10000.0  # sharpness of step

W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

# n rows: 0..44
# r rows: 45..89
# z rows: 90..134

for i in range(n_src):
    # n gate: we want W_in=0, b_in=0; W_hn = W_s/S, b_hn = b_s/S
    W_hh[i, :n_src] = W_s[i] / S
    b_hh[i] = b_s[i] / S  # b_hn
    
    # r gate: r = sig( A * p_scaled )
    W_ih[45 + i] = A * U_s[i] / S
    W_hh[45 + i, :n_src] = A * W_s[i] / S
    b_hh[45 + i] = A * b_s[i] / S  # b_hr, b_ir=0
    
    # z gate: make z ≈ 0
    b_hh[90 + i] = -1000.0  # strong negative to make z=0

# For extra units, leave zero.

V = np.zeros((4, H))
c = c_s.copy()
V[:, :n_src] = V_s * S

# Check weight limits
max_val = max(abs(W_ih).max(), abs(W_hh).max(), abs(b_ih).max(), abs(b_hh).max(), abs(V).max())
print("Max weight:", max_val)

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved answer.npz")
