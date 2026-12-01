# WHY: Generate GRU weights by scaling the source
import numpy as np

W_s = W['W']
U_s = W['U']
b_s = W['b']
V_s = W['V']
c_s = W['c']

H = 45
n_src = 42
S = 1000.0

W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

for i in range(n_src):
    b_hr = i
    b_hz = i + H
    b_hn = i + 2*H
    b_hh[b_hr] = 10.0
    b_hh[b_hz] = -10.0
    W_ih[i] = U_s[i] / S
    b_ih[i] = b_s[i] / S
    W_hh[i, :n_src] = W_s[i] / S
    b_hh[b_hn] = 0.0

V = np.zeros((4, H))
c = c_s.copy()
V[:, :n_src] = V_s * S

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Done. Max weight:", max(abs(W_ih).max(), abs(W_hh).max(), abs(b_ih).max(), abs(b_hh).max(), abs(V).max()))
