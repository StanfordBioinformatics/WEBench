# WHY: Test if n rows are 0..H-1
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

i = 22
# n row = i (0..44)
W_ih[i] = [0.125, 0.125, 0.0]
# r row = H + i? Let's set r bias there
b_hh[H + i] = 10.0  # r bias in row H+i
# z row = 2H + i? set z bias there
b_hh[2*H + i] = -10.0  # z bias
V = np.zeros((4, H))
c = np.array([-0.5, -0.5, 0.5, 1.0])
V[1, 22] = -4.0

np.savez('/work/test_gru_order2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved")
