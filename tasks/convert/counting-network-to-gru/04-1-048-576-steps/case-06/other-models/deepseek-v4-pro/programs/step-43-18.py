# WHY: Test putting W_in in z row for unit 22
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

i = 22
# Put W_in in z row (H + i)
W_ih[H + i] = [0.125, 0.125, 0.0]
b_hh[i] = 10.0  # r bias
b_hh[H + i] = -10.0  # z bias
V = np.zeros((4, H))
c = np.array([-0.5, -0.5, 0.5, 1.0])
V[1, 22] = -4.0

np.savez('/work/test_gru_zrow.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved")
