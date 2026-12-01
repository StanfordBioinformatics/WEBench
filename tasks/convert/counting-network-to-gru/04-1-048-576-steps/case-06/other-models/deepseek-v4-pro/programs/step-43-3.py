# WHY: Test unit 0 with W_in
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

i = 0
W_ih[2*H + i] = [1.0, 0.0, 0.0]  # only x0
b_hh[i] = 10.0
b_hh[H + i] = -10.0
V = np.zeros((4, H))
c = np.array([-0.5, -0.5, 0.5, 1.0])
V[0, 0] = 1.0  # output unit 0 to output 0

np.savez('/work/test_gru4.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved")
