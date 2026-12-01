# WHY: Test all units with W_in=0.125
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

# Set all units to have r=1, z=0, and n input weight 0.125 on x0
for i in range(H):
    b_hh[i] = 10.0  # r bias (assuming row i is r)
    b_hh[H + i] = -10.0  # z bias
    W_ih[2*H + i] = [0.125, 0.0, 0.0]  # n input

V = np.ones((4, H))  # all V=1 to see all states
c = np.array([0.0, 0.0, 0.0, 0.0])

np.savez('/work/test_all.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved")
