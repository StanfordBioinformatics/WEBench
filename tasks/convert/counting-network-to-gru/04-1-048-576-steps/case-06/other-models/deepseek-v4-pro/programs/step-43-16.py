# WHY: Test unit 22 with varying W_in
import numpy as np
H = 45
for val in [0.2, 0.25, 0.3, 0.375, 0.4]:
    W_ih = np.zeros((3*H, 3))
    W_hh = np.zeros((3*H, H))
    b_ih = np.zeros(3*H)
    b_hh = np.zeros(3*H)
    i = 22
    W_ih[2*H + i] = [val, 0.0, 0.0]
    b_hh[i] = 10.0
    b_hh[H + i] = -10.0
    V = np.zeros((4, H))
    c = np.array([-0.5, -0.5, 0.5, 1.0])
    V[1, 22] = -4.0
    np.savez(f'/work/test_gru_val_{val}.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved")
