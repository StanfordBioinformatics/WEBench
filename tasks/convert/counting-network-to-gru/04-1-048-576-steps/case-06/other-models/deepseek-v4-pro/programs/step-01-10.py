# WHY: Create a dummy candidate GRU
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V = np.zeros((4, H))
c = np.zeros(4)
np.savez('/work/dummy.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved dummy.npz")
