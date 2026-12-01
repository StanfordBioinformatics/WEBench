# WHY: Set rows 90..134 to 10
W_ih = np.zeros((3*H, 3))
W_ih[90:135] = 10.0
np.savez('/work/test_n90.npz', W_ih=W_ih, W_hh=np.zeros((3*H,H)), b_ih=np.zeros(3*H), b_hh=np.zeros(3*H), V=np.ones((4,H)), c=np.zeros(4))
print("Saved")
