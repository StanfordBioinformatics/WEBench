# WHY: Set only rows 45..89 to 10
W_ih = np.zeros((135,3))
W_ih[45:90] = 10.0
np.savez('/work/test_r_only.npz', W_ih=W_ih, W_hh=np.zeros((135,45)), b_ih=np.zeros(135), b_hh=np.zeros(135), V=np.ones((4,45)), c=np.zeros(4))
print("Saved")
