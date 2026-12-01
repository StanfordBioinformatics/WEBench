# WHY: Set all b_hh to 10
b_hh = np.ones(135) * 10.0
np.savez('/work/test_bhh10.npz', W_ih=np.zeros((135,3)), W_hh=np.zeros((135,45)), b_ih=np.zeros(135), b_hh=b_hh, V=np.ones((4,45)), c=np.zeros(4))
print("Saved")
