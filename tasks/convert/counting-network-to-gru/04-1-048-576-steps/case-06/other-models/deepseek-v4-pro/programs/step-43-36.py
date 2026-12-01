# WHY: Test mapping with z=1
W_ih = np.zeros((135,3))
W_ih[:45] = 10.0  # n
W_ih[45:90] = 10.0  # r
W_ih[90:135] = 10.0  # z
np.savez('/work/test_map2.npz', W_ih=W_ih, W_hh=np.zeros((135,45)), b_ih=np.zeros(135), b_hh=np.zeros(135), V=np.ones((4,45)), c=np.zeros(4))
print("Saved")
