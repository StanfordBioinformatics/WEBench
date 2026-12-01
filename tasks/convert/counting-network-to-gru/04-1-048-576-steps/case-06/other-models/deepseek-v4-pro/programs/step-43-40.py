# WHY: Set z biases to -10, n W_ih to 10
W_ih = np.zeros((135,3))
W_ih[:45] = 10.0  # n
b_hh = np.zeros(135)
b_hh[90:135] = -10.0  # z bias
np.savez('/work/test_n_z_bias.npz', W_ih=W_ih, W_hh=np.zeros((135,45)), b_ih=np.zeros(135), b_hh=b_hh, V=np.ones((4,45)), c=np.zeros(4))
print("Saved")
