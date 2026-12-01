# WHY: Test n=0.5, z=0.5
W_ih = np.zeros((135,3))
W_ih[:45] = 0.0  # n=0? Actually we want n = tanh(0.5) ≈ 0.462. Let's set W_ih[:45] = 0.5.
W_ih[:45] = 0.5
np.savez('/work/test_n05.npz', W_ih=W_ih, W_hh=np.zeros((135,45)), b_ih=np.zeros(135), b_hh=np.zeros(135), V=np.ones((4,45)), c=np.zeros(4))
print("Saved")
