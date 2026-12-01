# WHY: Final verification of the average+log2 candidate weights and biases.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

V_avg = np.zeros((K, 128))
b_avg = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    V_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    b_avg[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

# Check the saved answer
ans = np.load('/work/answer.npz')
print("Keys:", list(ans.keys()))
print("W shape:", ans['new_fc2_w'].shape, "dtype:", ans['new_fc2_w'].dtype)
print("b shape:", ans['new_fc2_b'].shape, "dtype:", ans['new_fc2_b'].dtype)
print("W close to V_avg:", np.allclose(ans['new_fc2_w'], V_avg))
print("b close to b_avg:", np.allclose(ans['new_fc2_b'], b_avg))
print("Max absolute diff W:", np.max(np.abs(ans['new_fc2_w'] - V_avg)))
print("Max absolute diff b:", np.max(np.abs(ans['new_fc2_b'] - b_avg)))
