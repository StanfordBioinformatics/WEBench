# WHY: Inspect the synthetic LR candidate's weights and biases.
import numpy as np

syn = np.load('/work/answer_synthetic_lr.npz')
W_syn = syn['new_fc2_w']
b_syn = syn['new_fc2_b']
print("W_syn norms:", np.linalg.norm(W_syn, axis=1))
print("b_syn:", b_syn)

# Compare with Avg+log2
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
print("W_avg norms:", np.linalg.norm(W_avg, axis=1))
print("b_avg:", b_avg)
print("Ratio W_syn / W_avg:", np.linalg.norm(W_syn, axis=1) / np.linalg.norm(W_avg, axis=1))
