# WHY: Compare corrected OptApprox2 with Avg+log2 on the 16 random h from pass_1 using ideal merged logits as reference.
import numpy as np
from scipy.special import logsumexp

# Load pass_1 data
data1 = np.load('/work/pass_1.npz')
h = data1['source__fc1']
source_logits = data1['source__outputs']

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
n_classes = 10
ideal_merged = np.zeros((16, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(source_logits[:, [i, j]], axis=1)
ideal_pred = np.argmax(ideal_merged, axis=1)

# Load candidates
opt2 = np.load('/work/answer_opt_approx2.npz')
W_opt2 = opt2['new_fc2_w']
b_opt2 = opt2['new_fc2_b']

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])

def evaluate(W, b, name):
    logits = h @ W.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_pred)
    # MSE of centered logits vs ideal centered
    logits_c = logits - np.mean(logits, axis=1, keepdims=True)
    ideal_c = ideal_merged - np.mean(ideal_merged, axis=1, keepdims=True)
    mse = np.mean((logits_c - ideal_c)**2)
    print(f"{name}: acc={acc:.4f}, MSE={mse:.6f}, preds={pred}")

evaluate(W_avg, b_avg, "Avg+log2")
evaluate(W_opt2, b_opt2, "OptApprox2")
