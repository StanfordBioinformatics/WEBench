# WHY: Compare z-scores (margin / std) for different candidates on the proxy means to select the best.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966
mu = sigma2 * fc2_w

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = sorted(source_to_target.values())

# LDA parameters
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
K_orig = coeff[1]  # = log(1/20) + C
log_prior_new = np.log(2/20)
log_prior_orig = np.log(1/20)

def compute_z_scores(new_w, new_b, name):
    min_z = np.inf
    for j in range(20):
        y = source_to_target.get(j, j)
        w_y = new_w[y]
        b_y = new_b[y]
        for k in range(20):
            if k == y or new_b[k] < -999:
                continue
            w_k = new_w[k]
            b_k = new_b[k]
            diff_w = w_y - w_k
            diff_b = b_y - b_k
            mean_diff = np.dot(diff_w, mu[j]) + diff_b
            std_diff = np.sqrt(sigma2 * np.sum(diff_w**2))
            if std_diff > 0:
                z = mean_diff / std_diff
                if z < min_z:
                    min_z = z
    print(f"{name}: worst-case z = {min_z:.6f}")
    return min_z

# Candidate average LDA
new_w_avg = np.zeros_like(fc2_w)
new_b_avg = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w_avg[t] = w_new
    new_b_avg[t] = -0.5 * sigma2 * np.sum(w_new**2) + K_orig + np.log(2)
for s in sources:
    new_w_avg[s] = 0.0
    new_b_avg[s] = -1000.0
compute_z_scores(new_w_avg, new_b_avg, "Average LDA")

# Candidate sum LDA
new_w_sum = np.zeros_like(fc2_w)
new_b_sum = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = fc2_w[t] + fc2_w[s]
    new_w_sum[t] = w_new
    new_b_sum[t] = -0.5 * sigma2 * np.sum(w_new**2) + K_orig + np.log(2)
for s in sources:
    new_w_sum[s] = 0.0
    new_b_sum[s] = -1000.0
compute_z_scores(new_w_sum, new_b_sum, "Sum LDA")

# Candidate answer (optimized alphas + LP biases)
ans = np.load('/work/answer.npz')
new_w_ans = ans['new_fc2_w']
new_b_ans = ans['new_fc2_b']
compute_z_scores(new_w_ans, new_b_ans, "Answer (opt alphas + LP)")

# Candidate final (average weights + LP biases)
fin = np.load('/work/candidate_final.npz')
new_w_fin = fin['new_fc2_w']
new_b_fin = fin['new_fc2_b']
compute_z_scores(new_w_fin, new_b_fin, "Final (avg + LP)")

# Also compute z-scores for the original network (source) on the original classes? Not needed.
