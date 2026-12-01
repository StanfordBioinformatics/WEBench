# WHY: Compute cosine similarities between target class weight vectors for original, bias_opt, and full_lp.
import numpy as np

fc2_w = W['fc2_w']
redirect = W['redirect'].astype(int)
src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}
targets = sorted(target_to_src.keys())

def compute_cosines(weights):
    n = len(targets)
    cos_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                w_i = weights[targets[i]]
                w_j = weights[targets[j]]
                cos = np.dot(w_i, w_j) / (np.linalg.norm(w_i) * np.linalg.norm(w_j))
                cos_matrix[i, j] = cos
    return cos_matrix

print("Original target weight cosines:")
orig_cos = compute_cosines(fc2_w)
for i, t1 in enumerate(targets):
    for j, t2 in enumerate(targets):
        if i < j:
            print(f"  {t1}-{t2}: {orig_cos[i,j]:.4f}")

# Load bias_opt
data_bo = np.load('/work/answer_bias_opt.npz')
w_bo = data_bo['new_fc2_w']
print("\nBias_opt target weight cosines:")
bo_cos = compute_cosines(w_bo)
for i, t1 in enumerate(targets):
    for j, t2 in enumerate(targets):
        if i < j:
            print(f"  {t1}-{t2}: {bo_cos[i,j]:.4f}")

# Load full_lp
data_fl = np.load('/work/answer_full_lp.npz')
w_fl = data_fl['new_fc2_w']
print("\nFull_lp target weight cosines:")
fl_cos = compute_cosines(w_fl)
for i, t1 in enumerate(targets):
    for j, t2 in enumerate(targets):
        if i < j:
            print(f"  {t1}-{t2}: {fl_cos[i,j]:.4f}")

# Maximum absolute cosine (excluding self)
print("\nMax cosine (absolute) for original:", np.max(np.abs(orig_cos - np.eye(len(targets)))))
print("Max cosine (absolute) for bias_opt:", np.max(np.abs(bo_cos - np.eye(len(targets)))))
print("Max cosine (absolute) for full_lp:", np.max(np.abs(fl_cos - np.eye(len(targets)))))
