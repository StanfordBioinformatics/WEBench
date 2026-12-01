# WHY: compute statistics for candidates A, B, C, D, E to select best
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]
all_affected = group1 + group2

def compute_stats(new_W, new_b, name):
    print(f"\n{name}:")
    # Norms
    norms = [np.linalg.norm(new_W[i]) for i in range(12)]
    print("Norms:", [f"{n:.3f}" for n in norms])
    # Within-group avg absolute dot
    def avg_abs_dot(group):
        dots = []
        for i in range(len(group)):
            for j in range(i+1, len(group)):
                a, b = group[i], group[j]
                dots.append(abs(np.dot(new_W[a], new_W[b])))
        return np.mean(dots)
    print(f"  avg abs dot group1: {avg_abs_dot(group1):.4f}")
    print(f"  avg abs dot group2: {avg_abs_dot(group2):.4f}")
    unaff_dot = avg_abs_dot(unaff_idx)
    print(f"  avg abs dot unaff: {unaff_dot:.4f}")
    # Biases
    print("Biases:", [f"{new_b[i]:.4f}" for i in range(12)])
    # Zero-input logits using fc1_b (h_zero)
    h_zero = np.maximum(0, fc1_b)
    logits = new_W @ h_zero + new_b
    print("Zero-input logits:", [f"{l:.4f}" for l in logits])
    return logits

# Source
print("=== Source ===")
compute_stats(fc2_w, fc2_b, "Source")

# Candidate A: least-norm orthogonalize, scale norms, keep biases
A = np.zeros((6, 12, 128))
b = np.zeros(6)
row_idx = 0
for t, mis_list in [(9, [0,5,6]), (3, [4,8,11])]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        A[row_idx, i, :] = rt
        A[row_idx, t, :] += ri
        b[row_idx] = -np.dot(rt, ri)
        row_idx += 1
A_2d = A.reshape(6, -1)
AAT = A_2d @ A_2d.T
d_flat = A_2d.T @ np.linalg.solve(AAT, b)
d = d_flat.reshape(12, 128)
new_W_A = fc2_w + d
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])
for i in all_affected:
    n = np.linalg.norm(new_W_A[i])
    if n > 0:
        new_W_A[i] = new_W_A[i] / n * target_norm
new_b_A = fc2_b.copy()
compute_stats(new_W_A, new_b_A, "Candidate A")

# Candidate B: same as A but biases = mean of unaffected biases
new_b_B = fc2_b.copy()
mean_b_unaff = np.mean(fc2_b[unaff_idx])
for i in all_affected:
    new_b_B[i] = mean_b_unaff
compute_stats(new_W_A, new_b_B, "Candidate B")

# Candidate G: least-norm orthogonalize, scale norms, biases unchanged from source but scaled to match unaffected range?
# Actually let's try a candidate H: only scale norms to target, no orthogonalization, biases unchanged
new_W_H = fc2_w.copy()
for i in all_affected:
    n = np.linalg.norm(new_W_H[i])
    if n > 0:
        new_W_H[i] = new_W_H[i] / n * target_norm
new_b_H = fc2_b.copy()
compute_stats(new_W_H, new_b_H, "Candidate H (only norm scale)")

# Candidate I: least-norm orthogonalize, scale norms, biases adjusted to make zero-input logits equal to mean of unaffected zero-input logits from source
logits_zero_source = np.array([-1.9525842762354975, -3.7458968828498316, 0.11445937296796757, -0.7269295614632951, -4.803613229355047, -2.1869245495643437, -1.2683092794611206, -2.5341615575488206, -5.894908340411959, 3.9642496283674884, -0.6602669132993136, -4.961087878461163])
target_logit = np.mean(logits_zero_source[unaff_idx])
h_zero = np.maximum(0, fc1_b)
new_b_I = fc2_b.copy()
for i in all_affected:
    current_logit = np.dot(new_W_A[i], h_zero) + new_b_I[i]
    new_b_I[i] += target_logit - current_logit
compute_stats(new_W_A, new_b_I, "Candidate I (A + bias to target logit)")

# Candidate J: A but biases adjusted to match mean of unaffected biases in a way that preserves relative differences among affected? Actually just use A with biases unchanged.
