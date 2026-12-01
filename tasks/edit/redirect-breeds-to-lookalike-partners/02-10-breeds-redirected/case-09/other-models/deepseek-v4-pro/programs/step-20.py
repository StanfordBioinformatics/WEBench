# WHY: Grid search over alpha for each target class, then LP for biases to maximize minimum margin.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

n_classes = 20
dim = 128
M = 1e6

src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}
targets = sorted(target_to_src.keys())
n_targets = len(targets)

# Prototypes: original w_i
protos = fc2_w

# Precompute dot products between all original weight vectors
D = protos @ protos.T  # (20,20)

# Base additive weights (alpha=1) and biases
def compute_E_with_alpha(alpha_arr):
    new_w = np.zeros_like(fc2_w)
    new_b = np.zeros_like(fc2_b)
    for s in src_target.keys():
        new_w[s] = 0.0
        new_b[s] = -M
    for i, t in enumerate(targets):
        s = target_to_src[t]
        alpha = alpha_arr[i]
        new_w[t] = fc2_w[t] + alpha * fc2_w[s]
        new_b[t] = fc2_b[t] + fc2_b[s]  # initial bias before LP
    # Compute prototype logits E
    E = protos @ new_w.T + new_b[None, :]  # (20,20)
    return E, new_w, new_b

# LP: given base E, optimize biases for target classes to maximize margin m
def optimize_biases(E_base, new_w_base, new_b_base):
    # Variables: delta_b for each target, and margin m
    var_idx = {t: i for i, t in enumerate(targets)}
    m_idx = n_targets
    n_vars = n_targets + 1
    
    A_rows = []
    b_rows = []
    
    for i in range(n_classes):
        d = src_target.get(i, i)
        for j in target_list:
            if j == d:
                continue
            base_diff = E_base[i, d] - E_base[i, j]
            row = np.zeros(n_vars)
            row[m_idx] = 1.0
            row[var_idx[d]] = -1.0
            row[var_idx[j]] = 1.0
            A_rows.append(row)
            b_rows.append(base_diff)
    
    A_ub = np.array(A_rows)
    b_ub = np.array(b_rows)
    
    bounds = []
    for t in targets:
        bounds.append((-0.5, 0.5))
    bounds.append((None, None))
    
    c = np.zeros(n_vars)
    c[m_idx] = -1.0
    
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
        m_opt = res.x[m_idx]
        delta_b = {t: res.x[var_idx[t]] for t in targets}
        new_b = new_b_base.copy()
        for t, db in delta_b.items():
            new_b[t] += db
        return m_opt, new_b, delta_b
    else:
        return -np.inf, None, None

# For speed, we can pre-filter j's: only target classes matter for constraints because source classes have bias -M and thus won't be max. But we should include all classes j != d. Actually, source classes have logit = -M + dot(0, proto) = -M, so they are never max. So we can restrict j to target classes only (plus maybe preserved non-target? Wait, there are classes that are neither source nor target? Let's check.
all_src = set(src_target.keys())
all_tgt = set(targets)
preserved = [i for i in range(20) if i not in all_src and i not in all_tgt]
print("Preserved classes (neither source nor target):", preserved)
# Actually, every class is either source or target because the redirect list has 10 pairs, covering 10 source and 10 target? Wait, there are 20 classes total. 10 redirect pairs means 10 sources and 10 targets. Are there any classes that are both? No, because redirect pairs are disjoint? They could be overlapping if a target is also a source? Let's check the pairs:
# 15->19, 16->17, 18->14, 7->2, 5->6, 10->13, 12->11, 9->0, 8->3, 4->1.
# Sources: 15,16,18,7,5,10,12,9,8,4 (10 classes)
# Targets: 19,17,14,2,6,13,11,0,3,1 (10 classes)
# All 20 classes are covered. So there are no preserved classes that are neither. So all classes are either source or target. Good.
# So for constraints, we only need to consider j in targets, because source classes have -M bias and will never be the max (unless all target logits are even smaller? But we can ensure target logits are > -M).
# However, we also need to consider that for a prototype i, the desired d is always a target. So the competing classes are all other targets.
target_list = targets

# Grid search over alpha
alpha_range = np.linspace(0.5, 2.0, 7)  # 7 values per target -> 7^10 too large
# Instead, we can optimize alpha for each target independently? The margins are coupled, but we can do a greedy or iterative search.
# Let's start with alpha=1 for all, then try to adjust each target's alpha while keeping others fixed, and iterate.
best_alphas = np.ones(n_targets)
best_margin = -np.inf

for iteration in range(5):
    improved = False
    for idx, t in enumerate(targets):
        # Try different alpha for this target
        candidate_margins = []
        for a in alpha_range:
            alphas = best_alphas.copy()
            alphas[idx] = a
            E_base, new_w_base, new_b_base = compute_E_with_alpha(alphas)
            m_opt, _, _ = optimize_biases(E_base, new_w_base, new_b_base)
            candidate_margins.append(m_opt)
        best_a = alpha_range[np.argmax(candidate_margins)]
        if candidate_margins[np.argmax(candidate_margins)] > best_margin:
            best_alphas[idx] = best_a
            best_margin = candidate_margins[np.argmax(candidate_margins)]
            improved = True
        print(f"  iter {iteration}, target {t}: best alpha={best_a:.2f}, margin={candidate_margins[np.argmax(candidate_margins)]:.4f}")
    if not improved:
        break

print("\nBest alphas:", best_alphas)
print("Best margin:", best_margin)

# Compute final weights with best alphas and optimize biases
E_base, new_w_base, new_b_base = compute_E_with_alpha(best_alphas)
m_opt, new_b_opt, delta_b = optimize_biases(E_base, new_w_base, new_b_base)
print("Final margin after bias opt:", m_opt)
print("Delta biases:", delta_b)

# Evaluate full E
E_final = protos @ new_w_base.T + new_b_opt[None, :]
print("\nFinal prototype margins:")
min_margin = np.inf
for i in range(20):
    d = src_target.get(i, i)
    row = E_final[i]
    desired_logit = row[d]
    others = np.delete(row, d)
    max_other = np.max(others)
    margin = desired_logit - max_other
    if margin < min_margin:
        min_margin = margin
    other_class = np.argmax(others)
    if other_class >= d: other_class += 1
    print(f" i={i:2d}: desired={d:2d}, logit={desired_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
print(f"Minimum margin: {min_margin:.4f}")

# Save
np.savez('/work/answer_alpha_lp.npz', new_fc2_w=new_w_base, new_fc2_b=new_b_opt)
print("Saved answer_alpha_lp.npz")
