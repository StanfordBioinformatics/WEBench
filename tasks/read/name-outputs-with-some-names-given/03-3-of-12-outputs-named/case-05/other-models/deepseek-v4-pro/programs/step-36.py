# WHY: Evaluate all partitions to find the best grouping and check robustness.
import numpy as np
from itertools import combinations

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def compute_optimal_g(u, steps=1000, lr=0.05):
    g = np.zeros(128)
    for t in range(steps):
        s = g @ fc1_w.T + fc1_b
        relu_grad = (s > 0).astype(np.float64)
        grad = fc1_w.T @ (fc2_w[u] * relu_grad)
        g += lr * grad
    return g

optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)

h_opt = np.maximum(optimal_g @ fc1_w.T + fc1_b, 0)
h_norm = np.linalg.norm(h_opt, axis=1, keepdims=True)
h_normed = h_opt / np.maximum(h_norm, 1e-10)
h_sim = h_normed @ h_normed.T

def group_score(group):
    if len(group) <= 1:
        return 0
    s = 0.0
    for i in range(len(group)):
        for j in range(i+1, len(group)):
            s += h_sim[group[i], group[j]]
    return s

unknown_units = [0,1,2,3,4,5,6,9,10]
scores = []
for x in unknown_units:
    rem1 = [u for u in unknown_units if u != x]
    for y, z in combinations(rem1, 2):
        rem2 = [u for u in rem1 if u not in (y, z)]
        for a,b,c in combinations(rem2, 3):
            group_A = [a,b,c]
            group_C = [u for u in rem2 if u not in group_A]
            if len(group_C) != 3:
                continue
            group_B = [7,8,x]
            group_D = [11,y,z]
            score = group_score(group_A) + group_score(group_B) + group_score(group_C) + group_score(group_D)
            scores.append((score, group_A, group_B, group_C, group_D))

scores.sort(key=lambda t: t[0], reverse=True)
print("Top 5 partitions by h_sim intra-group score:")
for rank, (score, A, B, C, D) in enumerate(scores[:5]):
    print(f"Rank {rank+1}: score={score:.4f}")
    print(f"  A: {A}")
    print(f"  B: {B} (must contain 7,8)")
    print(f"  C: {C}")
    print(f"  D: {D} (must contain 11)")

# Also compute using v_sim
v = fc2_w @ fc1_w
v_norm = np.linalg.norm(v, axis=1, keepdims=True)
v_normed = v / np.maximum(v_norm, 1e-10)
v_sim = v_normed @ v_normed.T

def group_score_v(group):
    if len(group) <= 1:
        return 0
    s = 0.0
    for i in range(len(group)):
        for j in range(i+1, len(group)):
            s += v_sim[group[i], group[j]]
    return s

scores_v = []
for x in unknown_units:
    rem1 = [u for u in unknown_units if u != x]
    for y, z in combinations(rem1, 2):
        rem2 = [u for u in rem1 if u not in (y, z)]
        for a,b,c in combinations(rem2, 3):
            group_A = [a,b,c]
            group_C = [u for u in rem2 if u not in group_A]
            if len(group_C) != 3:
                continue
            group_B = [7,8,x]
            group_D = [11,y,z]
            score = group_score_v(group_A) + group_score_v(group_B) + group_score_v(group_C) + group_score_v(group_D)
            scores_v.append((score, group_A, group_B, group_C, group_D))

scores_v.sort(key=lambda t: t[0], reverse=True)
print("\nTop 5 partitions by v_sim intra-group score:")
for rank, (score, A, B, C, D) in enumerate(scores_v[:5]):
    print(f"Rank {rank+1}: score={score:.4f}")
    print(f"  A: {A}")
    print(f"  B: {B}")
    print(f"  C: {C}")
    print(f"  D: {D}")
