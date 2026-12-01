# WHY: Compute the estimated healthy rows using sum conservation with flipped source rows scaled to target_norm.
import numpy as np

W2 = W['fc2_w']
target_norm = 0.9195646543438852  # median unaffected norm

groups = {
    'A': ([2,8,10], 3),
    'B': ([5,9,11], 6)
}

for gname, (src, tgt) in groups.items():
    S = np.sum(W2[[tgt] + src], axis=0)
    u_src = []
    for i in src:
        v = -W2[i]
        n = np.linalg.norm(v)
        if n > 1e-10:
            u = v / n * target_norm
        else:
            u = np.zeros(128)
        u_src.append(u)
    u_src_sum = np.sum(u_src, axis=0)
    u_tgt = S - u_src_sum
    n_tgt = np.linalg.norm(u_tgt)
    print(f"Group {gname}: u_tgt norm = {n_tgt:.4f}")
    # Compute cosine between u_tgt and each u_src
    for i, idx in enumerate(src):
        cos = np.dot(u_src[i], u_tgt) / (target_norm * n_tgt) if n_tgt > 1e-10 else 0
        print(f"  cos(u_src{idx}, u_tgt) = {cos:.4f}")
    print(f"  Sum of u_src + u_tgt equals S? norm diff = {np.linalg.norm(S - (u_src_sum + u_tgt)):.4e}")
