# WHY: For each group, test each breed as candidate target; compute separation of target row from mean of others, and within-other similarities.
import numpy as np

fc2_w = np.array(W['fc2_w'])
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    rows = fc2_w[idxs]  # 4,128
    for t in range(4):
        target_idx = idxs[t]
        other_idx = idxs[:t] + idxs[t+1:]
        target_row = rows[t]
        other_rows = rows[np.arange(4) != t]
        mean_other = np.mean(other_rows, axis=0)
        diff = target_row - mean_other
        diff_norm = np.linalg.norm(diff)
        # cosine between target and mean other
        cos_t_m = np.dot(target_row, mean_other) / (np.linalg.norm(target_row) * np.linalg.norm(mean_other) + 1e-10)
        # average cosine among others
        cos_others = []
        for i in range(3):
            for j in range(i+1,3):
                cos_others.append(np.dot(other_rows[i], other_rows[j]) / (np.linalg.norm(other_rows[i]) * np.linalg.norm(other_rows[j]) + 1e-10))
        avg_cos_others = np.mean(cos_others)
        # average cosine between target and others
        cos_t_others = []
        for i in range(3):
            cos_t_others.append(np.dot(target_row, other_rows[i]) / (np.linalg.norm(target_row) * np.linalg.norm(other_rows[i]) + 1e-10))
        avg_cos_t_others = np.mean(cos_t_others)
        print(f"  Target candidate {target_idx}: diff_norm={diff_norm:.4f}, cos(target, mean_other)={cos_t_m:.4f}, avg cos among others={avg_cos_others:.4f}, avg cos target-others={avg_cos_t_others:.4f}, bias={W['fc2_b'][target_idx]:.6f}")
