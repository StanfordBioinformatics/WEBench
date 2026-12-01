# WHY: Compute cosine similarities and stats of fc2 weight vectors to detect merged groups.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
normed = fc2_w / norms
cos_sim = normed @ normed.T

print("Cosine similarity matrix:")
print(np.array2string(cos_sim, precision=3, suppress_small=True, max_line_width=120))

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for g, idxs in groups.items():
    print(f"\nGroup {g}:")
    for i in idxs:
        print(f"  Unit {i}: bias={fc2_b[i]:.4f}, norm={norms[i,0]:.4f}")
    sub = cos_sim[np.ix_(idxs, idxs)]
    print(f"  Within-group cosine sim:\n{sub}")

print("\nEuclidean distances between normalized vectors (dist < 0.5):")
for i in range(12):
    for j in range(i+1,12):
        dist = np.linalg.norm(normed[i] - normed[j])
        if dist < 0.5:
            print(f"  {i}-{j}: {dist:.3f}")
