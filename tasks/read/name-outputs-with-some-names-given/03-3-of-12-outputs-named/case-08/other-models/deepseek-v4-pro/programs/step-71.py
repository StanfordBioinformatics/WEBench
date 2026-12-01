# WHY: Compute raw fc2_w centroid cosine similarities to decide cluster-to-group mapping.
import numpy as np

fc2_w = W['fc2_w']
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
norms[norms==0]=1
fc2_n = fc2_w / norms

clusters = {'A': [0,3,4], 'B': [1,2,7], 'C': [9,10,11], 'D': [5,6,8]}
centroids = {}
for name, units in clusters.items():
    c = np.mean(fc2_n[units], axis=0)
    centroids[name] = c / np.linalg.norm(c)

print("Raw fc2_w centroid cosine similarities:")
for n1 in ['A','B','C','D']:
    for n2 in ['A','B','C','D']:
        sim = np.dot(centroids[n1], centroids[n2])
        print(f"{n1}-{n2}: {sim:.4f}")

# Also look at the distances between individual units and the centroids to assign.
# For cluster B (units 1,2,7): which breeds? group 2 cats: 1 (British Shorthair), 2 (Egyptian Mau), 7 (Russian Blue).
# For cluster C (units 9,10,11): group 4 dogs: 5 (Pomeranian), 8 (Shiba Inu), 11 (Wheaten Terrier).
# We can try to assign within B and C by using the known cat and dog features.
