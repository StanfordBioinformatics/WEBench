# WHY: Compute centroid similarities between clusters in effective weight space to assign groups to cats/dogs.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # 12x128

# Normalize for cosine similarity
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms == 0] = 1
W_eff_n = W_eff / norms

clusters = {
    'A': [0,3,4],
    'B': [1,2,7],
    'C': [9,10,11],
    'D': [5,6,8]
}

centroids = {}
for name, units in clusters.items():
    centroids[name] = np.mean(W_eff_n[units], axis=0)
    centroids[name] /= np.linalg.norm(centroids[name])

print("Cosine similarities between cluster centroids:")
for name1 in ['A','B','C','D']:
    for name2 in ['A','B','C','D']:
        sim = np.dot(centroids[name1], centroids[name2])
        print(f"  {name1}-{name2}: {sim:.4f}")

# Also compute Euclidean distances
print("\nEuclidean distances:")
for name1 in ['A','B','C','D']:
    for name2 in ['A','B','C','D']:
        dist = np.linalg.norm(centroids[name1] - centroids[name2])
        print(f"  {name1}-{name2}: {dist:.4f}")
