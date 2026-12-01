# WHY: Compute similarity of each unit to the mean of known dog units to identify cat units.
import numpy as np

fc2_w = W['fc2_w']
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

dog_units = [2, 4, 5]  # Pom, Saint Bernard, Pit Bull
dog_mean = np.mean(fc2_n[dog_units], axis=0)
dog_mean = dog_mean / np.linalg.norm(dog_mean)

print("Similarity of each unit to dog mean:")
for i in range(12):
    sim = np.dot(fc2_n[i], dog_mean)
    print(f" unit {i}: {sim:.4f}")

# Also compute similarity to the mean of all units except the candidate cat ones?
# Let's do a 2-means clustering to separate cats and dogs.
from scipy.cluster.vq import kmeans2
centroids, labels = kmeans2(fc2_n, 2, minit='++', seed=42)
print("\n2-means clustering labels:", labels)
# One cluster should contain the known dogs; the other the cats?
