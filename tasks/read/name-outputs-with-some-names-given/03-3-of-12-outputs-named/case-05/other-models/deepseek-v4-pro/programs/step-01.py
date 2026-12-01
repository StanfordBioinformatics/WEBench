# WHY: Explore the given weights to understand the structure of fc2_w rows and their similarities.
import numpy as np

# W is preloaded; we can list keys
print("Keys in W:", list(W.keys()))

# Load the main arrays
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']  # (12,)
names_onehot = W['names_onehot']  # (12, 30)

print("fc2_w shape:", fc2_w.shape)
print("fc2_b:", fc2_b)
print("known_units:", known_units)

# Compute pairwise cosine similarities between rows of fc2_w
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
normed = fc2_w / np.maximum(norms, 1e-10)
sim = normed @ normed.T
print("Cosine similarity matrix:")
print(np.round(sim, 3))

# Also compute Euclidean distances
# ...

# Look at the groups from known_units: unit 7 -> breed 6 (Pomeranian), unit 8 -> breed 11 (Wheaten), unit 11 -> breed 9 (Scottish Terrier)
# Breeds and groups:
# group 1 (cats): 0 Abyssinian, 1 Bengal, 3 Maine Coon
# group 2: 6 Pomeranian, 10 Shiba Inu, 11 Wheaten Terrier
# group 3: 2 Great Pyrenees, 7 Pug, 8 Samoyed
# group 4: 4 Miniature Pinscher, 5 Newfoundland, 9 Scottish Terrier

# Let's see if units 7 and 8 are similar, and what other units are similar to them.
print("\nSimilarity of unit 7 (Pomeranian) with others:", sim[7])
print("Similarity of unit 8 (Wheaten) with others:", sim[8])
print("Similarity of unit 11 (Scottish Terrier) with others:", sim[11])
