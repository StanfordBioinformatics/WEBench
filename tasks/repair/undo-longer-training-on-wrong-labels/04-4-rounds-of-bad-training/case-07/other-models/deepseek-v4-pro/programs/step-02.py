# WHY: examine fc2_w rows for similarity patterns that might indicate mislabeling effects
import numpy as np

fc2_w = W['fc2_w']  # 12x128
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]
# Compute pairwise cosine similarity
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
normed = fc2_w / (norms + 1e-10)
sim = normed @ normed.T
print("Pairwise cosine similarity of fc2_w rows:")
print(sim)

# Also look at fc2_b
print("fc2_b:", W['fc2_b'])

# Look at fc1_w: maybe some directions are amplified
fc1_w = W['fc1_w']  # 128x128
# SVD of fc1_w
U, S, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("Top 12 singular values of fc1_w:", S[:12])
print("Top 12 singular values of fc2_w:", np.linalg.svd(fc2_w, full_matrices=False)[1])
