# WHY: compute effective linear weight matrix W_eff = fc2_w @ fc1_w and analyze
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc1_w = W['fc1_w']  # 128x128
fc1_b = W['fc1_b']  # 128
fc2_b = W['fc2_b']  # 12

W_eff = fc2_w @ fc1_w  # 12x128
b_eff = fc2_w @ fc1_b + fc2_b  # 12

print("W_eff shape:", W_eff.shape)
print("b_eff:", b_eff)

# Gram matrix of rows of W_eff
G = W_eff @ W_eff.T
print("\nGram matrix of W_eff rows (similarities):")
print(G)

# Normalized cosine similarity
norms = np.sqrt(np.diag(G))
cos_sim = G / np.outer(norms, norms + 1e-10)
print("\nCosine similarity of W_eff rows:")
print(cos_sim)
