# WHY: Compute correlation matrix of logits from pass 2 (16 random inputs) to see if units cluster similarly.
import numpy as np

outputs = np.load('/work/pass_2.npz')['source__outputs']  # (16, 12)
print("Outputs shape:", outputs.shape)

# Correlation matrix
corr = np.corrcoef(outputs, rowvar=False)
print("Correlation matrix (across 16 random inputs):")
print(np.array_str(corr, precision=3, suppress_small=True))

# Also compute pairwise distances in output space (standardized)
from scipy.spatial.distance import pdist, squareform
std = np.std(outputs, axis=0)
# Avoid division by zero
std[std < 1e-8] = 1.0
norm_out = (outputs - np.mean(outputs, axis=0)) / std
corr2 = (norm_out.T @ norm_out) / (norm_out.shape[0] - 1)
print("\nCorrelation matrix (computed manually):")
print(np.array_str(corr2, precision=3, suppress_small=True))

# Let's also see the mean output for each unit across these random inputs
print("\nMean logit for each unit:")
for i in range(12):
    print(f" unit {i}: mean={np.mean(outputs[:,i]):.4f}, std={np.std(outputs[:,i]):.4f}")
