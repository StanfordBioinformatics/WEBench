# WHY: Load the results from pass 1 and compute correlations between unit logits.
import numpy as np

# Load pass 1 results
pass1 = np.load('/work/pass_1.npz')
print("Keys in pass_1:", list(pass1.keys()))
outputs = pass1['source__outputs']  # (6, 12)
print("Outputs shape:", outputs.shape)
print("Outputs:")
print(np.array_str(outputs, precision=4, suppress_small=True))

# Compute correlation matrix of the 12 units across the 6 inputs
corr = np.corrcoef(outputs, rowvar=False)
print("\nCorrelation matrix (across 6 inputs):")
print(np.array_str(corr, precision=3, suppress_small=True))

# Also compute covariance
cov = np.cov(outputs, rowvar=False)
print("\nCovariance matrix:")
print(np.array_str(cov, precision=3, suppress_small=True))
