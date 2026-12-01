# WHY: Combine all previous pass outputs to compute a robust correlation matrix between output units.
import numpy as np

outputs_list = []
for fname in ['/work/pass_1.npz', '/work/pass_2.npz', '/work/pass_3.npz']:
    data = np.load(fname)
    outputs_list.append(data['source__outputs'])
all_outputs = np.concatenate(outputs_list, axis=0)  # (40, 12)
print("All outputs shape:", all_outputs.shape)

# Correlation of output units across the 40 inputs
corr = np.corrcoef(all_outputs.T)
print("\nCorrelation matrix of output units across 40 inputs:")
print(np.round(corr, 3))

# Also compute Euclidean distance between normalized response profiles
normed = all_outputs - all_outputs.mean(axis=0, keepdims=True)
norms = np.linalg.norm(normed, axis=0, keepdims=True)
norms[norms == 0] = 1
normed /= norms
dist = np.linalg.norm(normed.T[:, None, :] - normed.T[None, :, :], axis=2)
print("\nEuclidean distance between response profiles:")
print(np.round(dist, 3))
