# WHY: Load and analyze logits from pass 2 (16 random images) to see mean logit vector.
import numpy as np
data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']  # shape (16, 12)
print("Outputs shape:", outputs.shape)
mean_logit = np.mean(outputs, axis=0)
print("Mean logit per class:")
for i, val in enumerate(mean_logit):
    print(f"  {i}: {val:.4f}")
# Also compute covariance
cov = np.cov(outputs.T)
print("Covariance matrix diagonal:")
print(np.diag(cov))
# Principal component of the logits
U, S, Vt = np.linalg.svd(outputs - mean_logit, full_matrices=False)
print("Singular values of centered logits:", S)
print("First PC (in class space):", Vt[0])
