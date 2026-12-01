# WHY: Analyze logit correlations from random noise inputs.
import numpy as np
data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']  # 16 x 12
print("Mean logits per class:")
mean_logits = np.mean(outputs, axis=0)
for i in range(12):
    print(f"  {i}: {mean_logits[i]:.4f}")
print("\nLogit correlation matrix:")
corr = np.corrcoef(outputs, rowvar=False)
print(np.array2string(corr, precision=2, suppress_small=True))
print("\nCovariance matrix:")
cov = np.cov(outputs, rowvar=False)
print(np.array2string(cov, precision=3, suppress_small=True))
