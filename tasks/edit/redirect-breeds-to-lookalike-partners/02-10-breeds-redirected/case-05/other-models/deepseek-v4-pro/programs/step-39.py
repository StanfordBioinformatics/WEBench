# WHY: Compute Mahalanobis distance between source and target weight vectors (using estimated sigma2).
import numpy as np

fc2_w = W['fc2_w']
sigma2 = 0.039966
redirect = W['redirect']

print("Mahalanobis distance^2 between source and target means:")
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    diff = fc2_w[t] - fc2_w[s]
    dist2 = sigma2 * np.sum(diff**2)
    print(f"  {s:2d} -> {t:2d}: dist^2 = {dist2:.4f}")
