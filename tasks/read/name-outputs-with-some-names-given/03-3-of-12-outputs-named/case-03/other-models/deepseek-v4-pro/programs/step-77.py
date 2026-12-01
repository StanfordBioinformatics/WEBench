# WHY: Compute the maximum absolute cross-correlation between each unit's input sensitivity and each conv1 filter.
import numpy as np
from scipy.signal import correlate

sens = np.load('/work/sensitivities.npy').reshape(12, 3, 64, 64)
conv1_w = W['conv1_w']  # (32, 3, 3, 5)

# For each unit and filter, compute the maximum absolute cross-correlation (valid mode)
# across all spatial positions.
filter_importance = np.zeros((12, 32))
for u in range(12):
    grad = sens[u]  # (3, 64, 64)
    for f in range(32):
        w = conv1_w[f]  # (3, 3, 5)
        max_val = 0
        for c in range(3):
            # 2D cross-correlation
            corr = correlate(grad[c], w[c], mode='valid', method='fft')
            max_val = max(max_val, np.max(np.abs(corr)))
        filter_importance[u, f] = max_val
    print(f"Unit {u} done")

print("Filter importance shape:", filter_importance.shape)
np.save('/work/filter_importance.npy', filter_importance)
