# WHY: Create inputs from linear filters and run EXECUTE to see cross-unit responses.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
# Scale each filter to have max absolute value of 1.0 (to stay in typical input range)
filters_scaled = np.zeros_like(filters)
for u in range(12):
    f = filters[u]
    max_abs = np.max(np.abs(f))
    if max_abs > 0:
        filters_scaled[u] = f / max_abs
    else:
        filters_scaled[u] = f

# Flatten
inputs_flat = filters_scaled.reshape(12, -1)
print("Inputs shape:", inputs_flat.shape)
print("Max abs value:", np.max(np.abs(inputs_flat)))

np.save('/work/filter_inputs.npy', inputs_flat)
print("Saved filter inputs to /work/filter_inputs.npy")
