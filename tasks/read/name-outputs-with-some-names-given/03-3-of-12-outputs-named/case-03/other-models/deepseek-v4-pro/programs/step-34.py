# WHY: Analyze conv1 filters for color bias to help identify cat breeds.
import numpy as np

conv1_w = W['conv1_w']  # (32, 3, 3, 5)
# Sum over spatial dimensions to get color channel importance per filter
color_weights = np.sum(np.abs(conv1_w), axis=(2,3))  # (32, 3)
print("Color weights (absolute sum) for each filter:")
for i in range(32):
    print(f" filter {i}: R={color_weights[i,0]:.4f}, G={color_weights[i,1]:.4f}, B={color_weights[i,2]:.4f}")

# Normalize to see relative color preference
color_norm = color_weights / (np.sum(color_weights, axis=1, keepdims=True) + 1e-10)
# Find filters that are strongly biased to one color
for c in range(3):
    strong = np.where(color_norm[:,c] > 0.5)[0]
    print(f"Filters with >50% weight on channel {c}: {strong}")
