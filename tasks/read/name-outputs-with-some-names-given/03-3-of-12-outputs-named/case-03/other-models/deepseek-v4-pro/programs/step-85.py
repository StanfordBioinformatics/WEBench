# WHY: Visualize the spatial sensitivity maps for each unit (summed over colors) downsampled to 8x8 to see patterns.
import numpy as np

sens = np.load('/work/sensitivities.npy').reshape(12, 3, 64, 64)
spatial = np.sum(np.abs(sens), axis=1)  # (12, 64, 64)

# Downsample to 8x8 by averaging 8x8 blocks
spatial_8x8 = spatial.reshape(12, 8, 8, 8, 8).mean(axis=(2,4))
print("Spatial sensitivity maps (8x8):")
for u in range(12):
    print(f"\nUnit {u}:")
    # print as matrix with 2 decimals
    for i in range(8):
        row = ' '.join(f"{spatial_8x8[u,i,j]:.3f}" for j in range(8))
        print(f"  {row}")
