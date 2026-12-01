# WHY: Split the 17 points into batches of 8 and 1 to stay within sample cap.
import numpy as np

points = np.load('/work/unique_points.npy')
print("Total points:", len(points))
for i in range(0, len(points), 8):
    batch = points[i:i+8]
    np.save(f'/work/ubatch_{i//8}.npy', batch)
    print(f"Batch {i//8}: {len(batch)} points")
