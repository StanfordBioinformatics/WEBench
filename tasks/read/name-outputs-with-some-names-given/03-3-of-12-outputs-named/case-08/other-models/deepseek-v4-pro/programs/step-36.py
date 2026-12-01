# WHY: Compute bottom-center patch means for units 9,10,11 to check for white chest preference.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
for u in [9,10,11]:
    f = filters[u]
    # bottom-center: rows 35-55, cols 22-42
    patch = f[:, 35:55, 22:42]
    mean_patch = patch.mean(axis=(1,2))
    print(f"Unit {u}: bottom-center patch mean R={mean_patch[0]:.4f}, G={mean_patch[1]:.4f}, B={mean_patch[2]:.4f}")
    # face-center: rows 10-25, cols 22-42
    face = f[:, 10:25, 22:42]
    mean_face = face.mean(axis=(1,2))
    print(f"  face-center patch mean R={mean_face[0]:.4f}, G={mean_face[1]:.4f}, B={mean_face[2]:.4f}")
