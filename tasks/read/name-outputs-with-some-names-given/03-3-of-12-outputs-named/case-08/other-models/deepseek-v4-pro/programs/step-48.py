# WHY: Compute ear vs body color difference in linear filters to detect colorpoint pattern.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

def region_mean(f, y0, y1, x0, x1):
    patch = f[:, y0:y1, x0:x1]
    return patch.mean(axis=(1,2))  # (3,)

body_region = (25, 50, 18, 46)
ear_left_region = (6, 16, 18, 28)
ear_right_region = (6, 16, 36, 46)
face_region = (10, 25, 22, 42)

for u in range(12):
    body = region_mean(filters[u], *body_region)
    ear_left = region_mean(filters[u], *ear_left_region)
    ear_right = region_mean(filters[u], *ear_right_region)
    ears = (ear_left + ear_right) / 2
    diff = ears - body
    # Also face vs body
    face = region_mean(filters[u], *face_region)
    face_diff = face - body
    print(f"Unit {u}: ear-body diff R={diff[0]:.4f}, G={diff[1]:.4f}, B={diff[2]:.4f} | face-body diff R={face_diff[0]:.4f}, G={face_diff[1]:.4f}, B={face_diff[2]:.4f}")
