# WHY: Compute regional sums of linear filters to identify breed-specific preferences for white chest, dark face, spots, etc.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

def regional_stats(f, y0, y1, x0, x1):
    patch = f[:, y0:y1, x0:x1]  # (3, h, w)
    sum_per_channel = patch.sum(axis=(1,2))  # (3,)
    total_sum = patch.sum()
    return sum_per_channel, total_sum

# Regions:
chest_region = (35, 55, 22, 42)  # bottom-center (chest)
face_region = (10, 25, 22, 42)    # top-center (face)
paws_region = (50, 62, 22, 42)    # bottom (paws)
body_region = (25, 50, 18, 46)    # body area
ear_left = (6, 16, 18, 28)       # left ear
ear_right = (6, 16, 36, 46)      # right ear

print("Chest region (35-55,22-42) channel sums:")
for u in range(12):
    s, t = regional_stats(filters[u], *chest_region)
    print(f"Unit {u}: R={s[0]:.4f}, G={s[1]:.4f}, B={s[2]:.4f}, total={t:.4f}")

print("\nFace region (10-25,22-42) channel sums:")
for u in range(12):
    s, t = regional_stats(filters[u], *face_region)
    print(f"Unit {u}: R={s[0]:.4f}, G={s[1]:.4f}, B={s[2]:.4f}, total={t:.4f}")

print("\nPaws region (50-62,22-42) channel sums:")
for u in range(12):
    s, t = regional_stats(filters[u], *paws_region)
    print(f"Unit {u}: R={s[0]:.4f}, G={s[1]:.4f}, B={s[2]:.4f}, total={t:.4f}")

# Also compute sum of absolute values in these regions (energy)
print("\nChest region absolute sum:")
for u in range(12):
    patch = filters[u, :, 35:55, 22:42]
    abs_sum = np.abs(patch).sum()
    print(f"Unit {u}: {abs_sum:.4f}")
