# WHY: Create simple ear shape feature images and compute dot products with linear filters to infer ear shape preference.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_ears(ear_type='erect'):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if ear_type == 'erect':
        # two small circles at top
        circle1 = ((yy-10)**2 + (xx-22)**2) < 5**2
        circle2 = ((yy-10)**2 + (xx-42)**2) < 5**2
        mask = circle1 | circle2
    elif ear_type == 'floppy':
        # two ellipses hanging down
        ell1 = ((yy-14)**2 / 8**2 + (xx-22)**2 / 5**2) < 1
        ell2 = ((yy-14)**2 / 8**2 + (xx-42)**2 / 5**2) < 1
        mask = ell1 | ell2
    for ch in range(3):
        img[ch, mask] = 1.0  # positive white
    return img.ravel()

erect = make_ears('erect')
floppy = make_ears('floppy')

# Dot products
print("Erect ears dot product:")
for u in range(12):
    dot = np.dot(filters_flat[u], erect)
    print(f"Unit {u}: {dot:.2f}")
print("\nFloppy ears dot product:")
for u in range(12):
    dot = np.dot(filters_flat[u], floppy)
    print(f"Unit {u}: {dot:.2f}")
print("\nDifference (erect - floppy):")
for u in range(12):
    diff = np.dot(filters_flat[u], erect) - np.dot(filters_flat[u], floppy)
    print(f"Unit {u}: {diff:.2f}")
