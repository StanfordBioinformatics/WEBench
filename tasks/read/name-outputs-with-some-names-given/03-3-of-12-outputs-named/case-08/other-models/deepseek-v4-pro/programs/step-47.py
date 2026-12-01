# WHY: Create feature templates and compute dot products with linear filters to infer breed characteristics.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_feature_image(shape, color, position=None):
    # shape: 'rect' or 'ellipse'
    # color: (R,G,B) in standardized space
    # position: (y0,y1,x0,x1) for rect, or (cy,cx,ry,rx) for ellipse
    img = np.zeros((3,64,64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'rect':
        y0,y1,x0,x1 = position
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    elif shape == 'ellipse':
        cy,cx,ry,rx = position
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
    for ch in range(3):
        img[ch, mask] = color[ch]
    return img.ravel()

# Define colors
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])
red = np.array([1.0, -1.0, -1.5])
golden = np.array([0.6, -0.2, -1.4])
liver = np.array([-0.1, -0.8, -1.4])
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])

features = []
names = []

# 1. White chest (rect bottom center)
features.append(make_feature_image('rect', white, (35, 55, 22, 42)))
names.append('white_chest')

# 2. White paws (two rects at bottom)
img = np.zeros((3,64,64), dtype=np.float64)
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
paw1 = (yy >= 50) & (yy < 62) & (xx >= 22) & (xx < 30)
paw2 = (yy >= 50) & (yy < 62) & (xx >= 34) & (xx < 42)
img[:, paw1] = white[:, None]
img[:, paw2] = white[:, None]
features.append(img.ravel())
names.append('white_paws')

# 3. White chin (ellipse on face)
features.append(make_feature_image('ellipse', white, (24, 32, 3, 3)))
names.append('white_chin')

# 4. Black face mask (ellipse on face)
features.append(make_feature_image('ellipse', black, (16, 32, 6, 6)))
names.append('black_mask')

# 5. Spots (random small dark spots on body)
np.random.seed(0)
img = np.zeros((3,64,64), dtype=np.float64)
for _ in range(60):
    r = np.random.randint(25, 52)
    c = np.random.randint(10, 54)
    spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
    img[:, spot] = black[:, None]
features.append(img.ravel())
names.append('spots')

# 6. Solid blue-gray body (ellipse)
features.append(make_feature_image('ellipse', blue_gray, (38, 32, 18, 14)))
names.append('solid_blue')

# 7. Solid silver body
features.append(make_feature_image('ellipse', silver, (38, 32, 18, 14)))
names.append('solid_silver')

# 8. Golden body (ellipse)
features.append(make_feature_image('ellipse', golden, (38, 32, 18, 14)))
names.append('golden_body')

# 9. Red body (ellipse)
features.append(make_feature_image('ellipse', red, (38, 32, 18, 14)))
names.append('red_body')

# 10. Liver body
features.append(make_feature_image('ellipse', liver, (38, 32, 18, 14)))
names.append('liver_body')

# 11. Small size (body ellipse smaller)
features.append(make_feature_image('ellipse', red, (42, 32, 12, 10)))
names.append('small_body')

# 12. Large size (body ellipse larger)
features.append(make_feature_image('ellipse', golden, (36, 32, 22, 18)))
names.append('large_body')

# 13. High frequency texture (noise)
np.random.seed(1)
img = np.random.randn(3,64,64).astype(np.float64) * 1.0
features.append(img.ravel())
names.append('high_freq_texture')

# 14. Low frequency texture (smoothed noise)
from scipy.ndimage import gaussian_filter
img = np.random.randn(3,64,64).astype(np.float64)
img = gaussian_filter(img, sigma=4.0)
features.append(img.ravel())
names.append('low_freq_texture')

features = np.array(features)  # (num_features, 12288)
print("Features shape:", features.shape)

# Compute dot products
dot = filters_flat @ features.T  # 12 x num_features
print("Dot products between filters and features:")
for i, name in enumerate(names):
    print(f"\n{name}:")
    for u in range(12):
        print(f"  Unit {u}: {dot[u,i]:.4f}")
