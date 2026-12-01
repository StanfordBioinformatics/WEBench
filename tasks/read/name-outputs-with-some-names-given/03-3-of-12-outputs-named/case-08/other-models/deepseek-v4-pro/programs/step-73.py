# WHY: Compute dot products of linear filters with breed-specific feature templates to assign units within groups 1 and 2.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_body_template(body_color, body_shape='round', size='medium'):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if size == 'small':
        body_cy, body_cx, body_ry, body_rx = 42, 32, 12, 10
    elif size == 'large':
        body_cy, body_cx, body_ry, body_rx = 36, 32, 22, 18
    else:  # medium
        if body_shape == 'round':
            body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 16
        elif body_shape == 'sleek':
            body_cy, body_cx, body_ry, body_rx = 38, 32, 22, 12
        else:
            body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 14
    ellipse = ((yy-body_cy)**2 / body_ry**2 + (xx-body_cx)**2 / body_rx**2) < 1
    for ch in range(3):
        img[ch, ellipse] = body_color[ch]
    return img.ravel()

# Colors
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])
white = np.array([2.0, 2.0, 2.0])

# Group 1 cat features
# British Shorthair: round, blue-gray
bsh_body = make_body_template(blue_gray, 'round', 'medium')
# Russian Blue: sleek, blue-gray
rb_body = make_body_template(blue_gray, 'sleek', 'medium')
# Egyptian Mau: sleek, silver, spotted (we already have spotted feature)
mau_body = make_body_template(silver, 'sleek', 'medium')

# Dot products for group 1 units
print("Group 1 unit dot products with cat body templates:")
for u in [1,2,7]:
    dot_bsh = np.dot(filters_flat[u], bsh_body)
    dot_rb = np.dot(filters_flat[u], rb_body)
    dot_mau = np.dot(filters_flat[u], mau_body)
    print(f"Unit {u}: BSH={dot_bsh:.2f}, RB={dot_rb:.2f}, Mau={dot_mau:.2f}")

# Also spotted feature (from earlier, I had 'spots' feature)
spots_feature = np.load('/work/linear_filters.npy')? We'll recompute spots.
def make_spots():
    img = np.zeros((3,64,64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    black = np.array([-2.0, -2.0, -2.0])
    np.random.seed(42)
    for _ in range(50):
        r = np.random.randint(25,50)
        c = np.random.randint(12,52)
        spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
        for ch in range(3):
            img[ch, spot] = black[ch]
    return img.ravel()
spots = make_spots()
print("\nDot with spots (black spots on zero):")
for u in [1,2,7]:
    dot = np.dot(filters_flat[u], spots)
    print(f"Unit {u}: {dot:.2f}")

# Group 2 dog features
# Pom: small orange body
pom_body = make_body_template(orange, 'round', 'small')  # small size
# Shiba: medium red-tan with white chest? We'll do body only.
shiba_body = make_body_template(red_tan, 'round', 'medium')
# Wheaten: medium wheat body
wheat_body = make_body_template(wheat, 'round', 'medium')

# White chest feature (rect at bottom-center)
def make_white_chest():
    img = np.zeros((3,64,64), dtype=np.float64)
    img[:, 35:55, 22:42] = 2.0
    return img.ravel()
white_chest = make_white_chest()

# Floppy ears feature (from earlier)
floppy_ears = make_ears('floppy')  # we need make_ears function from earlier
def make_ears(ear_type='erect'):
    img = np.zeros((3,64,64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if ear_type == 'erect':
        circle1 = ((yy-10)**2 + (xx-22)**2) < 5**2
        circle2 = ((yy-10)**2 + (xx-42)**2) < 5**2
        mask = circle1 | circle2
    elif ear_type == 'floppy':
        ell1 = ((yy-14)**2 / 8**2 + (xx-22)**2 / 5**2) < 1
        ell2 = ((yy-14)**2 / 8**2 + (xx-42)**2 / 5**2) < 1
        mask = ell1 | ell2
    for ch in range(3):
        img[ch, mask] = 1.0
    return img.ravel()
floppy = make_ears('floppy')

print("\nGroup 2 unit dot products with dog body templates:")
for u in [9,10,11]:
    dot_pom = np.dot(filters_flat[u], pom_body)
    dot_shiba = np.dot(filters_flat[u], shiba_body)
    dot_wheat = np.dot(filters_flat[u], wheat_body)
    dot_wc = np.dot(filters_flat[u], white_chest)
    dot_floppy = np.dot(filters_flat[u], floppy)
    print(f"Unit {u}: Pom={dot_pom:.2f}, Shiba={dot_shiba:.2f}, Wheat={dot_wheat:.2f}, WhiteChest={dot_wc:.2f}, FloppyEars={dot_floppy:.2f}")
