# WHY: Compute dot products of linear filters with breed-specific feature images to assign units within group B (cats) and group C (dogs).
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_body(shape='round', color=None):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'round':
        body = ((yy-38)**2 / 18**2 + (xx-32)**2 / 16**2) < 1
    elif shape == 'sleek':
        body = ((yy-38)**2 / 22**2 + (xx-32)**2 / 12**2) < 1
    elif shape == 'small':
        body = ((yy-42)**2 / 12**2 + (xx-32)**2 / 10**2) < 1
    for ch in range(3):
        img[ch, body] = color[ch]
    return img.ravel()

def make_ears(ear_type='erect'):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if ear_type == 'erect':
        mask = ((yy-10)**2 + (xx-22)**2) < 5**2 | ((yy-10)**2 + (xx-42)**2) < 5**2
    elif ear_type == 'floppy':
        mask = ((yy-14)**2 / 8**2 + (xx-22)**2 / 5**2) < 1 | ((yy-14)**2 / 8**2 + (xx-42)**2 / 5**2) < 1
    for ch in range(3):
        img[ch, mask] = 1.0
    return img.ravel()

def make_spots():
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    black = np.array([-2.0, -2.0, -2.0])
    np.random.seed(42)
    for _ in range(50):
        r = np.random.randint(25, 50)
        c = np.random.randint(12, 52)
        spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
        for ch in range(3):
            img[ch, spot] = black[ch]
    return img.ravel()

def make_white_chest():
    img = np.zeros((3, 64, 64), dtype=np.float64)
    img[:, 35:55, 22:42] = 2.0
    return img.ravel()

def make_texture(high_freq=True):
    np.random.seed(1)
    img = np.random.randn(3, 64, 64).astype(np.float64)
    if not high_freq:
        from scipy.ndimage import gaussian_filter
        img = gaussian_filter(img, sigma=3.0)
    return img.ravel()

# Colors
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])

# Templates for group B (cats): British Shorthair (round, blue, small ears), Russian Blue (sleek, blue, large ears), Egyptian Mau (sleek, silver, spots)
bsh_body = make_body('round', blue_gray)
rb_body = make_body('sleek', blue_gray)
mau_body = make_body('sleek', silver)
erect_ears = make_ears('erect')
floppy_ears = make_ears('floppy')
spots = make_spots()
# ear size: for small ears, use smaller circle? We'll approximate with dot product of erect ears (which are small) vs floppy (which are larger). But BSH has small ears, RB has large ears. We can create large_erect ears: larger radius.
large_erect = make_ears('erect') * 1.5? Actually make_ears uses fixed radius 5. We'll create another with radius 7.
def make_ears_size(radius=5):
    img = np.zeros((3,64,64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    mask = ((yy-10)**2 + (xx-22)**2) < radius**2 | ((yy-10)**2 + (xx-42)**2) < radius**2
    for ch in range(3):
        img[ch, mask] = 1.0
    return img.ravel()
small_ears = make_ears_size(4)
large_ears = make_ears_size(6)

print("Group B (cats) unit dot products:")
for u in [1,2,7]:
    dot_bsh = np.dot(filters_flat[u], bsh_body)
    dot_rb = np.dot(filters_flat[u], rb_body)
    dot_mau = np.dot(filters_flat[u], mau_body)
    dot_spots = np.dot(filters_flat[u], spots)
    dot_small_ears = np.dot(filters_flat[u], small_ears)
    dot_large_ears = np.dot(filters_flat[u], large_ears)
    print(f"Unit {u}: BSH={dot_bsh:.2f}, RB={dot_rb:.2f}, Mau={dot_mau:.2f}, spots={dot_spots:.2f}, small_ears={dot_small_ears:.2f}, large_ears={dot_large_ears:.2f}")

# Templates for group C (dogs): Pom (small, orange), Shiba (medium, red_tan, white chest), Wheaten (medium, wheat, floppy ears)
pom_body = make_body('small', orange)
shiba_body = make_body('round', red_tan)
wheat_body = make_body('round', wheat)
white_chest = make_white_chest()
high_texture = make_texture(True)
low_texture = make_texture(False)

print("\nGroup C (dogs) unit dot products:")
for u in [9,10,11]:
    dot_pom = np.dot(filters_flat[u], pom_body)
    dot_shiba = np.dot(filters_flat[u], shiba_body)
    dot_wheat = np.dot(filters_flat[u], wheat_body)
    dot_wc = np.dot(filters_flat[u], white_chest)
    dot_erect = np.dot(filters_flat[u], erect_ears)
    dot_floppy = np.dot(filters_flat[u], floppy_ears)
    dot_high = np.dot(filters_flat[u], high_texture)
    dot_low = np.dot(filters_flat[u], low_texture)
    print(f"Unit {u}: Pom={dot_pom:.2f}, Shiba={dot_shiba:.2f}, Wheat={dot_wheat:.2f}, WC={dot_wc:.2f}, Erect={dot_erect:.2f}, Floppy={dot_floppy:.2f}, HiTex={dot_high:.2f}, LoTex={dot_low:.2f}")

# Group D (large dogs): GSP (liver, white chest, floppy ears), Leonberger (golden, black mask, floppy ears), Staffie (red, white chest, erect ears)
# We'll also compute for units 5,6,8.
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
red = np.array([1.0, -1.0, -1.5])
gsp_body = make_body('round', liver)
leon_body = make_body('round', golden)
staffie_body = make_body('round', red)
# black mask: ellipse on face
def make_black_mask():
    img = np.zeros((3,64,64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    mask = ((yy-14)**2 + (xx-32)**2) < 7**2
    for ch in range(3):
        img[ch, mask] = -2.0
    return img.ravel()
black_mask = make_black_mask()

print("\nGroup D (large dogs) unit dot products:")
for u in [5,6,8]:
    dot_gsp = np.dot(filters_flat[u], gsp_body)
    dot_leon = np.dot(filters_flat[u], leon_body)
    dot_staffie = np.dot(filters_flat[u], staffie_body)
    dot_wc = np.dot(filters_flat[u], white_chest)
    dot_mask = np.dot(filters_flat[u], black_mask)
    dot_erect = np.dot(filters_flat[u], erect_ears)
    dot_floppy = np.dot(filters_flat[u], floppy_ears)
    print(f"Unit {u}: GSP={dot_gsp:.2f}, Leon={dot_leon:.2f}, Staffie={dot_staffie:.2f}, WC={dot_wc:.2f}, Mask={dot_mask:.2f}, Erect={dot_erect:.2f}, Floppy={dot_floppy:.2f}")
