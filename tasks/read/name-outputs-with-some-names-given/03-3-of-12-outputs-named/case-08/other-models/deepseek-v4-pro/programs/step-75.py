# WHY: Compute dot products of linear filters with breed-specific feature templates to assign units within groups.
import numpy as np
from scipy.ndimage import gaussian_filter

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_body(shape='round', color=None, center_y=38, center_x=32, size_scale=1.0):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'round':
        ry, rx = 18 * size_scale, 16 * size_scale
    elif shape == 'sleek':
        ry, rx = 22 * size_scale, 12 * size_scale
    elif shape == 'small':
        ry, rx = 12, 10
        center_y, center_x = 42, 32
    else:
        ry, rx = 18, 14
    body = ((yy - center_y)**2 / ry**2 + (xx - center_x)**2 / rx**2) < 1
    for ch in range(3):
        img[ch, body] = color[ch]
    return img.ravel()

def make_ears(radius=5, center_y=10, center_x_left=22, center_x_right=42, shape='circle'):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'circle':
        mask = ((yy - center_y)**2 + (xx - center_x_left)**2) < radius**2 | \
               ((yy - center_y)**2 + (xx - center_x_right)**2) < radius**2
    else:  # floppy: ellipse
        mask = ((yy - (center_y + 4))**2 / (radius*1.6)**2 + (xx - center_x_left)**2 / (radius)**2) < 1 | \
               ((yy - (center_y + 4))**2 / (radius*1.6)**2 + (xx - center_x_right)**2 / (radius)**2) < 1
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
        spot = ((yy - r)**2 + (xx - c)**2) < 2.5**2
        for ch in range(3):
            img[ch, spot] = black[ch]
    return img.ravel()

def make_white_chest():
    img = np.zeros((3, 64, 64), dtype=np.float64)
    img[:, 35:55, 22:42] = 2.0
    return img.ravel()

def make_black_mask():
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    mask = ((yy - 14)**2 + (xx - 32)**2) < 7**2
    for ch in range(3):
        img[ch, mask] = -2.0
    return img.ravel()

def make_texture(high_freq=True):
    np.random.seed(1)
    img = np.random.randn(3, 64, 64).astype(np.float64)
    if not high_freq:
        img = gaussian_filter(img, sigma=3.0)
    return img.ravel()

# Colors
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
red = np.array([1.0, -1.0, -1.5])

# Templates
bsh_body = make_body('round', blue_gray)
rb_body = make_body('sleek', blue_gray)
mau_body = make_body('sleek', silver)
spots = make_spots()
small_ears = make_ears(radius=4, shape='circle')
large_ears = make_ears(radius=6, shape='circle')
floppy_ears = make_ears(radius=5, shape='floppy')
white_chest = make_white_chest()
black_mask = make_black_mask()
hi_tex = make_texture(True)
lo_tex = make_texture(False)

# Group B (cats): units 1,2,7
print("Group B (cats) dot products:")
for u in [1, 2, 7]:
    d_bsh = np.dot(filters_flat[u], bsh_body)
    d_rb = np.dot(filters_flat[u], rb_body)
    d_mau = np.dot(filters_flat[u], mau_body)
    d_spots = np.dot(filters_flat[u], spots)
    d_se = np.dot(filters_flat[u], small_ears)
    d_le = np.dot(filters_flat[u], large_ears)
    print(f"Unit {u}: BSH={d_bsh:7.2f}, RB={d_rb:7.2f}, Mau={d_mau:7.2f}, spots={d_spots:7.2f}, smallEars={d_se:7.2f}, largeEars={d_le:7.2f}")

# Group C (dogs): units 9,10,11
pom_body = make_body('small', orange)
shiba_body = make_body('round', red_tan)
wheat_body = make_body('round', wheat)
print("\nGroup C (dogs) dot products:")
for u in [9, 10, 11]:
    d_pom = np.dot(filters_flat[u], pom_body)
    d_shiba = np.dot(filters_flat[u], shiba_body)
    d_wheat = np.dot(filters_flat[u], wheat_body)
    d_wc = np.dot(filters_flat[u], white_chest)
    d_erect = np.dot(filters_flat[u], large_ears)  # large_ears approximates erect ears
    d_floppy = np.dot(filters_flat[u], floppy_ears)
    d_hi = np.dot(filters_flat[u], hi_tex)
    d_lo = np.dot(filters_flat[u], lo_tex)
    print(f"Unit {u}: Pom={d_pom:7.2f}, Shiba={d_shiba:7.2f}, Wheat={d_wheat:7.2f}, WC={d_wc:7.2f}, Erect={d_erect:7.2f}, Floppy={d_floppy:7.2f}, HiTex={d_hi:7.2f}, LoTex={d_lo:7.2f}")

# Group D (large dogs): units 5,6,8
gsp_body = make_body('round', liver, center_y=36, center_x=32, size_scale=1.2)  # larger
leon_body = make_body('round', golden, center_y=36, center_x=32, size_scale=1.3)  # giant
staffie_body = make_body('round', red, center_y=36, center_x=32, size_scale=1.1)  # muscular
print("\nGroup D (large dogs) dot products:")
for u in [5, 6, 8]:
    d_gsp = np.dot(filters_flat[u], gsp_body)
    d_leon = np.dot(filters_flat[u], leon_body)
    d_staff = np.dot(filters_flat[u], staffie_body)
    d_wc = np.dot(filters_flat[u], white_chest)
    d_mask = np.dot(filters_flat[u], black_mask)
    d_erect = np.dot(filters_flat[u], large_ears)
    d_floppy = np.dot(filters_flat[u], floppy_ears)
    print(f"Unit {u}: GSP={d_gsp:7.2f}, Leon={d_leon:7.2f}, Staff={d_staff:7.2f}, WC={d_wc:7.2f}, Mask={d_mask:7.2f}, Erect={d_erect:7.2f}, Floppy={d_floppy:7.2f}")
