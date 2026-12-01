# WHY: Compute linear filter dot products with simple feature templates to assign breeds within groups.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def make_template(shape, color=None, position=None):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'rect':
        y0, y1, x0, x1 = position
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    elif shape == 'circle':
        cy, cx, r = position
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
    elif shape == 'ellipse':
        cy, cx, ry, rx = position
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
    for ch in range(3):
        img[ch, mask] = color[ch]
    return img.ravel()

# Templates
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])

# White chest: rectangle at bottom center
white_chest = make_template('rect', white, (35, 55, 22, 42))
# White paws: two small rectangles at bottom
white_paws = np.zeros((3,64,64), dtype=np.float64)
white_paws[:, 52:62, 22:30] = 2.0
white_paws[:, 52:62, 34:42] = 2.0
white_paws = white_paws.ravel()
# Black mask: circle on face
black_mask = make_template('circle', black, (14, 32, 7))
# Spots: random small circles (fixed seed)
np.random.seed(42)
spots_img = np.zeros((3,64,64), dtype=np.float64)
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
for _ in range(50):
    r = np.random.randint(25, 50)
    c = np.random.randint(12, 52)
    spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
    spots_img[:, spot] = black[:, None]
spots = spots_img.ravel()
# Floppy ears: ellipses at sides
floppy_ears = np.zeros((3,64,64), dtype=np.float64)
ear1 = ((yy-14)**2 / 8**2 + (xx-22)**2 / 5**2) < 1
ear2 = ((yy-14)**2 / 8**2 + (xx-42)**2 / 5**2) < 1
floppy_ears[:, ear1 | ear2] = 1.0
floppy_ears = floppy_ears.ravel()
# Erect ears: circles at top
erect_ears = make_template('circle', np.array([1.0,1.0,1.0]), (10, 22, 5))
erect_ears2 = make_template('circle', np.array([1.0,1.0,1.0]), (10, 42, 5))
erect_ears_total = erect_ears + erect_ears2  # approximate
# Small size: body ellipse smaller
small_body = make_template('ellipse', np.array([1.0,1.0,1.0]), (42, 32, 12, 10))
# Large size: body ellipse larger
large_body = make_template('ellipse', np.array([1.0,1.0,1.0]), (36, 32, 24, 18))

# Compute dot products for all units
print("Unit dot products with feature templates:")
print("Unit\tWhiteChest\tWhitePaws\tBlackMask\tSpots\tFloppyEars\tErectEars\tSmallBody\tLargeBody")
for u in range(12):
    wc = np.dot(filters_flat[u], white_chest)
    wp = np.dot(filters_flat[u], white_paws)
    bm = np.dot(filters_flat[u], black_mask)
    sp = np.dot(filters_flat[u], spots)
    fe = np.dot(filters_flat[u], floppy_ears)
    ee = np.dot(filters_flat[u], erect_ears_total)
    sb = np.dot(filters_flat[u], small_body)
    lb = np.dot(filters_flat[u], large_body)
    print(f"{u}\t{wc: .2f}\t{wp: .2f}\t{bm: .2f}\t{sp: .2f}\t{fe: .2f}\t{ee: .2f}\t{sb: .2f}\t{lb: .2f}")
