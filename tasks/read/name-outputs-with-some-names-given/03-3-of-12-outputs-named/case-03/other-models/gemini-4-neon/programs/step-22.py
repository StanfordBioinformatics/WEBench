# WHY: Generate Pass 7 (16 controlled probes separating American Bulldog vs English Setter via spot-scale sweep and clean anatomy, plus PitBull/Havanese/Wheaten calibration)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def grass_bg(seed=700, with_sky=False):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(1.6, 0.7))
    f = 0.55*(n1/n1.std()) + 0.45*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([86, 128, 56])[None, None, :] * (1 - 0.32*grad) + np.array([50, 88, 32])[None, None, :] * (0.32*grad)
    img = base + f[:, :, None] * np.array([16, 22, 11])[None, None, :]
    if with_sky:
        top = np.clip((18 - Y) / 10.0, 0, 1)[:, :, None]
        sky = np.array([175, 192, 185])[None, None, :] + (n1/n1.std())[:, :, None] * 10.0
        img = img * (1 - 0.65*top) + sky * (0.65*top)
    return img

def indoor_bg(seed=750):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.2)
    f = 0.70*(n1/n1.std()) + 0.30*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([164, 152, 140])[None, None, :] * (1 - 0.30*grad) + np.array([112, 100, 88])[None, None, :] * (0.30*grad)
    return base + f[:, :, None] * 12.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.55):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def rect_mask(x0, y0, x1, y1, blur=0.8):
    m = ((Xg >= x0) & (Xg <= x1) & (Y >= y0) & (Y <= y1)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def fur_tex(amp=10.0, sx=0.85, sy=0.95, seed=710):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy*2.5, sx*2.5))
    f = 0.65*(n1/n1.std()) + 0.35*(n2/n2.std())
    return (f * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.07 - 0.26 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def add_dog_face(img, cx=32, ex_off=7.0, ey=25.5, er=2.1, eye_col=(24, 18, 14),
                 ny=33.0, nr=3.0, nose_col=(22, 18, 18), tongue=False,
                 jowl_lines=False, bangs_col=None, bangs_tex=None):
    for sx in [-1, 1]:
        em = ellipse_mask(cx + sx * ex_off, ey, er, er * 0.9, blur=0.4)
        img = paint(img, em, eye_col)
        cm = ellipse_mask(cx + sx * ex_off - 0.6, ey - 0.6, 0.7, 0.7, blur=0.25)
        img = paint(img, cm, (245, 248, 255))
    if bangs_col is not None:
        bm = ellipse_mask(cx, ey - 2.6, ex_off + 3.5, 2.5, blur=0.8)
        img = paint(img, bm, bangs_col, bangs_tex)
    if jowl_lines:
        img = paint(img, ellipse_mask(cx, ey - 4.5, 1.0, 4.2, blur=0.5), (170, 162, 158))
        img = paint(img, ellipse_mask(cx - 5.8, ny + 4.8, 4.6, 1.3, angle=0.28, blur=0.5), (36, 28, 28))
        img = paint(img, ellipse_mask(cx + 5.8, ny + 4.8, 4.6, 1.3, angle=-0.28, blur=0.5), (36, 28, 28))
    nm = ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.45)
    img = paint(img, nm, nose_col)
    if tongue:
        img = paint(img, ellipse_mask(cx, ny + 4.0, nr * 2.1, 2.2, blur=0.45), (40, 22, 22))
        img = paint(img, ellipse_mask(cx, ny + 6.8, nr * 1.3, 3.6, blur=0.5), (218, 108, 125))
    else:
        img = paint(img, ellipse_mask(cx, ny + 3.0, nr * 1.3, 0.9, blur=0.45), (36, 28, 26))
    return img

def make_spots_by_scale(sigma_field, thresh_quantile=0.22, dark_rgb=(32, 34, 38), base_rgb=(242, 240, 238), soft=0.55, seed=720):
    # Generates random spots of EXACT spatial scale sigma_field with EXACT dark area fraction = thresh_quantile!
    r = np.random.default_rng(seed)
    field = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=sigma_field)
    thr = np.quantile(field, thresh_quantile)
    # Smooth sigmoid around threshold so edges are photographic, NOT binary aliasing!
    w = 1.0 / (1.0 + np.exp((field - thr) / (soft * field.std() + 1e-8)))
    return np.array(base_rgb)[None, None, :] * (1 - w[:, :, None]) + np.array(dark_rgb)[None, None, :] * w[:, :, None]

imgs = []

# === BLOCK 1 (0..5): CONTROLLED SPOT-SCALE SWEEP ON IDENTICAL WHITE DOG SILHOUETTE & GRASS BG ===
def sweep_dog(coat, long_ears=False):
    im = grass_bg(701)
    m_body = ellipse_mask(32, 54, 21, 16, blur=0.8)
    if long_ears:
        m_ears = np.maximum(ellipse_mask(16, 32, 6.4, 14.5, angle=0.1, blur=0.7),
                            ellipse_mask(48, 32, 6.4, 14.5, angle=-0.1, blur=0.7))
        m_head = ellipse_mask(32, 27, 13.0, 14.5, blur=0.7)
    else:
        m_ears = np.maximum(ellipse_mask(16, 26, 5.5, 9.5, angle=0.22, blur=0.7),
                            ellipse_mask(48, 26, 5.5, 9.5, angle=-0.22, blur=0.7))
        m_head = ellipse_mask(32, 27, 15.5, 14.0, blur=0.7)
    dist = np.sqrt((Xg - 32)**2 + (Y - 26)**2) / 17.0
    shade = (1.06 - 0.22 * np.clip(dist, 0, 1.4)**1.5)[:, :, None]
    m_all = np.maximum.reduce([m_body, m_ears, m_head])[:, :, None]
    im = im * (1 - m_all) + (coat * shade) * m_all
    im = add_dog_face(im, ex_off=6.6 if not long_ears else 5.8, ey=25.5, er=2.1, ny=33.5 if not long_ears else 35.0, nr=2.9)
    return im

t_nat = fur_tex(10.0, 0.85, 0.95, seed=711)
# 00: Pure white smooth dog (0% spots)
imgs.append(sweep_dog(np.full((64, 64, 3), 240.0) + t_nat))
# 01: Fine ticking (sigma=0.85, 22% dark, soft natural photographic speckles - EngSetter!)
imgs.append(sweep_dog(make_spots_by_scale(0.85, 0.22, (34, 36, 40), (242, 241, 239), soft=0.45, seed=721)))
# 02: Medium mottling/speckles (sigma=1.8, 22% dark - EngSetter belton mottling!)
imgs.append(sweep_dog(make_spots_by_scale(1.8, 0.22, (34, 36, 40), (242, 241, 239), soft=0.35, seed=722)))
# 03: LARGE SOLID BLACK PATCHES (sigma=6.5, 22% dark - American Bulldog!)
imgs.append(sweep_dog(make_spots_by_scale(6.5, 0.22, (34, 36, 40), (242, 241, 239), soft=0.18, seed=723) + t_nat * 0.7))
# 04: LARGE SOLID BROWN PATCHES (sigma=6.5, 22% brown - American Bulldog!)
imgs.append(sweep_dog(make_spots_by_scale(6.5, 0.22, (125, 78, 40), (242, 241, 239), soft=0.18, seed=723) + t_nat * 0.7))
# 05: Pure white WITH LONG SETTER EARS & ELONGATED MUZZLE (anatomy only, 0% spots!)
imgs.append(sweep_dog(np.full((64, 64, 3), 240.0) + fur_tex(12.0, 0.75, 2.2, seed=712), long_ears=True))

# === BLOCK 2 (6..11): CLEAN NATURAL-PHOTO ANATOMY: AMERICAN BULLDOG (6..8) vs ENGLISH SETTER (9..11) ===
# 06: AmBulldog clean close-up on grass (pure white broad blocky head, strong wrinkles/flews, pink mouth/tongue, small folded ears)
im = grass_bg(702)
im = paint(im, ellipse_mask(32, 55, 24, 15, blur=0.8), (242, 240, 236), t_nat, (32, 52, 24))
im = paint(im, ellipse_mask(14, 21, 5.0, 7.2, angle=0.38, blur=0.7), (225, 218, 214), t_nat)
im = paint(im, ellipse_mask(50, 21, 5.0, 7.2, angle=-0.38, blur=0.7), (225, 218, 214), t_nat)
im = paint(im, ellipse_mask(32, 28, 18.5, 14.8, blur=0.8), (246, 244, 240), t_nat, (32, 25, 19))
im = paint(im, ellipse_mask(32, 35, 12.2, 6.2, blur=1.0), (234, 210, 206), t_nat)
im = add_dog_face(im, ex_off=8.5, ey=24.5, er=2.1, ny=31.5, nr=3.7, tongue=True, jowl_lines=True)
imgs.append(im)

# 07: AmBulldog close-up with classic ONE brown-brindle eye/ear patch + dark collar
im = grass_bg(703)
im = paint(im, ellipse_mask(32, 55, 24, 15, blur=0.8), (242, 240, 236), t_nat, (32, 52, 24))
im = paint(im, ellipse_mask(32, 44, 16.5, 3.0, blur=0.6), (35, 30, 30))
im = paint(im, ellipse_mask(14, 21, 5.0, 7.2, angle=0.38, blur=0.7), (225, 218, 214), t_nat)
im = paint(im, ellipse_mask(50, 21, 5.0, 7.2, angle=-0.38, blur=0.7), (125, 82, 46), t_nat)
im = paint(im, ellipse_mask(32, 28, 18.5, 14.8, blur=0.8), (246, 244, 240), t_nat, (32, 25, 19))
im = paint(im, ellipse_mask(42, 24, 7.5, 6.5, blur=0.9), (122, 78, 42), t_nat)
im = paint(im, ellipse_mask(32, 35, 12.2, 6.2, blur=1.0), (234, 210, 206), t_nat)
im = add_dog_face(im, ex_off=8.5, ey=24.5, er=2.1, ny=31.5, nr=3.7, tongue=True, jowl_lines=True)
imgs.append(im)

# 08: AmBulldog sitting front-3/4 on grass (wide muscular white chest, thick white front legs, blocky white head, pink tongue)
im = grass_bg(704, with_sky=True)
# broad muscular chest & thick wide front legs
im = paint(im, ellipse_mask(32, 45, 15.5, 12.0, blur=0.8), (244, 242, 238), t_nat, (32, 43, 16))
im = paint(im, rect_mask(21, 46, 27, 60, blur=0.7), (240, 238, 234), t_nat)
im = paint(im, rect_mask(37, 46, 43, 60, blur=0.7), (240, 238, 234), t_nat)
# dark patch on side/haunch
im = paint(im, ellipse_mask(46, 49, 6.5, 8.0, blur=0.8), (110, 72, 40), t_nat)
# blocky head
im = paint(im, ellipse_mask(21, 20, 3.6, 5.2, angle=0.35, blur=0.6), (225, 220, 216), t_nat)
im = paint(im, ellipse_mask(43, 20, 3.6, 5.2, angle=-0.35, blur=0.6), (110, 72, 40), t_nat)
im = paint(im, ellipse_mask(32, 24, 12.0, 10.0, blur=0.8), (246, 244, 240), t_nat, (32, 23, 12))
im = add_dog_face(im, ex_off=5.4, ey=22.5, er=1.6, ny=27.5, nr=2.6, tongue=True, jowl_lines=True)
imgs.append(im)

# 09: EngSetter clean close-up head on grass (soft realistic blue-belton ticking, long narrow face, long silky black drooping ears)
im = grass_bg(705)
coat_es = make_spots_by_scale(0.95, 0.24, (42, 44, 50), (242, 242, 244), soft=0.55, seed=724)
m_bh = np.maximum(ellipse_mask(32, 54, 19, 16, blur=0.9), ellipse_mask(32, 27, 12.2, 14.8, blur=0.8))
im = im * (1 - m_bh[:, :, None]) + coat_es * m_bh[:, :, None]
t_silk = fur_tex(12.0, 0.75, 2.8, seed=713)
im = paint(im, ellipse_mask(16, 33, 6.5, 15.0, angle=0.08, blur=0.8), (30, 32, 38), t_silk)
im = paint(im, ellipse_mask(48, 33, 6.5, 15.0, angle=-0.08, blur=0.8), (30, 32, 38), t_silk)
im = add_dog_face(im, ex_off=5.5, ey=25.0, er=2.1, ny=35.5, nr=2.8)
imgs.append(im)

# 10: EngSetter classic pointing/standing side-profile in green field (soft blue-belton ticking, outstretched feathered flag tail, feathered legs/chest, long black ear, long muzzle)
im = grass_bg(706, with_sky=True)
coat_es2 = make_spots_by_scale(0.95, 0.24, (45, 48, 54), (244, 244, 246), soft=0.55, seed=725)
m = ellipse_mask(34, 34, 15.5, 6.8, blur=0.8)
m = np.maximum(m, ellipse_mask(31, 40, 11.5, 4.5, blur=1.2)) # silky belly feathering
m = np.maximum(m, rect_mask(46, 29, 60, 34, blur=0.9))       # straight pointing tail
m = np.maximum(m, ellipse_mask(54, 35, 6.0, 3.2, blur=1.1))  # tail feathering
for lx in [22, 26, 43, 47]:
    m = np.maximum(m, rect_mask(lx-1.6, 38, lx+1.6, 56, blur=0.7))
m = np.maximum(m, ellipse_mask(16, 23, 6.5, 5.5, blur=0.7))
m = np.maximum(m, ellipse_mask(9, 25, 5.2, 2.6, blur=0.6))   # long pointing snout
im = im * (1 - m[:, :, None]) + coat_es2 * m[:, :, None]
im = paint(im, ellipse_mask(19, 27, 3.5, 8.2, blur=0.7), (32, 34, 40), t_silk)
im = paint(im, ellipse_mask(14, 22, 1.2, 1.1, blur=0.35), (20, 15, 12))
im = paint(im, ellipse_mask(5.2, 25, 1.5, 1.3, blur=0.35), (18, 16, 18))
imgs.append(im)

# 11: EngSetter ORANGE BELTON clean close-up head on grass (soft warm orange ticking, long narrow face, long orange-speckled feathered ears)
im = grass_bg(707)
coat_eso = make_spots_by_scale(0.95, 0.26, (195, 115, 48), (244, 240, 234), soft=0.55, seed=726)
m_bh = np.maximum(ellipse_mask(32, 54, 19, 16, blur=0.9), ellipse_mask(32, 27, 12.2, 14.8, blur=0.8))
m_e = np.maximum(ellipse_mask(16, 33, 6.5, 15.0, angle=0.08, blur=0.8),
                 ellipse_mask(48, 33, 6.5, 15.0, angle=-0.08, blur=0.8))
m_all = np.maximum(m_bh, m_e)[:, :, None]
im = im * (1 - m_all) + coat_eso * m_all
im = paint(im, m_e * 0.45, (185, 108, 44), t_silk)
im = add_dog_face(im, ex_off=5.5, ey=25.0, er=2.1, eye_col=(42, 26, 14), ny=35.5, nr=2.8)
imgs.append(im)

# === BLOCK 3 (12..15): CLEAN NATURAL CALIBRATION: PITBULL*, HAVANESE, WHEATEN ===
# 12: Pit Bull* (KNOWN u5) realistic golden-fawn red-nose close-up outdoors
im = grass_bg(708)
t_pb = fur_tex(11.0, 0.8, 0.85, seed=714)
im = paint(im, ellipse_mask(32, 55, 22, 16, blur=0.7), (168, 118, 72), t_pb, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 9.5, 13.0, blur=0.8), (244, 242, 238), t_pb)
im = paint(im, ellipse_mask(14, 20, 5.5, 4.0, angle=-0.32, blur=0.6), (150, 100, 58), t_pb)
im = paint(im, ellipse_mask(50, 20, 5.5, 4.0, angle=0.32, blur=0.6), (150, 100, 58), t_pb)
im = paint(im, ellipse_mask(32, 28, 17.0, 13.5, blur=0.7), (176, 126, 78), t_pb, (32, 26, 17))
im = paint(im, ellipse_mask(32, 23, 2.4, 9.0, blur=0.7), (244, 242, 238)) # thin white forehead stripe
im = add_dog_face(im, ex_off=8.0, ey=25.0, er=2.1, eye_col=(85, 58, 28), ny=31.5, nr=3.4, nose_col=(115, 62, 48), tongue=True)
imgs.append(im)

# 13: Pit Bull* (KNOWN u5) sitting/standing white-and-tan athletic outdoors
im = grass_bg(709, with_sky=True)
im = paint(im, ellipse_mask(32, 45, 14.5, 12.0, blur=0.8), (155, 105, 62), t_pb, (32, 43, 15))
im = paint(im, ellipse_mask(32, 46, 8.5, 11.5, blur=0.8), (244, 242, 238), t_pb)
im = paint(im, rect_mask(22, 47, 27, 60, blur=0.6), (240, 238, 234), t_pb)
im = paint(im, rect_mask(37, 47, 42, 60, blur=0.6), (240, 238, 234), t_pb)
im = paint(im, ellipse_mask(21, 19, 4.2, 3.5, angle=-0.3, blur=0.5), (140, 92, 52), t_pb)
im = paint(im, ellipse_mask(43, 19, 4.2, 3.5, angle=0.3, blur=0.5), (140, 92, 52), t_pb)
im = paint(im, ellipse_mask(32, 24, 11.5, 9.5, blur=0.7), (160, 110, 66), t_pb, (32, 23, 12))
im = paint(im, ellipse_mask(32, 28, 7.0, 4.5, blur=0.8), (244, 242, 238), t_pb)
im = add_dog_face(im, ex_off=5.2, ey=22.5, er=1.6, ny=27.0, nr=2.4, tongue=True)
imgs.append(im)

# 14: Havanese gentle soft silky white-and-cream-ear close-up indoors (realistic silky hair, NO zebra noise)
im = indoor_bg(751)
t_hv_soft = fur_tex(14.0, 0.75, 3.2, seed=715)
im = paint(im, ellipse_mask(32, 53, 21, 16, blur=1.2), (240, 236, 230), t_hv_soft, (32, 49, 22))
im = paint(im, ellipse_mask(15, 30, 7.8, 13.5, angle=0.12, blur=1.1), (162, 146, 130), t_hv_soft)
im = paint(im, ellipse_mask(49, 30, 7.8, 13.5, angle=-0.12, blur=1.1), (162, 146, 130), t_hv_soft)
im = paint(im, ellipse_mask(32, 27, 15.8, 13.8, blur=1.1), (246, 243, 238), t_hv_soft, (32, 26, 17))
im = add_dog_face(im, ex_off=5.8, ey=26.0, er=2.1, ny=32.5, nr=2.4, bangs_col=(244, 240, 235), bangs_tex=t_hv_soft)
imgs.append(im)

# 15: Wheaten Terrier gentle soft wavy honey-wheaten close-up on grass (realistic soft wavy coat + dark-tipped V-ears + heavy rectangular beard)
im = grass_bg(710)
t_wh_soft = fur_tex(15.0, 0.8, 3.0, seed=716)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.2), (218, 190, 142), t_wh_soft, (32, 50, 22))
im = paint(im, ellipse_mask(16, 26, 6.2, 10.5, angle=0.1, blur=1.0), (168, 138, 96), t_wh_soft)
im = paint(im, ellipse_mask(48, 26, 6.2, 10.5, angle=-0.1, blur=1.0), (168, 138, 96), t_wh_soft)
im = paint(im, np.maximum(rect_mask(18, 14, 46, 42, blur=1.6), ellipse_mask(32, 28, 14.5, 15.0, blur=1.0)),
           (228, 200, 152), t_wh_soft, (32, 26, 17))
im = add_dog_face(im, ex_off=5.6, ey=25.5, er=1.9, ny=34.0, nr=2.9, bangs_col=(222, 194, 146), bangs_tex=t_wh_soft)
imgs.append(im)

X7 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass07.npy", X7)
print("Saved /work/pass07.npy:", X7.shape, "range:", round(float(X7.min()), 3), round(float(X7.max()), 3))
