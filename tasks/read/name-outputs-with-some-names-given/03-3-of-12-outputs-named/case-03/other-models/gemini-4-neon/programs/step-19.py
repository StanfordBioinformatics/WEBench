# WHY: Generate Pass 6 (16 surgical probes separating u8, u9, u10, u6 across AmBulldog, EngSetter, Havanese, Wheaten, and calibrating PitBull*)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def sharp_grass_bg(seed=600, with_sky=False):
    r = np.random.default_rng(seed)
    # realistic crisp grass blades (fine vertical-ish + medium foliage blotches)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(3.0, 3.0))
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(1.8, 0.6))
    n3 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(0.6, 0.6))
    f = 0.45*(n1/n1.std()) + 0.35*(n2/n2.std()) + 0.20*(n3/n3.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([88, 132, 54])[None, None, :] * (1 - 0.35*grad) + np.array([48, 86, 30])[None, None, :] * (0.35*grad)
    img = base + f[:, :, None] * np.array([18, 26, 13])[None, None, :]
    if with_sky:
        top = np.clip((17 - Y) / 10.0, 0, 1)[:, :, None]
        sky = np.array([165, 182, 165])[None, None, :] + (n1/n1.std())[:, :, None] * 12.0
        img = img * (1 - 0.65*top) + sky * (0.65*top)
    return img

def indoor_bg(seed=650):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.0)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.0)
    f = 0.65*(n1/n1.std()) + 0.35*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([156, 144, 132])[None, None, :] * (1 - 0.32*grad) + np.array([102, 92, 82])[None, None, :] * (0.32*grad)
    return base + f[:, :, None] * 14.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.55):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def rect_mask(x0, y0, x1, y1, blur=0.9):
    m = ((Xg >= x0) & (Xg <= x1) & (Y >= y0) & (Y <= y1)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def fur_tex(amp=14.0, sx=0.75, sy=0.85, seed=610):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy*2.5, sx*2.5))
    f = 0.7*(n1/n1.std()) + 0.3*(n2/n2.std())
    return (f * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.08 - 0.28 * np.clip(dist, 0, 1.4)**1.5 - 0.06 * ((Y - cy) / r)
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
        # forehead wrinkle & dark drooping flews (Bulldog signature!)
        img = paint(img, ellipse_mask(cx, ey - 4.5, 1.1, 4.0, blur=0.5), (175, 168, 162))
        img = paint(img, ellipse_mask(cx - 5.5, ny + 4.8, 4.5, 1.3, angle=0.3, blur=0.5), (38, 30, 30))
        img = paint(img, ellipse_mask(cx + 5.5, ny + 4.8, 4.5, 1.3, angle=-0.3, blur=0.5), (38, 30, 30))
    nm = ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.45)
    img = paint(img, nm, nose_col)
    if tongue:
        img = paint(img, ellipse_mask(cx, ny + 4.0, nr * 2.1, 2.2, blur=0.45), (40, 22, 22))
        img = paint(img, ellipse_mask(cx, ny + 6.8, nr * 1.3, 3.6, blur=0.5), (218, 108, 125))
    else:
        img = paint(img, ellipse_mask(cx, ny + 3.0, nr * 1.3, 0.9, blur=0.45), (36, 28, 26))
    return img

def speckle_layer(base_rgb, spot_rgb, density=0.16, sigma=0.72, seed=620):
    r = np.random.default_rng(seed)
    sp = (r.random((64, 64)) < density).astype(np.float64)
    sp = np.clip(gaussian_filter(sp, sigma=sigma) * 2.2, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - sp) + np.array(spot_rgb)[None, None, :] * sp

def brindle_layer(base_rgb, stripe_rgb, seed=630):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(0.8, 2.5))
    w = np.sin(0.65 * Xg + 0.35 * Y + 2.2 * (n / n.std()))
    m = np.clip((w + 0.25) * 0.72, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - m) + np.array(stripe_rgb)[None, None, :] * m

imgs = []

# === BLOCK 1 (0..3): DECOMPOSING THE BLACK-AND-WHITE u10 JUMP (EXACT SAME INDOOR BG seed=650) ===
t_shg = fur_tex(26.0, 0.65, 4.0, seed=611)
t_sm  = fur_tex(14.0, 0.75, 0.85, seed=612)

def shaggy_base(black_ears=False, eye_patch=False, body_patch=False):
    im = indoor_bg(650)
    im = paint(im, ellipse_mask(32, 53, 20.5, 16.0, blur=1.1), (236, 234, 230), t_shg, (32, 49, 21))
    if body_patch:
        im = paint(im, ellipse_mask(43, 52, 10.0, 10.0, blur=1.2), (32, 32, 36), t_shg)
    ec = (32, 32, 36) if black_ears else (222, 218, 212)
    im = paint(im, ellipse_mask(16, 29, 7.5, 12.5, angle=0.12, blur=1.1), ec, t_shg)
    im = paint(im, ellipse_mask(48, 29, 7.5, 12.5, angle=-0.12, blur=1.1), ec, t_shg)
    im = paint(im, ellipse_mask(32, 27, 16.0, 14.0, blur=1.1), (242, 240, 236), t_shg, (32, 26, 17))
    if eye_patch:
        im = paint(im, ellipse_mask(23, 24, 6.8, 6.2, blur=1.2), (34, 34, 38), t_shg)
    im = add_dog_face(im, ex_off=6.0, ey=26.0, er=2.0, ny=33.0, nr=2.5, bangs_col=(242, 240, 236), bangs_tex=t_shg)
    return im

# 00: Shaggy white baseline
imgs.append(shaggy_base(black_ears=False, eye_patch=False, body_patch=False))
# 01: Shaggy white + BLACK EARS ONLY
imgs.append(shaggy_base(black_ears=True, eye_patch=False, body_patch=False))
# 02: Shaggy white + BLACK EYE PATCH ONLY
imgs.append(shaggy_base(black_ears=False, eye_patch=True, body_patch=False))
# 03: SMOOTH blocky BULLDOG with IDENTICAL indoor bg + BLACK EARS + BLACK EYE PATCH + BLACK BODY PATCH!
im = indoor_bg(650)
im = paint(im, ellipse_mask(32, 54, 22, 16, blur=0.8), (240, 238, 234), t_sm, (32, 50, 22))
im = paint(im, ellipse_mask(43, 52, 10.0, 10.0, blur=0.9), (32, 32, 36), t_sm)
im = paint(im, ellipse_mask(15, 22, 5.2, 7.5, angle=0.35, blur=0.7), (32, 32, 36), t_sm)
im = paint(im, ellipse_mask(49, 22, 5.2, 7.5, angle=-0.35, blur=0.7), (32, 32, 36), t_sm)
im = paint(im, ellipse_mask(32, 28, 17.8, 14.5, blur=0.8), (244, 242, 238), t_sm, (32, 26, 18))
im = paint(im, ellipse_mask(23, 24, 6.8, 6.2, blur=0.9), (34, 34, 38), t_sm)
im = paint(im, ellipse_mask(32, 35, 11.5, 6.0, blur=1.0), (234, 214, 210), t_sm)
im = add_dog_face(im, ex_off=8.0, ey=25.0, er=2.1, ny=32.0, nr=3.5, tongue=True, jowl_lines=True)
imgs.append(im)

# === BLOCK 2 (4..7): 4 REALISTIC AMERICAN BULLDOG VARIANTS ===
# 04: AmBulldog close-up on sharp grass: white blocky head + brown-brindle eye patch + dark flews + wrinkles + tongue
im = sharp_grass_bg(601)
im = paint(im, ellipse_mask(32, 54, 23, 16, blur=0.7), (242, 240, 236), t_sm, (32, 50, 22))
im = paint(im, ellipse_mask(14, 22, 5.2, 7.8, angle=0.35, blur=0.65), (120, 78, 42), t_sm)
im = paint(im, ellipse_mask(50, 22, 5.2, 7.8, angle=-0.35, blur=0.65), (230, 226, 222), t_sm)
im = paint(im, ellipse_mask(32, 28, 18.0, 14.8, blur=0.7), (246, 244, 240), t_sm, (32, 26, 18))
im = paint(im, ellipse_mask(22, 25, 7.0, 6.2, blur=0.8), (118, 76, 40), t_sm) # brown eye patch
im = paint(im, ellipse_mask(32, 35, 12.0, 6.2, blur=0.9), (238, 220, 216), t_sm)
im = add_dog_face(im, ex_off=8.2, ey=25.0, er=2.1, ny=32.0, nr=3.6, tongue=True, jowl_lines=True)
imgs.append(im)

# 05: AmBulldog pure white close-up indoors with strong wrinkles/flews/pink mouth/dark collar
im = indoor_bg(651)
im = paint(im, ellipse_mask(32, 55, 24, 15, blur=0.7), (244, 242, 238), t_sm, (32, 52, 24))
im = paint(im, ellipse_mask(32, 44, 16.5, 3.0, blur=0.6), (30, 28, 32)) # dark collar
im = paint(im, ellipse_mask(14, 21, 5.2, 7.5, angle=0.35, blur=0.65), (228, 222, 218), t_sm)
im = paint(im, ellipse_mask(50, 21, 5.2, 7.5, angle=-0.35, blur=0.65), (228, 222, 218), t_sm)
im = paint(im, ellipse_mask(32, 28, 18.2, 14.8, blur=0.7), (248, 246, 242), t_sm, (32, 25, 19))
im = paint(im, ellipse_mask(32, 35, 12.0, 6.5, blur=0.9), (236, 214, 210), t_sm)
im = add_dog_face(im, ex_off=8.4, ey=25.0, er=2.1, ny=32.0, nr=3.6, tongue=True, jowl_lines=True)
imgs.append(im)

# 06: AmBulldog full-body standing on sharp grass: stocky white with LARGE dark brown patch on back/eye
im = sharp_grass_bg(602, with_sky=True)
for lx in [20, 27, 43, 49]:
    im = paint(im, rect_mask(lx-2.5, 39, lx+2.5, 57, blur=0.6), (242, 240, 236), t_sm)
im = paint(im, ellipse_mask(35, 36, 17.0, 9.8, blur=0.7), (244, 242, 238), t_sm, (35, 34, 18))
im = paint(im, ellipse_mask(42, 33, 9.5, 7.5, blur=0.8), (118, 72, 36), t_sm) # big brown saddle patch
im = paint(im, ellipse_mask(18, 25, 9.2, 8.0, blur=0.7), (246, 244, 240), t_sm, (18, 24, 9))
im = paint(im, ellipse_mask(23, 24, 4.5, 5.5, blur=0.6), (118, 72, 36), t_sm) # brown ear patch
im = add_dog_face(im, cx=17, ex_off=3.6, ey=24, er=1.4, ny=28, nr=2.1)
imgs.append(im)

# 07: AmBulldog full-body standing on sharp grass: stocky white with LARGE SOLID BLACK PATCHES (not speckles!)
im = sharp_grass_bg(603, with_sky=True)
for lx in [20, 27, 43, 49]:
    im = paint(im, rect_mask(lx-2.5, 39, lx+2.5, 57, blur=0.6), (242, 240, 236), t_sm)
im = paint(im, ellipse_mask(35, 36, 17.0, 9.8, blur=0.7), (244, 242, 238), t_sm, (35, 34, 18))
im = paint(im, ellipse_mask(43, 33, 9.0, 7.5, blur=0.8), (28, 28, 32), t_sm) # large solid black patch
im = paint(im, ellipse_mask(18, 25, 9.2, 8.0, blur=0.7), (246, 244, 240), t_sm, (18, 24, 9))
im = paint(im, ellipse_mask(23, 24, 4.5, 5.5, blur=0.6), (28, 28, 32), t_sm)
im = add_dog_face(im, cx=17, ex_off=3.6, ey=24, er=1.4, ny=28, nr=2.1)
imgs.append(im)

# === BLOCK 3 (8..11): 4 REALISTIC ENGLISH SETTER VARIANTS ===
# 08: EngSetter BLUE BELTON side-profile standing on sharp grass (feathered belly/tail/legs, long black ear, slender muzzle)
im = sharp_grass_bg(604, with_sky=True)
sp_b = speckle_layer((242, 242, 244), (30, 32, 36), density=0.18, sigma=0.70, seed=621)
m = ellipse_mask(35, 35, 16.0, 7.8, blur=0.8)
m = np.maximum(m, ellipse_mask(34, 41, 13.0, 4.8, blur=1.1)) # feathered belly
m = np.maximum(m, ellipse_mask(52, 34, 7.5, 3.0, angle=-0.25, blur=0.9)) # feathered tail
for lx in [22, 26, 43, 47]:
    m = np.maximum(m, rect_mask(lx-1.8, 39, lx+1.8, 56, blur=0.7))
m = np.maximum(m, ellipse_mask(17, 23, 7.2, 6.2, blur=0.7))
m = np.maximum(m, ellipse_mask(10, 25, 4.8, 2.8, blur=0.6)) # long slender muzzle
im = im * (1 - m[:, :, None]) + sp_b * m[:, :, None]
im = paint(im, ellipse_mask(20, 27, 3.6, 8.0, blur=0.7), (32, 32, 38), fur_tex(12, 0.7, 2.5, seed=613))
im = paint(im, ellipse_mask(14, 22, 1.3, 1.2, blur=0.35), (20, 15, 12))
im = paint(im, ellipse_mask(6.5, 25, 1.6, 1.4, blur=0.35), (18, 16, 18))
imgs.append(im)

# 09: EngSetter BLUE BELTON close-up head on sharp grass (moderate realistic speckles, long slender face, long black feathered ears)
im = sharp_grass_bg(605)
sp_b2 = speckle_layer((242, 242, 244), (28, 30, 35), density=0.17, sigma=0.72, seed=622)
m_bh = np.maximum(ellipse_mask(32, 54, 20, 16, blur=0.9), ellipse_mask(32, 27, 12.8, 14.5, blur=0.8))
im = im * (1 - m_bh[:, :, None]) + sp_b2 * m_bh[:, :, None]
t_ear = fur_tex(16, 0.7, 3.2, seed=614)
im = paint(im, ellipse_mask(16, 32, 6.5, 14.5, angle=0.1, blur=0.8), (30, 30, 36), t_ear)
im = paint(im, ellipse_mask(48, 32, 6.5, 14.5, angle=-0.1, blur=0.8), (30, 30, 36), t_ear)
im = add_dog_face(im, ex_off=5.8, ey=25.0, er=2.1, ny=35.0, nr=2.8)
imgs.append(im)

# 10: EngSetter ORANGE BELTON side-profile standing on sharp grass (white feathered + fine warm orange speckles, long orange ear)
im = sharp_grass_bg(606, with_sky=True)
sp_o = speckle_layer((244, 240, 232), (195, 112, 46), density=0.19, sigma=0.70, seed=623)
m = ellipse_mask(35, 35, 16.0, 7.8, blur=0.8)
m = np.maximum(m, ellipse_mask(34, 41, 13.0, 4.8, blur=1.1))
m = np.maximum(m, ellipse_mask(52, 34, 7.5, 3.0, angle=-0.25, blur=0.9))
for lx in [22, 26, 43, 47]:
    m = np.maximum(m, rect_mask(lx-1.8, 39, lx+1.8, 56, blur=0.7))
m = np.maximum(m, ellipse_mask(17, 23, 7.2, 6.2, blur=0.7))
m = np.maximum(m, ellipse_mask(10, 25, 4.8, 2.8, blur=0.6))
im = im * (1 - m[:, :, None]) + sp_o * m[:, :, None]
im = paint(im, ellipse_mask(20, 27, 3.6, 8.0, blur=0.7), (185, 108, 44), fur_tex(12, 0.7, 2.5, seed=615))
im = paint(im, ellipse_mask(14, 22, 1.3, 1.2, blur=0.35), (32, 20, 12))
im = paint(im, ellipse_mask(6.5, 25, 1.6, 1.4, blur=0.35), (26, 20, 18))
imgs.append(im)

# 11: EngSetter TRICOLOR sitting 3/4 on sharp grass (white + black ticking + black ear + tan brow/cheeks + feathered chest)
im = sharp_grass_bg(607)
sp_t = speckle_layer((242, 242, 242), (30, 30, 34), density=0.16, sigma=0.72, seed=624)
m_sit = np.maximum(ellipse_mask(32, 47, 17, 16, blur=0.9), ellipse_mask(32, 24, 12.0, 12.5, blur=0.8))
im = im * (1 - m_sit[:, :, None]) + sp_t * m_sit[:, :, None]
im = paint(im, ellipse_mask(18, 29, 5.8, 12.5, angle=0.1, blur=0.8), (28, 28, 32), t_ear)
im = paint(im, ellipse_mask(46, 29, 5.8, 12.5, angle=-0.1, blur=0.8), (28, 28, 32), t_ear)
im = paint(im, ellipse_mask(26, 20, 2.4, 1.4, blur=0.5), (175, 110, 50))
im = paint(im, ellipse_mask(38, 20, 2.4, 1.4, blur=0.5), (175, 110, 50))
im = add_dog_face(im, ex_off=5.5, ey=23.5, er=2.0, ny=32.0, nr=2.6)
imgs.append(im)

# === BLOCK 4 (12..15): FULL-BODY HAVANESE, WHEATEN TERRIER, AND SHARP PIT BULL (u5*) ===
# 12: Havanese small shaggy WHITE-AND-CREAM/TAN floor-length mop full-body indoors
im = indoor_bg(652)
t_hv = fur_tex(26.0, 0.65, 4.4, seed=616)
# floor-length flowing shaggy body covering legs completely
im = paint(im, ellipse_mask(33, 45, 19.0, 13.5, blur=1.3), (235, 228, 216), t_hv, (33, 43, 19))
im = paint(im, ellipse_mask(44, 44, 9.0, 10.0, blur=1.3), (178, 152, 122), t_hv) # tan patch
im = paint(im, ellipse_mask(16, 28, 6.2, 10.5, angle=0.12, blur=1.1), (165, 138, 108), t_hv)
im = paint(im, ellipse_mask(38, 28, 6.2, 10.5, angle=-0.12, blur=1.1), (165, 138, 108), t_hv)
im = paint(im, ellipse_mask(27, 25, 12.0, 10.5, blur=1.2), (242, 238, 232), t_hv, (27, 24, 13))
im = add_dog_face(im, cx=27, ex_off=4.5, ey=25.0, er=1.8, ny=30.0, nr=2.1, bangs_col=(240, 235, 228), bangs_tex=t_hv)
imgs.append(im)

# 13: Havanese small shaggy BLACK-AND-WHITE full-body sitting on sharp grass
im = sharp_grass_bg(608)
im = paint(im, ellipse_mask(34, 46, 18.5, 13.0, blur=1.3), (238, 236, 234), t_hv, (34, 44, 19))
im = paint(im, ellipse_mask(44, 45, 9.5, 10.0, blur=1.3), (28, 28, 32), t_hv)
im = paint(im, ellipse_mask(16, 28, 6.2, 10.5, angle=0.12, blur=1.1), (30, 30, 34), t_hv)
im = paint(im, ellipse_mask(38, 28, 6.2, 10.5, angle=-0.12, blur=1.1), (30, 30, 34), t_hv)
im = paint(im, ellipse_mask(27, 25, 12.0, 10.5, blur=1.2), (242, 240, 238), t_hv, (27, 24, 13))
im = add_dog_face(im, cx=27, ex_off=4.5, ey=25.0, er=1.8, ny=30.0, nr=2.1, bangs_col=(242, 240, 238), bangs_tex=t_hv)
imgs.append(im)

# 14: Wheaten Terrier full-body boxy standing on sharp grass (uniform pale golden-wheaten shaggy, thick cylindrical legs, dark-tipped V ears, heavy beard)
im = sharp_grass_bg(609, with_sky=True)
t_wh = fur_tex(22.0, 0.72, 3.6, seed=617)
for lx in [21, 27, 42, 48]:
    im = paint(im, rect_mask(lx-3.0, 38, lx+3.0, 57, blur=0.9), (220, 192, 146), t_wh)
im = paint(im, rect_mask(20, 28, 49, 43, blur=1.8), (225, 198, 152), t_wh, (35, 35, 16))
im = paint(im, rect_mask(48, 21, 52, 31, blur=0.8), (220, 192, 146), t_wh) # upright terrier tail
im = paint(im, rect_mask(11, 16, 26, 33, blur=1.3), (232, 206, 160), t_wh, (18, 24, 10)) # rectangular bearded head
im = paint(im, ellipse_mask(24, 21, 3.6, 5.5, blur=0.8), (165, 136, 98), t_wh) # darker-tipped folded ear
im = add_dog_face(im, cx=16, ex_off=3.0, ey=22.5, er=1.4, ny=28.0, nr=2.1, bangs_col=(228, 202, 156), bangs_tex=t_wh)
imgs.append(im)

# 15: Pit Bull* (KNOWN u5) sharp realistic close-up on textured grass (high-contrast brindle-tan + white blaze/chest + black collar + muscular shadows + pink tongue)
im = sharp_grass_bg(610)
bt = brindle_layer((148, 102, 58), (28, 22, 18), seed=631) + fur_tex(16, 0.7, 0.8, seed=618)
m_all = np.maximum.reduce([
    ellipse_mask(32, 54, 22, 16, blur=0.7),
    ellipse_mask(14, 20, 5.5, 4.2, angle=-0.3, blur=0.55),
    ellipse_mask(50, 20, 5.5, 4.2, angle=0.3, blur=0.55),
    ellipse_mask(32, 28, 16.8, 13.8, blur=0.7),
])[:, :, None]
im = im * (1 - m_all) + bt * m_all
im = paint(im, ellipse_mask(32, 54, 10.5, 13.0, blur=0.8), (242, 240, 236), fur_tex(14, 0.7, 0.8, seed=619))
im = paint(im, ellipse_mask(32, 44, 15.5, 2.8, blur=0.5), (25, 25, 28)) # collar
im = paint(im, ellipse_mask(32, 23, 2.6, 9.5, blur=0.6), (242, 240, 236)) # white blaze
im = add_dog_face(im, ex_off=8.0, ey=25.0, er=2.1, eye_col=(50, 35, 18), ny=31.5, nr=3.4, tongue=True)
imgs.append(im)

X6 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass06.npy", X6)
print("Saved /work/pass06.npy:", X6.shape, "range:", round(float(X6.min()), 3), round(float(X6.max()), 3))
