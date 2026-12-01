# WHY: Generate Pass 8 (8 diverse American Bulldog probes + paired English Setter controls + Havanese/Wheaten/Shiba/Beagle/PitBull*/StBern* verification)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def grass_bg(seed=800, with_sky=False):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.2)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(1.6, 0.65))
    f = 0.55*(n1/n1.std()) + 0.45*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([86, 130, 54])[None, None, :] * (1 - 0.34*grad) + np.array([48, 86, 30])[None, None, :] * (0.34*grad)
    img = base + f[:, :, None] * np.array([17, 23, 12])[None, None, :]
    if with_sky:
        top = np.clip((17 - Y) / 9.0, 0, 1)[:, :, None]
        sky = np.array([172, 188, 178])[None, None, :] + (n1/n1.std())[:, :, None] * 10.0
        img = img * (1 - 0.65*top) + sky * (0.65*top)
    return img

def pave_bg(seed=840):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=0.9)
    f = 0.6*(n1/n1.std()) + 0.4*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([148, 145, 140])[None, None, :] * (1 - 0.22*grad) + np.array([108, 105, 100])[None, None, :] * (0.22*grad)
    return base + f[:, :, None] * 13.0

def indoor_bg(seed=860):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.2)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.1)
    f = 0.68*(n1/n1.std()) + 0.32*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([160, 148, 134])[None, None, :] * (1 - 0.32*grad) + np.array([104, 92, 80])[None, None, :] * (0.32*grad)
    return base + f[:, :, None] * 13.0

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

def tri_mask(p0, p1, p2, blur=0.55):
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def fur_tex(amp=11.0, sx=0.8, sy=0.9, seed=810):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy*2.4, sx*2.4))
    f = 0.68*(n1/n1.std()) + 0.32*(n2/n2.std())
    return (f * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.07 - 0.27 * np.clip(dist, 0, 1.4)**1.5 - 0.06 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def add_dog_face(img, cx=32, ex_off=7.0, ey=25.5, er=2.1, eye_col=(24, 18, 14),
                 ny=33.0, nr=3.0, nose_col=(22, 18, 18), tongue=False, jowl_lines=False,
                 bangs_col=None, bangs_tex=None):
    for sx in [-1, 1]:
        em = ellipse_mask(cx + sx * ex_off, ey, er, er * 0.9, blur=0.4)
        img = paint(img, em, eye_col)
        cm = ellipse_mask(cx + sx * ex_off - 0.6, ey - 0.6, 0.7, 0.7, blur=0.25)
        img = paint(img, cm, (245, 248, 255))
    if bangs_col is not None:
        bm = ellipse_mask(cx, ey - 2.6, ex_off + 3.5, 2.5, blur=0.8)
        img = paint(img, bm, bangs_col, bangs_tex)
    if jowl_lines:
        img = paint(img, ellipse_mask(cx, ey - 4.2, 1.1, 4.0, blur=0.5), (168, 160, 155))
        img = paint(img, ellipse_mask(cx - 5.8, ny + 4.8, 4.8, 1.4, angle=0.28, blur=0.5), (34, 26, 26))
        img = paint(img, ellipse_mask(cx + 5.8, ny + 4.8, 4.8, 1.4, angle=-0.28, blur=0.5), (34, 26, 26))
    nm = ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.45)
    img = paint(img, nm, nose_col)
    if tongue:
        img = paint(img, ellipse_mask(cx, ny + 4.0, nr * 2.1, 2.2, blur=0.45), (40, 22, 22))
        img = paint(img, ellipse_mask(cx, ny + 6.8, nr * 1.3, 3.6, blur=0.5), (218, 108, 125))
    else:
        img = paint(img, ellipse_mask(cx, ny + 3.0, nr * 1.3, 0.9, blur=0.45), (36, 28, 26))
    return img

def brindle_layer(base_rgb, stripe_rgb, seed=830):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(0.8, 2.4))
    w = np.sin(0.65 * Xg + 0.35 * Y + 2.2 * (n / n.std()))
    m = np.clip((w + 0.25) * 0.72, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - m) + np.array(stripe_rgb)[None, None, :] * m

def speckle_layer(base_rgb, spot_rgb, density=0.14, sigma=0.85, seed=820):
    r = np.random.default_rng(seed)
    field = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=sigma)
    thr = np.quantile(field, density)
    w = 1.0 / (1.0 + np.exp((field - thr) / (0.5 * field.std() + 1e-8)))
    return np.array(base_rgb)[None, None, :] * (1 - w[:, :, None]) + np.array(spot_rgb)[None, None, :] * w[:, :, None]

def draw_standing_bulldog(bg, patch_kind="none", seed=811):
    t = fur_tex(12.0, 0.8, 0.85, seed=seed)
    im = bg.copy()
    # Ground shadow under paws
    im = paint(im, ellipse_mask(35, 57, 19, 3.2, blur=1.3), (32, 48, 24))
    # Stocky muscular white legs
    for lx in [19, 25, 43, 49]:
        im = paint(im, rect_mask(lx-2.6, 38, lx+2.6, 56, blur=0.6), (242, 240, 236), t)
    # Thick barrel chest & muscular torso
    im = paint(im, ellipse_mask(35, 35, 17.5, 10.2, blur=0.7), (244, 242, 238), t, (35, 32, 18))
    # Short downward smooth tail
    im = paint(im, ellipse_mask(53, 39, 2.2, 6.5, angle=-0.2, blur=0.6), (236, 234, 230), t)
    # Patches
    if patch_kind == "fawn":
        im = paint(im, ellipse_mask(43, 33, 9.0, 7.5, blur=0.8), (185, 122, 62), t)
    elif patch_kind == "brindle":
        bt = brindle_layer((135, 92, 50), (30, 24, 18), seed=seed+20) + t * 0.5
        mp = np.maximum(ellipse_mask(44, 33, 8.5, 7.5, blur=0.8), ellipse_mask(26, 32, 5.5, 5.0, blur=0.8))[:, :, None]
        im = im * (1 - mp) + bt * mp
    # Thick muscular neck + collar
    im = paint(im, ellipse_mask(22, 29, 7.5, 7.5, blur=0.7), (242, 240, 236), t)
    im = paint(im, ellipse_mask(23, 31, 7.0, 2.0, angle=-0.5, blur=0.5), (32, 28, 30))
    # Broad square blocky head facing 3/4 left
    im = paint(im, ellipse_mask(17, 23, 9.0, 8.2, blur=0.7), (246, 244, 240), t, (17, 21, 10))
    # Short square muzzle
    im = paint(im, rect_mask(8, 22, 16, 29, blur=0.7), (242, 236, 232), t)
    # Small folded ear
    ec = (228, 222, 218)
    if patch_kind == "head_blk":
        ec = (32, 32, 36)
        im = paint(im, ellipse_mask(18, 21, 5.2, 4.8, blur=0.7), (32, 32, 36), t)
    elif patch_kind == "fawn":
        ec = (178, 116, 58)
    elif patch_kind == "brindle":
        ec = (85, 58, 34)
    im = paint(im, ellipse_mask(22, 21, 3.5, 5.2, angle=-0.2, blur=0.6), ec, t)
    # Eye, black wet nose, droopy black lip + pink tongue
    im = paint(im, ellipse_mask(14, 21.5, 1.5, 1.4, blur=0.35), (22, 16, 14))
    im = paint(im, ellipse_mask(9.2, 24.5, 2.0, 1.7, blur=0.4), (20, 18, 18))
    im = paint(im, ellipse_mask(11.5, 28.5, 3.5, 1.2, blur=0.4), (35, 26, 26))
    im = paint(im, ellipse_mask(10.5, 30.2, 1.8, 2.2, blur=0.4), (218, 112, 128))
    return im

imgs = []
# 00..04: Standing American Bulldogs (varied coat/bg!)
imgs.append(draw_standing_bulldog(grass_bg(801, with_sky=True), "none", seed=811))
imgs.append(draw_standing_bulldog(pave_bg(841), "none", seed=812))
imgs.append(draw_standing_bulldog(grass_bg(802, with_sky=True), "head_blk", seed=813))
imgs.append(draw_standing_bulldog(grass_bg(803, with_sky=True), "fawn", seed=814))
imgs.append(draw_standing_bulldog(grass_bg(804, with_sky=True), "brindle", seed=815))

# 05: AmBulldog extreme close-up square wrinkly white face indoors
im = indoor_bg(861)
t_sm = fur_tex(12.0, 0.8, 0.85, seed=816)
im = paint(im, ellipse_mask(32, 56, 25, 15, blur=0.8), (242, 240, 236), t_sm, (32, 52, 25))
im = paint(im, ellipse_mask(12, 21, 5.2, 8.0, angle=0.32, blur=0.65), (224, 218, 214), t_sm)
im = paint(im, ellipse_mask(52, 21, 5.2, 8.0, angle=-0.32, blur=0.65), (224, 218, 214), t_sm)
im = paint(im, np.maximum(rect_mask(13, 14, 51, 41, blur=2.2), ellipse_mask(32, 28, 19.5, 15.5, blur=0.8)),
           (248, 246, 242), t_sm, (32, 24, 20))
im = paint(im, ellipse_mask(32, 36, 13.5, 6.8, blur=1.0), (235, 214, 210), t_sm)
im = add_dog_face(im, ex_off=9.0, ey=24.5, er=2.2, ny=31.5, nr=4.0, tongue=True, jowl_lines=True)
imgs.append(im)

# 06: AmBulldog sitting indoors with black eye patch + black collar
im = indoor_bg(862)
im = paint(im, ellipse_mask(32, 47, 16.5, 13.5, blur=0.8), (242, 240, 236), t_sm, (32, 44, 17))
im = paint(im, rect_mask(21, 47, 27, 61, blur=0.7), (240, 238, 234), t_sm)
im = paint(im, rect_mask(37, 47, 43, 61, blur=0.7), (240, 238, 234), t_sm)
im = paint(im, ellipse_mask(32, 36, 11.5, 2.3, blur=0.5), (28, 26, 30)) # black collar
im = paint(im, ellipse_mask(20, 20, 3.8, 5.5, angle=0.35, blur=0.6), (30, 30, 34), t_sm)
im = paint(im, ellipse_mask(44, 20, 3.8, 5.5, angle=-0.35, blur=0.6), (225, 220, 216), t_sm)
im = paint(im, ellipse_mask(32, 24, 12.5, 10.5, blur=0.7), (246, 244, 240), t_sm, (32, 23, 13))
im = paint(im, ellipse_mask(25, 22, 5.5, 5.0, blur=0.8), (30, 30, 34), t_sm) # black eye patch
im = add_dog_face(im, ex_off=5.6, ey=22.5, er=1.7, ny=27.5, nr=2.7, tongue=True, jowl_lines=True)
imgs.append(im)

# 07: AmBulldog 3/4 SIDE-PROFILE HEAD on grass (short square upturned bulldog snout, deep stop, small folded ear)
im = grass_bg(805)
im = paint(im, ellipse_mask(39, 52, 18, 17, blur=0.8), (242, 240, 236), t_sm, (38, 48, 20))
im = paint(im, ellipse_mask(36, 28, 15.0, 14.5, blur=0.8), (246, 244, 240), t_sm, (35, 26, 16))
# short blunt square bulldog snout projecting left
im = paint(im, rect_mask(15, 25, 28, 39, blur=1.2), (244, 236, 232), t_sm)
# small folded ear on right back of head
im = paint(im, ellipse_mask(46, 24, 5.5, 8.2, angle=-0.25, blur=0.7), (225, 218, 214), t_sm)
im = paint(im, ellipse_mask(29, 24, 2.3, 2.1, blur=0.4), (22, 16, 14)) # eye
im = paint(im, ellipse_mask(28.3, 23.3, 0.7, 0.7, blur=0.25), (246, 248, 255))
im = paint(im, ellipse_mask(16.5, 28.5, 3.2, 2.8, blur=0.45), (20, 18, 18)) # big black nose
im = paint(im, ellipse_mask(21, 36.5, 6.2, 1.5, blur=0.45), (34, 26, 26)) # heavy droopy lip
im = paint(im, ellipse_mask(19, 39.5, 3.0, 3.2, blur=0.5), (218, 110, 126)) # pink tongue
imgs.append(im)

# 08: PAIRED CONTROL TO 07 -> English Setter 3/4 SIDE-PROFILE HEAD on IDENTICAL grass (long slender muzzle, long black feathered drooping ear, soft blue-belton ticking)
im = grass_bg(805)
coat_es = speckle_layer((243, 243, 245), (38, 40, 46), density=0.18, sigma=0.85, seed=821)
m_es = np.maximum.reduce([
    ellipse_mask(40, 52, 16, 17, blur=0.9),
    ellipse_mask(36, 26, 12.5, 12.0, blur=0.8),
    rect_mask(10, 26, 30, 34, blur=1.2), # LONG SLENDER SETTER MUZZLE!
])
im = im * (1 - m_es[:, :, None]) + coat_es * m_es[:, :, None]
t_ear = fur_tex(14.0, 0.7, 3.2, seed=817)
# VERY LONG LOW-SET BLACK FEATHERED EAR
im = paint(im, ellipse_mask(43, 35, 7.2, 15.5, angle=-0.12, blur=0.8), (28, 30, 36), t_ear)
im = paint(im, ellipse_mask(29, 23.5, 2.2, 2.0, blur=0.4), (24, 16, 12))
im = paint(im, ellipse_mask(28.4, 22.9, 0.65, 0.65, blur=0.25), (246, 248, 255))
im = paint(im, ellipse_mask(10.5, 29.0, 2.6, 2.2, blur=0.45), (20, 18, 18))
imgs.append(im)

# 09: PAIRED CONTROL TO 00 -> Slender WHITE feathered English Setter standing on IDENTICAL grass (light subtle grey ticking, long feathered belly/tail/ear, long muzzle)
im = grass_bg(801, with_sky=True)
coat_esw = speckle_layer((244, 244, 246), (75, 78, 86), density=0.14, sigma=0.85, seed=822)
m = ellipse_mask(34, 34, 15.5, 6.8, blur=0.8)
m = np.maximum(m, ellipse_mask(32, 40, 12.0, 4.8, blur=1.2)) # feathered belly fringe
m = np.maximum(m, rect_mask(46, 30, 60, 35, blur=0.9))
m = np.maximum(m, ellipse_mask(54, 36, 6.2, 3.4, blur=1.1)) # feathered flag tail
for lx in [22, 26, 43, 47]:
    m = np.maximum(m, rect_mask(lx-1.6, 38, lx+1.6, 56, blur=0.7))
m = np.maximum(m, ellipse_mask(16, 23, 6.5, 5.6, blur=0.7))
m = np.maximum(m, ellipse_mask(9, 25, 5.2, 2.6, blur=0.6))
im = im * (1 - m[:, :, None]) + coat_esw * m[:, :, None]
im = paint(im, ellipse_mask(19, 27, 3.6, 8.4, blur=0.7), (42, 44, 50), t_ear)
im = paint(im, ellipse_mask(14, 22, 1.2, 1.1, blur=0.35), (20, 15, 12))
im = paint(im, ellipse_mask(5.2, 25, 1.5, 1.3, blur=0.35), (18, 16, 18))
imgs.append(im)

# 10: Havanese small shaggy BLACK-AND-WHITE sitting full-body indoors
im = indoor_bg(863)
t_hv = fur_tex(24.0, 0.65, 4.2, seed=818)
im = paint(im, ellipse_mask(33, 46, 18.5, 13.5, blur=1.3), (238, 236, 234), t_hv, (33, 44, 19))
im = paint(im, ellipse_mask(44, 46, 9.0, 9.5, blur=1.3), (28, 28, 32), t_hv)
im = paint(im, ellipse_mask(16, 28, 6.5, 11.0, angle=0.12, blur=1.1), (28, 28, 32), t_hv)
im = paint(im, ellipse_mask(38, 28, 6.5, 11.0, angle=-0.12, blur=1.1), (28, 28, 32), t_hv)
im = paint(im, ellipse_mask(27, 25, 12.2, 10.8, blur=1.2), (242, 240, 238), t_hv, (27, 24, 13))
im = add_dog_face(im, cx=27, ex_off=4.6, ey=25.0, er=1.8, ny=30.0, nr=2.1, bangs_col=(242, 240, 238), bangs_tex=t_hv)
imgs.append(im)

# 11: Wheaten Terrier close-up indoors (soft wavy pale honey-wheaten, rectangular shaggy beard, dark-tipped folded V-ears, black nose)
im = indoor_bg(864)
t_wh = fur_tex(20.0, 0.72, 3.5, seed=819)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.2), (218, 188, 138), t_wh, (32, 50, 22))
im = paint(im, ellipse_mask(16, 26, 6.4, 10.8, angle=0.1, blur=1.1), (170, 140, 96), t_wh)
im = paint(im, ellipse_mask(48, 26, 6.4, 10.8, angle=-0.1, blur=1.1), (170, 140, 96), t_wh)
im = paint(im, np.maximum(rect_mask(18, 14, 46, 42, blur=1.6), ellipse_mask(32, 28, 14.5, 15.0, blur=1.1)),
           (228, 198, 148), t_wh, (32, 26, 17))
im = add_dog_face(im, ex_off=5.6, ey=25.5, er=1.9, ny=34.0, nr=2.9, bangs_col=(222, 192, 142), bangs_tex=t_wh)
imgs.append(im)

# 12: Shiba Inu sitting on grass (fox-red plush + crisp white urajiro cheeks/chest/belly + tall erect ears + curled tail peeking!)
im = grass_bg(806, with_sky=True)
t_sh = fur_tex(13.0, 0.85, 1.0, seed=820)
im = paint(im, ellipse_mask(45, 42, 6.0, 6.0, blur=0.8), (218, 128, 48), t_sh) # curled tail at side
im = paint(im, ellipse_mask(32, 46, 14.5, 13.5, blur=0.8), (214, 122, 44), t_sh, (32, 44, 15))
im = paint(im, ellipse_mask(32, 47, 9.0, 12.0, blur=0.9), (247, 244, 236), t_sh)
im = paint(im, tri_mask((21, 19), (18, 6), (29, 14), blur=0.5), (205, 112, 36), t_sh)
im = paint(im, tri_mask((43, 19), (46, 6), (35, 14), blur=0.5), (205, 112, 36), t_sh)
im = paint(im, ellipse_mask(32, 24, 12.2, 10.5, blur=0.8), (216, 124, 46), t_sh, (32, 23, 13))
im = paint(im, ellipse_mask(32, 29, 11.2, 6.0, blur=0.9), (248, 245, 238), t_sh)
im = paint(im, ellipse_mask(32, 25, 3.6, 4.5, blur=0.8), (216, 124, 46), t_sh)
im = add_dog_face(im, ex_off=5.2, ey=22.5, er=1.7, ny=28.5, nr=2.1)
imgs.append(im)

# 13: Beagle standing side-profile TRICOLOR on grass (black saddle, warm tan head/legs, long drooping tan ear, white chest/legs/tail-tip!)
im = grass_bg(807, with_sky=True)
for lx in [21, 26, 43, 47]:
    im = paint(im, rect_mask(lx-1.8, 39, lx+1.8, 56, blur=0.6), (244, 242, 238), t_sm)
im = paint(im, ellipse_mask(35, 35, 15.5, 8.2, blur=0.7), (24, 23, 23), t_sm, (35, 34, 16)) # black saddle!
im = paint(im, ellipse_mask(26, 39, 9.0, 5.2, blur=0.8), (244, 242, 238), t_sm) # white chest/belly
im = paint(im, ellipse_mask(44, 38, 6.5, 5.0, blur=0.8), (182, 114, 48), t_sm) # tan haunch
im = paint(im, rect_mask(49, 23, 52.5, 33, blur=0.7), (244, 242, 238), t_sm) # upright white-tipped hound tail!
im = paint(im, ellipse_mask(17, 23, 7.2, 6.8, blur=0.7), (186, 118, 50), t_sm, (17, 22, 8))
im = paint(im, ellipse_mask(11, 26, 4.5, 3.2, blur=0.6), (244, 242, 238), t_sm) # white muzzle
im = paint(im, ellipse_mask(20, 28, 3.8, 8.2, blur=0.6), (152, 88, 36), t_sm) # long drooping tan ear
im = paint(im, ellipse_mask(14, 22, 1.3, 1.2, blur=0.35), (24, 16, 12))
im = paint(im, ellipse_mask(7.5, 25.5, 1.6, 1.4, blur=0.35), (20, 18, 18))
imgs.append(im)

# 14: Pit Bull* (KNOWN u5) standing muscular BLUE-GREY & WHITE on grass (high contrast muscle contours, crisp coat)
im = grass_bg(808, with_sky=True)
t_pb = fur_tex(13.0, 0.75, 0.85, seed=821)
for lx in [21, 26, 43, 48]:
    im = paint(im, rect_mask(lx-2.1, 39, lx+2.1, 56, blur=0.6), (112, 118, 128), t_pb)
im = paint(im, ellipse_mask(35, 35, 15.8, 8.6, blur=0.7), (116, 122, 132), t_pb, (35, 33, 17))
im = paint(im, ellipse_mask(23, 37, 5.5, 6.5, blur=0.8), (244, 242, 238), t_pb) # white chest
im = paint(im, ellipse_mask(18, 24, 8.2, 7.2, blur=0.7), (118, 124, 134), t_pb, (18, 23, 9))
im = paint(im, ellipse_mask(21, 19, 3.5, 2.8, angle=-0.3, blur=0.5), (96, 102, 112), t_pb)
im = add_dog_face(im, cx=16, ex_off=3.4, ey=23.0, er=1.3, ny=26.5, nr=1.9, nose_col=(55, 58, 65), tongue=True)
imgs.append(im)

# 15: Saint Bernard* (KNOWN u4) standing giant on grass (mahogany mantle, huge white chest/collar/legs, dark mask + wide white blaze)
im = grass_bg(809, with_sky=True)
t_sb = fur_tex(14.0, 0.85, 1.5, seed=822)
for lx in [19, 25, 43, 49]:
    im = paint(im, rect_mask(lx-2.8, 39, lx+2.8, 57, blur=0.7), (244, 242, 238), t_sb)
im = paint(im, ellipse_mask(35, 35, 18.0, 10.5, blur=0.8), (138, 64, 28), t_sb, (35, 33, 18))
im = paint(im, ellipse_mask(24, 37, 9.5, 9.0, blur=0.9), (244, 242, 238), t_sb) # huge white collar/chest
im = paint(im, ellipse_mask(18, 24, 9.5, 8.8, blur=0.8), (142, 66, 28), t_sb, (18, 23, 10))
im = paint(im, ellipse_mask(16, 23, 6.0, 4.5, blur=0.8), (36, 24, 18), t_sb) # dark eye mask
im = paint(im, ellipse_mask(23, 27, 4.0, 7.5, blur=0.7), (38, 24, 18), t_sb) # dark drooping ear
im = paint(im, ellipse_mask(14, 27, 5.5, 4.2, blur=0.7), (246, 244, 240), t_sb) # white muzzle
im = paint(im, ellipse_mask(15, 21, 2.2, 6.5, blur=0.6), (246, 244, 240), t_sb) # white blaze
im = paint(im, ellipse_mask(14, 22.5, 1.4, 1.3, blur=0.35), (22, 16, 12))
im = paint(im, ellipse_mask(10, 26.5, 2.1, 1.7, blur=0.4), (20, 18, 18))
imgs.append(im)

X8 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass08.npy", X8)
print("Saved /work/pass08.npy:", X8.shape, "range:", round(float(X8.min()), 3), round(float(X8.max()), 3))
