# WHY: Build Pass 5 (16 controlled factorial dog-face probes with matched background and photographic micro-texture)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_matched_bg(seed=500, outdoor=True):
    # Identical photographic natural background (soft out-of-focus foliage/yard) across controlled comparisons
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=0.9)
    f = 0.65*(n1/n1.std()) + 0.35*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    if outdoor:
        base = np.array([105, 130, 82])[None, None, :] * (1 - 0.3*grad) + np.array([68, 92, 48])[None, None, :] * (0.3*grad)
    else:
        base = np.array([152, 142, 132])[None, None, :] * (1 - 0.3*grad) + np.array([105, 96, 86])[None, None, :] * (0.3*grad)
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

def rect_mask(x0, y0, x1, y1, blur=1.0):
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

def fur_tex(amp=14.0, sx=0.75, sy=0.85, seed=510):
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
        shade = 1.08 - 0.25 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def add_dog_face(img, cx=32, ex_off=7.0, ey=25.5, er=2.2, eye_col=(24, 18, 14),
                 ny=33.0, nr=3.0, nose_col=(22, 18, 18), tongue=False, bangs_col=None, bangs_tex=None):
    for sx in [-1, 1]:
        em = ellipse_mask(cx + sx * ex_off, ey, er, er * 0.9, blur=0.4)
        img = paint(img, em, eye_col)
        cm = ellipse_mask(cx + sx * ex_off - 0.6, ey - 0.6, 0.7, 0.7, blur=0.25)
        img = paint(img, cm, (245, 248, 255))
    if bangs_col is not None:
        # shaggy hair partially overhanging top of eyes
        bm = ellipse_mask(cx, ey - 2.6, ex_off + 3.5, 2.5, blur=0.8)
        img = paint(img, bm, bangs_col, bangs_tex)
    nm = ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.45)
    img = paint(img, nm, nose_col)
    # nostrils slight highlight
    img = paint(img, ellipse_mask(cx, ny - 0.8, nr * 0.6, 0.6, blur=0.35), (65, 60, 60))
    if tongue:
        img = paint(img, ellipse_mask(cx, ny + 4.2, nr * 2.1, 2.3, blur=0.5), (42, 22, 22))
        img = paint(img, ellipse_mask(cx, ny + 6.8, nr * 1.25, 3.4, blur=0.55), (218, 112, 128))
    else:
        img = paint(img, ellipse_mask(cx, ny + 3.0, nr * 1.35, 0.9, blur=0.45), (36, 28, 26))
    return img

def speckle_layer(base_rgb, spot_rgb, density=0.20, sigma=0.72, seed=520):
    r = np.random.default_rng(seed)
    sp = (r.random((64, 64)) < density).astype(np.float64)
    sp = np.clip(gaussian_filter(sp, sigma=sigma) * 2.5, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - sp) + np.array(spot_rgb)[None, None, :] * sp

def brindle_layer(base_rgb, stripe_rgb, seed=530):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(0.8, 2.5))
    w = np.sin(0.6 * Xg + 0.35 * Y + 2.0 * (n / n.std()))
    m = np.clip((w + 0.25) * 0.65, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - m) + np.array(stripe_rgb)[None, None, :] * m

imgs = []

# === BLOCK 1 (0..3): PURE COAT TEXTURE ON IDENTICAL WHITE FLOPPY-EAR DOG ===
def base_white_dog(coat_img, ear_col=None, ear_tex=None):
    im = make_matched_bg(seed=501, outdoor=True)
    m_body = ellipse_mask(32, 54, 21, 16, blur=0.8)
    m_ears = np.maximum(ellipse_mask(16, 31, 6.2, 13.0, angle=0.12, blur=0.7),
                        ellipse_mask(48, 31, 6.2, 13.0, angle=-0.12, blur=0.7))
    m_head = ellipse_mask(32, 27, 14.5, 14.0, blur=0.7)
    # Apply gentle 3D shading to coat_img around head
    dist = np.sqrt((Xg - 32)**2 + (Y - 26)**2) / 17.0
    shade = (1.06 - 0.20 * np.clip(dist, 0, 1.4)**1.5)[:, :, None]
    m_all = np.maximum.reduce([m_body, m_ears, m_head])[:, :, None]
    im = im * (1 - m_all) + (coat_img * shade) * m_all
    if ear_col is not None:
        im = paint(im, m_ears, ear_col, ear_tex)
    im = add_dog_face(im, ex_off=6.4, ey=25.5, er=2.1, ny=33.5, nr=2.9)
    return im

# 00: Smooth short white coat (matched micro-texture amp=14)
t_short = fur_tex(14.0, 0.75, 0.85, seed=511)
imgs.append(base_white_dog(np.full((64, 64, 3), 238.0) + t_short))

# 01: Black belton speckles on white (English Setter blue belton)
sp_blk = speckle_layer((242, 242, 242), (24, 25, 30), density=0.20, sigma=0.72, seed=521)
imgs.append(base_white_dog(sp_blk, ear_col=(36, 36, 42), ear_tex=fur_tex(14, 0.7, 2.5, seed=512)))

# 02: Orange belton speckles on white (English Setter orange belton)
sp_org = speckle_layer((244, 240, 232), (195, 108, 40), density=0.22, sigma=0.72, seed=522)
imgs.append(base_white_dog(sp_org))

# 03: Long shaggy wavy white fur (Havanese texture on exact same dog!)
t_shag = fur_tex(28.0, 0.65, 4.2, seed=513)
imgs.append(base_white_dog(np.full((64, 64, 3), 236.0) + t_shag))

# === BLOCK 2 (4..7): PURE COLOR ON IDENTICAL SHAGGY LONG-HAIRED DOG ===
def shaggy_dog(body_col, head_col, ear_col, patch_col=None, rect_head=False, outdoor=False):
    im = make_matched_bg(seed=502, outdoor=outdoor)
    t = fur_tex(26.0, 0.65, 4.0, seed=514)
    im = paint(im, ellipse_mask(32, 53, 20.5, 16.0, blur=1.1), body_col, t, (32, 49, 21))
    im = paint(im, ellipse_mask(16, 29, 7.5, 12.5, angle=0.12, blur=1.1), ear_col, t)
    im = paint(im, ellipse_mask(48, 29, 7.5, 12.5, angle=-0.12, blur=1.1), ear_col, t)
    if rect_head:
        hm = np.maximum(rect_mask(18, 14, 46, 42, blur=1.8), ellipse_mask(32, 28, 14.5, 15.0, blur=1.1))
    else:
        hm = ellipse_mask(32, 27, 16.0, 14.0, blur=1.1)
    im = paint(im, hm, head_col, t, (32, 26, 17))
    if patch_col is not None:
        im = paint(im, ellipse_mask(23, 24, 6.8, 6.2, blur=1.2), patch_col, t)
        im = paint(im, ellipse_mask(43, 52, 10.0, 10.0, blur=1.3), patch_col, t)
    im = add_dog_face(im, ex_off=6.0, ey=26.0, er=2.0, ny=33.0, nr=2.5, bangs_col=head_col, bangs_tex=t)
    return im

# 04: Shaggy pure WHITE (Havanese)
imgs.append(shaggy_dog((236, 234, 230), (242, 240, 236), (222, 218, 212), outdoor=False))
# 05: Shaggy BLACK-AND-WHITE (Havanese)
imgs.append(shaggy_dog((236, 234, 230), (240, 238, 234), (32, 32, 36), patch_col=(34, 34, 38), outdoor=False))
# 06: Shaggy SILVER-GREY & WHITE (Havanese)
imgs.append(shaggy_dog((195, 198, 204), (228, 228, 230), (112, 116, 124), patch_col=(120, 124, 132), outdoor=False))
# 07: Shaggy GOLDEN-WHEATEN rectangular bearded head (Wheaten Terrier!)
imgs.append(shaggy_dog((216, 182, 128), (226, 194, 140), (190, 154, 102), rect_head=True, outdoor=False))

# === BLOCK 3 (8..11): SHORT-HAIRED MUSCULAR / HOUND DOGS (CRISP MATCHED MICRO-TEXTURE amp=15) ===
t_crisp = fur_tex(15.0, 0.72, 0.75, seed=515)

# 08: American Bulldog - broad blocky WHITE head, pink jowls/tongue, small folded white ears, crisp texture
im = make_matched_bg(seed=501, outdoor=True)
im = paint(im, ellipse_mask(32, 54, 22, 16, blur=0.8), (240, 238, 234), t_crisp, (32, 50, 22))
im = paint(im, ellipse_mask(15, 22, 5.0, 7.5, angle=0.35, blur=0.7), (226, 220, 214), t_crisp)
im = paint(im, ellipse_mask(49, 22, 5.0, 7.5, angle=-0.35, blur=0.7), (226, 220, 214), t_crisp)
im = paint(im, ellipse_mask(32, 28, 17.8, 14.5, blur=0.8), (244, 242, 238), t_crisp, (32, 26, 18))
im = paint(im, ellipse_mask(32, 35, 11.5, 6.0, blur=1.0), (232, 210, 206), t_crisp)
im = add_dog_face(im, ex_off=8.2, ey=25.0, er=2.1, ny=32.0, nr=3.5, tongue=True)
imgs.append(im)

# 09: Pit Bull* (u5) - muscular FAWN/TAN wide head, small rose ears, white chest, smiling tongue, crisp texture
im = make_matched_bg(seed=501, outdoor=True)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=0.8), (158, 114, 74), t_crisp, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 9.5, 13.0, blur=0.9), (242, 240, 236), t_crisp)
im = paint(im, ellipse_mask(15, 20, 5.5, 4.2, angle=-0.3, blur=0.6), (140, 96, 58), t_crisp)
im = paint(im, ellipse_mask(49, 20, 5.5, 4.2, angle=0.3, blur=0.6), (140, 96, 58), t_crisp)
im = paint(im, ellipse_mask(32, 28, 16.5, 13.5, blur=0.8), (168, 122, 80), t_crisp, (32, 26, 17))
im = paint(im, ellipse_mask(32, 34, 8.5, 5.0, blur=1.0), (186, 146, 104), t_crisp)
im = add_dog_face(im, ex_off=8.0, ey=25.0, er=2.0, eye_col=(52, 36, 20), ny=31.5, nr=3.3, tongue=True)
imgs.append(im)

# 10: Pit Bull* (u5) - muscular DARK BRINDLE wide head, rose ears, white nose blaze & chest, smiling tongue, crisp
im = make_matched_bg(seed=501, outdoor=True)
bt = brindle_layer((132, 92, 52), (30, 24, 18), seed=531) + t_crisp * 0.6
m_b = ellipse_mask(32, 54, 21, 16, blur=0.8)
m_e = np.maximum(ellipse_mask(15, 20, 5.5, 4.2, angle=-0.3, blur=0.6),
                 ellipse_mask(49, 20, 5.5, 4.2, angle=0.3, blur=0.6))
m_h = ellipse_mask(32, 28, 16.5, 13.5, blur=0.8)
m_all = np.maximum.reduce([m_b, m_e, m_h])[:, :, None]
im = im * (1 - m_all) + bt * m_all
im = paint(im, ellipse_mask(32, 54, 10.0, 13.0, blur=0.9), (242, 240, 236), t_crisp)
im = paint(im, ellipse_mask(32, 24, 2.4, 9.0, blur=0.7), (242, 240, 236), t_crisp)
im = add_dog_face(im, ex_off=8.0, ey=25.0, er=2.0, eye_col=(48, 34, 20), ny=31.5, nr=3.3, tongue=True)
imgs.append(im)

# 11: Beagle - smooth TRICOLOR (black shoulders, crisp white chest/muzzle/blaze, warm tan head, long drooping tan ears)
im = make_matched_bg(seed=501, outdoor=True)
im = paint(im, ellipse_mask(32, 53, 21, 16, blur=0.8), (24, 23, 23), t_crisp, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 11, 13, blur=0.9), (244, 242, 238), t_crisp)
im = paint(im, ellipse_mask(16, 31, 6.2, 13.5, angle=0.12, blur=0.7), (152, 88, 36), t_crisp)
im = paint(im, ellipse_mask(48, 31, 6.2, 13.5, angle=-0.12, blur=0.7), (152, 88, 36), t_crisp)
im = paint(im, ellipse_mask(32, 27, 13.5, 13.0, blur=0.7), (186, 118, 52), t_crisp, (32, 25, 15))
im = paint(im, ellipse_mask(32, 34, 8.8, 6.0, blur=0.8), (245, 243, 238), t_crisp)
im = paint(im, ellipse_mask(32, 24, 2.8, 9.0, blur=0.8), (245, 243, 238), t_crisp)
im = add_dog_face(im, ex_off=6.4, ey=25.0, er=2.3, ny=33.0, nr=2.8)
imgs.append(im)

# === BLOCK 4 (12..15): SPITZ & WHEATEN CONTRASTS (MATCHED OUTDOOR BG seed=501) ===
# 12: Red Shiba Inu (sharp urajiro white cheeks/jaw/chest, erect triangular ears, plush orange-red)
im = make_matched_bg(seed=501, outdoor=True)
t_pl = fur_tex(14.0, 0.8, 1.0, seed=516)
im = paint(im, ellipse_mask(32, 53, 19, 16, blur=0.8), (212, 120, 42), t_pl, (32, 50, 20))
im = paint(im, ellipse_mask(32, 53, 11, 13, blur=1.0), (246, 242, 234), t_pl)
im = paint(im, tri_mask((18, 21), (14, 5), (27, 15), blur=0.55), (205, 112, 36), t_pl)
im = paint(im, tri_mask((46, 21), (50, 5), (37, 15), blur=0.55), (205, 112, 36), t_pl)
im = paint(im, tri_mask((19, 19), (16, 9), (25, 16), blur=0.5), (240, 224, 206))
im = paint(im, tri_mask((45, 19), (48, 9), (39, 16), blur=0.5), (240, 224, 206))
im = paint(im, ellipse_mask(32, 27, 14.5, 12.5, blur=0.8), (214, 122, 44), t_pl, (32, 25, 15))
im = paint(im, ellipse_mask(32, 33, 13.5, 7.2, blur=1.0), (247, 244, 236), t_pl)
im = paint(im, ellipse_mask(32, 28, 4.2, 5.5, blur=0.9), (214, 122, 44), t_pl)
im = add_dog_face(im, ex_off=6.4, ey=25.5, er=2.0, ny=33.0, nr=2.5)
imgs.append(im)

# 13: BLACK-AND-TAN Shiba Inu (erect triangular black ears, black head, tan cheeks/eyebrows, white chin/chest!)
im = make_matched_bg(seed=501, outdoor=True)
im = paint(im, ellipse_mask(32, 53, 19, 16, blur=0.8), (28, 26, 26), t_pl, (32, 50, 20))
im = paint(im, ellipse_mask(32, 53, 10.5, 13, blur=1.0), (244, 240, 232), t_pl)
im = paint(im, tri_mask((18, 21), (14, 5), (27, 15), blur=0.55), (26, 24, 24), t_pl)
im = paint(im, tri_mask((46, 21), (50, 5), (37, 15), blur=0.55), (26, 24, 24), t_pl)
im = paint(im, ellipse_mask(32, 27, 14.5, 12.5, blur=0.8), (30, 28, 28), t_pl, (32, 25, 15))
im = paint(im, ellipse_mask(32, 33, 13.5, 7.2, blur=1.0), (205, 138, 72), t_pl) # tan cheeks
im = paint(im, ellipse_mask(32, 35, 9.0, 5.2, blur=0.9), (246, 242, 234), t_pl) # white muzzle/chin
im = paint(im, ellipse_mask(32, 28, 4.0, 5.5, blur=0.8), (30, 28, 28), t_pl)     # black nose bridge
im = paint(im, ellipse_mask(26, 21.5, 2.2, 1.4, blur=0.5), (210, 142, 74))       # tan eyebrow pips!
im = paint(im, ellipse_mask(38, 21.5, 2.2, 1.4, blur=0.5), (210, 142, 74))
im = add_dog_face(im, ex_off=6.4, ey=25.5, er=2.0, ny=33.0, nr=2.5)
imgs.append(im)

# 14: Pomeranian* (u2) - round ultra-fluffy orange ball, tiny ears buried in fluff, outdoor bg
im = make_matched_bg(seed=501, outdoor=True)
t_fl = fur_tex(24.0, 0.85, 0.9, seed=517)
im = paint(im, ellipse_mask(32, 49, 22, 18, blur=1.5), (226, 134, 46), t_fl, (32, 45, 22))
im = paint(im, ellipse_mask(32, 46, 15, 11, blur=1.6), (244, 180, 100), t_fl)
im = paint(im, tri_mask((21, 18), (19, 8), (28, 14), blur=0.65), (205, 108, 32), t_fl)
im = paint(im, tri_mask((43, 18), (45, 8), (36, 14), blur=0.65), (205, 108, 32), t_fl)
im = paint(im, ellipse_mask(32, 27, 16.0, 14.5, blur=1.4), (228, 132, 42), t_fl, (32, 25, 16))
im = paint(im, ellipse_mask(32, 32, 6.0, 4.5, blur=1.2), (242, 188, 118), t_fl)
im = add_dog_face(im, ex_off=6.0, ey=26.0, er=2.0, ny=31.0, nr=2.1)
imgs.append(im)

# 15: Wheaten Terrier - pale CREAM-WHEATEN shaggy rectangular bearded face on outdoor bg
imgs.append(shaggy_dog((222, 198, 156), (232, 208, 166), (198, 172, 128), rect_head=True, outdoor=True))

X5 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass05.npy", X5)
print("Saved /work/pass05.npy:", X5.shape, "range:", round(float(X5.min()), 3), round(float(X5.max()), 3))
