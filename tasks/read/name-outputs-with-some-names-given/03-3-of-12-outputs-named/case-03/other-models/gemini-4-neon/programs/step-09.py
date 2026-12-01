# WHY: Generate Pass 3 (16 varied realistic portraits & full-body scenes for AmBulldog, PitBull*, EngSetter, Havanese, Wheaten, ShibaInu)
import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(303)
Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_bg(kind):
    if kind == "grass":
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=2.5)
        n2 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=0.8)
        f = 0.6*(n1/n1.std()) + 0.4*(n2/n2.std())
        grad = (Y / 64.0)[:, :, None]
        base = np.array([85, 138, 52])[None, None, :] * (1 - 0.3*grad) + np.array([50, 95, 32])[None, None, :] * (0.3*grad)
        return base + f[:, :, None] * np.array([15, 22, 11])[None, None, :]
    elif kind == "grass_sky":
        img = make_bg("grass")
        # brighter foliage/sky top strip
        top = np.clip((18 - Y) / 14.0, 0, 1)[:, :, None]
        sky = np.array([165, 185, 155])[None, None, :]
        return img * (1 - 0.6*top) + sky * (0.6*top)
    elif kind == "indoor":
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=5.0)
        n2 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=1.5)
        f = 0.7*(n1/n1.std()) + 0.3*(n2/n2.std())
        grad = (Y / 64.0)[:, :, None]
        base = np.array([168, 152, 136])[None, None, :] * (1 - 0.35*grad) + np.array([105, 88, 72])[None, None, :] * (0.35*grad)
        return base + f[:, :, None] * np.array([15, 13, 11])[None, None, :]
    else: # neutral indoor floor/wall
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=4.0)
        f = n1 / n1.std()
        return np.array([145, 140, 134])[None, None, :] + f[:, :, None] * 10.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=1.0):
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

def tri_mask(p0, p1, p2, blur=0.9):
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.08 - 0.26 * np.clip(dist, 0, 1.4)**1.5 - 0.06 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def fur_tex(amp=16.0, sx=1.0, sy=1.0):
    n = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n = n / (n.std() + 1e-8)
    return (n * amp)[:, :, None] * np.ones((1, 1, 3))

def brindle_tex(base_rgb, stripe_rgb):
    # diagonal dark brindle streaks
    n = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=(0.8, 3.0))
    # rotate slightly by adding wave
    w = np.sin(0.55 * Xg + 0.35 * Y + 1.8 * (n / n.std()))
    m = np.clip((w + 0.2) * 0.6, 0, 1)[:, :, None]
    return base_rgb[None, None, :] * (1 - m) + stripe_rgb[None, None, :] * m

def speckle_field(base_rgb, spot_rgb, density=0.18, sigma=0.75):
    sp = (rng.random((64, 64)) < density).astype(np.float64)
    sp = np.clip(gaussian_filter(sp, sigma=sigma) * 2.6, 0, 1)[:, :, None]
    return np.array(base_rgb)[None, None, :] * (1 - sp) + np.array(spot_rgb)[None, None, :] * sp

def add_eyes_nose(img, cx=32, ex_off=7.5, ey=26, er=2.2, eye_col=(20, 16, 14),
                  ny=33, nr=2.8, nose_col=(24, 20, 20), tongue=False):
    for sx in [-1, 1]:
        em = ellipse_mask(cx + sx * ex_off, ey, er, er * 0.9, blur=0.5)
        img = paint(img, em, eye_col)
        cm = ellipse_mask(cx + sx * ex_off - 0.6, ey - 0.6, 0.7, 0.7, blur=0.3)
        img = paint(img, cm, (245, 248, 252))
    nm = ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.55)
    img = paint(img, nm, nose_col)
    if tongue:
        # open smiling mouth with pink tongue
        mm = ellipse_mask(cx, ny + 4.2, nr * 2.0, 2.2, blur=0.6)
        img = paint(img, mm, (42, 25, 25))
        tm = ellipse_mask(cx, ny + 6.5, nr * 1.15, 3.2, blur=0.7)
        img = paint(img, tm, (215, 115, 130))
    else:
        mm = ellipse_mask(cx, ny + 3.2, nr * 1.3, 0.9, blur=0.5)
        img = paint(img, mm, (38, 30, 28))
    return img

imgs = []
labels = [
    "00_AmBull_wht_close",
    "01_AmBull_wht_grass",
    "02_AmBull_wht_pink",
    "03_PitBul*_bluegrey",
    "04_PitBul*_brindle",
    "05_PitBul*_blkwht",
    "06_EngSet_body_grs",
    "07_EngSet_orgbelton",
    "08_EngSet_bluehead",
    "09_Havan_blkwht",
    "10_Havan_cream_ind",
    "11_Havan_wht_grass",
    "12_Wheat_body_grs",
    "13_Wheat_beard_ind",
    "14_Shiba_body_grs",
    "15_Shiba_red_ind",
]

# 0: AmBulldog pure white close-up, wrinkly blocky jowls, pink lips/tongue, folded small ears, indoor
im = make_bg("neutral")
t = fur_tex(8, 1.2, 1.2)
im = paint(im, ellipse_mask(32, 55, 23, 15, blur=1.2), (242, 240, 236), t, (32, 52, 24))
# small folded rose ears
im = paint(im, ellipse_mask(15, 21, 5.0, 7.0, angle=0.4, blur=0.9), (225, 218, 214), t)
im = paint(im, ellipse_mask(49, 21, 5.0, 7.0, angle=-0.4, blur=0.9), (225, 218, 214), t)
# huge blocky wide white head
im = paint(im, ellipse_mask(32, 28, 18.0, 15.0, blur=1.0), (246, 244, 240), t, (32, 25, 19))
# pinkish skin tint around snout/jowls
im = paint(im, ellipse_mask(32, 35, 11.0, 6.5, blur=1.4), (235, 218, 215), t)
im = add_eyes_nose(im, ex_off=8.5, ey=25, er=2.1, ny=32, nr=3.5, tongue=True)
imgs.append(im)

# 1: AmBulldog full-body standing on grass, stocky smooth WHITE with brindle rump/eye patch
im = make_bg("grass_sky")
t = fur_tex(8, 1.1, 1.1)
# legs
for lx in [21, 27, 43, 49]:
    im = paint(im, rect_mask(lx-2.2, 40, lx+2.2, 57, blur=0.8), (238, 236, 232), t)
# stocky muscular white torso
im = paint(im, ellipse_mask(36, 36, 16.5, 9.5, blur=1.0), (242, 240, 236), t, (36, 34, 17))
# brindle patch on rump
bt = brindle_tex(np.array([120, 82, 48]), np.array([38, 28, 20]))
m_rump = ellipse_mask(46, 35, 7.5, 7.0, blur=1.0)
im = im * (1 - m_rump[:, :, None]) + bt * m_rump[:, :, None]
# blocky head on left facing 3/4
im = paint(im, ellipse_mask(19, 25, 8.5, 7.5, blur=0.9), (244, 242, 238), t, (19, 24, 9))
im = paint(im, ellipse_mask(13, 25, 3.0, 5.0, blur=0.8), (225, 220, 215), t) # ear
im = add_eyes_nose(im, cx=19, ex_off=3.5, ey=24, er=1.4, ny=28, nr=2.0)
imgs.append(im)

# 2: AmBulldog wide white face with pink jowls & tongue on grass
im = make_bg("grass")
t = fur_tex(9, 1.1, 1.1)
im = paint(im, ellipse_mask(32, 54, 22, 16, blur=1.2), (240, 238, 235), t, (32, 50, 22))
im = paint(im, ellipse_mask(15, 23, 5.2, 8.5, angle=0.3, blur=0.9), (232, 226, 220), t)
im = paint(im, ellipse_mask(49, 23, 5.2, 8.5, angle=-0.3, blur=0.9), (232, 226, 220), t)
im = paint(im, ellipse_mask(32, 28, 17.5, 14.5, blur=1.0), (245, 242, 238), t, (32, 26, 18))
im = paint(im, ellipse_mask(32, 36, 10.5, 6.0, blur=1.3), (232, 212, 208), t)
im = add_eyes_nose(im, ex_off=8.0, ey=25, er=2.1, ny=32, nr=3.4, tongue=True)
imgs.append(im)

# 3: PitBull* (KNOWN u5) - smooth BLUE-GREY coat, wide blocky head, folded rose ears, white chest, wide smile + pink tongue, grass
im = make_bg("grass")
t = fur_tex(8, 1.2, 1.2)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.2), (112, 118, 128), t, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 9.5, 13.0, blur=1.2), (242, 242, 240), t)
# folded rose ears on sides of wide skull (NOT tall pointy spitz ears!)
im = paint(im, ellipse_mask(15, 20, 5.5, 4.5, angle=-0.35, blur=0.8), (96, 102, 112), t)
im = paint(im, ellipse_mask(49, 20, 5.5, 4.5, angle=0.35, blur=0.8), (96, 102, 112), t)
im = paint(im, ellipse_mask(32, 28, 16.5, 13.5, blur=1.0), (118, 124, 135), t, (32, 26, 17))
im = paint(im, ellipse_mask(32, 34, 8.5, 5.0, blur=1.2), (138, 142, 150), t)
im = add_eyes_nose(im, ex_off=8.0, ey=25, er=2.0, eye_col=(65, 52, 35), ny=31, nr=3.2, nose_col=(55, 58, 65), tongue=True)
imgs.append(im)

# 4: PitBull* (KNOWN u5) - full-body muscular dark BRINDLE standing on grass, white chest
im = make_bg("grass_sky")
bt = brindle_tex(np.array([128, 86, 48]), np.array([32, 24, 18]))
m_body = ellipse_mask(36, 36, 15.5, 8.5, blur=1.0)
for lx in [22, 27, 43, 48]:
    m_body = np.maximum(m_body, rect_mask(lx-2.0, 40, lx+2.0, 56, blur=0.8))
m_head = ellipse_mask(19, 25, 8.0, 7.0, blur=0.9)
m_all = np.maximum(m_body, m_head)
im = im * (1 - m_all[:, :, None]) + bt * m_all[:, :, None]
im = paint(im, ellipse_mask(23, 38, 4.5, 6.0, blur=0.9), (240, 238, 234)) # white chest
im = add_eyes_nose(im, cx=18, ex_off=3.2, ey=24, er=1.3, ny=27, nr=1.9)
imgs.append(im)

# 5: PitBull* (KNOWN u5) - smooth BLACK AND WHITE blocky head, white blaze/muzzle/chest, rose ears, indoor
im = make_bg("indoor")
t = fur_tex(8, 1.2, 1.2)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.2), (28, 28, 30), t)
im = paint(im, ellipse_mask(32, 54, 11, 14, blur=1.2), (242, 240, 238), t)
im = paint(im, ellipse_mask(15, 20, 5.5, 4.5, angle=-0.3, blur=0.8), (22, 22, 25), t)
im = paint(im, ellipse_mask(49, 20, 5.5, 4.5, angle=0.3, blur=0.8), (22, 22, 25), t)
im = paint(im, ellipse_mask(32, 28, 16.5, 13.5, blur=1.0), (32, 32, 35), t, (32, 25, 17))
im = paint(im, ellipse_mask(32, 35, 10.0, 6.0, blur=1.1), (242, 240, 238), t)
im = paint(im, ellipse_mask(32, 23, 2.5, 10.0, blur=1.0), (242, 240, 238), t)
im = add_eyes_nose(im, ex_off=8.0, ey=25, er=2.0, eye_col=(45, 32, 20), ny=32, nr=3.2, tongue=True)
imgs.append(im)

# 6: EngSetter full-body standing on grass, white with fine black belton speckles, feathered legs/tail, long dark ear
im = make_bg("grass_sky")
sp = speckle_field((242, 242, 242), (28, 28, 32), density=0.22, sigma=0.7)
m_body = ellipse_mask(35, 35, 16.5, 8.0, blur=1.1)
# feathered belly fringe & tail & legs
m_body = np.maximum(m_body, ellipse_mask(35, 41, 13.0, 5.0, blur=1.3))
m_body = np.maximum(m_body, ellipse_mask(52, 35, 7.0, 3.2, angle=-0.3, blur=1.1))
for lx in [22, 26, 43, 47]:
    m_body = np.maximum(m_body, rect_mask(lx-2.0, 39, lx+2.0, 56, blur=0.9))
m_head = ellipse_mask(17, 23, 7.5, 6.5, blur=0.9)
m_snout = ellipse_mask(10, 25, 4.5, 3.0, blur=0.8)
m_all = np.maximum.reduce([m_body, m_head, m_snout])
im = im * (1 - m_all[:, :, None]) + sp * m_all[:, :, None]
im = paint(im, ellipse_mask(20, 27, 3.5, 7.5, blur=0.8), (35, 35, 40)) # long dark drooping ear
im = paint(im, ellipse_mask(14, 22, 1.2, 1.2, blur=0.4), (20, 15, 12)) # eye
im = paint(im, ellipse_mask(7, 25, 1.6, 1.4, blur=0.4), (20, 18, 18))  # nose
imgs.append(im)

# 7: EngSetter ORANGE BELTON close-up head on grass (white with warm orange-tan fine speckles, orange speckled long drooping ears)
im = make_bg("grass")
sp = speckle_field((244, 240, 234), (195, 110, 42), density=0.22, sigma=0.75)
m_body = ellipse_mask(32, 54, 21, 16, blur=1.2)
m_head = ellipse_mask(32, 27, 13.5, 14.5, blur=1.0)
m_ears = np.maximum(ellipse_mask(16, 32, 6.5, 14.0, angle=0.1, blur=1.0),
                    ellipse_mask(48, 32, 6.5, 14.0, angle=-0.1, blur=1.0))
m_all = np.maximum.reduce([m_body, m_head, m_ears])
im = im * (1 - m_all[:, :, None]) + sp * m_all[:, :, None]
# slightly denser orange on ears
im = paint(im, m_ears * 0.45, (190, 108, 42))
im = add_eyes_nose(im, ex_off=6.0, ey=25, er=2.1, eye_col=(45, 28, 16), ny=35, nr=2.8)
imgs.append(im)

# 8: EngSetter BLUE BELTON / TRICOLOR head on grass (heavily black-ticked white, long black feathered drooping ears, tan eyebrow spots)
im = make_bg("grass")
sp = speckle_field((240, 240, 242), (24, 25, 30), density=0.28, sigma=0.75)
m_body = ellipse_mask(32, 54, 21, 16, blur=1.2)
m_head = ellipse_mask(32, 27, 13.5, 14.5, blur=1.0)
im = im * (1 - np.maximum(m_body, m_head)[:, :, None]) + sp * np.maximum(m_body, m_head)[:, :, None]
t = fur_tex(14, 0.8, 3.2)
im = paint(im, ellipse_mask(16, 32, 6.5, 14.5, angle=0.1, blur=1.0), (28, 28, 32), t)
im = paint(im, ellipse_mask(48, 32, 6.5, 14.5, angle=-0.1, blur=1.0), (28, 28, 32), t)
im = paint(im, ellipse_mask(26, 21, 2.5, 1.5, blur=0.7), (175, 110, 52)) # tan eyebrow spot
im = paint(im, ellipse_mask(38, 21, 2.5, 1.5, blur=0.7), (175, 110, 52))
im = add_eyes_nose(im, ex_off=6.0, ey=25, er=2.1, eye_col=(35, 22, 14), ny=35, nr=2.8)
imgs.append(im)

# 9: Havanese BLACK-AND-WHITE long shaggy wavy fur indoors
im = make_bg("indoor")
t = fur_tex(26, 0.75, 4.5)
im = paint(im, ellipse_mask(32, 52, 21, 16, blur=1.5), (236, 234, 230), t, (32, 48, 22))
im = paint(im, ellipse_mask(43, 51, 10, 11, blur=1.5), (32, 32, 35), t) # black patch on body
im = paint(im, ellipse_mask(15, 30, 8.0, 13.5, angle=0.12, blur=1.4), (32, 32, 35), t) # shaggy black ears
im = paint(im, ellipse_mask(49, 30, 8.0, 13.5, angle=-0.12, blur=1.4), (32, 32, 35), t)
im = paint(im, ellipse_mask(32, 27, 16.0, 14.0, blur=1.5), (240, 238, 235), t, (32, 26, 17))
im = paint(im, ellipse_mask(23, 24, 7.0, 6.5, blur=1.5), (38, 38, 42), t) # black patch over one eye
im = add_eyes_nose(im, ex_off=6.0, ey=26, er=2.1, ny=32, nr=2.3)
imgs.append(im)

# 10: Havanese small CREAM/SILVER/TAN shaggy sitting full-body indoors
im = make_bg("indoor")
t = fur_tex(24, 0.75, 4.2)
im = paint(im, ellipse_mask(32, 46, 17.0, 14.5, blur=1.6), (218, 205, 185), t, (32, 45, 18))
im = paint(im, ellipse_mask(19, 28, 6.5, 11.0, angle=0.15, blur=1.3), (155, 140, 122), t)
im = paint(im, ellipse_mask(45, 28, 6.5, 11.0, angle=-0.15, blur=1.3), (155, 140, 122), t)
im = paint(im, ellipse_mask(32, 24, 13.0, 11.5, blur=1.4), (225, 214, 196), t, (32, 23, 14))
im = add_eyes_nose(im, ex_off=5.0, ey=24, er=1.9, ny=29, nr=2.1)
imgs.append(im)

# 11: Havanese small shaggy WHITE full-body sitting on GREEN GRASS
im = make_bg("grass_sky")
t = fur_tex(22, 0.75, 4.2)
im = paint(im, ellipse_mask(34, 44, 15.5, 12.0, blur=1.5), (238, 236, 232), t, (34, 42, 16))
im = paint(im, ellipse_mask(16, 29, 5.5, 9.5, angle=0.1, blur=1.2), (218, 215, 210), t)
im = paint(im, ellipse_mask(38, 29, 5.5, 9.5, angle=-0.1, blur=1.2), (218, 215, 210), t)
im = paint(im, ellipse_mask(27, 27, 11.5, 10.5, blur=1.4), (244, 242, 238), t, (27, 26, 12))
im = add_eyes_nose(im, cx=27, ex_off=4.5, ey=26, er=1.8, ny=31, nr=2.0)
imgs.append(im)

# 12: Wheaten Terrier full-body standing on GREEN GRASS (shaggy rectangular golden-wheaten coat + bearded boxy head)
im = make_bg("grass_sky")
t = fur_tex(22, 0.8, 3.8)
for lx in [22, 27, 42, 47]:
    im = paint(im, rect_mask(lx-2.6, 38, lx+2.6, 56, blur=1.1), (212, 178, 128), t)
im = paint(im, ellipse_mask(35, 36, 15.0, 9.0, blur=1.3), (220, 186, 134), t, (35, 34, 16))
# rectangular bearded terrier head
im = paint(im, rect_mask(12, 17, 26, 33, blur=1.4), (226, 194, 142), t, (19, 25, 10))
im = paint(im, ellipse_mask(24, 22, 3.5, 5.5, blur=1.0), (190, 155, 105), t) # folded ear
im = add_eyes_nose(im, cx=17, ex_off=3.2, ey=23, er=1.4, ny=28, nr=2.0)
imgs.append(im)

# 13: Wheaten Terrier close-up BEARDED SHAGGY head on neutral indoor bg
im = make_bg("neutral")
t = fur_tex(24, 0.8, 4.2)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.5), (216, 182, 132), t, (32, 50, 22))
im = paint(im, ellipse_mask(16, 26, 6.2, 10.0, angle=0.1, blur=1.3), (188, 152, 104), t)
im = paint(im, ellipse_mask(48, 26, 6.2, 10.0, angle=-0.1, blur=1.3), (188, 152, 104), t)
im = paint(im, rect_mask(18, 14, 46, 42, blur=2.2), (225, 192, 142), t, (32, 27, 17))
im = paint(im, ellipse_mask(32, 22, 12.0, 3.5, blur=1.3), (200, 166, 118), t) # hair fall over eyes
im = add_eyes_nose(im, ex_off=5.5, ey=26, er=1.8, ny=34, nr=2.8)
imgs.append(im)

# 14: Shiba Inu full-body standing on GREEN GRASS (fox-red plush coat, white belly/chest/legs/cheeks, erect ears, CURLED TAIL!)
im = make_bg("grass_sky")
t = fur_tex(12, 1.0, 1.2)
# legs (cream/white lower)
for lx in [21, 26, 42, 47]:
    im = paint(im, rect_mask(lx-2.0, 39, lx+2.0, 56, blur=0.8), (235, 222, 200), t)
# orange-red back/body + crisp white underside
im = paint(im, ellipse_mask(35, 36, 15.0, 8.2, blur=1.0), (212, 122, 44), t, (35, 34, 16))
im = paint(im, ellipse_mask(34, 41, 12.5, 4.2, blur=1.1), (246, 242, 232), t)
# curled spitz tail over rump!
im = paint(im, ellipse_mask(49, 27, 5.2, 5.2, blur=0.9), (218, 130, 50), t)
im = paint(im, ellipse_mask(49, 28, 2.2, 2.2, blur=0.6), (85, 138, 52))
# erect pointed triangular ears + fox head with white cheeks
im = paint(im, tri_mask((15, 20), (14, 10), (20, 16), blur=0.7), (205, 112, 38), t)
im = paint(im, tri_mask((23, 20), (26, 10), (20, 16), blur=0.7), (205, 112, 38), t)
im = paint(im, ellipse_mask(19, 24, 8.0, 7.0, blur=0.9), (215, 125, 46), t, (19, 23, 9))
im = paint(im, ellipse_mask(18, 27, 7.0, 3.8, blur=0.9), (246, 242, 232), t) # white urajiro cheeks
im = add_eyes_nose(im, cx=17, ex_off=3.2, ey=23, er=1.3, ny=27, nr=1.7)
imgs.append(im)

# 15: Shiba Inu close-up classic red face on neutral indoor bg (sharp urajiro cheeks, erect triangular ears, sleeker plush coat than Pomeranian)
im = make_bg("neutral")
t = fur_tex(10, 1.0, 1.2)
im = paint(im, ellipse_mask(32, 53, 18, 15, blur=1.1), (208, 118, 42), t, (32, 50, 19))
im = paint(im, ellipse_mask(32, 53, 11, 13, blur=1.2), (246, 242, 234), t)
im = paint(im, tri_mask((18, 21), (14, 5), (27, 15), blur=0.7), (202, 110, 36), t)
im = paint(im, tri_mask((46, 21), (50, 5), (37, 15), blur=0.7), (202, 110, 36), t)
im = paint(im, tri_mask((19, 19), (16, 9), (25, 16), blur=0.6), (238, 224, 206))
im = paint(im, tri_mask((45, 19), (48, 9), (39, 16), blur=0.6), (238, 224, 206))
im = paint(im, ellipse_mask(32, 27, 14.5, 12.5, blur=1.0), (212, 120, 44), t, (32, 25, 15))
im = paint(im, ellipse_mask(32, 33, 13.5, 7.2, blur=1.2), (247, 244, 236), t)
im = paint(im, ellipse_mask(32, 28, 4.2, 5.5, blur=1.0), (212, 120, 44), t)
im = add_eyes_nose(im, ex_off=6.5, ey=25, er=2.0, ny=33, nr=2.5)
imgs.append(im)

X3 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass03.npy", X3)
print("Saved /work/pass03.npy:", X3.shape, "range:", round(float(X3.min()), 3), round(float(X3.max()), 3))
