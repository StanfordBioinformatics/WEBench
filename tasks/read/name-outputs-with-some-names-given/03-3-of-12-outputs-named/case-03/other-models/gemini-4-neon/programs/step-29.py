# WHY: Build Pass 10 (16 surgical probes: 6 sleek Siamese, 3 Birman, 3 Ragdoll, 2 pale Wheaten Terrier, 2 pure-white American Bulldog)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_bg(seed=1000, top_col=(145, 140, 134), bot_col=(95, 90, 84), amp=11.0):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.0)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.1)
    f = 0.68*(n1/n1.std()) + 0.32*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array(top_col)[None, None, :] * (1 - grad) + np.array(bot_col)[None, None, :] * grad
    return base + f[:, :, None] * amp

def grass_bg(seed=1050, with_sky=False):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.2)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(1.6, 0.65))
    f = 0.55*(n1/n1.std()) + 0.45*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([86, 130, 54])[None, None, :] * (1 - 0.34*grad) + np.array([48, 86, 30])[None, None, :] * (0.34*grad)
    img = base + f[:, :, None] * np.array([16, 22, 11])[None, None, :]
    if with_sky:
        top = np.clip((17 - Y) / 9.0, 0, 1)[:, :, None]
        sky = np.array([172, 188, 178])[None, None, :] + (n1/n1.std())[:, :, None] * 10.0
        img = img * (1 - 0.65*top) + sky * (0.65*top)
    return img

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.6):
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

def fur_tex(amp=8.0, sx=0.9, sy=1.0, seed=1010):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n = n / (n.std() + 1e-8)
    return (n * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.06 - 0.24 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def draw_cat_eyes_nose(img, cx=32, ey=25.0, ex_off=6.2, er=2.7, eye_col=(55, 155, 245),
                       almond=True, ny=32.5, nose_col=(24, 18, 15), sc=1.0):
    for sx in [-1, 1]:
        ang = sx * 0.28 if almond else 0.0
        ry = er * (0.70 if almond else 0.96)
        rm = ellipse_mask(cx + sx * ex_off, ey, er + 0.6*sc, ry + 0.5*sc, angle=ang, blur=0.38)
        img = paint(img, rm, (20, 16, 15))
        em = ellipse_mask(cx + sx * ex_off, ey, er, ry, angle=ang, blur=0.35)
        img = paint(img, em, eye_col)
        pm = ellipse_mask(cx + sx * ex_off, ey, er * 0.36, ry * 0.72, blur=0.28)
        img = paint(img, pm, (8, 8, 12))
        cm = ellipse_mask(cx + sx * ex_off - 0.7*sc, ey - 0.6*sc, 0.65*sc, 0.65*sc, blur=0.25)
        img = paint(img, cm, (248, 250, 255))
    nm = tri_mask((cx - 2.1*sc, ny - 1.1*sc), (cx + 2.1*sc, ny - 1.1*sc), (cx, ny + 1.4*sc), blur=0.4)
    img = paint(img, nm, nose_col)
    return img

imgs = []

# === 00..05: 6 DIVERSE SLEEK SIAMESE VARIANTS (testing u7 vs u3!) ===
# 00: Modern sleek seal-point Siamese close-up (cool pale fawn-ivory coat, MASSIVE wide-flared dark bat ears, narrow long wedge face, jet-dark mask, cool neutral bg)
im = make_bg(1001, (132, 136, 134), (78, 82, 80))
t = fur_tex(7.0, 0.85, 0.9, seed=1011)
im = paint(im, ellipse_mask(32, 55, 13.5, 17, blur=0.6), (212, 202, 188), t, (32, 50, 16))
im = paint(im, tri_mask((19, 23), (5, 2), (29, 15), blur=0.5), (30, 22, 18), t) # huge flared bat ears
im = paint(im, tri_mask((45, 23), (59, 2), (35, 15), blur=0.5), (30, 22, 18), t)
hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 43), blur=0.7), ellipse_mask(32, 25, 11.2, 10.5, blur=0.6))
im = paint(im, hm, (212, 202, 188), t)
im = paint(im, ellipse_mask(32, 29, 9.8, 9.2, blur=1.1), (32, 24, 20), t)
im = draw_cat_eyes_nose(im, cx=32, ey=25.0, ex_off=6.0, er=2.7, almond=True, ny=33.0, nose_col=(20, 15, 14))
imgs.append(im)

# 01: Walking / standing SIDE-PROFILE SLEEK SIAMESE (slender pale fawn torso, dark shaded back, long thin dark legs/paws/tail, wedge head, huge dark ears)
im = make_bg(1002, (138, 142, 136), (88, 92, 86))
t = fur_tex(6.5, 0.85, 0.9, seed=1012)
# long slender dark tail curving up
im = paint(im, ellipse_mask(52, 27, 2.2, 11.5, angle=0.2, blur=0.6), (32, 24, 20), t)
# thin dark legs
for lx in [22, 27, 43, 47]:
    im = paint(im, rect_mask(lx-1.6, 38, lx+1.6, 57, blur=0.5), (36, 28, 22), t)
# sleek slender pale fawn body + shaded brown spine
im = paint(im, ellipse_mask(35, 36, 15.5, 6.8, blur=0.65), (214, 200, 180), t, (35, 35, 16))
im = paint(im, ellipse_mask(36, 32, 13.5, 3.2, blur=1.2), (138, 118, 98), t)
# sleek neck & angular wedge head
im = paint(im, ellipse_mask(21, 28, 4.5, 6.5, angle=0.3, blur=0.6), (212, 198, 178), t)
im = paint(im, tri_mask((17, 19), (12, 5), (23, 14), blur=0.5), (30, 22, 18), t) # huge ears
im = paint(im, tri_mask((22, 19), (25, 5), (18, 14), blur=0.5), (30, 22, 18), t)
im = paint(im, ellipse_mask(17, 21, 6.8, 5.5, blur=0.6), (208, 194, 174), t)
im = paint(im, ellipse_mask(14, 22.5, 5.2, 4.2, blur=0.9), (32, 24, 20), t) # dark mask
im = paint(im, ellipse_mask(14.5, 21, 1.5, 1.2, blur=0.3), (55, 155, 245)) # blue eye
imgs.append(im)

# 02: Full-body sitting SLEEK SIAMESE on cool dark-grey indoor floor (dark brown legs/tail/mask/huge ears, cool ivory sleek body)
im = make_bg(1003, (118, 124, 126), (68, 74, 76))
t = fur_tex(6.5, 0.85, 0.9, seed=1013)
im = paint(im, ellipse_mask(32, 45, 10.2, 14.5, blur=0.65), (218, 210, 196), t, (32, 43, 14))
im = paint(im, ellipse_mask(46, 53, 9.0, 2.5, angle=-0.2, blur=0.55), (30, 22, 18), t)
im = paint(im, ellipse_mask(28, 52, 2.5, 10.5, blur=0.55), (32, 24, 18), t)
im = paint(im, ellipse_mask(36, 52, 2.5, 10.5, blur=0.55), (32, 24, 18), t)
im = paint(im, tri_mask((21, 18), (11, 2), (29, 13), blur=0.5), (28, 20, 16), t)
im = paint(im, tri_mask((43, 18), (53, 2), (35, 13), blur=0.5), (28, 20, 16), t)
hm = np.maximum(tri_mask((21, 18), (43, 18), (32, 34), blur=0.7), ellipse_mask(32, 21, 9.2, 8.2, blur=0.6))
im = paint(im, hm, (218, 210, 196), t)
im = paint(im, ellipse_mask(32, 24, 7.8, 7.2, blur=1.0), (30, 22, 18), t)
im = draw_cat_eyes_nose(im, cx=32, ey=21.0, ex_off=4.8, er=2.3, almond=True, ny=26.8, nose_col=(18, 14, 12), sc=0.8)
imgs.append(im)

# 03: Sleek Siamese OUTDOORS on green grass (cool dark green foliage bg, crisp sleek ivory + dark seal points + huge ears)
im = grass_bg(1051)
t = fur_tex(6.5, 0.85, 0.9, seed=1014)
im = paint(im, ellipse_mask(32, 54, 14.0, 17, blur=0.65), (222, 214, 200), t, (32, 50, 16))
im = paint(im, tri_mask((19, 22), (7, 3), (29, 15), blur=0.5), (32, 24, 18), t)
im = paint(im, tri_mask((45, 22), (57, 3), (35, 15), blur=0.5), (32, 24, 18), t)
hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 42), blur=0.75), ellipse_mask(32, 25, 11.5, 10.5, blur=0.65))
im = paint(im, hm, (222, 214, 200), t)
im = paint(im, ellipse_mask(32, 29, 9.8, 9.0, blur=1.1), (34, 25, 20), t)
im = draw_cat_eyes_nose(im, cx=32, ey=25.0, ex_off=6.0, er=2.7, almond=True, ny=33.0, nose_col=(20, 15, 14))
imgs.append(im)

# 04: Older DARK-BODIED seal-point Siamese sitting indoors (shaded medium brown body, very dark seal legs/mask/huge ears, vivid blue eyes)
im = make_bg(1004, (132, 128, 122), (78, 75, 70))
t = fur_tex(7.0, 0.85, 0.9, seed=1015)
im = paint(im, ellipse_mask(32, 46, 11.0, 14.5, blur=0.7), (142, 122, 104), t, (32, 44, 15))
im = paint(im, ellipse_mask(28, 53, 2.6, 10.0, blur=0.55), (30, 22, 18), t)
im = paint(im, ellipse_mask(36, 53, 2.6, 10.0, blur=0.55), (30, 22, 18), t)
im = paint(im, tri_mask((21, 18), (11, 2), (29, 13), blur=0.5), (28, 20, 16), t)
im = paint(im, tri_mask((43, 18), (53, 2), (35, 13), blur=0.5), (28, 20, 16), t)
hm = np.maximum(tri_mask((21, 18), (43, 18), (32, 34), blur=0.7), ellipse_mask(32, 21, 9.4, 8.4, blur=0.6))
im = paint(im, hm, (162, 142, 122), t)
im = paint(im, ellipse_mask(32, 24, 8.2, 7.6, blur=1.0), (28, 20, 16), t)
im = draw_cat_eyes_nose(im, cx=32, ey=21.0, ex_off=4.8, er=2.3, almond=True, ny=26.8, nose_col=(18, 14, 12), sc=0.8)
imgs.append(im)

# 05: Blue-point SLEEK SIAMESE close-up (cool grey-blue sleek ears/mask, sleek platinum-grey body, huge bat ears, narrow wedge face)
im = make_bg(1005, (130, 136, 142), (76, 82, 88))
t = fur_tex(7.0, 0.85, 0.9, seed=1016)
im = paint(im, ellipse_mask(32, 55, 13.5, 17, blur=0.6), (218, 222, 226), t, (32, 50, 16))
im = paint(im, tri_mask((19, 23), (5, 2), (29, 15), blur=0.5), (78, 86, 98), t)
im = paint(im, tri_mask((45, 23), (59, 2), (35, 15), blur=0.5), (78, 86, 98), t)
hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 43), blur=0.7), ellipse_mask(32, 25, 11.2, 10.5, blur=0.6))
im = paint(im, hm, (218, 222, 226), t)
im = paint(im, ellipse_mask(32, 29, 9.6, 9.0, blur=1.1), (82, 90, 102), t)
im = draw_cat_eyes_nose(im, cx=32, ey=25.0, ex_off=6.0, er=2.7, almond=True, ny=33.0, nose_col=(52, 58, 68))
imgs.append(im)

# === 06..08: 3 CLEAN BIRMAN VARIANTS (warm golden-cream silky coat, full seal mask, dark legs + white gloves, NO white Ragdoll bib) ===
# 06: Birman close-up warm golden-cream silky coat, full dark chocolate mask, round cheeks, medium dark ears, warm indoor bg
im = make_bg(1006, (172, 156, 136), (118, 102, 84))
t = fur_tex(9.0, 0.9, 1.8, seed=1017)
im = paint(im, ellipse_mask(32, 54, 21.0, 17, blur=1.1), (228, 210, 180), t, (32, 50, 22))
im = paint(im, tri_mask((19, 21), (15, 7), (28, 15), blur=0.6), (48, 34, 24), t)
im = paint(im, tri_mask((45, 21), (49, 7), (36, 15), blur=0.6), (48, 34, 24), t)
im = paint(im, ellipse_mask(32, 27, 15.5, 13.8, blur=1.0), (232, 214, 184), t, (32, 25, 16))
im = paint(im, ellipse_mask(32, 29, 10.5, 8.8, blur=2.0), (48, 34, 24), t)
im = draw_cat_eyes_nose(im, cx=32, ey=25.5, ex_off=6.4, er=2.9, almond=False, ny=32.5, nose_col=(28, 20, 16))
imgs.append(im)

# 07: Birman full-body sitting on warm wooden floor (thick golden-cream body, dark brown front legs with crisp WHITE GLOVES, full seal mask)
im = make_bg(1007, (176, 158, 136), (124, 104, 82))
t = fur_tex(9.0, 0.9, 1.8, seed=1018)
im = paint(im, ellipse_mask(32, 46, 16.5, 15.5, blur=1.1), (230, 212, 182), t, (32, 44, 18))
im = paint(im, ellipse_mask(49, 50, 8.5, 5.0, angle=-0.25, blur=1.1), (46, 32, 22), t)
im = paint(im, ellipse_mask(26, 54, 3.6, 7.8, blur=0.7), (48, 34, 24), t)
im = paint(im, ellipse_mask(38, 54, 3.6, 7.8, blur=0.7), (48, 34, 24), t)
im = paint(im, ellipse_mask(26, 60.5, 4.2, 2.8, blur=0.55), (248, 248, 246))
im = paint(im, ellipse_mask(38, 60.5, 4.2, 2.8, blur=0.55), (248, 248, 246))
im = paint(im, tri_mask((21, 18), (17, 6), (29, 13), blur=0.55), (46, 32, 22), t)
im = paint(im, tri_mask((43, 18), (47, 6), (35, 13), blur=0.55), (46, 32, 22), t)
im = paint(im, ellipse_mask(32, 22, 12.2, 10.8, blur=0.95), (232, 214, 184), t)
im = paint(im, ellipse_mask(32, 24, 8.4, 7.2, blur=1.7), (46, 32, 22), t)
im = draw_cat_eyes_nose(im, cx=32, ey=21.5, ex_off=5.2, er=2.4, almond=False, ny=27.0, nose_col=(28, 20, 16), sc=0.82)
imgs.append(im)

# 08: Birman lounging 3/4 on indoor couch (silky golden-cream body, full chocolate-seal mask, round blue eyes, white front paws tucked)
im = make_bg(1008, (168, 152, 134), (112, 98, 84))
t = fur_tex(9.0, 0.9, 1.8, seed=1019)
im = paint(im, ellipse_mask(35, 44, 19.5, 12.5, blur=1.1), (228, 210, 180), t, (35, 42, 20))
im = paint(im, ellipse_mask(22, 54, 5.2, 3.2, blur=0.6), (248, 248, 246))
im = paint(im, ellipse_mask(33, 55, 5.2, 3.2, blur=0.6), (248, 248, 246))
im = paint(im, tri_mask((17, 20), (13, 8), (24, 15), blur=0.55), (46, 32, 22), t)
im = paint(im, tri_mask((38, 20), (42, 8), (31, 15), blur=0.55), (46, 32, 22), t)
im = paint(im, ellipse_mask(27.5, 24, 12.5, 11.2, blur=1.0), (232, 214, 184), t)
im = paint(im, ellipse_mask(27.5, 26, 8.8, 7.5, blur=1.7), (46, 32, 22), t)
im = draw_cat_eyes_nose(im, cx=27.5, ey=23.5, ex_off=5.2, er=2.4, almond=False, ny=29.0, nose_col=(28, 20, 16), sc=0.82)
imgs.append(im)

# === 09..11: 3 CLEAN RAGDOLL VARIANTS (snow-white massive plush ruff, bicolor white V + pink nose, mitted, blue bicolor) ===
# 09: Seal Bicolor Ragdoll close-up
im = make_bg(1009, (160, 152, 144), (112, 104, 96))
t = fur_tex(8.5, 1.0, 1.8, seed=1020)
im = paint(im, ellipse_mask(32, 54, 24.0, 17, blur=1.3), (248, 247, 245), t, (32, 50, 24))
im = paint(im, tri_mask((18, 21), (14, 7), (28, 15), blur=0.6), (58, 44, 34), t)
im = paint(im, tri_mask((46, 21), (50, 7), (36, 15), blur=0.6), (58, 44, 34), t)
im = paint(im, ellipse_mask(32, 27, 17.5, 14.5, blur=1.2), (248, 247, 245), t, (32, 25, 18))
im = paint(im, ellipse_mask(23, 22, 8.8, 6.8, angle=-0.35, blur=1.5), (60, 46, 36), t)
im = paint(im, ellipse_mask(41, 22, 8.8, 6.8, angle=0.35, blur=1.5), (60, 46, 36), t)
im = paint(im, tri_mask((32, 20), (19, 38), (45, 38), blur=1.2), (251, 250, 249), t)
im = draw_cat_eyes_nose(im, cx=32, ey=25.5, ex_off=6.6, er=3.0, almond=False, ny=32.5, nose_col=(220, 140, 148))
imgs.append(im)

# 10: Blue Bicolor Ragdoll lounging full-body (huge fluffy white coat, soft blue-grey ears/upper forehead/tail, white inverted V, pink nose)
im = make_bg(1010, (158, 156, 154), (108, 106, 104))
t = fur_tex(8.5, 1.0, 1.8, seed=1021)
im = paint(im, ellipse_mask(34, 46, 21.0, 14.5, blur=1.3), (248, 248, 249), t, (34, 44, 21))
im = paint(im, ellipse_mask(52, 50, 8.5, 5.2, angle=-0.2, blur=1.2), (122, 128, 138), t)
im = paint(im, tri_mask((19, 19), (15, 7), (27, 14), blur=0.6), (112, 118, 128), t)
im = paint(im, tri_mask((43, 19), (47, 7), (35, 14), blur=0.6), (112, 118, 128), t)
im = paint(im, ellipse_mask(31, 23, 14.2, 12.0, blur=1.1), (249, 249, 250), t)
im = paint(im, ellipse_mask(23, 20, 6.8, 5.2, angle=-0.35, blur=1.4), (115, 120, 130), t)
im = paint(im, ellipse_mask(39, 20, 6.8, 5.2, angle=0.35, blur=1.4), (115, 120, 130), t)
im = paint(im, tri_mask((31, 18), (20, 32), (42, 32), blur=1.1), (251, 251, 252), t)
im = draw_cat_eyes_nose(im, cx=31, ey=22.5, ex_off=5.5, er=2.5, almond=False, ny=28.0, nose_col=(222, 142, 150), sc=0.84)
imgs.append(im)

# 11: Mitted Blue-Point Ragdoll close-up (huge snow-white ruff, soft grey-blue upper mask, bright WHITE CHIN & upper lip, big round blue eyes)
im = make_bg(1011, (158, 154, 150), (108, 104, 100))
t = fur_tex(8.5, 1.0, 1.8, seed=1022)
im = paint(im, ellipse_mask(32, 54, 24.0, 17, blur=1.3), (248, 248, 249), t, (32, 50, 24))
im = paint(im, tri_mask((18, 21), (14, 7), (28, 15), blur=0.6), (104, 110, 122), t)
im = paint(im, tri_mask((46, 21), (50, 7), (36, 15), blur=0.6), (104, 110, 122), t)
im = paint(im, ellipse_mask(32, 27, 17.5, 14.5, blur=1.2), (246, 246, 248), t, (32, 25, 18))
im = paint(im, ellipse_mask(32, 28, 10.5, 8.2, blur=2.0), (108, 114, 126), t)
im = paint(im, ellipse_mask(32, 37, 7.5, 4.2, blur=1.1), (251, 251, 252), t) # white chin!
im = draw_cat_eyes_nose(im, cx=32, ey=25.5, ex_off=6.6, er=3.0, almond=False, ny=32.5, nose_col=(72, 76, 86))
imgs.append(im)

# === 12..13: 2 PALE CREAM-WHEAT SHAGGY WHEATEN TERRIERS (testing u6 hitting #1!) ===
# 12: Pale straw-beige shaggy Wheaten Terrier close-up indoors (LESS saturated orange, long shaggy hair covering eyes, big black button nose, rectangular shaggy beard!)
im = make_bg(1012, (148, 142, 134), (96, 90, 82))
t_wh = fur_tex(22.0, 0.7, 3.8, seed=1023)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.3), (206, 190, 162), t_wh, (32, 50, 22))
im = paint(im, ellipse_mask(15, 27, 6.8, 11.2, angle=0.1, blur=1.1), (168, 150, 122), t_wh)
im = paint(im, ellipse_mask(49, 27, 6.8, 11.2, angle=-0.1, blur=1.1), (168, 150, 122), t_wh)
im = paint(im, np.maximum(rect_mask(17, 13, 47, 43, blur=1.8), ellipse_mask(32, 28, 15.0, 15.5, blur=1.2)),
           (216, 200, 172), t_wh, (32, 26, 17))
# heavy hair fall almost completely covering eyes (Wheaten classic!), ONLY tiny dark hint of eyes + big black nose!
im = paint(im, ellipse_mask(26.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(37.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(32, 22.5, 13.5, 4.2, blur=1.1), (210, 194, 166), t_wh)
im = paint(im, ellipse_mask(32, 34.5, 3.6, 2.7, blur=0.45), (20, 18, 18)) # big black terrier nose!
imgs.append(im)

# 13: Pale cream-wheat shaggy Wheaten Terrier on grass (same pale straw-beige shaggy mop + rectangular beard, grass bg)
im = grass_bg(1052)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.3), (206, 190, 162), t_wh, (32, 50, 22))
im = paint(im, ellipse_mask(15, 27, 6.8, 11.2, angle=0.1, blur=1.1), (168, 150, 122), t_wh)
im = paint(im, ellipse_mask(49, 27, 6.8, 11.2, angle=-0.1, blur=1.1), (168, 150, 122), t_wh)
im = paint(im, np.maximum(rect_mask(17, 13, 47, 43, blur=1.8), ellipse_mask(32, 28, 15.0, 15.5, blur=1.2)),
           (216, 200, 172), t_wh, (32, 26, 17))
im = paint(im, ellipse_mask(26.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(37.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(32, 22.5, 13.5, 4.2, blur=1.1), (210, 194, 166), t_wh)
im = paint(im, ellipse_mask(32, 34.5, 3.6, 2.7, blur=0.45), (20, 18, 18))
imgs.append(im)

# === 14..15: 2 PURE-WHITE AMERICAN BULLDOG VARIANTS (verifying u8 hitting #1!) ===
# 14: Stocky pure-white American Bulldog standing facing right on grass (flipped from P8:00 to confirm flip invariance!)
im = grass_bg(1053, with_sky=True)
t_sm = fur_tex(12.0, 0.8, 0.85, seed=1024)
im = paint(im, ellipse_mask(29, 57, 19, 3.2, blur=1.3), (32, 48, 24))
for lx in [15, 21, 39, 45]:
    im = paint(im, rect_mask(lx-2.6, 38, lx+2.6, 56, blur=0.6), (242, 240, 236), t_sm)
im = paint(im, ellipse_mask(29, 35, 17.5, 10.2, blur=0.7), (244, 242, 238), t_sm, (29, 32, 18))
im = paint(im, ellipse_mask(11, 39, 2.2, 6.5, angle=0.2, blur=0.6), (236, 234, 230), t_sm)
im = paint(im, ellipse_mask(42, 29, 7.5, 7.5, blur=0.7), (242, 240, 236), t_sm)
im = paint(im, ellipse_mask(41, 31, 7.0, 2.0, angle=0.5, blur=0.5), (32, 28, 30))
im = paint(im, ellipse_mask(47, 23, 9.0, 8.2, blur=0.7), (246, 244, 240), t_sm, (47, 21, 10))
im = paint(im, rect_mask(48, 22, 56, 29, blur=0.7), (242, 236, 232), t_sm)
im = paint(im, ellipse_mask(42, 21, 3.5, 5.2, angle=0.2, blur=0.6), (228, 222, 218), t_sm)
im = paint(im, ellipse_mask(50, 21.5, 1.5, 1.4, blur=0.35), (22, 16, 14))
im = paint(im, ellipse_mask(54.8, 24.5, 2.0, 1.7, blur=0.4), (20, 18, 18))
im = paint(im, ellipse_mask(52.5, 28.5, 3.5, 1.2, blur=0.4), (35, 26, 26))
im = paint(im, ellipse_mask(53.5, 30.2, 1.8, 2.2, blur=0.4), (218, 112, 128))
imgs.append(im)

# 15: Stocky pure-white American Bulldog standing 3/4 facing camera on grass (wide muscular white chest, thick white legs, blocky head, small folded ears, black nose, pink tongue)
im = grass_bg(1054, with_sky=True)
im = paint(im, ellipse_mask(32, 58, 18, 3.0, blur=1.3), (32, 48, 24))
for lx in [21, 26, 38, 43]:
    im = paint(im, rect_mask(lx-2.5, 39, lx+2.5, 57, blur=0.6), (242, 240, 236), t_sm)
im = paint(im, ellipse_mask(32, 36, 15.5, 11.0, blur=0.7), (244, 242, 238), t_sm, (32, 34, 16))
im = paint(im, ellipse_mask(32, 29, 10.5, 2.2, blur=0.5), (30, 28, 30))
im = paint(im, ellipse_mask(21, 18, 3.5, 5.5, angle=0.32, blur=0.6), (226, 220, 216), t_sm)
im = paint(im, ellipse_mask(43, 18, 3.5, 5.5, angle=-0.32, blur=0.6), (226, 220, 216), t_sm)
im = paint(im, ellipse_mask(32, 22, 11.5, 9.8, blur=0.7), (246, 244, 240), t_sm, (32, 20, 12))
im = paint(im, ellipse_mask(27.5, 20.5, 1.6, 1.5, blur=0.35), (22, 16, 14))
im = paint(im, ellipse_mask(36.5, 20.5, 1.6, 1.5, blur=0.35), (22, 16, 14))
im = paint(im, ellipse_mask(32, 24.5, 2.4, 1.9, blur=0.4), (20, 18, 18))
im = paint(im, ellipse_mask(32, 28.5, 2.4, 2.8, blur=0.45), (218, 110, 126))
imgs.append(im)

X10 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass10.npy", X10)
print("Saved /work/pass10.npy:", X10.shape, "range:", round(float(X10.min()), 3), round(float(X10.max()), 3))
