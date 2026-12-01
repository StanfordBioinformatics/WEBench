# WHY: Build Pass 11 (16 zero-confound anatomical factorial cat probes on identical neutral background and identical ivory/seal colors)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

# ONE IDENTICAL NEUTRAL BG FOR ALL 16 IMAGES!
r_bg = np.random.default_rng(1100)
n1 = gaussian_filter(r_bg.normal(0, 1, (64, 64)), sigma=4.2)
n2 = gaussian_filter(r_bg.normal(0, 1, (64, 64)), sigma=1.2)
f_bg = 0.70*(n1/n1.std()) + 0.30*(n2/n2.std())
grad = (Y / 64.0)[:, :, None]
NEUTRAL_BG = (np.array([150.0, 146.0, 142.0])[None, None, :] * (1 - grad) +
              np.array([102.0, 98.0, 94.0])[None, None, :] * grad +
              f_bg[:, :, None] * 10.0)

# ONE IDENTICAL SOFT FUR TEXTURE FOR ALL 16 IMAGES!
r_tex = np.random.default_rng(1111)
nt = gaussian_filter(r_tex.normal(0, 1, (64, 64)), sigma=(1.3, 1.0))
SOFT_TEX = ((nt / nt.std()) * 7.5)[:, :, None] * np.ones((1, 1, 3))

# IDENTICAL BASE COLORS FOR ALL 16 IMAGES!
BODY_COL = (228, 220, 206)
POINT_COL = (36, 26, 20)

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.65):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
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

def paint(img, mask, color, texture=SOFT_TEX, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.06 - 0.22 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def draw_eyes_nose(img, cx=32, ey=25.0, ex_off=6.2, er=2.7, almond=True,
                   ny=32.5, nose_col=(22, 16, 14), sc=1.0):
    for sx in [-1, 1]:
        ang = sx * 0.28 if almond else 0.0
        ry = er * (0.70 if almond else 0.96)
        rm = ellipse_mask(cx + sx * ex_off, ey, er + 0.55*sc, ry + 0.45*sc, angle=ang, blur=0.38)
        img = paint(img, rm, (22, 16, 15), None)
        em = ellipse_mask(cx + sx * ex_off, ey, er, ry, angle=ang, blur=0.35)
        img = paint(img, em, (58, 155, 245), None)
        pm = ellipse_mask(cx + sx * ex_off, ey, er * 0.38, ry * 0.72, blur=0.28)
        img = paint(img, pm, (8, 8, 12), None)
        cm = ellipse_mask(cx + sx * ex_off - 0.7*sc, ey - 0.6*sc, 0.65*sc, 0.65*sc, blur=0.25)
        img = paint(img, cm, (248, 250, 255), None)
    nm = tri_mask((cx - 2.1*sc, ny - 1.1*sc), (cx + 2.1*sc, ny - 1.1*sc), (cx, ny + 1.4*sc), blur=0.4)
    img = paint(img, nm, nose_col, None)
    return img

def portrait_factorial(siam_head, birm_body, bicolor_V,
                       force_paws=None, snow_ruff=False, extra_dark_mask=False, mitted_chin=False):
    im = NEUTRAL_BG.copy()
    # Body factor: sleek slender + dark paws vs broad fluffy ruff + white paws
    if birm_body:
        im = paint(im, ellipse_mask(32, 54, 23.0, 17, blur=1.2), BODY_COL, SOFT_TEX, (32, 50, 24))
        rc = (250, 250, 250) if snow_ruff else (238, 232, 220)
        im = paint(im, ellipse_mask(32, 46, 20.5, 11.5, blur=1.8), rc, SOFT_TEX)
        paws = "white" if force_paws is None else force_paws
    else:
        im = paint(im, ellipse_mask(32, 54, 13.5, 17, blur=0.65), BODY_COL, SOFT_TEX, (32, 50, 16))
        paws = "dark" if force_paws is None else force_paws

    if paws == "white":
        im = paint(im, ellipse_mask(24, 60.5, 5.2, 3.2, blur=0.65), (249, 249, 249), None)
        im = paint(im, ellipse_mask(40, 60.5, 5.2, 3.2, blur=0.65), (249, 249, 249), None)
    elif paws == "dark":
        im = paint(im, ellipse_mask(24, 60.5, 4.4, 3.2, blur=0.65), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(40, 60.5, 4.4, 3.2, blur=0.65), POINT_COL, SOFT_TEX)

    # Head factor: huge flared bat ears + angular wedge + almond eyes vs medium ears + broad round head + round eyes
    if siam_head:
        im = paint(im, tri_mask((19, 23), (6, 2), (29, 15), blur=0.5), POINT_COL, SOFT_TEX)
        im = paint(im, tri_mask((45, 23), (58, 2), (35, 15), blur=0.5), POINT_COL, SOFT_TEX)
        hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 43), blur=0.7),
                        ellipse_mask(32, 25, 11.2, 10.5, blur=0.6))
        im = paint(im, hm, BODY_COL, SOFT_TEX)
    else:
        im = paint(im, tri_mask((18, 21), (14, 8), (28, 15), blur=0.6), POINT_COL, SOFT_TEX)
        im = paint(im, tri_mask((46, 21), (50, 8), (36, 15), blur=0.6), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(32, 27, 16.5, 14.2, blur=1.0), BODY_COL, SOFT_TEX, (32, 25, 17))

    # Mask factor: full dark seal mask vs bicolor white inverted V + pink nose
    if bicolor_V:
        im = paint(im, ellipse_mask(23, 22, 8.6, 6.6, angle=-0.35, blur=1.5), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(41, 22, 8.6, 6.6, angle=0.35, blur=1.5), POINT_COL, SOFT_TEX)
        im = paint(im, tri_mask((32, 20), (19, 38), (45, 38), blur=1.2), (249, 248, 246), SOFT_TEX)
        nc = (218, 138, 145)
    else:
        rx, ry = (11.2, 10.2) if extra_dark_mask else (10.0, 9.0)
        mc = (24, 18, 15) if extra_dark_mask else POINT_COL
        im = paint(im, ellipse_mask(32, 29, rx, ry, blur=1.4), mc, SOFT_TEX)
        if mitted_chin:
            im = paint(im, ellipse_mask(32, 37, 7.2, 4.0, blur=1.0), (249, 249, 248), SOFT_TEX)
        nc = (22, 16, 14)

    im = draw_eyes_nose(im, cx=32, ey=25.0 if siam_head else 25.5, ex_off=6.0 if siam_head else 6.5,
                        er=2.7 if siam_head else 2.9, almond=siam_head, ny=32.8, nose_col=nc)
    return im

def fullbody_factorial(siam_head, birm_body):
    im = NEUTRAL_BG.copy()
    if birm_body:
        im = paint(im, ellipse_mask(32, 46, 17.5, 15.5, blur=1.1), BODY_COL, SOFT_TEX, (32, 44, 18))
        im = paint(im, ellipse_mask(49, 50, 8.5, 5.2, angle=-0.25, blur=1.1), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(32, 38, 14.5, 8.5, blur=1.6), (240, 234, 224), SOFT_TEX)
        im = paint(im, ellipse_mask(26, 54, 3.6, 7.6, blur=0.7), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(38, 54, 3.6, 7.6, blur=0.7), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(26, 60.5, 4.2, 2.8, blur=0.55), (249, 249, 248), None)
        im = paint(im, ellipse_mask(38, 60.5, 4.2, 2.8, blur=0.55), (249, 249, 248), None)
    else:
        im = paint(im, ellipse_mask(32, 45, 10.0, 14.5, blur=0.65), BODY_COL, SOFT_TEX, (32, 43, 14))
        im = paint(im, ellipse_mask(46, 53, 9.0, 2.5, angle=-0.2, blur=0.55), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(28, 52, 2.5, 10.5, blur=0.55), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(36, 52, 2.5, 10.5, blur=0.55), POINT_COL, SOFT_TEX)

    if siam_head:
        im = paint(im, tri_mask((21, 18), (11, 2), (29, 13), blur=0.5), POINT_COL, SOFT_TEX)
        im = paint(im, tri_mask((43, 18), (53, 2), (35, 13), blur=0.5), POINT_COL, SOFT_TEX)
        hm = np.maximum(tri_mask((21, 18), (43, 18), (32, 34), blur=0.7),
                        ellipse_mask(32, 21, 9.2, 8.2, blur=0.6))
        im = paint(im, hm, BODY_COL, SOFT_TEX)
    else:
        im = paint(im, tri_mask((21, 18), (17, 6), (29, 13), blur=0.55), POINT_COL, SOFT_TEX)
        im = paint(im, tri_mask((43, 18), (47, 6), (35, 13), blur=0.55), POINT_COL, SOFT_TEX)
        im = paint(im, ellipse_mask(32, 22, 12.8, 11.2, blur=0.95), BODY_COL, SOFT_TEX)

    im = paint(im, ellipse_mask(32, 24, 8.0, 7.2, blur=1.2), POINT_COL, SOFT_TEX)
    im = draw_eyes_nose(im, cx=32, ey=21.2, ex_off=5.0, er=2.3 if siam_head else 2.5,
                        almond=siam_head, ny=26.8, nose_col=(20, 14, 12), sc=0.8)
    return im

imgs = [
    # 00..07: 2x2x2 portrait factorial (siam_head, birm_body, bicolor_V)
    portrait_factorial(True,  False, False),  # 00: SH + SB + Full (Siamese)
    portrait_factorial(True,  True,  False),  # 01: SH + BB + Full
    portrait_factorial(False, False, False),  # 02: BH + SB + Full
    portrait_factorial(False, True,  False),  # 03: BH + BB + Full (Birman)
    portrait_factorial(True,  False, True),   # 04: SH + SB + BicV
    portrait_factorial(True,  True,  True),   # 05: SH + BB + BicV
    portrait_factorial(False, False, True),   # 06: BH + SB + BicV
    portrait_factorial(False, True,  True),   # 07: BH + BB + BicV (Ragdoll)
    # 08..11: 2x2 full-body factorial (siam_head, birm_body)
    fullbody_factorial(True,  False),         # 08: FB SH + SB (Siamese)
    fullbody_factorial(True,  True),          # 09: FB SH + BB
    fullbody_factorial(False, False),         # 10: FB BH + SB
    fullbody_factorial(False, True),          # 11: FB BH + BB (Birman)
    # 12..15: 4 single-feature ablations
    portrait_factorial(False, True,  False, force_paws="dark"),       # 12: 03 with dark paws
    portrait_factorial(False, True,  False, snow_ruff=True),          # 13: 03 with snow-white ruff
    portrait_factorial(True,  False, False, extra_dark_mask=True),    # 14: 00 with extra dark mask
    portrait_factorial(False, True,  False, mitted_chin=True),        # 15: 03 with white chin (mitted)
]

X11 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass11.npy", X11)
print("Saved /work/pass11.npy:", X11.shape, "range:", round(float(X11.min()), 3), round(float(X11.max()), 3))
