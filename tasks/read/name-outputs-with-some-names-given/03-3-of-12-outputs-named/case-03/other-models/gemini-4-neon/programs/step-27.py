# WHY: Build Pass 9 (16 clean high-realism cat factorial stimuli to definitively separate Siamese, Birman, and Ragdoll across u1, u3, u7)
import numpy as np
from scipy.ndimage import gaussian_filter

Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_bg(seed=900, top_col=(165, 152, 138), bot_col=(115, 102, 88)):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.4)
    f = 0.72*(n1/n1.std()) + 0.28*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array(top_col)[None, None, :] * (1 - grad) + np.array(bot_col)[None, None, :] * grad
    return base + f[:, :, None] * 10.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.75):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def tri_mask(p0, p1, p2, blur=0.65):
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def soft_fur(amp=7.0, sx=1.1, sy=1.3, seed=910):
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
        shade = 1.06 - 0.22 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def draw_cat_eyes_nose(img, cx=32, ey=25.5, ex_off=6.4, er=2.8, eye_col=(60, 155, 245),
                       almond=False, ny=32.5, nose_col=(30, 22, 18), eyering=True, sc=1.0):
    for sx in [-1, 1]:
        ang = sx * 0.26 if almond else 0.0
        ry = er * (0.72 if almond else 0.96)
        if eyering:
            rm = ellipse_mask(cx + sx * ex_off, ey, er + 0.6*sc, ry + 0.5*sc, angle=ang, blur=0.4)
            img = paint(img, rm, (26, 20, 18))
        em = ellipse_mask(cx + sx * ex_off, ey, er, ry, angle=ang, blur=0.38)
        img = paint(img, em, eye_col)
        pm = ellipse_mask(cx + sx * ex_off, ey, er * 0.42, ry * 0.72, blur=0.3)
        img = paint(img, pm, (10, 10, 14))
        cm = ellipse_mask(cx + sx * ex_off - 0.75*sc, ey - 0.65*sc, 0.7*sc, 0.7*sc, blur=0.25)
        img = paint(img, cm, (248, 250, 255))
    nm = tri_mask((cx - 2.2*sc, ny - 1.1*sc), (cx + 2.2*sc, ny - 1.1*sc), (cx, ny + 1.5*sc), blur=0.45)
    img = paint(img, nm, nose_col)
    return img

def cat_portrait(bg_seed=901, bg_top=(162, 150, 138), bg_bot=(112, 100, 88),
                 body_col=(234, 222, 200), ruff_col=None, point_col=(44, 30, 22),
                 ear_size="huge", head_shape="wedge", ruff_width=16.0,
                 mask_style="full_sharp", nose_col=(28, 20, 16),
                 paws="none", almond=True, eyering=True, fur_amp=7.0, edge_blur=0.75):
    im = make_bg(bg_seed, bg_top, bg_bot)
    t = soft_fur(fur_amp, 1.0, 1.4, seed=bg_seed + 100)
    # Body / ruff
    im = paint(im, ellipse_mask(32, 54, ruff_width, 17, blur=edge_blur + 0.4), body_col, t, (32, 50, ruff_width+2))
    if ruff_col is not None:
        # soft fluffy plush chest mane & cheek ruff!
        im = paint(im, ellipse_mask(32, 47, ruff_width * 0.92, 12.0, blur=2.0), ruff_col, t)
        im = paint(im, ellipse_mask(32, 35, ruff_width * 0.80, 9.5, blur=2.2), ruff_col, t)
    if paws == "white":
        im = paint(im, ellipse_mask(24, 60.5, 5.2, 3.2, blur=0.7), (248, 248, 248))
        im = paint(im, ellipse_mask(40, 60.5, 5.2, 3.2, blur=0.7), (248, 248, 248))
    elif paws == "dark":
        im = paint(im, ellipse_mask(24, 60.5, 4.4, 3.2, blur=0.7), point_col)
        im = paint(im, ellipse_mask(40, 60.5, 4.4, 3.2, blur=0.7), point_col)

    # Ears
    if ear_size == "huge":
        eL = ((18, 22), (8, 3), (29, 15))
        eR = ((46, 22), (56, 3), (35, 15))
    elif ear_size == "med":
        eL = ((18, 21), (14, 7), (28, 15))
        eR = ((46, 21), (50, 7), (36, 15))
    else: # small
        eL = ((19, 21), (16, 10), (27, 16))
        eR = ((45, 21), (48, 10), (37, 16))
    im = paint(im, tri_mask(*eL, blur=0.65), point_col, t)
    im = paint(im, tri_mask(*eR, blur=0.65), point_col, t)

    # Head
    if head_shape == "wedge":
        hm = np.maximum(tri_mask((18, 22), (46, 22), (32, 42), blur=edge_blur + 0.3),
                        ellipse_mask(32, 26, 12.2, 11.2, blur=edge_blur))
    elif head_shape == "round":
        hm = ellipse_mask(32, 27, 16.0, 14.0, blur=edge_blur + 0.3)
    else: # broad_plush
        hm = ellipse_mask(32, 27, 17.5, 14.8, blur=edge_blur + 0.6)
    im = paint(im, hm, body_col, t, (32, 25, 16))

    # Mask
    if mask_style == "full_sharp":
        im = paint(im, ellipse_mask(32, 29, 10.0, 9.0, blur=1.4), point_col, t)
    elif mask_style == "full_soft":
        im = paint(im, ellipse_mask(32, 29, 10.5, 8.8, blur=2.2), point_col, t)
    elif mask_style == "mitted":
        im = paint(im, ellipse_mask(32, 28, 10.5, 8.0, blur=2.0), point_col, t)
        im = paint(im, ellipse_mask(32, 37, 6.8, 4.0, blur=1.2), (249, 248, 246), t)
    elif mask_style == "bicolor_V":
        # soft upper dark patches over eyes/forehead + crisp white inverted V on forehead/nose/cheeks!
        im = paint(im, ellipse_mask(23, 22, 8.8, 6.8, angle=-0.35, blur=1.6), point_col, t)
        im = paint(im, ellipse_mask(41, 22, 8.8, 6.8, angle=0.35, blur=1.6), point_col, t)
        im = paint(im, tri_mask((32, 20), (19, 38), (45, 38), blur=1.3), (249, 248, 246), t)

    im = draw_cat_eyes_nose(im, cx=32, ey=25.5, ex_off=6.4, er=2.8 if almond else 3.0,
                            almond=almond, ny=32.5, nose_col=nose_col, eyering=eyering)
    return im

imgs = []

# === SWEEP 1 (0..2): PURE SHAPE / EAR / RUFF ABLATION (IDENTICAL BG=901, IDENTICAL COLORS!) ===
# 00: Extreme Siamese (wedge head, huge flared ears, sleek narrow body, sharp full dark mask, almond blue eyes)
imgs.append(cat_portrait(901, ear_size="huge", head_shape="wedge", ruff_width=15.0,
                         mask_style="full_sharp", almond=True))
# 01: EXACT SAME colors/mask/smoothness, ONLY round head + medium ears + round blue eyes!
imgs.append(cat_portrait(901, ear_size="med", head_shape="round", ruff_width=17.5,
                         mask_style="full_soft", almond=False))
# 02: EXACT SAME as 01, ONLY add huge soft plush white-cream cheek & chest ruff!
imgs.append(cat_portrait(901, ear_size="med", head_shape="broad_plush", ruff_width=23.5,
                         ruff_col=(246, 242, 234), mask_style="full_soft", almond=False, fur_amp=9.0))

# === SWEEP 2 (3..9): PURE MASK & POINT COLOR ABLATIONS (IDENTICAL BG=901, ROUND PLUSH HEAD, MED EARS!) ===
# 03: Birman classic: warm golden-cream plush body, full dark seal mask, dark nose, NO paws
imgs.append(cat_portrait(901, body_col=(238, 224, 198), ruff_col=(246, 238, 222),
                         point_col=(46, 32, 22), ear_size="med", head_shape="round", ruff_width=22.0,
                         mask_style="full_soft", nose_col=(28, 20, 16), paws="none", almond=False, fur_amp=8.5))
# 04: EXACT SAME as 03, PLUS BRIGHT WHITE PAWS ("gloves") at bottom -> Birman signature!
imgs.append(cat_portrait(901, body_col=(238, 224, 198), ruff_col=(246, 238, 222),
                         point_col=(46, 32, 22), ear_size="med", head_shape="round", ruff_width=22.0,
                         mask_style="full_soft", nose_col=(28, 20, 16), paws="white", almond=False, fur_amp=8.5))
# 05: EXACT SAME as 04, PLUS WHITE CHIN -> Mitted Seal Ragdoll!
imgs.append(cat_portrait(901, body_col=(242, 238, 232), ruff_col=(250, 249, 247),
                         point_col=(52, 38, 30), ear_size="med", head_shape="broad_plush", ruff_width=23.5,
                         mask_style="mitted", nose_col=(32, 24, 20), paws="white", almond=False, fur_amp=8.5))
# 06: SEAL BICOLOR RAGDOLL (white inverted V + pink nose + huge white plush ruff!)
imgs.append(cat_portrait(901, body_col=(246, 244, 240), ruff_col=(250, 249, 247),
                         point_col=(56, 42, 32), ear_size="med", head_shape="broad_plush", ruff_width=24.0,
                         mask_style="bicolor_V", nose_col=(218, 138, 145), paws="none", almond=False, fur_amp=8.5))
# 07: BLUE BICOLOR RAGDOLL (cool blue-grey upper patches + white inverted V + pink nose + snow white ruff!)
imgs.append(cat_portrait(901, body_col=(246, 246, 246), ruff_col=(250, 250, 250),
                         point_col=(112, 118, 128), ear_size="med", head_shape="broad_plush", ruff_width=24.0,
                         mask_style="bicolor_V", nose_col=(218, 140, 148), paws="none", almond=False, fur_amp=8.5))
# 08: BLUE COLORPOINT RAGDOLL/BIRMAN (soft cool blue-grey full mask + platinum-white plush body!)
imgs.append(cat_portrait(901, body_col=(242, 242, 244), ruff_col=(249, 249, 250),
                         point_col=(104, 110, 122), ear_size="med", head_shape="round", ruff_width=22.5,
                         mask_style="full_soft", nose_col=(68, 72, 82), paws="white", almond=False, fur_amp=8.5))
# 09: PALE LILAC/CREAM RAGDOLL (very soft light taupe points + bright white-cream plush ruff!)
imgs.append(cat_portrait(901, body_col=(246, 242, 236), ruff_col=(250, 248, 244),
                         point_col=(145, 132, 122), ear_size="small", head_shape="broad_plush", ruff_width=23.5,
                         mask_style="full_soft", nose_col=(165, 125, 125), paws="none", almond=False, fur_amp=8.5))

# === SWEEP 3 (10..12): FULL-BODY SITTING SIAMESE vs BIRMAN vs RAGDOLL ===
# 10: Full-body sitting SLENDER SIAMESE (thin sleek cream body, long dark chocolate legs/paws/tail, wedge head, huge dark ears)
im = make_bg(902)
t = soft_fur(6.5, 1.0, 1.1, seed=920)
im = paint(im, ellipse_mask(32, 44, 10.5, 14.5, blur=0.7), (232, 220, 198), t, (32, 42, 14))
im = paint(im, ellipse_mask(46, 53, 8.5, 2.6, angle=-0.2, blur=0.6), (38, 26, 20), t) # slender dark tail
im = paint(im, ellipse_mask(28, 52, 2.6, 10.0, blur=0.6), (40, 28, 20), t) # long dark front legs
im = paint(im, ellipse_mask(36, 52, 2.6, 10.0, blur=0.6), (40, 28, 20), t)
im = paint(im, tri_mask((21, 18), (13, 3), (29, 13), blur=0.55), (38, 26, 20), t) # huge flared ears
im = paint(im, tri_mask((43, 18), (51, 3), (35, 13), blur=0.55), (38, 26, 20), t)
hm = np.maximum(tri_mask((21, 18), (43, 18), (32, 33), blur=0.8), ellipse_mask(32, 21, 9.5, 8.5, blur=0.7))
im = paint(im, hm, (232, 220, 198), t)
im = paint(im, ellipse_mask(32, 24, 7.8, 7.2, blur=1.2), (40, 28, 20), t) # sharp dark mask
im = draw_cat_eyes_nose(im, cx=32, ey=21.0, ex_off=5.0, er=2.3, almond=True, ny=26.5, nose_col=(24, 18, 14), sc=0.8)
imgs.append(im)

# 11: Full-body sitting PLUSH BIRMAN (thick golden-cream silky body & white-cream ruff, dark mask/ears/legs, BRIGHT WHITE PAWS, bushy dark tail)
im = make_bg(902)
t = soft_fur(8.5, 1.0, 1.6, seed=921)
im = paint(im, ellipse_mask(32, 46, 17.0, 15.5, blur=1.2), (238, 224, 198), t, (32, 44, 18))
im = paint(im, ellipse_mask(49, 51, 8.5, 5.2, angle=-0.25, blur=1.2), (48, 34, 24), t) # bushy dark tail
im = paint(im, ellipse_mask(32, 38, 14.5, 9.0, blur=1.8), (246, 238, 222), t) # silky ruff
im = paint(im, ellipse_mask(26, 54, 3.8, 7.5, blur=0.8), (52, 36, 26), t) # dark front legs
im = paint(im, ellipse_mask(38, 54, 3.8, 7.5, blur=0.8), (52, 36, 26), t)
im = paint(im, ellipse_mask(26, 60.5, 4.2, 2.8, blur=0.6), (250, 250, 250)) # BRIGHT WHITE GLOVES!
im = paint(im, ellipse_mask(38, 60.5, 4.2, 2.8, blur=0.6), (250, 250, 250))
im = paint(im, tri_mask((21, 18), (17, 6), (29, 13), blur=0.6), (48, 34, 24), t)
im = paint(im, tri_mask((43, 18), (47, 6), (35, 13), blur=0.6), (48, 34, 24), t)
im = paint(im, ellipse_mask(32, 22, 12.5, 11.0, blur=1.0), (238, 224, 198), t)
im = paint(im, ellipse_mask(32, 24, 8.5, 7.2, blur=1.8), (48, 34, 24), t)
im = draw_cat_eyes_nose(im, cx=32, ey=21.5, ex_off=5.2, er=2.4, almond=False, ny=27.0, nose_col=(28, 20, 16), sc=0.82)
imgs.append(im)

# 12: Full-body sitting/lounging HUGE FLUFFY BICOLOR RAGDOLL (massive snow-white plush body & ruff, white paws, soft seal/grey ears, white inverted V, pink nose)
im = make_bg(902)
t = soft_fur(8.5, 1.0, 1.6, seed=922)
im = paint(im, ellipse_mask(33, 47, 20.5, 15.0, blur=1.4), (247, 246, 244), t, (33, 45, 21))
im = paint(im, ellipse_mask(50, 52, 9.0, 5.5, angle=-0.2, blur=1.3), (88, 76, 68), t) # fluffy grey-brown tail
im = paint(im, ellipse_mask(32, 38, 17.0, 9.5, blur=1.8), (251, 250, 249), t) # huge snow white ruff
im = paint(im, tri_mask((20, 18), (16, 6), (29, 13), blur=0.65), (72, 58, 48), t)
im = paint(im, tri_mask((44, 18), (48, 6), (35, 13), blur=0.65), (72, 58, 48), t)
im = paint(im, ellipse_mask(32, 22, 14.0, 11.8, blur=1.1), (248, 247, 245), t)
im = paint(im, ellipse_mask(24, 19, 6.8, 5.2, angle=-0.35, blur=1.4), (76, 62, 52), t)
im = paint(im, ellipse_mask(40, 19, 6.8, 5.2, angle=0.35, blur=1.4), (76, 62, 52), t)
im = paint(im, tri_mask((32, 17), (21, 31), (43, 31), blur=1.1), (250, 250, 249), t) # white inverted V
im = draw_cat_eyes_nose(im, cx=32, ey=21.5, ex_off=5.5, er=2.5, almond=False, ny=27.0, nose_col=(220, 140, 148), sc=0.84)
imgs.append(im)

# === SWEEP 4 (13..15): BACKGROUND / WARMTH / SHARPNESS CONTROLS ON #00 SIAMESE (isolating u3 vs u7!) ===
# 13: Same sleek Siamese as #00, on WARM GOLDEN-CREAM BG + warmer golden-cream body
imgs.append(cat_portrait(901, bg_top=(192, 172, 142), bg_bot=(145, 122, 92),
                         body_col=(240, 224, 192), point_col=(44, 30, 22),
                         ear_size="huge", head_shape="wedge", ruff_width=15.0,
                         mask_style="full_sharp", almond=True))
# 14: Same sleek Siamese as #00, on COOL DARK GREEN-SLATE BG + cooler pale white-ivory body
imgs.append(cat_portrait(901, bg_top=(82, 102, 88), bg_bot=(48, 64, 52),
                         body_col=(236, 234, 228), point_col=(36, 28, 24),
                         ear_size="huge", head_shape="wedge", ruff_width=15.0,
                         mask_style="full_sharp", almond=True))
# 15: Same sleek Siamese as #00, NO dark eye outline rings + softer blur=1.1 (matching P2:10_Siamese style!)
imgs.append(cat_portrait(901, bg_top=(175, 160, 145), bg_bot=(120, 100, 85),
                         body_col=(234, 222, 200), point_col=(44, 30, 22),
                         ear_size="huge", head_shape="wedge", ruff_width=15.5,
                         mask_style="full_sharp", almond=True, eyering=False, edge_blur=1.1))

X9 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass09.npy", X9)
print("Saved /work/pass09.npy:", X9.shape, "range:", round(float(X9.min()), 3), round(float(X9.max()), 3))
