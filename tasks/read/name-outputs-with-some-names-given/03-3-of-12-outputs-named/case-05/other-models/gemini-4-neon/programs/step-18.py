# WHY: Generate four surgical diagnostic batches (p09..p12) to cleanly separate {Abyssinian, Bengal, Maine Coon, Miniature Pinscher} across {u0, u6, u9, u10} and confirm all remaining breed pairs.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate

def to_std(imgs_rgb_0_255):
    arr = np.clip(imgs_rgb_0_255, 0.0, 255.0).astype(np.float64)
    arr = (arr / 255.0 - 0.5) / 0.25
    arr = np.transpose(arr, (0, 3, 1, 2))
    return arr.reshape(arr.shape[0], -1)

def fur_texture(base_rgb, amp=18.0, sx=1.2, sy=1.2, seed=0):
    r = np.random.default_rng(seed)
    n = r.standard_normal((64, 64))
    if sx > 0 or sy > 0:
        n = gaussian_filter(n, sigma=(sy, sx))
    n = n / (np.std(n) + 1e-8) * amp
    img = np.zeros((64, 64, 3), dtype=np.float64)
    for c in range(3):
        img[:, :, c] = base_rgb[c] + n
    return img

def make_bg(bg_type, seed=0):
    yy, xx = np.mgrid[0:64, 0:64]
    if bg_type == "grass":
        return fur_texture((72, 134, 48), amp=22.0, sx=1.0, sy=1.5, seed=seed)
    elif bg_type == "indoor":
        bg = fur_texture((158, 136, 114), amp=12.0, sx=3.0, sy=3.0, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -14.0)[:, :, None]
    elif bg_type == "neutral":
        return fur_texture((140, 140, 142), amp=6.0, sx=3.0, sy=3.0, seed=seed)
    elif bg_type == "blanket":
        bg = fur_texture((228, 224, 218), amp=8.0, sx=3.5, sy=3.5, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -10.0)[:, :, None]
    elif bg_type == "snow_sky":
        bg = np.zeros((64, 64, 3), dtype=np.float64)
        sky = fur_texture((135, 182, 232), amp=8.0, sx=3.0, sy=2.0, seed=seed)
        snw = fur_texture((228, 236, 246), amp=10.0, sx=2.5, sy=2.5, seed=seed+1)
        m = np.clip((yy - 26.0) / 8.0, 0.0, 1.0)[:, :, None]
        return sky * (1 - m) + snw * m
    elif bg_type == "water":
        return fur_texture((58, 104, 152), amp=18.0, sx=3.5, sy=1.0, seed=seed)
    elif bg_type == "grass_fence":
        g = fur_texture((68, 132, 46), amp=20.0, sx=1.0, sy=1.5, seed=seed)
        f = fur_texture((138, 108, 78), amp=12.0, sx=2.5, sy=2.5, seed=seed+1)
        m = np.clip((yy - 22.0) / 6.0, 0.0, 1.0)[:, :, None]
        return f * (1 - m) + g * m
    else:
        return fur_texture((135, 135, 135), amp=8.0, sx=2.0, sy=2.0, seed=seed)

def paint_ellipse(img, cy, cx, ry, rx, color, blur=1.0, alpha=1.0):
    yy, xx = np.mgrid[0:64, 0:64]
    m = ((((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0).astype(np.float64)
    if blur > 0:
        m = gaussian_filter(m, sigma=blur)
    m = np.clip(m * alpha, 0.0, 1.0)[:, :, None]
    col = np.array(color, dtype=np.float64)[None, None, :] if np.ndim(color) == 1 else color
    return img * (1.0 - m) + col * m

def paint_triangle(img, p0, p1, p2, color, blur=0.8, alpha=1.0):
    yy, xx = np.mgrid[0:64, 0:64]
    def sign(y1, x1, y2, x2):
        return (xx - x2) * (y1 - y2) - (x1 - x2) * (yy - y2)
    d1 = sign(p0[0], p0[1], p1[0], p1[1])
    d2 = sign(p1[0], p1[1], p2[0], p2[1])
    d3 = sign(p2[0], p2[1], p0[0], p0[1])
    m = (~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))).astype(np.float64)
    if blur > 0:
        m = gaussian_filter(m, sigma=blur)
    m = np.clip(m * alpha, 0.0, 1.0)[:, :, None]
    col = np.array(color, dtype=np.float64)[None, None, :] if np.ndim(color) == 1 else color
    return img * (1.0 - m) + col * m

def paint_line(img, y0, x0, y1, x1, width, color, blur=0.5, alpha=1.0):
    yy, xx = np.mgrid[0:64, 0:64]
    dy, dx = y1 - y0, x1 - x0
    L2 = dy*dy + dx*dx + 1e-8
    t = np.clip(((yy - y0)*dy + (xx - x0)*dx) / L2, 0.0, 1.0)
    dist = np.sqrt((yy - (y0 + t*dy))**2 + (xx - (x0 + t*dx))**2)
    m = (dist <= width).astype(np.float64)
    if blur > 0:
        m = gaussian_filter(m, sigma=blur)
    m = np.clip(m * alpha, 0.0, 1.0)[:, :, None]
    col = np.array(color, dtype=np.float64)[None, None, :] if np.ndim(color) == 1 else color
    return img * (1.0 - m) + col * m

def add_cat_face(img, eye_y=28, eye_sep=6.4, nose_y=36, eye_rgb=(162, 206, 72),
                 nose_rgb=(188, 110, 98), whiskers=True, big_eyes=False):
    er = 3.5 if big_eyes else 2.6
    for sgn in [-1, 1]:
        cx = 32 + sgn * eye_sep
        img = paint_ellipse(img, eye_y, cx, er+0.5, er*1.25+0.4, (22, 18, 16), blur=0.4)
        img = paint_ellipse(img, eye_y, cx, er, er*1.2, eye_rgb, blur=0.4)
        img = paint_ellipse(img, eye_y, cx, er*0.85, er*0.32, (10, 10, 10), blur=0.25)
    img = paint_triangle(img, (nose_y-1.6, 29.8), (nose_y-1.6, 34.2), (nose_y+2.0, 32), nose_rgb, blur=0.45)
    if whiskers:
        for dy in [-1.6, 0.4, 2.4]:
            img = paint_line(img, nose_y+1+dy*0.4, 25, nose_y+1+dy*2.3, 8, 0.55, (240, 238, 234), blur=0.25, alpha=0.85)
            img = paint_line(img, nose_y+1+dy*0.4, 39, nose_y+1+dy*2.3, 56, 0.55, (240, 238, 234), blur=0.25, alpha=0.85)
    return img

def add_dog_face(img, eye_y=27, eye_sep=6.2, nose_y=37, eye_rgb=(32, 22, 16), eye_r=2.2, nose_r=3.0):
    for sgn in [-1, 1]:
        cx = 32 + sgn * eye_sep
        img = paint_ellipse(img, eye_y, cx, eye_r, eye_r, eye_rgb, blur=0.4)
        img = paint_ellipse(img, eye_y, cx, eye_r*0.45, eye_r*0.45, (10, 10, 10), blur=0.25)
    img = paint_ellipse(img, nose_y, 32, nose_r*0.85, nose_r*1.15, (16, 15, 15), blur=0.5)
    return img

def draw_head_base(bg_type, coat_rgb, fur_amp=14.0, sx=1.0, sy=1.0,
                   ear_type="pointed", ear_rgb=None, ear_inner=None,
                   head_ry=15, head_rx=14, body_rgb=None, seed=900):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    body_c = coat if body_rgb is None else fur_texture(body_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+2)
    ear_c = fur_texture(coat_rgb if ear_rgb is None else ear_rgb, amp=fur_amp*0.8, sx=sx, sy=sy, seed=seed+3)
    img = paint_ellipse(bg, 56, 32, 16, 20, body_c, blur=1.4)
    if ear_type == "pointed":
        img = paint_triangle(img, (6, 17), (22, 14), (20, 28), ear_c, blur=0.8)
        img = paint_triangle(img, (6, 47), (22, 50), (20, 36), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (10, 18), (20, 17), (19, 25), ear_inner, blur=0.6)
            img = paint_triangle(img, (10, 46), (20, 47), (19, 39), ear_inner, blur=0.6)
    elif ear_type == "tall_pointed":
        img = paint_triangle(img, (2, 19), (22, 14), (20, 27), ear_c, blur=0.7)
        img = paint_triangle(img, (2, 45), (22, 50), (20, 37), ear_c, blur=0.7)
        if ear_inner is not None:
            img = paint_triangle(img, (6, 20), (20, 17), (19, 25), ear_inner, blur=0.6)
            img = paint_triangle(img, (6, 44), (20, 47), (19, 39), ear_inner, blur=0.6)
    elif ear_type == "wide_cat":
        img = paint_triangle(img, (5, 12), (24, 15), (19, 28), ear_c, blur=0.8)
        img = paint_triangle(img, (5, 52), (24, 49), (19, 36), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (9, 14), (22, 17), (19, 25), ear_inner, blur=0.6)
            img = paint_triangle(img, (9, 50), (22, 47), (19, 39), ear_inner, blur=0.6)
    elif ear_type == "small_pointed":
        img = paint_triangle(img, (10, 19), (21, 16), (20, 27), ear_c, blur=1.0)
        img = paint_triangle(img, (10, 45), (21, 48), (20, 37), ear_c, blur=1.0)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 32, 15, 11.5, 5.5, ear_c, blur=1.2)
        img = paint_ellipse(img, 32, 49, 11.5, 5.5, ear_c, blur=1.2)
    elif ear_type == "small_floppy":
        img = paint_triangle(img, (19, 14), (31, 13), (22, 23), ear_c, blur=0.9)
        img = paint_triangle(img, (19, 50), (31, 51), (22, 41), ear_c, blur=0.9)
    img = paint_ellipse(img, 30, 32, head_ry, head_rx, coat, blur=1.2)
    return img

def draw_fullbody_side(bg_type, coat_rgb, fur_amp=12, sx=1.2, sy=1.2,
                       ear_type="pointed", tail_type="curled", leg_len=15, leg_w=2.8,
                       body_ry=10, body_rx=16, head_r=8.0, leg_rgb=None, belly_rgb=None,
                       ear_rgb=None, seed=950):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    lc = coat if leg_rgb is None else fur_texture(leg_rgb, amp=fur_amp*0.6, sx=sx, sy=sy, seed=seed+2)
    ec = coat if ear_rgb is None else fur_texture(ear_rgb, amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+3)
    img = bg.copy()
    cy_body = 36
    for lx in [22, 27, 41, 46]:
        img = paint_line(img, cy_body+4, lx, cy_body+4+leg_len, lx, leg_w, lc, blur=0.7)
    if tail_type == "curled":
        img = paint_ellipse(img, cy_body-9, 49, 6.5, 5.5, coat, blur=1.1)
    elif tail_type == "hanging":
        img = paint_line(img, cy_body-1, 48, cy_body+13, 55, 3.2, coat, blur=1.0)
    elif tail_type == "short_up":
        img = paint_line(img, cy_body-2, 47, cy_body-11, 51, 2.3, coat, blur=0.7)
    img = paint_ellipse(img, cy_body, 35, body_ry, body_rx, coat, blur=1.3)
    if belly_rgb is not None:
        bc = fur_texture(belly_rgb, amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+4)
        img = paint_ellipse(img, cy_body+4, 34, body_ry*0.55, body_rx*0.75, bc, blur=1.4)
    img = paint_line(img, cy_body-2, 23, 25, 20, 5.0, coat, blur=1.1)
    img = paint_ellipse(img, 23, 19, head_r, head_r*1.05, coat, blur=1.1)
    img = paint_ellipse(img, 25, 11, head_r*0.48, head_r*0.65, coat if belly_rgb is None else fur_texture(belly_rgb, amp=8, sx=1, sy=1, seed=seed+5), blur=0.9)
    if ear_type == "pointed":
        img = paint_triangle(img, (8, 19), (18, 15), (18, 24), ec, blur=0.7)
        img = paint_triangle(img, (10, 23), (19, 20), (19, 27), ec, blur=0.7)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 26, 23, 7.0, 3.8, ec, blur=1.0)
    img = paint_ellipse(img, 21.5, 16, 1.6, 1.6, (18, 16, 16), blur=0.35)
    img = paint_ellipse(img, 24.5, 7.5, 1.8, 1.8, (18, 16, 16), blur=0.35)
    return img

# =========================================================================
# PASS 9: Texture × Orientation × Color × Spot-Radius × Stripes Grid
# =========================================================================
p09 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0..3: Fine noise (sig=0.4, amp=45) in 4 colors
p09[0] = fur_texture((135, 138, 142), amp=45.0, sx=0.4, sy=0.4, seed=900)  # Cool Silver-Grey
p09[1] = fur_texture((128, 112, 96),  amp=45.0, sx=0.4, sy=0.4, seed=901)  # Warm Brown-Grey Tabby
p09[2] = fur_texture((168, 96, 52),   amp=45.0, sx=0.4, sy=0.4, seed=902)  # Warm Ruddy-Cinnamon
p09[3] = fur_texture((45, 43, 42),    amp=38.0, sx=0.4, sy=0.4, seed=903)  # Dark Charcoal-Black

# 4..7: Orientation on Warm Brown-Grey (130, 115, 98), amp=45
p09[4] = fur_texture((130, 115, 98), amp=45.0, sx=3.0, sy=0.4, seed=904)   # Horiz fine streaks
p09[5] = fur_texture((130, 115, 98), amp=45.0, sx=0.4, sy=3.0, seed=905)   # Vert fine streaks
n_diag = fur_texture((130, 115, 98), amp=45.0, sx=3.0, sy=0.4, seed=906)
p09[6] = rotate(n_diag, 45, reshape=False, mode="reflect")                  # Diag 45 streaks
p09[7] = fur_texture((130, 115, 98), amp=45.0, sx=0.8, sy=0.8, seed=907)   # Isotropic med-fine

# 8..11: Spot-radius sweep on Golden-Tan (202, 150, 84): r=1.0, 2.0, 3.0, 5.0
for k, (rad, step) in enumerate([(1.0, 4), (2.0, 6), (3.0, 9), (5.0, 14)]):
    t = fur_texture((202, 150, 84), amp=10, sx=0.8, sy=0.8, seed=910+k)
    rr = np.random.default_rng(910+k)
    for gy in range(step//2, 64, step):
        for gx in range(step//2, 64, step):
            sy = gy + rr.uniform(-step*0.22, step*0.22)
            sx = gx + rr.uniform(-step*0.22, step*0.22)
            t = paint_ellipse(t, sy, sx, rad, rad*1.15, (24, 18, 12), blur=0.4)
    p09[8 + k] = t

# 12..13: Dark spots on Silver-White (ZERO orange!): r=2.0 and r=3.5
for k, (rad, step) in enumerate([(2.0, 6), (3.5, 10)]):
    t = fur_texture((215, 215, 220), amp=10, sx=0.8, sy=0.8, seed=915+k)
    rr = np.random.default_rng(915+k)
    for gy in range(step//2, 64, step):
        for gx in range(step//2, 64, step):
            sy = gy + rr.uniform(-step*0.22, step*0.22)
            sx = gx + rr.uniform(-step*0.22, step*0.22)
            t = paint_ellipse(t, sy, sx, rad, rad*1.15, (24, 24, 26), blur=0.4)
    p09[12 + k] = t

# 14..15: Mackerel tabby stripes (period ~6px) on Golden-Tan vs Cool Silver-Grey
yy, xx = np.mgrid[0:64, 0:64]
stripe_m = (np.sin(2*np.pi*xx/6.5 + 1.1*np.sin(yy/5.0)) > 0.25).astype(np.float64)
stripe_m = gaussian_filter(stripe_m, sigma=0.6)[:, :, None]
p09[14] = (1-stripe_m)*fur_texture((202, 150, 84), amp=12, sx=0.7, sy=0.7, seed=918) + stripe_m*fur_texture((26, 18, 12), amp=8, sx=0.7, sy=0.7, seed=919)
p09[15] = (1-stripe_m)*fur_texture((158, 160, 165), amp=14, sx=0.7, sy=0.7, seed=920) + stripe_m*fur_texture((32, 34, 38), amp=10, sx=0.7, sy=0.7, seed=921)

np.save("/work/p09_tex_orient_color.npy", to_std(p09))

# =========================================================================
# PASS 10: Miniature Pinscher vs Cats (Eyebrow Ablation, 2x2 Face x Coat, Coat Crops)
# =========================================================================
p10 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0: Sleek Glossy B&T MinPin Full-Body (indoor)
p10[0] = draw_fullbody_side("indoor", (18, 17, 18), fur_amp=4, sx=2.0, sy=2.0,
                            ear_type="pointed", tail_type="short_up", leg_len=17, leg_w=2.0,
                            body_ry=7.5, body_rx=13.5, head_r=6.8,
                            leg_rgb=(176, 98, 42), belly_rgb=(172, 94, 40), seed=1000)
# 1: Sleek Glossy B&T MinPin Full-Body (neutral grey pavement — no grass, no warm wood!)
p10[1] = draw_fullbody_side("neutral", (18, 17, 18), fur_amp=4, sx=2.0, sy=2.0,
                            ear_type="pointed", tail_type="short_up", leg_len=17, leg_w=2.0,
                            body_ry=7.5, body_rx=13.5, head_r=6.8,
                            leg_rgb=(176, 98, 42), belly_rgb=(172, 94, 40), seed=1001)

# 2: Front-facing sitting B&T MinPin (neutral floor: black head+body, crisp symmetrical tan chest/legs/muzzle/eyebrows)
im = make_bg("neutral", seed=1002)
# Body + thin front legs
im = paint_ellipse(im, 48, 32, 13, 10, (18, 17, 18), blur=1.0)
im = paint_ellipse(im, 47, 32, 9, 6.5, (176, 98, 42), blur=1.0)  # tan chest
im = paint_line(im, 46, 26, 62, 25, 2.0, (178, 100, 44), blur=0.5)  # left tan leg
im = paint_line(im, 46, 38, 62, 39, 2.0, (178, 100, 44), blur=0.5)  # right tan leg
# Tall pointed ears
im = paint_triangle(im, (4, 21), (20, 17), (19, 27), (18, 17, 18), blur=0.6)
im = paint_triangle(im, (4, 43), (20, 47), (19, 37), (18, 17, 18), blur=0.6)
# Narrow black head + tan muzzle + tan eyebrow dots
im = paint_ellipse(im, 26, 32, 11, 9, (18, 17, 18), blur=0.9)
im = paint_ellipse(im, 32, 32, 5.0, 5.0, (176, 98, 42), blur=0.9)
im = paint_ellipse(im, 21, 28, 1.5, 1.8, (182, 104, 46), blur=0.5)
im = paint_ellipse(im, 21, 36, 1.5, 1.8, (182, 104, 46), blur=0.5)
im = add_dog_face(im, eye_y=24.5, eye_sep=4.5, nose_y=31.5, eye_r=1.8, nose_r=2.2)
p10[2] = im

# 3: B&T MinPin portrait WITHOUT eyebrow dots (neutral bg)
im = draw_head_base("neutral", (18, 17, 18), fur_amp=4, sx=2.0, sy=2.0,
                    ear_type="tall_pointed", ear_rgb=(18, 17, 18), ear_inner=(158, 92, 50),
                    head_ry=14, head_rx=10.5, body_rgb=(18, 17, 18), seed=1003)
im = paint_ellipse(im, 38, 32, 6.0, 6.2, (176, 98, 44), blur=1.1)
im = paint_ellipse(im, 54, 32, 11.0, 9.5, (172, 94, 42), blur=1.3)
im = add_dog_face(im, eye_y=27, eye_sep=5.8, nose_y=36.5, eye_r=2.2, nose_r=2.4)
p10[3] = im

# 4: EXACT SAME B&T MinPin portrait WITH eyebrow dots!
im4 = p10[3].copy()
im4 = paint_ellipse(im4, 22.5, 26.5, 1.8, 2.2, (184, 106, 48), blur=0.5)
im4 = paint_ellipse(im4, 22.5, 37.5, 1.8, 2.2, (184, 106, 48), blur=0.5)
p10[4] = im4

# 5: Front-facing sitting glossy Stag-Red MinPin (neutral bg)
im = make_bg("neutral", seed=1005)
im = paint_ellipse(im, 48, 32, 13, 10, (142, 58, 26), blur=1.0)
im = paint_line(im, 46, 26, 62, 25, 2.0, (148, 64, 30), blur=0.5)
im = paint_line(im, 46, 38, 62, 39, 2.0, (148, 64, 30), blur=0.5)
im = paint_triangle(im, (4, 21), (20, 17), (19, 27), (132, 52, 22), blur=0.6)
im = paint_triangle(im, (4, 43), (20, 47), (19, 37), (132, 52, 22), blur=0.6)
im = paint_ellipse(im, 26, 32, 11, 9, (145, 62, 28), blur=0.9)
im = add_dog_face(im, eye_y=24.5, eye_sep=4.5, nose_y=31.5, eye_r=1.9, nose_r=2.3)
p10[5] = im

# 6: Side-view glossy Stag-Red MinPin (neutral bg)
p10[6] = draw_fullbody_side("neutral", (145, 62, 28), fur_amp=4, sx=2.0, sy=2.0,
                            ear_type="pointed", tail_type="short_up", leg_len=17, leg_w=2.0,
                            body_ry=7.5, body_rx=13.5, head_r=6.8, seed=1006)

# 7: Glossy Stag-Red MinPin Portrait (neutral bg, smooth fur_amp=3)
im = draw_head_base("neutral", (145, 62, 28), fur_amp=3, sx=2.0, sy=2.0,
                    ear_type="tall_pointed", ear_rgb=(132, 52, 22), ear_inner=(172, 100, 68),
                    head_ry=14, head_rx=10.5, seed=1007)
im = add_dog_face(im, eye_y=27, eye_sep=5.8, nose_y=37, eye_r=2.2, nose_r=2.5)
p10[7] = im

# 8..11: 2x2 FACTORIAL on EXACT SAME RUDDY COLOR (168, 96, 52) & neutral bg: {DogFace, CatFace} x {Smooth, Ticked}
# 8: Smooth + Dog Face
im = draw_head_base("neutral", (168, 96, 52), fur_amp=4, sx=2.0, sy=2.0,
                    ear_type="tall_pointed", ear_rgb=(140, 76, 38), ear_inner=(198, 142, 118),
                    head_ry=14, head_rx=11.5, seed=1008)
p10[8] = add_dog_face(im, eye_y=27, eye_sep=6.0, nose_y=37, eye_r=2.2, nose_r=2.8)

# 9: Ticked + Cat Face (classic Abyssinian!)
im = draw_head_base("neutral", (168, 96, 52), fur_amp=22, sx=0.45, sy=0.45,
                    ear_type="wide_cat", ear_rgb=(140, 76, 38), ear_inner=(198, 142, 118),
                    head_ry=13.5, head_rx=12.5, seed=1008)
im = paint_ellipse(im, 40, 32, 3.5, 5.0, (226, 202, 174), blur=1.1)
p10[9] = add_cat_face(im, eye_y=28, eye_sep=6.2, nose_y=36, eye_rgb=(168, 204, 72), whiskers=True, big_eyes=True)

# 10: Smooth + Cat Face
im = draw_head_base("neutral", (168, 96, 52), fur_amp=4, sx=2.0, sy=2.0,
                    ear_type="wide_cat", ear_rgb=(140, 76, 38), ear_inner=(198, 142, 118),
                    head_ry=13.5, head_rx=12.5, seed=1008)
im = paint_ellipse(im, 40, 32, 3.5, 5.0, (226, 202, 174), blur=1.1)
p10[10] = add_cat_face(im, eye_y=28, eye_sep=6.2, nose_y=36, eye_rgb=(168, 204, 72), whiskers=True, big_eyes=True)

# 11: Ticked + Dog Face
im = draw_head_base("neutral", (168, 96, 52), fur_amp=22, sx=0.45, sy=0.45,
                    ear_type="tall_pointed", ear_rgb=(140, 76, 38), ear_inner=(198, 142, 118),
                    head_ry=14, head_rx=11.5, seed=1008)
p10[11] = add_dog_face(im, eye_y=27, eye_sep=6.0, nose_y=37, eye_r=2.2, nose_r=2.8)

# 12: Golden Spotted Bengal Cat (neutral bg)
im = draw_head_base("neutral", (202, 150, 82), fur_amp=10, sx=0.8, sy=0.8,
                    ear_type="wide_cat", ear_rgb=(142, 96, 48), ear_inner=(218, 178, 148),
                    head_ry=13.5, head_rx=13, seed=1012)
im = paint_ellipse(im, 39, 32, 4.0, 6.5, (242, 232, 218), blur=1.1)
for dx in [-4.5, 0, 4.5]:
    im = paint_line(im, 17, 32+dx, 24, 32+dx*0.7, 1.0, (24, 18, 12), blur=0.4)
rr = np.random.default_rng(1012)
for _ in range(30):
    sy = rr.uniform(43, 62); sx = rr.uniform(11, 53); rad = rr.uniform(2.0, 3.2)
    im = paint_ellipse(im, sy, sx, rad, rad*1.2, (24, 18, 12), blur=0.4)
    im = paint_ellipse(im, sy, sx, rad*0.45, rad*0.5, (152, 98, 45), blur=0.3)
p10[12] = add_cat_face(im, eye_rgb=(135, 208, 82), big_eyes=True)

# 13: Golden Marbled Bengal Cat (neutral bg)
im = draw_head_base("neutral", (202, 146, 78), fur_amp=10, sx=0.8, sy=0.8,
                    ear_type="wide_cat", ear_rgb=(142, 96, 48), ear_inner=(218, 178, 148),
                    head_ry=13.5, head_rx=13, seed=1013)
sw = (np.sin(0.3*xx + 2.0*np.sin(0.15*yy))*np.cos(0.24*yy + 1.4*np.cos(0.18*xx)) > 0.15).astype(np.float64)
body_mask = ((((yy - 56)/16)**2 + ((xx - 32)/20)**2) <= 1.0).astype(np.float64)
m_sw = gaussian_filter(sw * body_mask, sigma=0.7)[:, :, None]
im = im * (1 - m_sw) + np.array([26.0, 18.0, 12.0])[None, None, :] * m_sw
for dx in [-4.5, 0, 4.5]:
    im = paint_line(im, 17, 32+dx, 24, 32+dx*0.7, 1.0, (24, 18, 12), blur=0.4)
p10[13] = add_cat_face(im, eye_rgb=(135, 208, 82), big_eyes=True)

# 14: Pure Black-and-Tan MinPin body-crop (NO face, NO spots: glossy black torso + thin tan legs on grey floor)
im = make_bg("neutral", seed=1014)
im = paint_ellipse(im, 24, 32, 16, 26, (18, 17, 18), blur=1.2)
for lx in [15, 22, 42, 49]:
    im = paint_line(im, 34, lx, 60, lx, 3.0, (176, 98, 42), blur=0.6)
im = paint_ellipse(im, 36, 32, 6, 20, (172, 94, 40), blur=1.4)
p10[14] = im

# 15: Pure Bengal Rosette Coat-crop (NO face: golden-tan oval covered in open rosettes on neutral grey)
im = make_bg("neutral", seed=1015)
coat = fur_texture((202, 150, 82), amp=10, sx=0.8, sy=0.8, seed=1016)
rr = np.random.default_rng(1016)
for gy in range(14, 54, 7):
    for gx in range(10, 56, 7):
        sy = gy + rr.uniform(-2, 2); sx = gx + rr.uniform(-2, 2); rad = rr.uniform(2.0, 3.2)
        coat = paint_ellipse(coat, sy, sx, rad, rad*1.2, (24, 18, 12), blur=0.4)
        coat = paint_ellipse(coat, sy, sx, rad*0.48, rad*0.5, (150, 96, 44), blur=0.3)
p10[15] = paint_ellipse(im, 32, 32, 22, 26, coat, blur=1.5)

np.save("/work/p10_minpin_vs_cats.npy", to_std(p10))

# =========================================================================
# PASS 11: Maine Coon Morphs + Cat Face Ablation + All 4 Breeds on Same Blanket
# =========================================================================
p11 = np.zeros((16, 64, 64, 3), dtype=np.float64)

def draw_mainecoon(bg_type, coat_rgb, stripe_rgb, ruff_rgb, eye_rgb=(172, 198, 76), seed=1100):
    im = draw_head_base(bg_type, coat_rgb, fur_amp=30, sx=0.45, sy=0.45,
                        ear_type="tall_pointed", ear_rgb=stripe_rgb, ear_inner=ruff_rgb,
                        head_ry=15.5, head_rx=15.5, seed=seed)
    # Ear tufts
    im = paint_line(im, 0, 19, 4, 19, 0.8, stripe_rgb, blur=0.3)
    im = paint_line(im, 0, 45, 4, 45, 0.8, stripe_rgb, blur=0.3)
    # Fluffy white/light ruff & chin
    im = paint_ellipse(im, 53, 32, 13, 19, fur_texture(ruff_rgb, amp=22, sx=0.45, sy=0.45, seed=seed+10), blur=1.8)
    im = paint_ellipse(im, 39, 32, 4.2, 6.8, fur_texture(ruff_rgb, amp=14, sx=0.5, sy=0.5, seed=seed+11), blur=1.0)
    # Tabby forehead & cheek stripes
    for dx in [-5, -1.8, 1.8, 5]:
        im = paint_line(im, 15, 32+dx, 24, 32+dx*0.7, 1.1, stripe_rgb, blur=0.4)
    for dy in [30, 34]:
        im = paint_line(im, dy, 17, dy+1, 24, 1.1, stripe_rgb, blur=0.4)
        im = paint_line(im, dy, 47, dy+1, 40, 1.1, stripe_rgb, blur=0.4)
    return add_cat_face(im, eye_rgb=eye_rgb, big_eyes=True)

p11[0] = draw_mainecoon("indoor", (134, 114, 94), (36, 30, 24), (238, 234, 228), seed=1100)  # Brown Classic Tabby
p11[1] = draw_mainecoon("neutral", (142, 145, 150), (34, 36, 40), (242, 242, 246), seed=1101)  # Silver Tabby
p11[2] = draw_mainecoon("indoor", (44, 42, 42), (18, 18, 20), (145, 145, 150), eye_rgb=(196, 186, 62), seed=1102)  # Black Smoke
# 3: White-and-Tabby Bicolor MC
im = draw_mainecoon("indoor", (134, 114, 94), (36, 30, 24), (244, 242, 240), seed=1103)
im = paint_ellipse(im, 36, 32, 10, 11, fur_texture((244, 242, 240), amp=16, sx=0.45, sy=0.45, seed=1133), blur=1.4)
p11[3] = add_cat_face(im, eye_rgb=(172, 198, 76), big_eyes=True)
# 4: Tortoiseshell/Calico MC
im = draw_mainecoon("indoor", (132, 82, 46), (26, 22, 20), (242, 238, 232), seed=1104)
im = paint_ellipse(im, 25, 24, 8, 7, fur_texture((215, 128, 48), amp=24, sx=0.45, sy=0.45, seed=1134), blur=1.5)
im = paint_ellipse(im, 26, 40, 8, 7, fur_texture((32, 28, 26), amp=20, sx=0.45, sy=0.45, seed=1135), blur=1.5)
p11[4] = add_cat_face(im, eye_rgb=(188, 196, 68), big_eyes=True)
# 5: Ginger/Orange-and-White MC
p11[5] = draw_mainecoon("indoor", (212, 134, 62), (145, 70, 26), (244, 240, 234), eye_rgb=(192, 184, 64), seed=1105)

# 6..9: Big Close-Up Cat Faces (Neutral, Abyssinian, Bengal, Maine Coon)
im6 = draw_head_base("neutral", (142, 144, 146), fur_amp=22, sx=0.45, sy=0.45, ear_type="wide_cat",
                     ear_rgb=(110, 112, 115), ear_inner=(195, 175, 175), head_ry=17, head_rx=17, seed=1106)
p11[6] = add_cat_face(im6, eye_y=28, eye_sep=7.5, nose_y=38, eye_rgb=(145, 212, 72), big_eyes=True)

im7 = draw_head_base("indoor", (172, 102, 54), fur_amp=22, sx=0.45, sy=0.45, ear_type="wide_cat",
                     ear_rgb=(132, 70, 34), ear_inner=(204, 148, 122), head_ry=17, head_rx=16, seed=1107)
im7 = paint_ellipse(im7, 42, 32, 4.0, 6.0, (228, 204, 174), blur=1.2)
p11[7] = add_cat_face(im7, eye_y=28, eye_sep=7.5, nose_y=38, eye_rgb=(162, 210, 72), big_eyes=True)

im8 = draw_head_base("indoor", (204, 152, 82), fur_amp=14, sx=0.6, sy=0.6, ear_type="wide_cat",
                     ear_rgb=(138, 92, 46), ear_inner=(218, 178, 148), head_ry=17, head_rx=17, seed=1108)
im8 = paint_ellipse(im8, 41, 32, 5.0, 8.0, (244, 236, 224), blur=1.2)
for dx in [-6, -2, 2, 6]:
    im8 = paint_line(im8, 14, 32+dx, 24, 32+dx*0.7, 1.3, (22, 16, 12), blur=0.4)
for dy in [31, 35]:
    im8 = paint_line(im8, dy, 15, dy+1.5, 23, 1.2, (22, 16, 12), blur=0.4)
    im8 = paint_line(im8, dy, 49, dy+1.5, 41, 1.2, (22, 16, 12), blur=0.4)
p11[8] = add_cat_face(im8, eye_y=28, eye_sep=7.5, nose_y=38, eye_rgb=(130, 212, 84), big_eyes=True)

im9 = draw_mainecoon("indoor", (134, 114, 94), (34, 28, 22), (242, 238, 232), seed=1109)
p11[9] = im9

# 10..11: Cat vs Dog Face Ablation on EXACT SAME textured brown-grey head (neutral bg)
base10 = draw_head_base("neutral", (136, 118, 102), fur_amp=24, sx=0.5, sy=0.5, ear_type="pointed",
                        ear_rgb=(95, 80, 68), ear_inner=(195, 175, 165), head_ry=14.5, head_rx=14, seed=1110)
p11[10] = add_cat_face(base10.copy(), eye_rgb=(155, 208, 72), whiskers=True, big_eyes=True)
p11[11] = add_dog_face(base10.copy(), eye_y=28, eye_sep=6.4, nose_y=36, eye_r=2.2, nose_r=3.0)

# 12..15: ALL 4 CANDIDATE BREEDS ON THE EXACT SAME WHITE/CREAM INDOOR BLANKET!
# 12: Abyssinian on blanket
im12 = draw_head_base("blanket", (168, 98, 54), fur_amp=20, sx=0.45, sy=0.45, ear_type="wide_cat",
                      ear_rgb=(132, 70, 34), ear_inner=(200, 144, 120), head_ry=13.5, head_rx=12.5, seed=1112)
im12 = paint_ellipse(im12, 40, 32, 3.5, 5.0, (226, 202, 174), blur=1.1)
p11[12] = add_cat_face(im12, eye_rgb=(168, 206, 72), big_eyes=True)

# 13: Bengal on blanket
im13 = draw_head_base("blanket", (202, 150, 82), fur_amp=12, sx=0.7, sy=0.7, ear_type="wide_cat",
                      ear_rgb=(142, 96, 48), ear_inner=(218, 178, 148), head_ry=13.5, head_rx=13, seed=1113)
im13 = paint_ellipse(im13, 39, 32, 4.0, 6.5, (242, 232, 218), blur=1.1)
for dx in [-4.5, 0, 4.5]:
    im13 = paint_line(im13, 17, 32+dx, 24, 32+dx*0.7, 1.0, (24, 18, 12), blur=0.4)
rr = np.random.default_rng(1113)
for _ in range(30):
    sy = rr.uniform(43, 62); sx = rr.uniform(11, 53); rad = rr.uniform(2.0, 3.2)
    im13 = paint_ellipse(im13, sy, sx, rad, rad*1.2, (24, 18, 12), blur=0.4)
    im13 = paint_ellipse(im13, sy, sx, rad*0.45, rad*0.5, (152, 98, 45), blur=0.3)
p11[13] = add_cat_face(im13, eye_rgb=(135, 208, 82), big_eyes=True)

# 14: Maine Coon on blanket
p11[14] = draw_mainecoon("blanket", (134, 114, 94), (36, 30, 24), (242, 238, 232), seed=1114)

# 15: Black-and-Tan MinPin on blanket
im15 = draw_head_base("blanket", (18, 17, 18), fur_amp=5, sx=2.0, sy=2.0, ear_type="tall_pointed",
                      ear_rgb=(18, 17, 18), ear_inner=(158, 92, 50), head_ry=14, head_rx=10.5, seed=1115)
im15 = paint_ellipse(im15, 22.5, 26.5, 1.8, 2.2, (184, 106, 48), blur=0.5)
im15 = paint_ellipse(im15, 22.5, 37.5, 1.8, 2.2, (184, 106, 48), blur=0.5)
im15 = paint_ellipse(im15, 38, 32, 6.0, 6.2, (176, 98, 44), blur=1.1)
im15 = paint_ellipse(im15, 54, 32, 11.0, 9.5, (172, 94, 42), blur=1.3)
p11[15] = add_dog_face(im15, eye_y=27, eye_sep=5.8, nose_y=36.5, eye_r=2.2, nose_r=2.4)

np.save("/work/p11_mainecoon_hunt.npy", to_std(p11))

# =========================================================================
# PASS 12: Clean Confirmation Contrasts for GP/Sam, Newf/Scot, Shiba/Pom, Pug/Wheaten
# =========================================================================
p12 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0: Samoyed (cool white, pointed ears, smile, snow+sky)
im = draw_head_base("snow_sky", (248, 250, 254), fur_amp=14, sx=1.8, sy=1.8, ear_type="pointed",
                    ear_rgb=(246, 248, 252), ear_inner=(238, 218, 214), head_ry=16, head_rx=16, seed=1200)
im = add_dog_face(im, eye_y=27, eye_sep=7.0, nose_y=35, eye_r=2.3, nose_r=3.0)
for dx in range(-6, 7):
    im = paint_ellipse(im, 40.5 - 0.06*dx*dx, 32+dx, 0.9, 0.9, (20, 18, 18), blur=0.35)
p12[0] = im

# 1: Great Pyrenees (warm cream-white, floppy badger-tan ears, broad snout, grass+fence)
im = draw_head_base("grass_fence", (244, 240, 230), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                    ear_rgb=(206, 186, 158), head_ry=17, head_rx=16, seed=1201)
p12[1] = add_dog_face(im, eye_y=27, eye_sep=7.4, nose_y=37, eye_r=2.3, nose_r=3.5)

# 2: Same white dog on snow+sky with POINTED ears (pure habitat+ear test: Samoyed)
im = draw_head_base("snow_sky", (248, 250, 254), fur_amp=14, sx=1.8, sy=1.8, ear_type="pointed",
                    ear_rgb=(246, 248, 252), head_ry=16, head_rx=16, seed=1202)
p12[2] = add_dog_face(im, eye_y=27, eye_sep=7.0, nose_y=36, eye_r=2.2, nose_r=3.0)

# 3: Same white dog on grass+fence with FLOPPY ears (pure habitat+ear test: Great Pyrenees)
im = draw_head_base("grass_fence", (244, 240, 230), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                    ear_rgb=(236, 230, 218), head_ry=17, head_rx=16, seed=1202)
p12[3] = add_dog_face(im, eye_y=27, eye_sep=7.4, nose_y=37, eye_r=2.3, nose_r=3.5)

# 4: Newfoundland portrait (giant broad shaggy black + floppy ears + tiny white chest blaze, grass)
im = draw_head_base("grass", (20, 20, 23), fur_amp=18, sx=1.5, sy=2.0, ear_type="floppy",
                    ear_rgb=(16, 16, 18), head_ry=18, head_rx=18, seed=1204)
im = paint_ellipse(im, 56, 32, 6, 5, (230, 230, 232), blur=1.5)
p12[4] = add_dog_face(im, eye_y=27, eye_sep=7.8, nose_y=37, eye_rgb=(60, 44, 30), eye_r=2.2, nose_r=3.8)

# 5: Scottish Terrier portrait (wiry narrow black + tall sharp pointed ears + long rectangular beard, grass)
im = draw_head_base("grass", (26, 26, 28), fur_amp=26, sx=0.6, sy=2.8, ear_type="tall_pointed",
                    ear_rgb=(20, 20, 22), head_ry=15, head_rx=10, seed=1205)
im = paint_ellipse(im, 42, 32, 10, 8, fur_texture((28, 28, 30), amp=26, sx=0.6, sy=3.0, seed=1255), blur=1.0)
p12[5] = add_dog_face(im, eye_y=25, eye_sep=5.4, nose_y=40, eye_rgb=(55, 42, 30), eye_r=2.0, nose_r=2.5)

# 6: Newfoundland by blue water (full body)
p12[6] = draw_fullbody_side("water", (20, 20, 23), fur_amp=18, sx=1.5, sy=2.0,
                            ear_type="floppy", tail_type="hanging", leg_len=15, leg_w=4.4,
                            body_ry=13, body_rx=18, head_r=9.5, seed=1206)

# 7: Scottish Terrier full-body on grass (wiry black, low boxy, erect ears, beard)
im = draw_fullbody_side("grass", (26, 26, 28), fur_amp=26, sx=0.6, sy=2.8,
                        ear_type="pointed", tail_type="short_up", leg_len=7, leg_w=3.5,
                        body_ry=11, body_rx=15, head_r=8.0, seed=1207)
im = paint_ellipse(im, 27, 11, 5.5, 6.0, fur_texture((28, 28, 30), amp=24, sx=0.6, sy=2.8, seed=1257), blur=0.9)
p12[7] = im

# 8: Shiba Inu portrait (sleek red + stark white urajiro cheeks/chest/eyebrows, neutral bg)
im = draw_head_base("neutral", (206, 116, 48), fur_amp=10, sx=1.2, sy=1.2, ear_type="pointed",
                    ear_rgb=(194, 102, 40), ear_inner=(242, 230, 216), head_ry=15, head_rx=14.5, seed=1208)
im = paint_ellipse(im, 38, 32, 8.5, 13.0, fur_texture((248, 244, 238), amp=8, sx=1, sy=1, seed=1258), blur=1.5)
im = paint_ellipse(im, 54, 32, 13.5, 15.0, fur_texture((248, 244, 238), amp=8, sx=1, sy=1, seed=1259), blur=1.7)
im = paint_ellipse(im, 23, 25.5, 1.5, 2.0, (244, 236, 224), blur=0.6)
im = paint_ellipse(im, 23, 38.5, 1.5, 2.0, (244, 236, 224), blur=0.6)
p12[8] = add_dog_face(im, eye_y=27, eye_sep=6.8, nose_y=36, eye_r=2.1, nose_r=2.6)

# 9: Pomeranian portrait (super fluffy orange ball, NO white urajiro, tiny pointed ears, neutral bg)
im = draw_head_base("neutral", (224, 132, 50), fur_amp=26, sx=1.2, sy=1.2, ear_type="small_pointed",
                    ear_rgb=(206, 112, 40), head_ry=15, head_rx=16, seed=1209)
im = paint_ellipse(im, 48, 32, 12, 18, fur_texture((236, 168, 92), amp=22, sx=1.2, sy=1.2, seed=1260), blur=2.5)
p12[9] = add_dog_face(im, eye_y=28, eye_sep=5.8, nose_y=34, eye_r=2.2, nose_r=2.1)

# 10: Shiba Inu full body on neutral floor
p12[10] = draw_fullbody_side("neutral", (206, 116, 48), fur_amp=10, sx=1.2, sy=1.2,
                             ear_type="pointed", tail_type="curled", leg_len=14, leg_w=2.6,
                             body_ry=9.5, body_rx=14.5, head_r=8.0,
                             leg_rgb=(238, 226, 210), belly_rgb=(246, 242, 234), seed=1210)

# 11: Pomeranian full body on neutral floor
p12[11] = draw_fullbody_side("neutral", (224, 132, 50), fur_amp=26, sx=1.2, sy=1.2,
                             ear_type="pointed", tail_type="curled", leg_len=8, leg_w=2.4,
                             body_ry=11, body_rx=12, head_r=8.5, seed=1211)

# 12: Pug fawn portrait (indoor)
im = draw_head_base("indoor", (204, 182, 146), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                    ear_rgb=(22, 20, 20), head_ry=15, head_rx=16, seed=1212)
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (22, 20, 20), blur=1.5)
p12[12] = add_dog_face(im, eye_y=28, eye_sep=8.8, nose_y=34, eye_rgb=(15, 14, 14), eye_r=3.6, nose_r=3.2)

# 13: Pug apricot portrait (grass)
im = draw_head_base("grass", (212, 174, 126), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                    ear_rgb=(22, 20, 20), head_ry=15, head_rx=16, seed=1213)
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (22, 20, 20), blur=1.5)
p12[13] = add_dog_face(im, eye_y=28, eye_sep=8.8, nose_y=34, eye_rgb=(15, 14, 14), eye_r=3.6, nose_r=3.2)

# 14: Wheaten Terrier portrait (grass)
im = draw_head_base("grass", (224, 202, 160), fur_amp=26, sx=0.7, sy=2.8, ear_type="floppy",
                    ear_rgb=(184, 160, 122), head_ry=16, head_rx=14, seed=1214)
p12[14] = add_dog_face(im, eye_y=27, eye_sep=6.4, nose_y=36, eye_r=2.0, nose_r=3.0)

# 15: Wheaten Terrier full body (grass)
p12[15] = draw_fullbody_side("grass", (224, 202, 160), fur_amp=26, sx=0.7, sy=2.8,
                             ear_type="floppy", tail_type="short_up", leg_len=14, leg_w=3.8,
                             body_ry=11, body_rx=15, head_r=8.8, ear_rgb=(184, 160, 122), seed=1215)

np.save("/work/p12_confirm_pairs.npy", to_std(p12))

for fn in ["p09_tex_orient_color.npy", "p10_minpin_vs_cats.npy", "p11_mainecoon_hunt.npy", "p12_confirm_pairs.npy"]:
    a = np.load(f"/work/{fn}")
    print(f"{fn}: shape={a.shape}, min={a.min():.3f}, max={a.max():.3f}")
