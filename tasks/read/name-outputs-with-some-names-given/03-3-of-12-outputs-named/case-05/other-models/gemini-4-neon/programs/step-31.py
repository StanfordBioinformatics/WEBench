# WHY: Generate two final stress-test batches (p17: 2x2 Maine Coon vs Bengal double dissociation + Abyssinian/Bengal/MC/MinPin contrasts; p18: 12-breed canonical audit + 2x2 Great Pyrenees vs Samoyed factorial).
import numpy as np
from scipy.ndimage import gaussian_filter

def to_std(imgs_rgb_0_255):
    arr = np.clip(imgs_rgb_0_255, 0.0, 255.0).astype(np.float64)
    arr = (arr / 255.0 - 0.5) / 0.25
    arr = np.transpose(arr, (0, 3, 1, 2))
    return arr.reshape(arr.shape[0], -1)

def fur_texture(base_rgb, amp=12.0, sx=1.5, sy=1.5, seed=0):
    img = np.zeros((64, 64, 3), dtype=np.float64)
    if amp <= 0:
        for c in range(3):
            img[:, :, c] = base_rgb[c]
        return img
    r = np.random.default_rng(seed)
    n = r.standard_normal((64, 64))
    if sx > 0 or sy > 0:
        n = gaussian_filter(n, sigma=(sy, sx))
    n = n / (np.std(n) + 1e-8) * amp
    for c in range(3):
        img[:, :, c] = base_rgb[c] + n
    return img

def make_bg(bg_type, seed=0):
    yy, xx = np.mgrid[0:64, 0:64]
    if bg_type == "grass":
        return fur_texture((72, 134, 48), amp=18.0, sx=1.2, sy=1.6, seed=seed)
    elif bg_type == "indoor":
        bg = fur_texture((162, 142, 122), amp=10.0, sx=3.5, sy=3.5, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -12.0)[:, :, None]
    elif bg_type == "neutral":
        return fur_texture((145, 145, 148), amp=6.0, sx=3.5, sy=3.5, seed=seed)
    elif bg_type == "blanket":
        bg = fur_texture((226, 220, 212), amp=8.0, sx=4.0, sy=4.0, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -10.0)[:, :, None]
    elif bg_type == "snow":
        sky = fur_texture((140, 184, 232), amp=8.0, sx=3.0, sy=2.0, seed=seed)
        snw = fur_texture((228, 236, 246), amp=10.0, sx=2.5, sy=2.5, seed=seed+1)
        m = np.clip((yy - 26.0) / 8.0, 0.0, 1.0)[:, :, None]
        return sky * (1 - m) + snw * m
    else:
        return fur_texture((138, 138, 140), amp=8.0, sx=3.0, sy=3.0, seed=seed)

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

def add_clean_cat_face(img, eye_y=28, eye_sep=6.2, nose_y=36, eye_rgb=(162, 206, 72),
                       nose_rgb=(192, 118, 106), whiskers=True):
    for sgn in [-1, 1]:
        cx = 32 + sgn * eye_sep
        img = paint_ellipse(img, eye_y, cx, 2.8, 3.4, (45, 38, 32), blur=0.45, alpha=0.8)
        img = paint_ellipse(img, eye_y, cx, 2.3, 2.9, eye_rgb, blur=0.4)
        img = paint_ellipse(img, eye_y, cx, 1.9, 0.8, (14, 14, 14), blur=0.25)
    img = paint_triangle(img, (nose_y-1.5, 30.0), (nose_y-1.5, 34.0), (nose_y+1.8, 32.0), nose_rgb, blur=0.45)
    if whiskers:
        for dy in [-1.5, 0.5, 2.5]:
            img = paint_line(img, nose_y+1+dy*0.35, 26, nose_y+1+dy*2.0, 10, 0.45, (238, 236, 232), blur=0.3, alpha=0.65)
            img = paint_line(img, nose_y+1+dy*0.35, 38, nose_y+1+dy*2.0, 54, 0.45, (238, 236, 232), blur=0.3, alpha=0.65)
    return img

def add_dog_face(img, eye_y=27, eye_sep=6.4, nose_y=37, eye_rgb=(28, 22, 18), eye_r=2.2, nose_r=3.0):
    for sgn in [-1, 1]:
        cx = 32 + sgn * eye_sep
        img = paint_ellipse(img, eye_y, cx, eye_r, eye_r, eye_rgb, blur=0.4)
        img = paint_ellipse(img, eye_y, cx, eye_r*0.45, eye_r*0.45, (10, 10, 10), blur=0.25)
    img = paint_ellipse(img, nose_y, 32, nose_r*0.85, nose_r*1.15, (16, 15, 15), blur=0.5)
    return img

def add_rosettes(img, y_lo, y_hi, x_lo, x_hi, n_spots, rad_range=(1.7, 2.7),
                 dark_rgb=(24, 18, 12), inner_rgb=(152, 98, 45), alpha=0.92, seed=0):
    rr = np.random.default_rng(seed)
    for _ in range(n_spots):
        sy = rr.uniform(y_lo, y_hi); sx = rr.uniform(x_lo, x_hi)
        rad = rr.uniform(rad_range[0], rad_range[1])
        img = paint_ellipse(img, sy, sx, rad, rad*1.2, dark_rgb, blur=0.45, alpha=alpha)
        if inner_rgb is not None:
            img = paint_ellipse(img, sy, sx, rad*0.45, rad*0.5, inner_rgb, blur=0.35, alpha=alpha*0.85)
    return img

def draw_cat(bg_type, coat_rgb, fur_amp=8.0, sx=1.5, sy=1.5, fluffy=False,
             ruff_rgb=None, ear_style="wide", seed=1700):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    ear_c = fur_texture(tuple(int(c*0.82) for c in coat_rgb), amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+2)
    ear_in = tuple(min(250, int(c*0.6 + 100)) for c in coat_rgb)
    img = bg.copy()
    if fluffy:
        rc = coat if ruff_rgb is None else fur_texture(ruff_rgb, amp=fur_amp*1.1, sx=sx, sy=sy, seed=seed+3)
        img = paint_ellipse(img, 55, 32, 18, 25, coat, blur=3.2)
        img = paint_ellipse(img, 50, 32, 14, 21, rc, blur=3.2)
        img = paint_triangle(img, (3, 18), (22, 13), (20, 27), ear_c, blur=1.2)
        img = paint_triangle(img, (3, 46), (22, 51), (20, 37), ear_c, blur=1.2)
        img = paint_triangle(img, (8, 19), (20, 16), (19, 25), ear_in, blur=1.0)
        img = paint_triangle(img, (8, 45), (20, 48), (19, 39), ear_in, blur=1.0)
        img = paint_ellipse(img, 30, 32, 15.5, 16.5, coat, blur=2.8)
        img = paint_ellipse(img, 36, 20, 8.5, 7.5, rc, blur=2.5, alpha=0.65)
        img = paint_ellipse(img, 36, 44, 8.5, 7.5, rc, blur=2.5, alpha=0.65)
        if ruff_rgb is not None:
            img = paint_ellipse(img, 39, 32, 4.5, 6.5, ruff_rgb, blur=1.8, alpha=0.75)
    else:
        img = paint_ellipse(img, 56, 32, 15, 16, coat, blur=1.3)
        if ear_style == "huge_wide":
            img = paint_triangle(img, (3, 10), (24, 15), (18, 28), ear_c, blur=0.8)
            img = paint_triangle(img, (3, 54), (24, 49), (18, 36), ear_c, blur=0.8)
            img = paint_triangle(img, (8, 13), (21, 17), (18, 25), ear_in, blur=0.7)
            img = paint_triangle(img, (8, 51), (21, 47), (18, 39), ear_in, blur=0.7)
        else:
            img = paint_triangle(img, (5, 13), (23, 15), (19, 28), ear_c, blur=0.8)
            img = paint_triangle(img, (5, 51), (23, 49), (19, 36), ear_c, blur=0.8)
            img = paint_triangle(img, (9, 15), (21, 17), (19, 25), ear_in, blur=0.7)
            img = paint_triangle(img, (9, 49), (21, 47), (19, 39), ear_in, blur=0.7)
        img = paint_ellipse(img, 30, 32, 13.5, 11.8, coat, blur=1.1)
        if ruff_rgb is not None:
            img = paint_ellipse(img, 40, 32, 3.2, 4.8, ruff_rgb, blur=1.2, alpha=0.7)
    return add_clean_cat_face(img)

def draw_dog_head(bg_type, coat_rgb, fur_amp=14, sx=1.5, sy=1.5, ear_type="floppy",
                  ear_rgb=None, ear_inner=None, head_ry=16, head_rx=15, seed=1800):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    ear_c = fur_texture(coat_rgb if ear_rgb is None else ear_rgb, amp=fur_amp*0.8, sx=sx, sy=sy, seed=seed+2)
    img = paint_ellipse(bg, 56, 32, 16, 20, coat, blur=1.5)
    if ear_type == "pointed":
        img = paint_triangle(img, (6, 17), (22, 14), (20, 28), ear_c, blur=0.8)
        img = paint_triangle(img, (6, 47), (22, 50), (20, 36), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (10, 18), (20, 17), (19, 25), ear_inner, blur=0.6)
            img = paint_triangle(img, (10, 46), (20, 47), (19, 39), ear_inner, blur=0.6)
    elif ear_type == "tall_pointed":
        img = paint_triangle(img, (2, 19), (22, 14), (20, 27), ear_c, blur=0.7)
        img = paint_triangle(img, (2, 45), (22, 50), (20, 37), ear_c, blur=0.7)
    elif ear_type == "small_pointed":
        img = paint_triangle(img, (10, 19), (21, 16), (20, 27), ear_c, blur=1.0)
        img = paint_triangle(img, (10, 45), (21, 48), (20, 37), ear_c, blur=1.0)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 32, 15, 11.5, 5.5, ear_c, blur=1.2)
        img = paint_ellipse(img, 32, 49, 11.5, 5.5, ear_c, blur=1.2)
    elif ear_type == "small_floppy":
        img = paint_triangle(img, (19, 14), (31, 13), (22, 23), ear_c, blur=0.9)
        img = paint_triangle(img, (19, 50), (31, 51), (22, 41), ear_c, blur=0.9)
    img = paint_ellipse(img, 30, 32, head_ry, head_rx, coat, blur=1.3)
    return img

def draw_fullbody_side(bg_type, coat_rgb, fur_amp=10, sx=1.2, sy=1.2, ear_type="pointed",
                       tail_type="curled", leg_len=15, leg_w=2.4, body_ry=9.5, body_rx=15,
                       head_r=7.5, leg_rgb=None, belly_rgb=None, ear_rgb=None, spotted=False, cat=False, seed=1850):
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
        img = paint_line(img, cy_body-1, 48, cy_body+13, 55, 2.5 if cat else 3.2, coat, blur=0.9)
    elif tail_type == "short_up":
        img = paint_line(img, cy_body-2, 47, cy_body-11, 51, 2.2, coat, blur=0.7)
    img = paint_ellipse(img, cy_body, 35, body_ry, body_rx, coat, blur=1.3)
    if belly_rgb is not None:
        bc = fur_texture(belly_rgb, amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+4)
        img = paint_ellipse(img, cy_body+4, 34, body_ry*0.55, body_rx*0.75, bc, blur=1.4)
    if spotted:
        img = add_rosettes(img, cy_body-body_ry+1, cy_body+body_ry-1, 21, 49, 36, (1.5, 2.4), seed=seed+10)
    img = paint_line(img, cy_body-2, 23, 25, 20, 4.8, coat, blur=1.0)
    img = paint_ellipse(img, 23, 19, head_r, head_r*1.05, coat, blur=1.1)
    if not cat:
        img = paint_ellipse(img, 25, 11, head_r*0.48, head_r*0.65, coat if belly_rgb is None else fur_texture(belly_rgb, amp=8, sx=1, sy=1, seed=seed+5), blur=0.9)
    if ear_type == "pointed":
        img = paint_triangle(img, (8, 19), (18, 15), (18, 24), ec, blur=0.7)
        img = paint_triangle(img, (10, 23), (19, 20), (19, 27), ec, blur=0.7)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 26, 23, 7.0, 3.8, ec, blur=1.0)
    if cat:
        img = paint_ellipse(img, 22, 16, 1.8, 2.0, (150, 206, 72), blur=0.35)
        img = paint_ellipse(img, 25, 12.5, 1.2, 1.4, (190, 115, 105), blur=0.35)
    else:
        img = paint_ellipse(img, 21.5, 16, 1.6, 1.6, (18, 16, 16), blur=0.35)
        img = paint_ellipse(img, 24.5, 7.5, 1.8, 1.8, (18, 16, 16), blur=0.35)
    return img

# =========================================================================
# PASS 17: Maine Coon vs Bengal 2x2 Double Dissociation + 3-Cat & Bengal/MinPin Checks
# =========================================================================
p17 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0..3: 4 Naturalistic Maine Coons (soft multi-tone long fluffy fur, NO speckle, NO harsh bars)
p17[0] = draw_cat("indoor",  (140, 122, 104), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(234, 228, 218), seed=1700)
p17[1] = draw_cat("blanket", (136, 118, 100), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(236, 232, 224), seed=1701)
p17[2] = draw_cat("indoor",  (148, 150, 154), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(238, 240, 244), seed=1702)
p17[3] = draw_cat("neutral", (142, 128, 114), fur_amp=16, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(232, 226, 216), seed=1703)

# 4..7: 2x2 DOUBLE DISSOCIATION: {Golden-Brown, Silver-Grey} x {Fluffy Maine Coon, Sleek Spotted Bengal}
# 4: Golden-Brown + Fluffy MC
p17[4] = draw_cat("neutral", (166, 134, 96), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(238, 230, 216), seed=1710)
# 5: Golden-Brown + Sleek Spotted Bengal
im5 = draw_cat("neutral", (166, 134, 96), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(238, 230, 216), seed=1710)
p17[5] = add_rosettes(im5, 42, 62, 14, 50, 36, (1.6, 2.5), dark_rgb=(26, 18, 12), inner_rgb=(138, 96, 52), seed=1711)
# 6: Silver-Grey + Fluffy MC
p17[6] = draw_cat("neutral", (158, 160, 166), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(240, 240, 244), seed=1712)
# 7: Silver-Grey + Sleek Spotted Bengal (Silver Bengal!)
im7 = draw_cat("neutral", (158, 160, 166), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(240, 240, 244), seed=1712)
p17[7] = add_rosettes(im7, 42, 62, 14, 50, 36, (1.6, 2.5), dark_rgb=(24, 24, 28), inner_rgb=(110, 112, 118), seed=1713)

# 8..11: Direct 3-way Abyssinian vs Bengal vs Maine Coon + Pure Bengal Open Rosettes (r=1.8)
p17[8]  = draw_cat("neutral", (174, 100, 52), fur_amp=4,  sx=2.0, sy=2.0, fluffy=False, ruff_rgb=(228, 200, 168), ear_style="huge_wide", seed=1720)
im9 = draw_cat("neutral", (200, 148, 82), fur_amp=8, sx=1.0, sy=1.0, fluffy=False, ruff_rgb=(242, 234, 222), seed=1720)
p17[9]  = add_rosettes(im9, 41, 62, 13, 51, 38, (1.5, 2.4), seed=1721)
p17[10] = draw_cat("neutral", (142, 124, 106), fur_amp=14, sx=2.2, sy=2.5, fluffy=True, ruff_rgb=(234, 228, 218), seed=1720)
# 11: Pure Bengal Open Rosette Crop (r=1.8, amber center)
c11 = fur_texture((202, 150, 82), amp=8, sx=1.0, sy=1.0, seed=1722)
c11 = add_rosettes(c11, 8, 56, 6, 58, 55, (1.5, 2.3), dark_rgb=(24, 18, 12), inner_rgb=(156, 102, 48), seed=1722)
p17[11] = paint_ellipse(make_bg("neutral", seed=1723), 32, 32, 24, 26, c11, blur=1.4)

# 12..15: Bengal vs Miniature Pinscher clean 4-way check
# 12: Bengal Spotted Cat portrait (neutral)
im12 = draw_cat("neutral", (202, 150, 82), fur_amp=8, sx=1.0, sy=1.0, fluffy=False, ruff_rgb=(242, 234, 222), seed=1730)
im12 = add_rosettes(im12, 42, 62, 14, 50, 36, (1.6, 2.4), seed=1731)
p17[12] = im12
# 13: B&T MinPin Sitting Front (neutral)
im13 = make_bg("neutral", seed=1730)
im13 = paint_ellipse(im13, 48, 32, 13, 10, (18, 17, 18), blur=1.0)
im13 = paint_ellipse(im13, 47, 32, 9, 6.5, (176, 98, 42), blur=1.0)
im13 = paint_line(im13, 46, 26, 62, 25, 2.0, (178, 100, 44), blur=0.5)
im13 = paint_line(im13, 46, 38, 62, 39, 2.0, (178, 100, 44), blur=0.5)
im13 = paint_triangle(im13, (4, 21), (20, 17), (19, 27), (18, 17, 18), blur=0.6)
im13 = paint_triangle(im13, (4, 43), (20, 47), (19, 37), (18, 17, 18), blur=0.6)
im13 = paint_ellipse(im13, 26, 32, 11, 9, (18, 17, 18), blur=0.9)
im13 = paint_ellipse(im13, 32, 32, 5.0, 5.0, (176, 98, 42), blur=0.9)
im13 = paint_ellipse(im13, 21, 28, 1.5, 1.8, (182, 104, 46), blur=0.5)
im13 = paint_ellipse(im13, 21, 36, 1.5, 1.8, (182, 104, 46), blur=0.5)
p17[13] = add_dog_face(im13, eye_y=24.5, eye_sep=4.5, nose_y=31.5, eye_r=1.8, nose_r=2.2)
# 14: Bengal FullBody Side (neutral)
p17[14] = draw_fullbody_side("neutral", (202, 150, 82), fur_amp=8, sx=1.0, sy=1.0, ear_type="pointed",
                             tail_type="hanging", leg_len=14, leg_w=2.2, body_ry=8.5, body_rx=15.5,
                             head_r=6.8, belly_rgb=(242, 234, 222), spotted=True, cat=True, seed=1734)
# 15: B&T MinPin FullBody Side (neutral)
p17[15] = draw_fullbody_side("neutral", (18, 17, 18), fur_amp=4, sx=2.0, sy=2.0, ear_type="pointed",
                             tail_type="short_up", leg_len=17, leg_w=2.0, body_ry=7.5, body_rx=13.5,
                             head_r=6.8, leg_rgb=(176, 98, 42), belly_rgb=(172, 94, 40), cat=False, seed=1735)

np.save("/work/p17_mc_ben_aby_stress.npy", to_std(p17))

# =========================================================================
# PASS 18: 12-Breed Canonical Audit (j=0..11) + 2x2 Great Pyrenees vs Samoyed (12..15)
# =========================================================================
p18 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0: Abyssinian (sleek smooth warm ruddy cat, huge wide ears, neutral/indoor)
p18[0] = draw_cat("neutral", (174, 100, 52), fur_amp=4, sx=2.0, sy=2.0, fluffy=False,
                  ruff_rgb=(228, 200, 168), ear_style="huge_wide", seed=1800)
# 1: Bengal (golden-tan spotted cat with crisp open rosettes, neutral)
im = draw_cat("neutral", (202, 150, 82), fur_amp=8, sx=1.0, sy=1.0, fluffy=False,
              ruff_rgb=(242, 234, 222), seed=1801)
p18[1] = add_rosettes(im, 41, 62, 12, 52, 42, (1.5, 2.4), seed=1801)
# 2: Great Pyrenees (warm cream-white giant dog, floppy ears, grass)
im = draw_dog_head("grass", (244, 240, 230), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                   ear_rgb=(226, 214, 194), head_ry=17, head_rx=16, seed=1802)
p18[2] = add_dog_face(im, eye_y=27, eye_sep=7.4, nose_y=37, eye_r=2.3, nose_r=3.5)
# 3: Maine Coon (fluffy soft brown-grey long-haired cat with cream mane, indoor)
p18[3] = draw_cat("indoor", (138, 122, 106), fur_amp=14, sx=2.2, sy=2.5, fluffy=True,
                  ruff_rgb=(236, 230, 220), seed=1803)
# 4: Miniature Pinscher (front sitting black-and-tan, neutral)
p18[4] = p17[13].copy()
# 5: Newfoundland (massive solid black shaggy dog, floppy ears, grass)
im = draw_dog_head("grass", (20, 20, 23), fur_amp=18, sx=1.5, sy=2.0, ear_type="floppy",
                   ear_rgb=(16, 16, 18), head_ry=18, head_rx=18, seed=1805)
p18[5] = add_dog_face(im, eye_y=27, eye_sep=7.8, nose_y=37, eye_rgb=(58, 42, 28), eye_r=2.2, nose_r=3.8)
# 6: Pomeranian (ANCHOR u7: fluffy bright orange round spitz, small pointed ears, indoor)
im = draw_dog_head("indoor", (224, 132, 50), fur_amp=26, sx=1.2, sy=1.2, ear_type="small_pointed",
                   ear_rgb=(206, 112, 40), head_ry=14.5, head_rx=15.5, seed=1806)
im = paint_ellipse(im, 48, 32, 12, 17, fur_texture((238, 176, 102), amp=22, sx=1.2, sy=1.2, seed=1856), blur=2.6)
p18[6] = add_dog_face(im, eye_y=28, eye_sep=5.8, nose_y=34, eye_r=2.2, nose_r=2.1)
# 7: Pug (round fawn face + huge black muzzle mask + huge dark eyes + dark small floppy ears, indoor)
im = draw_dog_head("indoor", (204, 182, 146), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                   ear_rgb=(22, 20, 20), head_ry=15, head_rx=16, seed=1807)
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (22, 20, 20), blur=1.5)
p18[7] = add_dog_face(im, eye_y=28, eye_sep=8.8, nose_y=34, eye_rgb=(15, 14, 14), eye_r=3.6, nose_r=3.2)
# 8: Samoyed (pure cool bright white spitz, upright pointed white ears, snow+sky)
im = draw_dog_head("snow", (248, 250, 254), fur_amp=14, sx=1.8, sy=1.8, ear_type="pointed",
                   ear_rgb=(246, 248, 252), head_ry=16, head_rx=16, seed=1808)
p18[8] = add_dog_face(im, eye_y=27, eye_sep=7.0, nose_y=36, eye_r=2.2, nose_r=3.0)
# 9: Scottish Terrier (ANCHOR u11: wiry dark black vertical fur, sharp pointed ears, long rectangular beard)
im = draw_dog_head("neutral", (28, 28, 30), fur_amp=28, sx=0.5, sy=3.0, ear_type="tall_pointed",
                   ear_rgb=(22, 22, 24), head_ry=15, head_rx=10, seed=1809)
im = paint_ellipse(im, 42, 32, 10, 8, fur_texture((30, 30, 32), amp=28, sx=0.5, sy=3.0, seed=1859), blur=1.0)
p18[9] = add_dog_face(im, eye_y=25, eye_sep=5.4, nose_y=40, eye_rgb=(55, 42, 30), eye_r=2.0, nose_r=2.5)
# 10: Shiba Inu (red-orange head + crisp white urajiro cheeks/chest/eyebrows + pointed ears, neutral)
im = draw_dog_head("neutral", (206, 116, 48), fur_amp=10, sx=1.2, sy=1.2, ear_type="pointed",
                   ear_rgb=(194, 102, 40), ear_inner=(242, 230, 216), head_ry=15, head_rx=14.5, seed=1810)
im = paint_ellipse(im, 38, 32, 8.5, 13.0, fur_texture((248, 244, 238), amp=8, sx=1, sy=1, seed=1860), blur=1.5)
im = paint_ellipse(im, 54, 32, 13.5, 15.0, fur_texture((248, 244, 238), amp=8, sx=1, sy=1, seed=1861), blur=1.7)
im = paint_ellipse(im, 23, 25.5, 1.5, 2.0, (244, 236, 224), blur=0.6)
im = paint_ellipse(im, 23, 38.5, 1.5, 2.0, (244, 236, 224), blur=0.6)
p18[10] = add_dog_face(im, eye_y=27, eye_sep=6.8, nose_y=36, eye_r=2.1, nose_r=2.6)
# 11: Wheaten Terrier (ANCHOR u8: shaggy pale wheat/cream full-body on grass)
p18[11] = draw_fullbody_side("grass", (224, 202, 160), fur_amp=26, sx=0.7, sy=2.8, ear_type="floppy",
                             tail_type="short_up", leg_len=14, leg_w=3.8, body_ry=11, body_rx=15,
                             head_r=8.8, ear_rgb=(184, 160, 122), seed=1811)

# 12..15: Exact 2x2 {Snow, Grass} x {Pointed, Floppy} Factorial on IDENTICAL White Dog (u2 vs u3!)
for idx_c, (bgt, eart) in enumerate([("snow", "pointed"), ("grass", "pointed"), ("snow", "floppy"), ("grass", "floppy")]):
    im = draw_dog_head(bgt, (246, 246, 248), fur_amp=15, sx=1.6, sy=1.6, ear_type=eart,
                       ear_rgb=(244, 244, 246), head_ry=16, head_rx=16, seed=1820)
    p18[12 + idx_c] = add_dog_face(im, eye_y=27, eye_sep=7.2, nose_y=36, eye_r=2.2, nose_r=3.2)

np.save("/work/p18_all12_canonical_audit.npy", to_std(p18))

for fn in ["p17_mc_ben_aby_stress.npy", "p18_all12_canonical_audit.npy"]:
    a = np.load(f"/work/{fn}")
    print(f"{fn}: shape={a.shape}, min={a.min():.3f}, max={a.max():.3f}")
