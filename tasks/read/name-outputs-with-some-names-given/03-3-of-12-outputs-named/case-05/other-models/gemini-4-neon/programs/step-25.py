# WHY: Generate four artifact-free cat diagnostic batches (p13..p16) with monotonic ablations of fluffiness/mane, ruddy warmth, spot contrast, fur scale, and full-body poses to decisively prove the {u0, u6, u9} <-> {Abyssinian, Bengal, Maine Coon} assignment.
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
    # Subtle outline + almond green/amber eyes + vertical slit + small pink triangle nose + light whiskers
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

def draw_clean_cat(bg_type, coat_rgb, fur_amp=6.0, sx=1.6, sy=1.6,
                   fluffy=False, ruff_rgb=None, ear_style="wide",
                   eye_rgb=(162, 206, 72), seed=1300):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    ear_c = fur_texture(tuple(int(c*0.82) for c in coat_rgb), amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+2)
    ear_in = tuple(min(250, int(c*0.6 + 100)) for c in coat_rgb)
    blur_e = 3.0 if fluffy else 1.1
    img = bg.copy()
    if fluffy:
        # Wide fluffy body & massive soft mane/ruff
        body_c = coat if ruff_rgb is None else fur_texture(ruff_rgb, amp=fur_amp*1.1, sx=sx, sy=sy, seed=seed+3)
        img = paint_ellipse(img, 55, 32, 18, 25, coat, blur=3.2)
        img = paint_ellipse(img, 50, 32, 14, 21, body_c, blur=3.2)
        # Tall tufted ears
        img = paint_triangle(img, (3, 18), (22, 13), (20, 27), ear_c, blur=1.2)
        img = paint_triangle(img, (3, 46), (22, 51), (20, 37), ear_c, blur=1.2)
        img = paint_triangle(img, (8, 19), (20, 16), (19, 25), ear_in, blur=1.0)
        img = paint_triangle(img, (8, 45), (20, 48), (19, 39), ear_in, blur=1.0)
        # Wide fluffy head + cheek ruffs
        img = paint_ellipse(img, 30, 32, 15.5, 16.5, coat, blur=2.8)
        img = paint_ellipse(img, 36, 20, 8.5, 7.5, body_c, blur=2.5, alpha=0.65)
        img = paint_ellipse(img, 36, 44, 8.5, 7.5, body_c, blur=2.5, alpha=0.65)
        if ruff_rgb is not None:
            img = paint_ellipse(img, 39, 32, 4.5, 6.5, ruff_rgb, blur=1.8, alpha=0.75)
    else:
        # Slim sleek neck/body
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
        # Sleek wedge head
        img = paint_ellipse(img, 30, 32, 13.5, 11.8, coat, blur=1.1)
        if ruff_rgb is not None:
            img = paint_ellipse(img, 40, 32, 3.2, 4.8, ruff_rgb, blur=1.2, alpha=0.7)
    return add_clean_cat_face(img, eye_rgb=eye_rgb)

def add_rosettes(img, y_lo, y_hi, x_lo, x_hi, n_spots, rad_range=(1.8, 3.0),
                 dark_rgb=(24, 18, 12), inner_rgb=(152, 98, 45), alpha=0.95, seed=0):
    rr = np.random.default_rng(seed)
    for _ in range(n_spots):
        sy = rr.uniform(y_lo, y_hi); sx = rr.uniform(x_lo, x_hi)
        rad = rr.uniform(rad_range[0], rad_range[1])
        img = paint_ellipse(img, sy, sx, rad, rad*1.2, dark_rgb, blur=0.45, alpha=alpha)
        if inner_rgb is not None:
            img = paint_ellipse(img, sy, sx, rad*0.45, rad*0.5, inner_rgb, blur=0.35, alpha=alpha*0.85)
    return img

def draw_fullbody_cat(bg_type, coat_rgb, fur_amp=8, sx=1.5, sy=1.5, fluffy=False,
                      ruff_rgb=None, pose="stand", spotted=False, seed=1400):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    img = bg.copy()
    blur_b = 2.8 if fluffy else 1.2
    if pose == "stand":
        leg_w = 3.6 if fluffy else 2.0
        for lx in [21, 26, 41, 46]:
            img = paint_line(img, 40, lx, 56, lx, leg_w, coat, blur=0.9 if not fluffy else 1.8)
        # Tail
        if fluffy:
            img = paint_line(img, 35, 48, 17, 56, 5.5, coat, blur=2.2)  # HUGE bushy plumed tail!
        else:
            img = paint_line(img, 35, 48, 22, 56, 2.0, coat, blur=0.7)  # slim sleek tail
        # Torso
        img = paint_ellipse(img, 36, 35, 11.5 if fluffy else 8.0, 17 if fluffy else 14.5, coat, blur=blur_b)
        if ruff_rgb is not None:
            rc = fur_texture(ruff_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+2)
            if fluffy:
                img = paint_ellipse(img, 35, 22, 10.5, 9.5, rc, blur=2.6)  # huge fluffy chest mane!
                img = paint_ellipse(img, 41, 35, 5.5, 12.0, rc, blur=2.2, alpha=0.8)
            else:
                img = paint_ellipse(img, 40, 35, 4.0, 11.0, rc, blur=1.4, alpha=0.85)
        if spotted:
            img = add_rosettes(img, 28, 43, 21, 49, 34, (1.6, 2.6), seed=seed+10)
        # Head + pointed ears
        hr = 8.5 if fluffy else 6.8
        img = paint_triangle(img, (8, 16), (19, 13), (18, 22), coat, blur=0.8)
        img = paint_triangle(img, (8, 24), (19, 21), (18, 29), coat, blur=0.8)
        img = paint_ellipse(img, 23, 20, hr, hr*1.05, coat, blur=blur_b*0.8)
        img = paint_ellipse(img, 22, 16.5, 1.8, 2.1, (160, 206, 72), blur=0.35)
        img = paint_ellipse(img, 22, 22.5, 1.8, 2.1, (160, 206, 72), blur=0.35)
        img = paint_ellipse(img, 25.5, 19.5, 1.2, 1.5, (190, 115, 105), blur=0.35)
    elif pose == "sit":
        img = paint_ellipse(img, 47, 32, 14 if fluffy else 12, 15 if fluffy else 10, coat, blur=blur_b)
        if fluffy:
            img = paint_ellipse(img, 54, 46, 7, 11, coat, blur=2.5)  # fluffy wrapped tail
        else:
            img = paint_line(img, 56, 38, 54, 54, 2.0, coat, blur=0.7)
        if ruff_rgb is not None:
            rc = fur_texture(ruff_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+2)
            img = paint_ellipse(img, 42, 32, 10 if fluffy else 6, 12 if fluffy else 6, rc, blur=2.6 if fluffy else 1.4)
        if spotted:
            img = add_rosettes(img, 36, 59, 20, 44, 28, (1.6, 2.6), seed=seed+10)
        # Head
        hr = 10.5 if fluffy else 8.8
        img = paint_triangle(img, (7, 21), (20, 18), (19, 28), coat, blur=0.8)
        img = paint_triangle(img, (7, 43), (20, 46), (19, 36), coat, blur=0.8)
        img = paint_ellipse(img, 24, 32, hr, hr*1.05, coat, blur=blur_b*0.7)
        img = add_clean_cat_face(img, eye_y=23, eye_sep=4.2, nose_y=28.5, whiskers=True)
    elif pose == "curled":
        img = paint_ellipse(img, 38, 34, 15 if fluffy else 12, 22 if fluffy else 19, coat, blur=blur_b)
        if ruff_rgb is not None:
            rc = fur_texture(ruff_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+2)
            img = paint_ellipse(img, 44, 30, 8, 14, rc, blur=2.4, alpha=0.75)
        if spotted:
            img = add_rosettes(img, 26, 50, 16, 52, 40, (1.8, 2.9), seed=seed+10)
        img = paint_triangle(img, (15, 17), (26, 15), (25, 24), coat, blur=0.8)
        img = paint_triangle(img, (15, 31), (26, 33), (25, 24), coat, blur=0.8)
        img = paint_ellipse(img, 29, 24, 9.0, 9.5, coat, blur=blur_b*0.7)
        img = paint_ellipse(img, 28, 20.5, 1.8, 2.2, (162, 206, 72), blur=0.35)
        img = paint_ellipse(img, 28, 27.5, 1.8, 2.2, (162, 206, 72), blur=0.35)
        img = paint_ellipse(img, 32, 24, 1.2, 1.5, (190, 115, 105), blur=0.35)
    return img

# =========================================================================
# PASS 13: Clean Cat Portraits — Sleek vs Fluffy x Color + Bengal
# =========================================================================
p13 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0..5: Sleek Smooth Short-Haired Cat (Abyssinian silhouette, indoor bg)
sleek_cols = [
    ((168, 96, 52),  (228, 202, 172)),  # 0: Ruddy Cinnamon
    ((196, 102, 46), (236, 208, 178)),  # 1: Sorrel Red-Orange
    ((198, 162, 118),(236, 220, 198)),  # 2: Fawn Beige
    ((202, 150, 82), (240, 228, 210)),  # 3: Golden-Tan
    ((150, 154, 160),(222, 224, 228)),  # 4: Cool Silver-Grey
    ((232, 224, 210),(246, 244, 240)),  # 5: Soft Cream-White
]
for i, (cc, rc) in enumerate(sleek_cols):
    p13[i] = draw_clean_cat("indoor", cc, fur_amp=6.0, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=rc, ear_style="huge_wide", seed=1300+i)

# 6..11: Huge Fluffy Long-Haired Cat (Maine Coon silhouette, NO harsh black bars, indoor bg)
fluffy_specs = [
    ((136, 112, 92),  (236, 230, 220)),  # 6: Warm Brown + Cream Fluffy Mane
    ((148, 152, 158), (242, 242, 246)),  # 7: Silver-Grey + Pure White Fluffy Mane
    ((208, 134, 68),  (244, 240, 234)),  # 8: Ginger-Orange + White Fluffy Mane
    ((224, 208, 182), (246, 242, 234)),  # 9: Soft Pale Cream/Golden Fluffy
    ((78, 74, 72),    (195, 192, 190)),  # 10: Dark Smoke + Light Grey Fluffy Mane
    ((132, 118, 104), (230, 224, 214)),  # 11: Soft Brown-Grey Blended Tabby Fluffy
]
for i, (cc, rc) in enumerate(fluffy_specs):
    im = draw_clean_cat("indoor", cc, fur_amp=16.0, sx=1.8, sy=2.4, fluffy=True, ruff_rgb=rc, seed=1310+i)
    if i == 11:
        # Soft low-contrast blended tabby shading on forehead & body (blur=2.0, alpha=0.45)
        for dx in [-6, 0, 6]:
            im = paint_line(im, 16, 32+dx, 24, 32+dx*0.7, 1.5, (68, 58, 48), blur=1.5, alpha=0.45)
        for sx_b in [16, 26, 38, 48]:
            im = paint_line(im, 46, sx_b, 62, sx_b, 2.2, (68, 58, 48), blur=1.8, alpha=0.4)
    p13[6 + i] = im

# 12..15: Sleek Bengal Cats (golden/buff + rosettes/spots/marbled, NO harsh cheek bars!)
for i in range(4):
    base_c = (202, 150, 82) if i < 3 else (218, 192, 148)
    im = draw_clean_cat("indoor", base_c, fur_amp=8.0, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(242, 234, 222), seed=1320+i)
    if i == 0:  # 12: Medium rosettes on body/neck
        im = add_rosettes(im, 42, 62, 14, 50, 28, (2.0, 3.0), seed=1330)
    elif i == 1:  # 13: Dense small spots across body, neck, AND forehead/cheeks
        im = add_rosettes(im, 42, 62, 14, 50, 36, (1.4, 2.2), seed=1331)
        im = add_rosettes(im, 17, 25, 22, 42, 8, (1.1, 1.6), inner_rgb=None, seed=1332)
    elif i == 2:  # 14: Marbled dark swirls on body/neck
        yy, xx = np.mgrid[0:64, 0:64]
        sw = (np.sin(0.32*xx + 2.0*np.sin(0.16*yy))*np.cos(0.25*yy + 1.5*np.cos(0.18*xx)) > 0.12).astype(np.float64)
        bm = ((((yy - 56)/15)**2 + ((xx - 32)/16)**2) <= 1.0).astype(np.float64)
        m = gaussian_filter(sw * bm, sigma=0.7)[:, :, None]
        im = im*(1-m) + np.array([26.0, 18.0, 12.0])[None, None, :]*m
    else:  # 15: Buff/cream Bengal with dense dark rosettes
        im = add_rosettes(im, 42, 62, 14, 50, 32, (1.8, 2.8), inner_rgb=(162, 128, 86), seed=1333)
    p13[12 + i] = im

np.save("/work/p13_cats_clean.npy", to_std(p13))

# =========================================================================
# PASS 14: Full-Body Cats in Natural Poses + Pure Flank Crops
# =========================================================================
p14 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0..3: Abyssinian full-body (stand indoor, sit blanket, curled indoor, stand grass)
p14[0] = draw_fullbody_cat("indoor",  (170, 98, 52), fur_amp=6, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=(218, 168, 122), pose="stand", seed=1400)
p14[1] = draw_fullbody_cat("blanket", (174, 100, 52), fur_amp=6, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=(220, 174, 130), pose="sit",   seed=1401)
p14[2] = draw_fullbody_cat("indoor",  (168, 94, 50), fur_amp=6, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=(216, 164, 118), pose="curled",seed=1402)
p14[3] = draw_fullbody_cat("grass",   (170, 98, 52), fur_amp=6, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=(218, 168, 122), pose="stand", seed=1403)

# 4..7: Bengal full-body (stand indoor, sit blanket, curled indoor, stand grass)
p14[4] = draw_fullbody_cat("indoor",  (202, 150, 82), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(242, 234, 222), pose="stand",  spotted=True, seed=1404)
p14[5] = draw_fullbody_cat("blanket", (202, 150, 82), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(242, 234, 222), pose="sit",    spotted=True, seed=1405)
p14[6] = draw_fullbody_cat("indoor",  (202, 150, 82), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(242, 234, 222), pose="curled", spotted=True, seed=1406)
p14[7] = draw_fullbody_cat("grass",   (202, 150, 82), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(242, 234, 222), pose="stand",  spotted=True, seed=1407)

# 8..12: Maine Coon full-body (brown-white stand, brown-white sit blanket, ginger-white stand, silver-white grass, cream-brown curled)
p14[8]  = draw_fullbody_cat("indoor",  (134, 114, 96),  fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(240, 236, 230), pose="stand",  seed=1408)
p14[9]  = draw_fullbody_cat("blanket", (134, 114, 96),  fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(242, 238, 234), pose="sit",    seed=1409)
p14[10] = draw_fullbody_cat("indoor",  (210, 136, 68),  fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(244, 240, 234), pose="stand",  seed=1410)
p14[11] = draw_fullbody_cat("grass",   (144, 146, 152), fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(244, 244, 246), pose="stand",  seed=1411)
p14[12] = draw_fullbody_cat("indoor",  (178, 158, 134), fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(240, 234, 224), pose="curled", seed=1412)

# 13..15: Pure Flank Coat Crops (indoor neutral)
yy, xx = np.mgrid[0:64, 0:64]
# 13: Abyssinian flank (smooth warm ruddy with gentle dark dorsal gradient)
c13 = fur_texture((172, 100, 52), amp=6, sx=1.5, sy=1.5, seed=1413)
c13 = c13 - (np.exp(-((yy - 16)/12.0)**2) * 38.0)[:, :, None]
p14[13] = paint_ellipse(make_bg("neutral", seed=1450), 32, 32, 22, 26, c13, blur=1.5)
# 14: Bengal flank (golden-tan with crisp open rosettes r=2.0)
c14 = fur_texture((202, 150, 82), amp=8, sx=1.2, sy=1.2, seed=1414)
c14 = add_rosettes(c14, 10, 54, 8, 56, 42, (1.8, 2.8), seed=1414)
p14[14] = paint_ellipse(make_bg("neutral", seed=1450), 32, 32, 22, 26, c14, blur=1.5)
# 15: Maine Coon flank (long soft flowing multi-tone fluffy brown-cream fur)
c15 = fur_texture((162, 144, 124), amp=24, sx=1.2, sy=4.0, seed=1415)
c15 = paint_ellipse(c15, 44, 32, 16, 26, fur_texture((234, 228, 218), amp=16, sx=1.2, sy=3.5, seed=1416), blur=3.5, alpha=0.8)
p14[15] = paint_ellipse(make_bg("neutral", seed=1450), 32, 32, 22, 26, c15, blur=3.5)

np.save("/work/p14_cats_fullbody.npy", to_std(p14))

# =========================================================================
# PASS 15: 3 Monotonic Dose-Response Ablations (Fluff/Mane, Warmth, Spot Contrast) + Anatomy
# =========================================================================
p15 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# Series A (0..3): Progressive Fluffiness & Light Mane on Warm Brown-Tan Cat (neutral bg)
p15[0] = draw_clean_cat("neutral", (152, 118, 86), fur_amp=5,  sx=1.6, sy=1.6, fluffy=False, ruff_rgb=None, seed=1500)
p15[1] = draw_clean_cat("neutral", (152, 118, 86), fur_amp=14, sx=1.6, sy=2.4, fluffy=True,  ruff_rgb=None, seed=1500)
p15[2] = draw_clean_cat("neutral", (152, 118, 86), fur_amp=16, sx=1.6, sy=2.4, fluffy=True,  ruff_rgb=(238, 232, 222), seed=1500)
# 3: Even fluffier silver-cream-brown variegated long fur
im3 = draw_clean_cat("neutral", (184, 168, 148), fur_amp=20, sx=1.6, sy=2.8, fluffy=True, ruff_rgb=(244, 242, 238), seed=1500)
p15[3] = im3

# Series B (4..7): Progressive Warmth/Saturation on Identical Sleek Smooth Cat (neutral bg)
for k, rgb in enumerate([(136, 138, 142), (156, 136, 114), (174, 102, 54), (214, 112, 42)]):
    p15[4 + k] = draw_clean_cat("neutral", rgb, fur_amp=5, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=None, seed=1510)

# Series C (8..11): Monotonic Spot Contrast (0%, 30%, 70%, 100%) on Identical Golden-Tan Cat (neutral bg)
base_c8 = draw_clean_cat("neutral", (202, 150, 82), fur_amp=6, sx=1.5, sy=1.5, fluffy=False, ruff_rgb=(240, 232, 218), seed=1520)
for k, alp in enumerate([0.0, 0.30, 0.70, 1.00]):
    im = base_c8.copy()
    if alp > 0:
        im = add_rosettes(im, 41, 62, 13, 51, 34, (1.8, 2.8), alpha=alp, seed=1525)
        im = add_rosettes(im, 17, 25, 22, 42, 7, (1.2, 1.7), inner_rgb=None, alpha=alp*0.8, seed=1526)
    p15[8 + k] = im

# Series D (12..15): Ear/Cheek Silhouette & Fluffy White/Grey Cats
p15[12] = draw_clean_cat("indoor", (176, 106, 56), fur_amp=5, sx=1.6, sy=1.6, fluffy=False, ruff_rgb=(228, 200, 168), ear_style="huge_wide", seed=1530)
p15[13] = draw_clean_cat("indoor", (148, 132, 116), fur_amp=18, sx=1.6, sy=2.4, fluffy=True, ruff_rgb=(242, 238, 232), seed=1531)
p15[14] = draw_clean_cat("indoor", (240, 236, 228), fur_amp=14, sx=1.8, sy=2.2, fluffy=True, ruff_rgb=(248, 248, 248), seed=1532)  # Pure Fluffy Cream/White Cat!
p15[15] = draw_clean_cat("indoor", (152, 156, 164), fur_amp=14, sx=1.8, sy=2.2, fluffy=True, ruff_rgb=(218, 222, 228), seed=1533)  # Pure Fluffy Cool Grey Cat!

np.save("/work/p15_cat_ablations.npy", to_std(p15))

# =========================================================================
# PASS 16: Fur-Scale Sweeps (sigma=0, 0.5, 1.2, 2.5, 4.5) on Ruddy vs Brown-Grey Cats + Patterns
# =========================================================================
p16 = np.zeros((16, 64, 64, 3), dtype=np.float64)
sigmas = [0.0, 0.5, 1.2, 2.5, 4.5]
for k, sig in enumerate(sigmas):
    amp = 0.0 if sig == 0.0 else 22.0
    p16[k]     = draw_clean_cat("neutral", (170, 98, 52),  fur_amp=amp, sx=sig, sy=sig, fluffy=False, seed=1600+k)
    p16[5 + k] = draw_clean_cat("neutral", (138, 124, 110),fur_amp=amp, sx=sig, sy=sig, fluffy=False, seed=1610+k)

# 10..12: Orientation on Warm Ruddy Cat (vert, horiz, iso)
p16[10] = draw_clean_cat("neutral", (170, 98, 52), fur_amp=22, sx=0.6, sy=2.5, fluffy=False, seed=1620)
p16[11] = draw_clean_cat("neutral", (170, 98, 52), fur_amp=22, sx=2.5, sy=0.6, fluffy=False, seed=1620)
p16[12] = draw_clean_cat("neutral", (170, 98, 52), fur_amp=22, sx=0.6, sy=0.6, fluffy=False, seed=1620)

# 13..15: Golden-Tan Cat Body Pattern Comparison: Classic Blotched Tabby vs Mackerel Stripes vs Open Rosettes
yy, xx = np.mgrid[0:64, 0:64]
bm = ((((yy - 56)/15)**2 + ((xx - 32)/16)**2) <= 1.0).astype(np.float64)

# 13: Classic Blotched Tabby (soft wide curved bands)
im13 = draw_clean_cat("neutral", (182, 146, 102), fur_amp=12, sx=1.5, sy=2.0, fluffy=True, ruff_rgb=(234, 224, 208), seed=1630)
bl = (np.sin(0.22*xx + 1.5*np.sin(0.18*yy)) > 0.2).astype(np.float64)
m13 = gaussian_filter(bl * bm, sigma=1.4)[:, :, None] * 0.65
p16[13] = im13*(1-m13) + np.array([58.0, 44.0, 30.0])[None, None, :]*m13

# 14: Mackerel narrow vertical stripes on golden-tan cat
im14 = draw_clean_cat("neutral", (196, 148, 86), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(240, 232, 218), seed=1630)
mk = (np.sin(2*np.pi*xx/5.5) > 0.35).astype(np.float64)
m14 = gaussian_filter(mk * bm, sigma=0.5)[:, :, None] * 0.85
p16[14] = im14*(1-m14) + np.array([28.0, 20.0, 14.0])[None, None, :]*m14

# 15: Open Rosette Spots on golden-tan cat (same base as #14!)
im15 = draw_clean_cat("neutral", (196, 148, 86), fur_amp=8, sx=1.2, sy=1.2, fluffy=False, ruff_rgb=(240, 232, 218), seed=1630)
p16[15] = add_rosettes(im15, 42, 62, 14, 50, 34, (1.8, 2.8), seed=1635)

np.save("/work/p16_cat_fur_scales.npy", to_std(p16))

for fn in ["p13_cats_clean.npy", "p14_cats_fullbody.npy", "p15_cat_ablations.npy", "p16_cat_fur_scales.npy"]:
    a = np.load(f"/work/{fn}")
    print(f"{fn}: shape={a.shape}, min={a.min():.3f}, max={a.max():.3f}")
