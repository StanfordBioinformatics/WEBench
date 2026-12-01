# WHY: Generate four targeted diagnostic batches (p05..p08) to verify white/Pug/black dog assignments and cleanly separate Abyssinian, Bengal, Maine Coon, Miniature Pinscher, and Shiba Inu.
import numpy as np
from scipy.ndimage import gaussian_filter

def to_std(imgs_rgb_0_255):
    arr = np.clip(imgs_rgb_0_255, 0.0, 255.0).astype(np.float64)
    arr = (arr / 255.0 - 0.5) / 0.25
    arr = np.transpose(arr, (0, 3, 1, 2))
    return arr.reshape(arr.shape[0], -1)

def fur_texture(base_rgb, amp=18.0, sx=1.2, sy=1.2, seed=0):
    r = np.random.default_rng(seed)
    n = r.standard_normal((64, 64))
    n = gaussian_filter(n, sigma=(sy, sx))
    n = n / (np.std(n) + 1e-8) * amp
    img = np.zeros((64, 64, 3), dtype=np.float64)
    for c in range(3):
        img[:, :, c] = base_rgb[c] + n
    return img

def make_bg(bg_type, seed=0):
    yy, xx = np.mgrid[0:64, 0:64]
    if bg_type == "grass":
        bg = fur_texture((72, 134, 48), amp=22.0, sx=1.0, sy=1.5, seed=seed)
        # Lighter sky/horizon near top
        sky = fur_texture((175, 198, 215), amp=8.0, sx=3.0, sy=2.0, seed=seed+50)
        m = np.clip((14.0 - yy) / 10.0, 0.0, 1.0)[:, :, None] * 0.45
        return bg * (1 - m) + sky * m
    elif bg_type == "pure_grass":
        return fur_texture((72, 134, 48), amp=22.0, sx=1.0, sy=1.5, seed=seed)
    elif bg_type == "indoor":
        bg = fur_texture((158, 136, 114), amp=12.0, sx=3.0, sy=3.0, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -14.0)[:, :, None]
    elif bg_type == "indoor_cool":
        bg = fur_texture((165, 168, 174), amp=12.0, sx=3.0, sy=3.0, seed=seed)
        return bg + ((yy - 32.0) / 32.0 * -12.0)[:, :, None]
    elif bg_type == "snow":
        return fur_texture((210, 222, 236), amp=12.0, sx=2.5, sy=2.5, seed=seed)
    elif bg_type == "water":
        return fur_texture((65, 108, 148), amp=18.0, sx=3.0, sy=1.0, seed=seed)
    else:
        return fur_texture((135, 135, 135), amp=8.0, sx=2.0, sy=2.0, seed=seed)

def paint_ellipse(img, cy, cx, ry, rx, color, blur=1.0, alpha=1.0):
    yy, xx = np.mgrid[0:64, 0:64]
    mask = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
    m = mask.astype(np.float64)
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
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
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

def draw_portrait(bg_type, coat_rgb, fur_amp=16.0, sx=1.0, sy=1.0,
                  ear_type="pointed", ear_rgb=None, ear_inner=None,
                  eye_rgb=(25, 22, 18), eye_r=2.5, eye_sep=7.2, eye_y=27,
                  nose_rgb=(22, 20, 20), nose_y=36, nose_r=2.8,
                  head_ry=15, head_rx=14, body_rgb=None, seed=500):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    body_c = coat if body_rgb is None else fur_texture(body_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+2)
    ear_c = fur_texture(coat_rgb if ear_rgb is None else ear_rgb, amp=fur_amp*0.8, sx=sx, sy=sy, seed=seed+3)
    img = paint_ellipse(bg, 55, 32, 16, 20, body_c, blur=1.5)
    if ear_type == "pointed":
        img = paint_triangle(img, (6, 17), (22, 14), (20, 28), ear_c, blur=0.9)
        img = paint_triangle(img, (6, 47), (22, 50), (20, 36), ear_c, blur=0.9)
        if ear_inner is not None:
            img = paint_triangle(img, (10, 18), (20, 17), (19, 25), ear_inner, blur=0.7)
            img = paint_triangle(img, (10, 46), (20, 47), (19, 39), ear_inner, blur=0.7)
    elif ear_type == "tall_pointed":
        img = paint_triangle(img, (3, 19), (22, 14), (20, 27), ear_c, blur=0.8)
        img = paint_triangle(img, (3, 45), (22, 50), (20, 37), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (7, 20), (20, 17), (19, 25), ear_inner, blur=0.6)
            img = paint_triangle(img, (7, 44), (20, 47), (19, 39), ear_inner, blur=0.6)
    elif ear_type == "wide_cat":
        img = paint_triangle(img, (5, 13), (24, 15), (19, 28), ear_c, blur=0.8)
        img = paint_triangle(img, (5, 51), (24, 49), (19, 36), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (9, 15), (22, 17), (19, 25), ear_inner, blur=0.7)
            img = paint_triangle(img, (9, 49), (22, 47), (19, 39), ear_inner, blur=0.7)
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
    img = paint_ellipse(img, eye_y, 32 - eye_sep, eye_r, eye_r*1.15, eye_rgb, blur=0.5)
    img = paint_ellipse(img, eye_y, 32 + eye_sep, eye_r, eye_r*1.15, eye_rgb, blur=0.5)
    img = paint_ellipse(img, eye_y, 32 - eye_sep, eye_r*0.42, eye_r*0.42, (10, 10, 10), blur=0.3)
    img = paint_ellipse(img, eye_y, 32 + eye_sep, eye_r*0.42, eye_r*0.42, (10, 10, 10), blur=0.3)
    img = paint_ellipse(img, nose_y, 32, nose_r*0.85, nose_r*1.1, nose_rgb, blur=0.6)
    return img

def draw_fullbody_side(bg_type, coat_rgb, fur_amp=16, sx=1.2, sy=1.2,
                       ear_type="pointed", tail_type="curled", leg_len=15, leg_w=3.0,
                       body_ry=10, body_rx=16, head_r=8.5, leg_rgb=None, belly_rgb=None,
                       ear_rgb=None, seed=600):
    bg = make_bg(bg_type, seed=seed)
    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed+1)
    lc = coat if leg_rgb is None else fur_texture(leg_rgb, amp=fur_amp*0.6, sx=sx, sy=sy, seed=seed+2)
    ec = coat if ear_rgb is None else fur_texture(ear_rgb, amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+3)
    img = bg.copy()
    cy_body = 36
    # Legs (4 legs)
    for lx in [22, 27, 41, 46]:
        img = paint_line(img, cy_body+4, lx, cy_body+4+leg_len, lx, leg_w, lc, blur=0.8)
    # Tail
    if tail_type == "curled":
        img = paint_ellipse(img, cy_body-9, 49, 6.5, 5.5, coat, blur=1.2)
    elif tail_type == "hanging":
        img = paint_line(img, cy_body-1, 48, cy_body+13, 55, 3.2, coat, blur=1.0)
    elif tail_type == "bushy_up":
        img = paint_line(img, cy_body-1, 48, cy_body-15, 55, 4.5, coat, blur=1.2)
    elif tail_type == "short_up":
        img = paint_line(img, cy_body-2, 47, cy_body-11, 51, 2.5, coat, blur=0.8)
    # Torso
    img = paint_ellipse(img, cy_body, 35, body_ry, body_rx, coat, blur=1.4)
    if belly_rgb is not None:
        bc = fur_texture(belly_rgb, amp=fur_amp*0.7, sx=sx, sy=sy, seed=seed+4)
        img = paint_ellipse(img, cy_body+4, 34, body_ry*0.55, body_rx*0.75, bc, blur=1.5)
    # Neck + Head (facing left at x=19, y=24)
    img = paint_line(img, cy_body-2, 23, 25, 20, 5.5, coat, blur=1.2)
    img = paint_ellipse(img, 23, 19, head_r, head_r*1.05, coat, blur=1.2)
    # Snout facing left
    img = paint_ellipse(img, 25, 11, head_r*0.48, head_r*0.65, coat if belly_rgb is None else fur_texture(belly_rgb, amp=10, sx=1, sy=1, seed=seed+5), blur=1.0)
    # Ears
    if ear_type == "pointed":
        img = paint_triangle(img, (8, 19), (18, 15), (18, 24), ec, blur=0.8)
        img = paint_triangle(img, (10, 23), (19, 20), (19, 27), ec, blur=0.8)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 26, 23, 7.0, 3.8, ec, blur=1.0)
    # Eye & Nose
    img = paint_ellipse(img, 21.5, 16, 1.7, 1.7, (18, 16, 16), blur=0.4)
    img = paint_ellipse(img, 24.5, 7.5, 1.8, 1.8, (18, 16, 16), blur=0.4)
    return img

# =========================================================================
# PASS 5: White dogs (Great Pyrenees vs Samoyed), Pug ablations, Wheaten controls
# =========================================================================
p05 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0: Samoyed classic (snow, cool pure white, pointed ears, smile)
im = draw_portrait("snow", (248, 248, 252), fur_amp=14, sx=1.8, sy=1.8, ear_type="pointed",
                   ear_rgb=(246, 246, 250), ear_inner=(236, 218, 214), head_ry=16, head_rx=16, seed=501)
for dx in range(-6, 7):
    im = paint_ellipse(im, 40.5 - 0.06*dx*dx, 32+dx, 0.9, 0.9, (22, 20, 20), blur=0.4)
p05[0] = im

# 1: Samoyed on grass (cool pure white, pointed ears, smile)
im = draw_portrait("pure_grass", (248, 248, 252), fur_amp=14, sx=1.8, sy=1.8, ear_type="pointed",
                   ear_rgb=(246, 246, 250), ear_inner=(236, 218, 214), head_ry=16, head_rx=16, seed=502)
for dx in range(-6, 7):
    im = paint_ellipse(im, 40.5 - 0.06*dx*dx, 32+dx, 0.9, 0.9, (22, 20, 20), blur=0.4)
p05[1] = im

# 2: Great Pyrenees classic (grass, warm white, floppy white ears, wide snout)
p05[2] = draw_portrait("pure_grass", (244, 242, 234), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                       ear_rgb=(238, 234, 224), nose_r=3.5, head_ry=17, head_rx=16, seed=503)

# 3: Great Pyrenees with light tan/badger markings on floppy ears & cheeks (grass)
im = draw_portrait("pure_grass", (244, 242, 236), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                   ear_rgb=(202, 182, 152), nose_r=3.5, head_ry=17, head_rx=16, seed=504)
im = paint_ellipse(im, 25, 22, 5.5, 4.5, (214, 196, 170), blur=2.0, alpha=0.6)
im = paint_ellipse(im, 25, 42, 5.5, 4.5, (214, 196, 170), blur=2.0, alpha=0.6)
p05[3] = im

# 4: Full-body Samoyed (white spitz, pointed ears, curled tail, snow)
p05[4] = draw_fullbody_side("snow", (248, 248, 252), fur_amp=14, sx=1.6, sy=1.6,
                            ear_type="pointed", tail_type="curled", leg_len=14, leg_w=3.2,
                            body_ry=11, body_rx=15, head_r=8.5, seed=505)

# 5: Full-body Great Pyrenees (giant white guardian, floppy ears, hanging tail, grass)
p05[5] = draw_fullbody_side("pure_grass", (244, 242, 235), fur_amp=16, sx=1.5, sy=1.5,
                            ear_type="floppy", tail_type="hanging", leg_len=16, leg_w=3.8,
                            body_ry=12, body_rx=17, head_r=9.0, ear_rgb=(220, 208, 190), seed=506)

# 6: Badger-eared Great Pyrenees on snow (bg vs ear/marking contrast!)
p05[6] = draw_portrait("snow", (244, 242, 236), fur_amp=16, sx=1.5, sy=1.5, ear_type="floppy",
                       ear_rgb=(202, 182, 152), nose_r=3.5, head_ry=17, head_rx=16, seed=507)

# 7: Exact match to #0 (snow, pure white, smile) EXCEPT FLOPPY white ears!
im = draw_portrait("snow", (248, 248, 252), fur_amp=14, sx=1.8, sy=1.8, ear_type="floppy",
                   ear_rgb=(246, 246, 250), head_ry=16, head_rx=16, seed=501)
for dx in range(-6, 7):
    im = paint_ellipse(im, 40.5 - 0.06*dx*dx, 32+dx, 0.9, 0.9, (22, 20, 20), blur=0.4)
p05[7] = im

# 8: Pug ablation 1: Fawn round head ONLY (no black mask, normal eyes, fawn floppy ears, indoor)
p05[8] = draw_portrait("indoor", (204, 182, 146), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                       ear_rgb=(188, 165, 130), eye_r=2.3, eye_sep=7.0, nose_r=2.8, head_ry=15, head_rx=16, seed=508)

# 9: Pug ablation 2: Fawn round head + BLACK MUZZLE MASK ONLY (normal eyes, fawn ears, indoor)
im = p05[8].copy()
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (24, 22, 22), blur=1.5)
p05[9] = im

# 10: Pug FULL features on GREEN GRASS (outdoors!)
im = draw_portrait("pure_grass", (204, 182, 146), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                   ear_rgb=(22, 20, 20), eye_rgb=(16, 14, 14), eye_r=3.6, eye_sep=8.8, eye_y=28,
                   nose_r=3.2, head_ry=15, head_rx=16, seed=510)
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (24, 22, 22), blur=1.5)
p05[10] = im

# 11: Silver-fawn Pug (cool light grey-beige + black mask + dark round eyes + dark floppy ears, indoor)
im = draw_portrait("indoor_cool", (195, 190, 182), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                   ear_rgb=(22, 20, 20), eye_rgb=(16, 14, 14), eye_r=3.6, eye_sep=8.8, eye_y=28,
                   nose_r=3.2, head_ry=15, head_rx=16, seed=511)
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (24, 22, 22), blur=1.5)
p05[11] = im

# 12: Full-body stout fawn Pug (sitting/standing side with black face/ears & curled tail)
im = draw_fullbody_side("indoor", (206, 184, 148), fur_amp=10, sx=1.2, sy=1.2,
                        ear_type="floppy", tail_type="curled", leg_len=11, leg_w=3.2,
                        body_ry=11, body_rx=14, head_r=9.0, ear_rgb=(24, 22, 22), seed=512)
im = paint_ellipse(im, 25, 12, 5.5, 6.0, (24, 22, 22), blur=1.2)
p05[12] = im

# 13: Wheaten Terrier anchor (full-body shaggy wheat on grass)
p05[13] = draw_fullbody_side("pure_grass", (224, 202, 160), fur_amp=26, sx=0.8, sy=2.8,
                             ear_type="floppy", tail_type="short_up", leg_len=14, leg_w=3.8,
                             body_ry=11, body_rx=15, head_r=8.8, ear_rgb=(182, 158, 122), seed=513)

# 14: Wheaten Terrier anchor portrait indoors
p05[14] = draw_portrait("indoor", (226, 204, 162), fur_amp=26, sx=0.8, sy=2.8, ear_type="floppy",
                        ear_rgb=(188, 162, 122), eye_r=2.0, eye_sep=6.5, nose_r=3.0, head_ry=16, head_rx=14, seed=514)

# 15: Black Pug (solid black face, huge dark eyes, dark floppy ears, indoor)
p05[15] = draw_portrait("indoor", (28, 26, 26), fur_amp=10, sx=1.2, sy=1.2, ear_type="small_floppy",
                        ear_rgb=(18, 18, 18), eye_rgb=(55, 42, 32), eye_r=3.6, eye_sep=8.8, eye_y=28,
                        nose_rgb=(15, 15, 15), nose_r=3.2, head_ry=15, head_rx=16, seed=515)

np.save("/work/p05_white_pug.npy", to_std(p05))

# =========================================================================
# PASS 6: Dark dogs — Newfoundland, Scottish Terrier (anchor u11), Miniature Pinscher
# =========================================================================
p06 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0: Newfoundland close-up portrait (grass)
p06[0] = draw_portrait("pure_grass", (22, 22, 25), fur_amp=18, sx=1.5, sy=2.2, ear_type="floppy",
                       ear_rgb=(16, 16, 18), eye_rgb=(58, 42, 30), eye_r=2.2, eye_sep=7.8,
                       nose_rgb=(36, 36, 40), nose_r=3.8, head_ry=18, head_rx=18, seed=601)

# 1: Newfoundland full-body on grass
p06[1] = draw_fullbody_side("pure_grass", (22, 22, 25), fur_amp=18, sx=1.5, sy=2.2,
                            ear_type="floppy", tail_type="hanging", leg_len=15, leg_w=4.4,
                            body_ry=13, body_rx=18, head_r=9.5, seed=602)

# 2: Newfoundland near blue water
p06[2] = draw_portrait("water", (22, 22, 25), fur_amp=18, sx=1.5, sy=2.2, ear_type="floppy",
                       ear_rgb=(16, 16, 18), eye_rgb=(58, 42, 30), eye_r=2.2, eye_sep=7.8,
                       nose_rgb=(36, 36, 40), nose_r=3.8, head_ry=18, head_rx=18, seed=603)

# 3: Landseer Newfoundland (white body + big black patches + black head, grass)
im = draw_fullbody_side("pure_grass", (240, 240, 242), fur_amp=18, sx=1.5, sy=2.0,
                        ear_type="floppy", tail_type="hanging", leg_len=15, leg_w=4.2,
                        body_ry=13, body_rx=18, head_r=9.5, ear_rgb=(18, 18, 20), seed=604)
im = paint_ellipse(im, 34, 38, 10, 10, (20, 20, 22), blur=1.5)
im = paint_ellipse(im, 22, 19, 8.5, 8.5, (20, 20, 22), blur=1.2)
p06[3] = im

# 4: Scottish Terrier full-body (anchor u11: low-slung boxy black, pointed ears, bearded snout, grass)
im = draw_fullbody_side("pure_grass", (24, 24, 26), fur_amp=22, sx=0.7, sy=2.5,
                        ear_type="pointed", tail_type="short_up", leg_len=7, leg_w=3.5,
                        body_ry=11, body_rx=15, head_r=8.0, seed=605)
im = paint_ellipse(im, 27, 11, 5.5, 6.0, (26, 26, 28), blur=0.9)  # beard
p06[4] = im

# 5: Scottish Terrier iconic side silhouette on light bright background
im = draw_fullbody_side("indoor_cool", (22, 22, 24), fur_amp=20, sx=0.7, sy=2.5,
                        ear_type="pointed", tail_type="short_up", leg_len=7, leg_w=3.5,
                        body_ry=11, body_rx=15, head_r=8.0, seed=606)
im = paint_ellipse(im, 27, 11, 5.5, 6.0, (24, 24, 26), blur=0.9)
p06[5] = im

# 6: Black-and-Tan Miniature Pinscher FULL-BODY (indoor: sleek black + thin TAN legs + tan chest/muzzle + pointed ears)
im = draw_fullbody_side("indoor", (22, 20, 20), fur_amp=7, sx=1.5, sy=1.5,
                        ear_type="pointed", tail_type="short_up", leg_len=16, leg_w=2.0,
                        body_ry=7.5, body_rx=13, head_r=6.5, leg_rgb=(178, 102, 46),
                        belly_rgb=(172, 98, 44), seed=607)
p06[6] = im

# 7: Black-and-Tan Miniature Pinscher FULL-BODY on GRASS
im = draw_fullbody_side("pure_grass", (22, 20, 20), fur_amp=7, sx=1.5, sy=1.5,
                        ear_type="pointed", tail_type="short_up", leg_len=16, leg_w=2.0,
                        body_ry=7.5, body_rx=13, head_r=6.5, leg_rgb=(178, 102, 46),
                        belly_rgb=(172, 98, 44), seed=608)
p06[7] = im

# 8: Black-and-Tan Miniature Pinscher PORTRAIT (indoor)
im = draw_portrait("indoor", (22, 20, 20), fur_amp=7, sx=1.5, sy=1.5, ear_type="tall_pointed",
                   ear_rgb=(22, 20, 20), ear_inner=(162, 94, 52), eye_rgb=(32, 24, 18),
                   eye_r=2.3, eye_sep=5.8, nose_r=2.2, head_ry=14, head_rx=10.5, seed=609)
im = paint_ellipse(im, 22.5, 27, 1.8, 2.2, (182, 106, 48), blur=0.6)
im = paint_ellipse(im, 22.5, 37, 1.8, 2.2, (182, 106, 48), blur=0.6)
im = paint_ellipse(im, 38, 32, 6.0, 6.2, (176, 100, 44), blur=1.1)
im = paint_ellipse(im, 53, 32, 11.0, 9.5, (172, 96, 42), blur=1.4)
im = paint_ellipse(im, 36.5, 32, 2.0, 2.4, (16, 15, 15), blur=0.4)
p06[8] = im

# 9: Black-and-Tan Miniature Pinscher PORTRAIT on GRASS
im = draw_portrait("pure_grass", (22, 20, 20), fur_amp=7, sx=1.5, sy=1.5, ear_type="tall_pointed",
                   ear_rgb=(22, 20, 20), ear_inner=(162, 94, 52), eye_rgb=(32, 24, 18),
                   eye_r=2.3, eye_sep=5.8, nose_r=2.2, head_ry=14, head_rx=10.5, seed=610)
im = paint_ellipse(im, 22.5, 27, 1.8, 2.2, (182, 106, 48), blur=0.6)
im = paint_ellipse(im, 22.5, 37, 1.8, 2.2, (182, 106, 48), blur=0.6)
im = paint_ellipse(im, 38, 32, 6.0, 6.2, (176, 100, 44), blur=1.1)
im = paint_ellipse(im, 53, 32, 11.0, 9.5, (172, 96, 42), blur=1.4)
im = paint_ellipse(im, 36.5, 32, 2.0, 2.4, (16, 15, 15), blur=0.4)
p06[9] = im

# 10: Stag-Red Miniature Pinscher FULL-BODY (indoor: glossy mahogany-red, skinny legs, pointed ears)
p06[10] = draw_fullbody_side("indoor", (148, 66, 32), fur_amp=7, sx=1.5, sy=1.5,
                             ear_type="pointed", tail_type="short_up", leg_len=16, leg_w=2.0,
                             body_ry=7.5, body_rx=13, head_r=6.5, seed=611)

# 11: Stag-Red Miniature Pinscher FULL-BODY on GRASS
p06[11] = draw_fullbody_side("pure_grass", (148, 66, 32), fur_amp=7, sx=1.5, sy=1.5,
                             ear_type="pointed", tail_type="short_up", leg_len=16, leg_w=2.0,
                             body_ry=7.5, body_rx=13, head_r=6.5, seed=612)

# 12: Chocolate-and-Tan Min Pin portrait (indoor)
im = draw_portrait("indoor", (68, 38, 24), fur_amp=7, sx=1.5, sy=1.5, ear_type="tall_pointed",
                   ear_rgb=(60, 32, 20), ear_inner=(162, 98, 56), eye_rgb=(32, 22, 16),
                   eye_r=2.3, eye_sep=5.8, nose_r=2.2, head_ry=14, head_rx=10.5, seed=613)
im = paint_ellipse(im, 22.5, 27, 1.8, 2.2, (182, 112, 54), blur=0.6)
im = paint_ellipse(im, 22.5, 37, 1.8, 2.2, (182, 112, 54), blur=0.6)
im = paint_ellipse(im, 38, 32, 6.0, 6.2, (178, 108, 52), blur=1.1)
im = paint_ellipse(im, 53, 32, 11.0, 9.5, (174, 104, 50), blur=1.4)
p06[12] = im

# 13: Pure Black-Top + Smooth Rust-Tan Bottom (no face, no spots!)
t13 = np.zeros((64, 64, 3), dtype=np.float64)
t13[:32] = fur_texture((20, 18, 18), amp=6, sx=2.0, sy=2.0, seed=614)[:32]
t13[32:] = fur_texture((176, 98, 44), amp=6, sx=2.0, sy=2.0, seed=615)[32:]
p06[13] = gaussian_filter(t13, sigma=(1.2, 1.2, 0))

# 14: Pure Glossy Mahogany-Red smooth sheen
yy, xx = np.mgrid[0:64, 0:64]
sheen = 32.0 * np.exp(-((yy - 24)**2 + (xx - 28)**2) / (2 * 14**2))
p06[14] = fur_texture((136, 56, 26), amp=5, sx=2.5, sy=2.5, seed=616) + sheen[:, :, None]

# 15: Pure Heavy Shaggy Black Fur
p06[15] = fur_texture((22, 22, 24), amp=20, sx=1.2, sy=2.5, seed=617)

np.save("/work/p06_dark_dogs.npy", to_std(p06))

# =========================================================================
# PASS 7: Detailed Cats — Abyssinian, Bengal (incl. Silver-White Spotted!), Maine Coon
# =========================================================================
p07 = np.zeros((16, 64, 64, 3), dtype=np.float64)

def add_cat_features(img, eye_y=28, eye_sep=6.2, nose_y=36, eye_rgb=(165, 205, 72),
                     nose_rgb=(188, 110, 98), whiskers=True):
    # Almond eyes with dark outline + slit pupil
    for sgn in [-1, 1]:
        cx = 32 + sgn * eye_sep
        img = paint_ellipse(img, eye_y, cx, 3.0, 3.6, (25, 20, 18), blur=0.4)
        img = paint_ellipse(img, eye_y, cx, 2.4, 3.0, eye_rgb, blur=0.4)
        img = paint_ellipse(img, eye_y, cx, 2.0, 0.9, (12, 12, 12), blur=0.3)
    # Small pink/terracotta triangle nose
    img = paint_triangle(img, (nose_y-1.5, 30), (nose_y-1.5, 34), (nose_y+2.0, 32), nose_rgb, blur=0.5)
    # White whiskers
    if whiskers:
        for dy in [-1.5, 0.5, 2.5]:
            img = paint_line(img, nose_y+1+dy*0.4, 26, nose_y+1+dy*2.2, 10, 0.5, (238, 236, 232), blur=0.3, alpha=0.8)
            img = paint_line(img, nose_y+1+dy*0.4, 38, nose_y+1+dy*2.2, 54, 0.5, (238, 236, 232), blur=0.3, alpha=0.8)
    return img

# 0: Abyssinian Ruddy portrait (sleek ticked warm ruddy-brown, big wide ears, green eyes, indoor)
im = draw_portrait("indoor", (166, 100, 56), fur_amp=18, sx=0.5, sy=0.5, ear_type="wide_cat",
                   ear_rgb=(128, 70, 36), ear_inner=(198, 142, 118), eye_r=0.1, nose_r=0.1,
                   head_ry=13, head_rx=12, seed=701)
im = paint_ellipse(im, 40, 32, 3.5, 5.0, (226, 202, 174), blur=1.2)  # cream chin
im = add_cat_features(im, eye_rgb=(172, 202, 74))
p07[0] = im

# 1: Abyssinian Sorrel/Copper portrait (brighter warm terracotta/orange-red, indoor)
im = draw_portrait("indoor", (188, 98, 48), fur_amp=18, sx=0.5, sy=0.5, ear_type="wide_cat",
                   ear_rgb=(152, 72, 34), ear_inner=(215, 152, 125), eye_r=0.1, nose_r=0.1,
                   head_ry=13, head_rx=12, seed=702)
im = paint_ellipse(im, 40, 32, 3.5, 5.0, (234, 208, 178), blur=1.2)
im = add_cat_features(im, eye_rgb=(195, 185, 65))
p07[1] = im

# 2: Abyssinian full-body sitting/standing (sleek warm ruddy ticked, NO spots/stripes, indoor)
im = draw_fullbody_side("indoor", (168, 102, 56), fur_amp=16, sx=0.5, sy=0.5,
                        ear_type="pointed", tail_type="hanging", leg_len=15, leg_w=2.2,
                        body_ry=8.0, body_rx=14, head_r=7.0, ear_rgb=(128, 70, 36), seed=703)
p07[2] = im

# 3: Abyssinian portrait on soft green outdoor bg
im = draw_portrait("pure_grass", (166, 100, 56), fur_amp=18, sx=0.5, sy=0.5, ear_type="wide_cat",
                   ear_rgb=(128, 70, 36), ear_inner=(198, 142, 118), eye_r=0.1, nose_r=0.1,
                   head_ry=13, head_rx=12, seed=704)
im = paint_ellipse(im, 40, 32, 3.5, 5.0, (226, 202, 174), blur=1.2)
im = add_cat_features(im, eye_rgb=(172, 202, 74))
p07[3] = im

# 4: Bengal Portrait (golden-orange, bold black forehead M, cheek stripes, body rosettes, green eyes, indoor)
im = draw_portrait("indoor", (202, 150, 82), fur_amp=12, sx=0.8, sy=0.8, ear_type="pointed",
                   ear_rgb=(142, 96, 48), ear_inner=(218, 178, 148), eye_r=0.1, nose_r=0.1,
                   head_ry=13.5, head_rx=13, seed=705)
im = paint_ellipse(im, 39, 32, 4.0, 6.5, (242, 232, 218), blur=1.1)  # white whisker pads
for dx in [-4.5, 0, 4.5]:
    im = paint_line(im, 17, 32+dx, 24, 32+dx*0.7, 1.0, (24, 18, 12), blur=0.4)
im = paint_line(im, 32, 23, 35, 19, 1.0, (24, 18, 12), blur=0.4)
im = paint_line(im, 32, 41, 35, 45, 1.0, (24, 18, 12), blur=0.4)
r_b = np.random.default_rng(705)
for _ in range(28):
    sy = r_b.uniform(43, 62); sx = r_b.uniform(11, 53); rad = r_b.uniform(2.0, 3.3)
    im = paint_ellipse(im, sy, sx, rad, rad*1.2, (24, 18, 12), blur=0.45)
    im = paint_ellipse(im, sy, sx, rad*0.45, rad*0.5, (152, 98, 45), blur=0.35)
im = add_cat_features(im, eye_rgb=(135, 205, 85))
p07[4] = im

# 5: Bengal Full-Body side (sleek golden-tan covered in black rosettes, indoor)
im = draw_fullbody_side("indoor", (202, 150, 82), fur_amp=10, sx=0.8, sy=0.8,
                        ear_type="pointed", tail_type="hanging", leg_len=14, leg_w=2.4,
                        body_ry=9.0, body_rx=16, head_r=7.0, belly_rgb=(242, 234, 220), seed=706)
r_b = np.random.default_rng(706)
for _ in range(32):
    sy = r_b.uniform(27, 44); sx = r_b.uniform(20, 50); rad = r_b.uniform(1.8, 2.8)
    im = paint_ellipse(im, sy, sx, rad, rad*1.15, (24, 18, 12), blur=0.4)
    im = paint_ellipse(im, sy, sx, rad*0.45, rad*0.45, (152, 98, 45), blur=0.3)
p07[5] = im

# 6: Bengal Full-Body on grass
im = draw_fullbody_side("pure_grass", (202, 150, 82), fur_amp=10, sx=0.8, sy=0.8,
                        ear_type="pointed", tail_type="hanging", leg_len=14, leg_w=2.4,
                        body_ry=9.0, body_rx=16, head_r=7.0, belly_rgb=(242, 234, 220), seed=707)
r_b = np.random.default_rng(707)
for _ in range(32):
    sy = r_b.uniform(27, 44); sx = r_b.uniform(20, 50); rad = r_b.uniform(1.8, 2.8)
    im = paint_ellipse(im, sy, sx, rad, rad*1.15, (24, 18, 12), blur=0.4)
    im = paint_ellipse(im, sy, sx, rad*0.45, rad*0.45, (152, 98, 45), blur=0.3)
p07[6] = im

# 7: SILVER/SNOW BENGAL (CRITICAL CONTROL: black spots/rosettes on PALE SILVER-WHITE coat, ZERO orange!)
im = draw_fullbody_side("indoor_cool", (222, 222, 226), fur_amp=10, sx=0.8, sy=0.8,
                        ear_type="pointed", tail_type="hanging", leg_len=14, leg_w=2.4,
                        body_ry=9.0, body_rx=16, head_r=7.0, belly_rgb=(244, 244, 246), seed=708)
r_b = np.random.default_rng(708)
for _ in range(34):
    sy = r_b.uniform(26, 45); sx = r_b.uniform(19, 51); rad = r_b.uniform(1.8, 2.9)
    im = paint_ellipse(im, sy, sx, rad, rad*1.15, (22, 22, 24), blur=0.4)
p07[7] = im

# 8: Maine Coon Portrait — Fluffy Brown Classic Tabby (tufted ears, big white fluffy ruff, whiskers, indoor)
im = draw_portrait("indoor", (134, 114, 96), fur_amp=28, sx=0.8, sy=2.4, ear_type="tall_pointed",
                   ear_rgb=(88, 74, 62), ear_inner=(220, 212, 205), eye_r=0.1, nose_r=0.1,
                   head_ry=15.5, head_rx=15.5, seed=709)
# Big fluffy white chest ruff & muzzle
im = paint_ellipse(im, 52, 32, 13, 18, fur_texture((242, 240, 236), amp=20, sx=0.9, sy=2.5, seed=710), blur=2.2)
im = paint_ellipse(im, 39, 32, 4.5, 7.0, (236, 232, 226), blur=1.2)
# Dark tabby stripes on forehead & cheeks
for dx in [-5, -2, 2, 5]:
    im = paint_line(im, 15, 32+dx, 24, 32+dx*0.7, 1.1, (36, 30, 25), blur=0.5)
for dy in [30, 34]:
    im = paint_line(im, dy, 17, dy+1, 24, 1.1, (36, 30, 25), blur=0.5)
    im = paint_line(im, dy, 47, dy+1, 40, 1.1, (36, 30, 25), blur=0.5)
im = add_cat_features(im, eye_rgb=(178, 188, 78))
p07[8] = im

# 9: Maine Coon Portrait — Fluffy Silver/Grey Tabby (cool grey + black stripes + huge white ruff, indoor)
im = draw_portrait("indoor_cool", (142, 144, 148), fur_amp=28, sx=0.8, sy=2.4, ear_type="tall_pointed",
                   ear_rgb=(82, 84, 88), ear_inner=(226, 226, 230), eye_r=0.1, nose_r=0.1,
                   head_ry=15.5, head_rx=15.5, seed=711)
im = paint_ellipse(im, 52, 32, 13, 18, fur_texture((244, 244, 246), amp=20, sx=0.9, sy=2.5, seed=712), blur=2.2)
im = paint_ellipse(im, 39, 32, 4.5, 7.0, (238, 238, 242), blur=1.2)
for dx in [-5, -2, 2, 5]:
    im = paint_line(im, 15, 32+dx, 24, 32+dx*0.7, 1.1, (32, 34, 38), blur=0.5)
im = add_cat_features(im, eye_rgb=(162, 196, 82))
p07[9] = im

# 10: Maine Coon Portrait — Fluffy Orange/Ginger Tabby + white ruff (tests fluffy cat vs orange color!)
im = draw_portrait("indoor", (212, 136, 68), fur_amp=28, sx=0.8, sy=2.4, ear_type="tall_pointed",
                   ear_rgb=(188, 108, 48), ear_inner=(238, 220, 205), eye_r=0.1, nose_r=0.1,
                   head_ry=15.5, head_rx=15.5, seed=713)
im = paint_ellipse(im, 52, 32, 13, 18, fur_texture((244, 240, 234), amp=20, sx=0.9, sy=2.5, seed=714), blur=2.2)
im = paint_ellipse(im, 39, 32, 4.5, 7.0, (242, 236, 228), blur=1.2)
for dx in [-5, -2, 2, 5]:
    im = paint_line(im, 15, 32+dx, 24, 32+dx*0.7, 1.1, (145, 72, 28), blur=0.5)
im = add_cat_features(im, eye_rgb=(188, 182, 68))
p07[10] = im

# 11: Maine Coon Full-Body (big fluffy brown-grey striped cat with HUGE bushy tail + white ruff, indoor)
im = draw_fullbody_side("indoor", (134, 120, 106), fur_amp=26, sx=0.8, sy=2.2,
                        ear_type="pointed", tail_type="bushy_up", leg_len=13, leg_w=3.4,
                        body_ry=11, body_rx=17, head_r=8.2, belly_rgb=(238, 234, 230), seed=715)
for sx_st in range(23, 49, 5):
    im = paint_line(im, 26, sx_st, 42, sx_st+1, 1.3, (40, 34, 30), blur=0.6, alpha=0.8)
p07[11] = im

# 12: Fine agouti ticked warm ruddy fur (low contrast pixel-scale ticking, full frame)
p07[12] = fur_texture((168, 102, 58), amp=28.0, sx=0.4, sy=0.4, seed=716)

# 13: Dense black rosettes on PALE SILVER-WHITE (ZERO orange/tan, pure spot pattern control!)
t13 = fur_texture((218, 218, 222), amp=10, sx=0.8, sy=0.8, seed=717)
r_s = np.random.default_rng(717)
for gy in range(6, 62, 8):
    for gx in range(6, 62, 8):
        sy = gy + r_s.uniform(-2.2, 2.2); sx = gx + r_s.uniform(-2.2, 2.2); rad = r_s.uniform(2.0, 3.2)
        t13 = paint_ellipse(t13, sy, sx, rad, rad*1.2, (24, 24, 26), blur=0.45)
        t13 = paint_ellipse(t13, sy, sx, rad*0.42, rad*0.42, (150, 150, 155), blur=0.35)
p07[13] = t13

# 14: Long shaggy multi-tone grey-brown-white fur streaks (Maine Coon fur texture, full frame)
t14 = fur_texture((135, 126, 118), amp=42, sx=0.6, sy=3.8, seed=718)
p07[14] = t14

# 15: Neutral Grey Cat Face (pure cat anatomy: wide pointed ears, green almond eyes, pink triangle nose, whiskers)
im = draw_portrait("neutral", (145, 145, 145), fur_amp=12, sx=1.0, sy=1.0, ear_type="wide_cat",
                   ear_rgb=(120, 120, 120), ear_inner=(195, 175, 175), eye_r=0.1, nose_r=0.1,
                   head_ry=13.5, head_rx=13, seed=719)
im = add_cat_features(im, eye_rgb=(150, 200, 75))
p07[15] = im

np.save("/work/p07_cats.npy", to_std(p07))

# =========================================================================
# PASS 8: Shiba Inu vs Pomeranian + Grayscale Spatial Frequency & Spot-Scale Sweeps
# =========================================================================
p08 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0: Classic Red Shiba Inu Portrait (indoor: orange-red + stark white urajiro cheeks/muzzle/chest + pointed ears)
im = draw_portrait("indoor", (206, 116, 48), fur_amp=12, sx=1.0, sy=1.0, ear_type="pointed",
                   ear_rgb=(194, 102, 40), ear_inner=(240, 228, 212), eye_rgb=(26, 18, 14),
                   eye_r=2.1, eye_sep=6.8, eye_y=27, nose_r=2.6, head_ry=15, head_rx=14.5, seed=801)
im = paint_ellipse(im, 38, 32, 8.5, 13.0, fur_texture((246, 242, 236), amp=9, sx=1, sy=1, seed=802), blur=1.6)
im = paint_ellipse(im, 53, 32, 13.5, 15.0, fur_texture((246, 242, 236), amp=9, sx=1, sy=1, seed=803), blur=1.8)
im = paint_ellipse(im, 23, 25.5, 1.5, 2.0, (242, 234, 222), blur=0.7)
im = paint_ellipse(im, 23, 38.5, 1.5, 2.0, (242, 234, 222), blur=0.7)
im = paint_ellipse(im, 36, 32, 2.3, 2.8, (18, 16, 16), blur=0.5)
p08[0] = im

# 1: Classic Red Shiba Inu Full-Body on grass (orange-red + white belly/legs/cheeks + curled tail + pointed ears)
p08[1] = draw_fullbody_side("pure_grass", (206, 116, 48), fur_amp=12, sx=1.0, sy=1.0,
                            ear_type="pointed", tail_type="curled", leg_len=14, leg_w=2.6,
                            body_ry=9.5, body_rx=14.5, head_r=8.0,
                            leg_rgb=(235, 222, 204), belly_rgb=(245, 240, 232), seed=804)

# 2: Cream/White Shiba Inu Portrait (on grass)
p08[2] = draw_portrait("pure_grass", (236, 226, 206), fur_amp=12, sx=1.0, sy=1.0, ear_type="pointed",
                       ear_rgb=(220, 198, 166), ear_inner=(242, 232, 220), eye_rgb=(24, 18, 14),
                       eye_r=2.1, eye_sep=6.8, eye_y=27, nose_r=2.6, head_ry=15, head_rx=14.5, seed=805)

# 3: Black-and-Tan Shiba Inu Portrait (black + stark WHITE urajiro cheeks/chest + tan eyebrows, on grass)
im = draw_portrait("pure_grass", (26, 24, 24), fur_amp=12, sx=1.0, sy=1.0, ear_type="pointed",
                   ear_rgb=(26, 24, 24), ear_inner=(225, 215, 202), eye_rgb=(24, 18, 14),
                   eye_r=2.1, eye_sep=6.8, eye_y=27, nose_r=2.6, head_ry=15, head_rx=14.5, seed=806)
im = paint_ellipse(im, 38, 32, 8.5, 13.0, fur_texture((244, 238, 228), amp=9, sx=1, sy=1, seed=807), blur=1.6)
im = paint_ellipse(im, 53, 32, 13.5, 15.0, fur_texture((244, 238, 228), amp=9, sx=1, sy=1, seed=808), blur=1.8)
im = paint_ellipse(im, 23, 25.5, 1.8, 2.2, (195, 132, 74), blur=0.6)
im = paint_ellipse(im, 23, 38.5, 1.8, 2.2, (195, 132, 74), blur=0.6)
im = paint_ellipse(im, 36, 32, 2.3, 2.8, (18, 16, 16), blur=0.5)
p08[3] = im

# 4: Pomeranian (anchor u7) Portrait indoors (super round fluffy orange ball, tiny pointed ears)
im = draw_portrait("indoor", (224, 134, 52), fur_amp=26, sx=1.2, sy=1.2, ear_type="small_pointed",
                   ear_rgb=(206, 114, 42), eye_rgb=(18, 14, 14), eye_r=2.3, eye_sep=5.8,
                   nose_r=2.2, head_ry=14, head_rx=15.5, seed=809)
im = paint_ellipse(im, 47, 32, 12, 17, fur_texture((238, 176, 102), amp=22, sx=1.2, sy=1.2, seed=810), blur=2.6)
p08[4] = im

# 5: Pomeranian (anchor u7) Full-Body on grass (tiny round super-fluffy orange dog)
p08[5] = draw_fullbody_side("pure_grass", (222, 132, 50), fur_amp=26, sx=1.2, sy=1.2,
                            ear_type="pointed", tail_type="curled", leg_len=8, leg_w=2.4,
                            body_ry=11, body_rx=12, head_r=8.5, seed=811)

# 6: Cream/White Pomeranian (anchor u7) Portrait indoors
im = draw_portrait("indoor", (242, 228, 202), fur_amp=26, sx=1.2, sy=1.2, ear_type="small_pointed",
                   ear_rgb=(232, 210, 178), eye_rgb=(18, 14, 14), eye_r=2.3, eye_sep=5.8,
                   nose_r=2.2, head_ry=14, head_rx=15.5, seed=812)
p08[6] = im

# 7: Pure Orange-Red Top + Bright White Bottom on grass (Shiba urajiro color control, no face!)
bg7 = make_bg("pure_grass", seed=813)
oval = fur_texture((206, 116, 48), amp=12, sx=1.0, sy=1.0, seed=814)
oval[35:, :, :] = fur_texture((245, 240, 232), amp=10, sx=1.0, sy=1.0, seed=815)[35:, :, :]
oval = gaussian_filter(oval, sigma=(1.5, 1.5, 0))
p08[7] = paint_ellipse(bg7, 34, 32, 20, 18, oval, blur=1.8)

# 8: Pure Solid Bright Orange oval on grass (same geometry as #7, NO white bottom!)
bg8 = make_bg("pure_grass", seed=813)
oval8 = fur_texture((206, 116, 48), amp=12, sx=1.0, sy=1.0, seed=814)
p08[8] = paint_ellipse(bg8, 34, 32, 20, 18, oval8, blur=1.8)

# 9..12: 4 Grayscale Spatial Frequency Sweeps (same mean=128, same std=48, sigma=0.3, 1.0, 2.5, 6.0)
for idx_s, sig in enumerate([0.3, 1.0, 2.5, 6.0]):
    p08[9 + idx_s] = fur_texture((128, 128, 128), amp=48.0, sx=sig, sy=sig, seed=820 + idx_s)

# 13..15: 3 Spot-Scale Controls on Golden-Tan (radius=1.4px tiny dots, 3.2px Bengal spots, 8.5px big patches)
for idx_r, (rad, step) in enumerate([(1.4, 5), (3.2, 9), (8.5, 22)]):
    t = fur_texture((202, 150, 84), amp=10, sx=0.8, sy=0.8, seed=830 + idx_r)
    rr = np.random.default_rng(830 + idx_r)
    for gy in range(step//2, 64, step):
        for gx in range(step//2, 64, step):
            sy = gy + rr.uniform(-step*0.25, step*0.25)
            sx = gx + rr.uniform(-step*0.25, step*0.25)
            t = paint_ellipse(t, sy, sx, rad, rad*1.15, (24, 18, 12), blur=0.45)
    p08[13 + idx_r] = t

np.save("/work/p08_shiba_pom_freq.npy", to_std(p08))

for fn in ["p05_white_pug.npy", "p06_dark_dogs.npy", "p07_cats.npy", "p08_shiba_pom_freq.npy"]:
    a = np.load(f"/work/{fn}")
    print(f"{fn}: shape={a.shape}, min={a.min():.3f}, max={a.max():.3f}")
