# WHY: Generate 4 controlled batches of synthetic 64x64 RGB visual stimuli (pure colors, coat-on-background, coat textures/patterns, and schematic breed portraits) to probe the 12 units via EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(42)

def to_std(imgs_rgb_0_255):
    # imgs_rgb_0_255: (N, 64, 64, 3) in [0, 255] -> (N, 12288) in C,H,W order
    arr = np.clip(imgs_rgb_0_255, 0.0, 255.0).astype(np.float64)
    arr = (arr / 255.0 - 0.5) / 0.25
    arr = np.transpose(arr, (0, 3, 1, 2))  # (N, 3, 64, 64)
    return arr.reshape(arr.shape[0], -1)

def make_noise(h, w, sigma, scale=1.0, seed=0):
    r = np.random.default_rng(seed)
    n = r.standard_normal((h, w))
    if sigma > 0:
        n = gaussian_filter(n, sigma=sigma)
    n = n / (np.std(n) + 1e-8) * scale
    return n

def fur_texture(base_rgb, amp=18.0, sx=1.2, sy=1.2, seed=0):
    r = np.random.default_rng(seed)
    n = r.standard_normal((64, 64))
    n = gaussian_filter(n, sigma=(sy, sx))
    n = n / (np.std(n) + 1e-8) * amp
    img = np.zeros((64, 64, 3), dtype=np.float64)
    for c in range(3):
        img[:, :, c] = base_rgb[c] + n
    return img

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

# =========================================================================
# BATCH 1: 16 Pure Uniform Colors
# =========================================================================
p01_colors_rgb = [
    (10, 10, 10),     # 0: Pure Black
    (38, 32, 28),     # 1: Dark Charcoal/Brown-Black
    (128, 128, 134),  # 2: Medium Cool Grey
    (215, 218, 224),  # 3: Light Cool Silver/White
    (248, 248, 248),  # 4: Pure Bright White
    (232, 212, 175),  # 5: Warm Cream / Wheat
    (200, 175, 135),  # 6: Pale Fawn / Beige
    (215, 155, 85),   # 7: Golden Tan / Light Orange
    (210, 115, 45),   # 8: Bright Fox Orange
    (155, 75, 35),    # 9: Deep Ruddy Cinnamon
    (85, 50, 30),     # 10: Dark Chocolate Brown
    (160, 125, 85),   # 11: Warm Wood / Indoor Tan
    (70, 145, 50),    # 12: Bright Green Grass
    (45, 85, 35),     # 13: Dark Olive Foliage
    (140, 185, 235),  # 14: Sky Blue / Snow Shadow
    (128, 128, 128),  # 15: Exact Mid-Grey (0.0)
]
p01 = np.zeros((16, 64, 64, 3), dtype=np.float64)
for i, rgb in enumerate(p01_colors_rgb):
    p01[i, :, :, :] = rgb
np.save("/work/p01_colors.npy", to_std(p01))

# =========================================================================
# BATCH 2: 8 Textured Coats on Green Grass (0..7) vs Warm Indoor Bg (8..15)
# =========================================================================
grass_bg = fur_texture((75, 135, 52), amp=22.0, sx=1.0, sy=1.5, seed=101)
indoor_bg = fur_texture((155, 132, 108), amp=12.0, sx=3.0, sy=3.0, seed=102)
# Add slight vertical wall/floor gradient to indoor_bg
yy, xx = np.mgrid[0:64, 0:64]
indoor_bg = indoor_bg + ((yy - 32.0) / 32.0 * -15.0)[:, :, None]

coat_specs = [
    ("White",     (244, 244, 246), 12.0),
    ("Wheat",     (228, 206, 168), 18.0),
    ("Fawn",      (196, 170, 132), 14.0),
    ("Orange",    (212, 124, 52),  20.0),
    ("Ruddy",     (154, 80, 42),   16.0),
    ("GreyBrown", (126, 118, 112), 20.0),
    ("Black",     (22, 22, 24),    14.0),
    ("Spotted",   (198, 148, 86),  14.0),  # will add dark rosettes
]
p02 = np.zeros((16, 64, 64, 3), dtype=np.float64)
for bg_idx, bg in enumerate([grass_bg, indoor_bg]):
    for c_idx, (name, rgb, amp) in enumerate(coat_specs):
        idx = bg_idx * 8 + c_idx
        coat = fur_texture(rgb, amp=amp, sx=1.1, sy=1.1, seed=200 + idx)
        if name == "Spotted":
            # Add high-contrast dark brown/black leopard spots/rosettes
            r_sp = np.random.default_rng(777)
            for _ in range(38):
                sy = r_sp.uniform(12, 52)
                sx = r_sp.uniform(14, 50)
                rad = r_sp.uniform(2.0, 3.8)
                coat = paint_ellipse(coat, sy, sx, rad, rad * r_sp.uniform(0.8, 1.3), (28, 18, 12), blur=0.5, alpha=0.92)
                coat = paint_ellipse(coat, sy, sx, rad*0.45, rad*0.45, (145, 92, 42), blur=0.4, alpha=0.7)
        img = paint_ellipse(bg.copy(), 34, 32, 20, 18, coat, blur=1.8, alpha=1.0)
        p02[idx] = img
np.save("/work/p02_coat_bg.npy", to_std(p02))

# =========================================================================
# BATCH 3: 16 Coat Textures & Distinct Color-Pattern Motifs
# =========================================================================
p03 = np.zeros((16, 64, 64, 3), dtype=np.float64)
# 0: Fine ticked ruddy-cinnamon (Abyssinian agouti)
t0 = fur_texture((162, 92, 52), amp=22.0, sx=0.5, sy=0.5, seed=300)
p03[0] = t0 + make_noise(64, 64, sigma=4.0, scale=15.0, seed=301)[:, :, None]

# 1: Leopard spots/rosettes on golden-tan (Bengal)
t1 = fur_texture((202, 152, 86), amp=12.0, sx=0.8, sy=0.8, seed=302)
r_sp = np.random.default_rng(303)
for gy in range(6, 62, 8):
    for gx in range(6, 62, 8):
        sy = gy + r_sp.uniform(-2.5, 2.5)
        sx = gx + r_sp.uniform(-2.5, 2.5)
        rad = r_sp.uniform(2.2, 3.6)
        t1 = paint_ellipse(t1, sy, sx, rad, rad * r_sp.uniform(0.8, 1.3), (26, 18, 12), blur=0.5, alpha=0.95)
        t1 = paint_ellipse(t1, sy, sx, rad*0.45, rad*0.45, (148, 95, 45), blur=0.4, alpha=0.7)
p03[1] = t1

# 2: Bold marbled dark swirls on golden-orange (Marbled Bengal)
swirl = np.sin(0.32 * xx + 2.2 * np.sin(0.15 * yy)) * np.cos(0.25 * yy + 1.5 * np.cos(0.18 * xx))
m_sw = (swirl > 0.15).astype(np.float64)
m_sw = gaussian_filter(m_sw, sigma=0.8)[:, :, None]
p03[2] = (1 - m_sw) * fur_texture((205, 145, 78), amp=10, sx=0.8, sy=0.8, seed=304) + m_sw * fur_texture((32, 22, 15), amp=8, sx=0.8, sy=0.8, seed=305)

# 3: Horizontal tabby stripes grey-brown (Maine Coon)
st_h = 0.5 + 0.5 * np.sin(0.55 * yy + 1.2 * np.sin(0.15 * xx))
st_h = (st_h > 0.55).astype(np.float64)
st_h = gaussian_filter(st_h, sigma=0.9)[:, :, None]
p03[3] = (1 - st_h) * fur_texture((145, 134, 122), amp=18, sx=0.8, sy=2.0, seed=306) + st_h * fur_texture((48, 42, 38), amp=12, sx=0.8, sy=2.0, seed=307)

# 4: Fluffy tabby grey-brown top + bright white fluffy chest bottom (Maine Coon)
t4 = p03[3].copy()
t4 = paint_ellipse(t4, 52, 32, 18, 22, fur_texture((238, 236, 234), amp=15, sx=1.0, sy=2.5, seed=308), blur=2.5)
p03[4] = t4

# 5: Soft fluffy pure white cloud texture (Samoyed / Great Pyrenees)
p03[5] = fur_texture((242, 244, 248), amp=14.0, sx=2.5, sy=2.5, seed=309) + make_noise(64, 64, sigma=0.9, scale=8.0, seed=310)[:, :, None]

# 6: Coarse shaggy wavy pale wheat vertical fur strands (Wheaten Terrier)
p03[6] = fur_texture((224, 200, 158), amp=26.0, sx=0.7, sy=3.2, seed=311)

# 7: Fluffy bright orange-fox fur ball on soft neutral bg (Pomeranian)
p03[7] = paint_ellipse(fur_texture((140, 145, 120), amp=12, sx=2.0, sy=2.0, seed=312), 32, 32, 20, 20,
                       fur_texture((218, 128, 52), amp=24.0, sx=1.2, sy=1.2, seed=313), blur=3.0)

# 8: Orange-red top + clean bright white bottom (Shiba Inu urajiro)
t8 = fur_texture((208, 118, 48), amp=14.0, sx=1.0, sy=1.0, seed=314)
t8 = paint_ellipse(t8, 54, 32, 22, 30, fur_texture((245, 240, 232), amp=10.0, sx=1.0, sy=1.0, seed=315), blur=2.5)
p03[8] = t8

# 9: Pale fawn/beige with bold central BLACK MASK (Pug motif!)
t9 = fur_texture((204, 182, 144), amp=14.0, sx=1.2, sy=1.2, seed=316)
t9 = paint_ellipse(t9, 36, 32, 13, 14, fur_texture((22, 20, 20), amp=8.0, sx=1.0, sy=1.0, seed=317), blur=2.2)
p03[9] = t9

# 10: Glossy black with distinct warm RUST/TAN points (Min Pinscher motif!)
t10 = fur_texture((20, 18, 18), amp=10.0, sx=2.0, sy=2.0, seed=318)
t10 = paint_ellipse(t10, 44, 32, 12, 12, (165, 92, 42), blur=2.0)
t10 = paint_ellipse(t10, 24, 24, 3.5, 4.0, (175, 100, 48), blur=1.0)
t10 = paint_ellipse(t10, 24, 40, 3.5, 4.0, (175, 100, 48), blur=1.0)
p03[10] = t10

# 11: Heavy shaggy solid jet black fur texture (Newfoundland)
p03[11] = fur_texture((20, 20, 22), amp=18.0, sx=1.5, sy=2.5, seed=319)

# 12: Wiry dark charcoal vertical bristly texture (Scottish Terrier)
p03[12] = fur_texture((32, 32, 34), amp=26.0, sx=0.6, sy=3.0, seed=320)

# 13: High-contrast Black & White large patches (Landseer / contrast)
t13 = fur_texture((242, 242, 242), amp=12.0, sx=1.5, sy=1.5, seed=321)
t13 = paint_ellipse(t13, 24, 22, 18, 18, (18, 18, 20), blur=1.5)
t13 = paint_ellipse(t13, 46, 46, 16, 16, (18, 18, 20), blur=1.5)
p03[13] = t13

# 14: Pure high-frequency grayscale noise (fine texture control)
p03[14] = fur_texture((128, 128, 128), amp=55.0, sx=0.5, sy=0.5, seed=322)

# 15: Pure low-frequency grayscale clouds (smooth/fluffy control)
p03[15] = fur_texture((128, 128, 128), amp=55.0, sx=5.0, sy=5.0, seed=323)

np.save("/work/p03_textures.npy", to_std(p03))

# =========================================================================
# BATCH 4: 16 Schematic 64x64 Portraits (all 12 breeds + 4 ear/color contrasts)
# =========================================================================
def draw_base_portrait(bg_type, coat_rgb, fur_amp=16.0, sx=1.0, sy=1.0,
                       ear_type="pointed", ear_rgb=None, ear_inner=None,
                       eye_rgb=(25, 22, 18), eye_r=2.5, eye_sep=7.5, eye_y=27,
                       nose_rgb=(25, 20, 20), nose_y=36, nose_r=2.8,
                       head_ry=15, head_rx=14, body_rgb=None, seed=400):
    if bg_type == "grass":
        bg = fur_texture((72, 132, 48), amp=22.0, sx=1.0, sy=1.5, seed=seed)
    elif bg_type == "indoor":
        bg = fur_texture((155, 132, 110), amp=14.0, sx=3.0, sy=3.0, seed=seed)
    elif bg_type == "snow":
        bg = fur_texture((205, 218, 232), amp=14.0, sx=2.5, sy=2.5, seed=seed)
    else:
        bg = fur_texture((135, 135, 135), amp=10.0, sx=2.0, sy=2.0, seed=seed)

    coat = fur_texture(coat_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed + 1)
    body_c = coat if body_rgb is None else fur_texture(body_rgb, amp=fur_amp, sx=sx, sy=sy, seed=seed + 2)
    e_rgb = coat_rgb if ear_rgb is None else ear_rgb
    ear_c = fur_texture(e_rgb, amp=fur_amp*0.8, sx=sx, sy=sy, seed=seed + 3)

    img = bg.copy()
    # Body/shoulders at bottom
    img = paint_ellipse(img, 55, 32, 16, 20, body_c, blur=1.5)
    # Ears
    if ear_type == "pointed":
        img = paint_triangle(img, (6, 17), (22, 14), (20, 28), ear_c, blur=0.9)
        img = paint_triangle(img, (6, 47), (22, 50), (20, 36), ear_c, blur=0.9)
        if ear_inner is not None:
            img = paint_triangle(img, (10, 18), (20, 17), (19, 25), ear_inner, blur=0.8)
            img = paint_triangle(img, (10, 46), (20, 47), (19, 39), ear_inner, blur=0.8)
    elif ear_type == "tall_pointed":
        img = paint_triangle(img, (3, 19), (22, 15), (20, 27), ear_c, blur=0.8)
        img = paint_triangle(img, (3, 45), (22, 49), (20, 37), ear_c, blur=0.8)
        if ear_inner is not None:
            img = paint_triangle(img, (7, 20), (20, 18), (19, 25), ear_inner, blur=0.7)
            img = paint_triangle(img, (7, 44), (20, 46), (19, 39), ear_inner, blur=0.7)
    elif ear_type == "small_pointed":
        img = paint_triangle(img, (10, 19), (21, 16), (20, 27), ear_c, blur=1.0)
        img = paint_triangle(img, (10, 45), (21, 48), (20, 37), ear_c, blur=1.0)
    elif ear_type == "floppy":
        img = paint_ellipse(img, 31, 16, 11, 5.5, ear_c, blur=1.2)
        img = paint_ellipse(img, 31, 48, 11, 5.5, ear_c, blur=1.2)
    elif ear_type == "small_floppy":
        img = paint_triangle(img, (19, 14), (31, 13), (22, 23), ear_c, blur=0.9)
        img = paint_triangle(img, (19, 50), (31, 51), (22, 41), ear_c, blur=0.9)
    # Head
    img = paint_ellipse(img, 30, 32, head_ry, head_rx, coat, blur=1.3)
    # Eyes
    img = paint_ellipse(img, eye_y, 32 - eye_sep, eye_r, eye_r * 1.15, eye_rgb, blur=0.5)
    img = paint_ellipse(img, eye_y, 32 + eye_sep, eye_r, eye_r * 1.15, eye_rgb, blur=0.5)
    # Pupils / eye highlight
    img = paint_ellipse(img, eye_y, 32 - eye_sep, eye_r*0.45, eye_r*0.45, (10, 10, 10), blur=0.3)
    img = paint_ellipse(img, eye_y, 32 + eye_sep, eye_r*0.45, eye_r*0.45, (10, 10, 10), blur=0.3)
    # Nose
    img = paint_ellipse(img, nose_y, 32, nose_r * 0.85, nose_r * 1.1, nose_rgb, blur=0.6)
    return img

p04 = np.zeros((16, 64, 64, 3), dtype=np.float64)

# 0: Abyssinian (ruddy ticked cat, large pointed ears, green-gold eyes, indoor)
im = draw_base_portrait("indoor", (168, 102, 56), fur_amp=16, sx=0.6, sy=0.6,
                        ear_type="tall_pointed", ear_rgb=(135, 74, 38), ear_inner=(195, 138, 115),
                        eye_rgb=(175, 195, 70), eye_r=3.0, eye_sep=6.5, eye_y=28,
                        nose_rgb=(170, 95, 85), nose_y=36, nose_r=2.0, head_ry=13, head_rx=12, seed=410)
p04[0] = im

# 1: Bengal (golden spotted cat with dark forehead M & rosettes on body, green eyes, indoor)
im = draw_base_portrait("indoor", (198, 146, 82), fur_amp=12, sx=0.8, sy=0.8,
                        ear_type="pointed", ear_rgb=(140, 95, 48), ear_inner=(215, 175, 145),
                        eye_rgb=(145, 195, 85), eye_r=3.2, eye_sep=6.5, eye_y=28,
                        nose_rgb=(175, 95, 75), nose_y=36, nose_r=2.2, head_ry=13, head_rx=13, seed=411)
# Add forehead stripes & body spots
for dx in [-4, 0, 4]:
    im = paint_ellipse(im, 20, 32 + dx, 4.0, 1.0, (25, 18, 12), blur=0.5)
r_b = np.random.default_rng(412)
for _ in range(22):
    sy = r_b.uniform(41, 61)
    sx = r_b.uniform(14, 50)
    im = paint_ellipse(im, sy, sx, 2.4, 2.8, (25, 18, 12), blur=0.5)
p04[1] = im

# 2: Maine Coon (fluffy grey-brown tabby cat, tufted ears, white ruff/chin, indoor)
im = draw_base_portrait("indoor", (132, 120, 110), fur_amp=24, sx=1.0, sy=2.0,
                        ear_type="tall_pointed", ear_rgb=(95, 86, 78), ear_inner=(210, 200, 195),
                        eye_rgb=(180, 175, 85), eye_r=3.0, eye_sep=6.8, eye_y=28,
                        nose_rgb=(145, 100, 95), nose_y=36, nose_r=2.2, head_ry=15, head_rx=15, seed=413)
# White fluffy chest ruff & tabby forehead lines
im = paint_ellipse(im, 49, 32, 11, 14, fur_texture((236, 234, 232), amp=16, sx=1.0, sy=2.2, seed=414), blur=2.0)
im = paint_ellipse(im, 39, 32, 4.5, 6.5, (230, 226, 222), blur=1.2)
for dx in [-5, 0, 5]:
    im = paint_ellipse(im, 20, 32 + dx, 4.5, 1.2, (42, 38, 35), blur=0.6)
p04[2] = im

# 3: Pomeranian (ANCHOR u7: tiny fluffy orange fox ball, small pointed ears, dark button eyes/nose, grass)
im = draw_base_portrait("grass", (222, 134, 54), fur_amp=24, sx=1.3, sy=1.3,
                        ear_type="small_pointed", ear_rgb=(205, 112, 42),
                        eye_rgb=(20, 16, 14), eye_r=2.3, eye_sep=6.0, eye_y=28,
                        nose_rgb=(18, 16, 16), nose_y=34, nose_r=2.2, head_ry=14, head_rx=15, seed=415)
# Lighter fluffy ruff
im = paint_ellipse(im, 47, 32, 11, 16, fur_texture((235, 175, 105), amp=20, sx=1.3, sy=1.3, seed=416), blur=2.5)
p04[3] = im

# 4: Shiba Inu (orange-red head + white cheeks/muzzle/chest urajiro + sharp pointed ears, grass)
im = draw_base_portrait("grass", (206, 118, 50), fur_amp=14, sx=1.0, sy=1.0,
                        ear_type="pointed", ear_rgb=(195, 105, 42), ear_inner=(238, 224, 205),
                        eye_rgb=(28, 20, 16), eye_r=2.1, eye_sep=6.8, eye_y=27,
                        nose_rgb=(20, 18, 18), nose_y=36, nose_r=2.6, head_ry=15, head_rx=14, seed=417)
# White urajiro cheeks, muzzle, chest!
im = paint_ellipse(im, 38, 32, 8.5, 12.5, fur_texture((245, 240, 232), amp=10, sx=1.0, sy=1.0, seed=418), blur=1.8)
im = paint_ellipse(im, 53, 32, 13, 14, fur_texture((245, 240, 232), amp=10, sx=1.0, sy=1.0, seed=419), blur=2.0)
# Redraw nose on top of white muzzle
im = paint_ellipse(im, 36, 32, 2.3, 2.8, (20, 18, 18), blur=0.5)
p04[4] = im

# 5: Wheaten Terrier (ANCHOR u8: shaggy pale wheat/cream, floppy darker-tip ears, shaggy bangs/beard, grass)
im = draw_base_portrait("grass", (226, 204, 162), fur_amp=26, sx=0.8, sy=2.8,
                        ear_type="floppy", ear_rgb=(188, 162, 122),
                        eye_rgb=(22, 18, 16), eye_r=2.2, eye_sep=6.5, eye_y=27,
                        nose_rgb=(24, 22, 20), nose_y=36, nose_r=3.0, head_ry=16, head_rx=14, seed=420)
p04[5] = im

# 6: Great Pyrenees (huge fluffy white head, FLOPPY ears slightly cream/tan, wide snout, black nose, grass)
im = draw_base_portrait("grass", (244, 242, 236), fur_amp=16, sx=1.5, sy=1.5,
                        ear_type="floppy", ear_rgb=(218, 205, 186),
                        eye_rgb=(26, 22, 18), eye_r=2.2, eye_sep=7.2, eye_y=27,
                        nose_rgb=(22, 20, 20), nose_y=37, nose_r=3.4, head_ry=17, head_rx=16, seed=421)
p04[6] = im

# 7: Samoyed (bright pure white fluffy head, UPRIGHT POINTED white ears, black eyes/nose/smile, snow/cool bg)
im = draw_base_portrait("snow", (248, 248, 250), fur_amp=14, sx=1.8, sy=1.8,
                        ear_type="pointed", ear_rgb=(246, 246, 248), ear_inner=(238, 222, 218),
                        eye_rgb=(18, 18, 20), eye_r=2.3, eye_sep=7.0, eye_y=27,
                        nose_rgb=(18, 18, 20), nose_y=35, nose_r=3.0, head_ry=16, head_rx=16, seed=422)
# Sammy smile curve
for dx in range(-6, 7):
    dy = 40.5 - 0.06 * dx * dx
    im = paint_ellipse(im, dy, 32 + dx, 1.0, 1.0, (25, 22, 22), blur=0.4)
p04[7] = im

# 8: Pug (round fawn head, HUGE BLACK MUZZLE/MASK, huge dark round eyes, small dark floppy ears, indoor)
im = draw_base_portrait("indoor", (204, 182, 146), fur_amp=10, sx=1.2, sy=1.2,
                        ear_type="small_floppy", ear_rgb=(24, 22, 20),
                        eye_rgb=(16, 14, 14), eye_r=3.6, eye_sep=8.8, eye_y=28,
                        nose_rgb=(15, 15, 15), nose_y=34, nose_r=3.2, head_ry=15, head_rx=16, seed=423)
# Big black muzzle mask!
im = paint_ellipse(im, 35, 32, 7.5, 9.5, (24, 22, 22), blur=1.5)
p04[8] = im

# 9: Miniature Pinscher (black & tan: sleek narrow black head, tall pointed ears, rust muzzle/eyebrows/chest, indoor)
im = draw_base_portrait("indoor", (22, 20, 20), fur_amp=8, sx=1.5, sy=1.5,
                        ear_type="tall_pointed", ear_rgb=(22, 20, 20), ear_inner=(155, 90, 50),
                        eye_rgb=(32, 24, 18), eye_r=2.3, eye_sep=6.0, eye_y=27,
                        nose_rgb=(15, 15, 15), nose_y=37, nose_r=2.2, head_ry=14, head_rx=11, seed=424)
# Tan eyebrows, muzzle, chest!
im = paint_ellipse(im, 23, 27, 2.0, 2.4, (175, 102, 48), blur=0.7)
im = paint_ellipse(im, 23, 37, 2.0, 2.4, (175, 102, 48), blur=0.7)
im = paint_ellipse(im, 38, 32, 6.0, 6.5, (170, 96, 44), blur=1.2)
im = paint_ellipse(im, 53, 32, 10.0, 9.5, (168, 94, 42), blur=1.5)
im = paint_ellipse(im, 37, 32, 2.0, 2.4, (15, 15, 15), blur=0.4)
p04[9] = im

# 10: Miniature Pinscher (solid stag red/rust, sleek narrow head, tall pointed ears, indoor)
im = draw_base_portrait("indoor", (148, 68, 34), fur_amp=8, sx=1.5, sy=1.5,
                        ear_type="tall_pointed", ear_rgb=(135, 58, 28), ear_inner=(175, 105, 78),
                        eye_rgb=(22, 18, 16), eye_r=2.3, eye_sep=6.0, eye_y=27,
                        nose_rgb=(18, 16, 16), nose_y=37, nose_r=2.2, head_ry=14, head_rx=11, seed=425)
p04[10] = im

# 11: Newfoundland (massive broad solid black head, floppy black ears, heavy shaggy black coat, grass)
im = draw_base_portrait("grass", (22, 22, 25), fur_amp=16, sx=1.5, sy=2.0,
                        ear_type="floppy", ear_rgb=(18, 18, 20),
                        eye_rgb=(50, 38, 28), eye_r=2.2, eye_sep=7.5, eye_y=28,
                        nose_rgb=(35, 35, 38), nose_y=37, nose_r=3.6, head_ry=18, head_rx=18, seed=426)
p04[11] = im

# 12: Scottish Terrier (ANCHOR u11: solid black, sharp upright pointed ears, rectangular bearded snout, grass)
im = draw_base_portrait("grass", (26, 26, 28), fur_amp=22, sx=0.7, sy=2.5,
                        ear_type="tall_pointed", ear_rgb=(22, 22, 24),
                        eye_rgb=(55, 42, 32), eye_r=2.0, eye_sep=5.8, eye_y=26,
                        nose_rgb=(45, 45, 48), nose_y=39, nose_r=2.6, head_ry=16, head_rx=11, seed=427)
# Rectangular shaggy beard
im = paint_ellipse(im, 41, 32, 9.0, 8.5, fur_texture((28, 28, 30), amp=24, sx=0.6, sy=3.0, seed=428), blur=1.2)
p04[12] = im

# 13: Controlled Contrast — Pure white dog + POINTED ears on grass (Samoyed vs GP test)
p04[13] = draw_base_portrait("grass", (246, 246, 248), fur_amp=16, sx=1.6, sy=1.6,
                             ear_type="pointed", ear_rgb=(246, 246, 248),
                             eye_rgb=(20, 20, 20), eye_r=2.3, eye_sep=7.0, eye_y=27,
                             nose_rgb=(20, 20, 20), nose_y=36, nose_r=3.0, head_ry=16, head_rx=16, seed=430)

# 14: Controlled Contrast — EXACT SAME pure white dog + FLOPPY ears on grass
p04[14] = draw_base_portrait("grass", (246, 246, 248), fur_amp=16, sx=1.6, sy=1.6,
                             ear_type="floppy", ear_rgb=(246, 246, 248),
                             eye_rgb=(20, 20, 20), eye_r=2.3, eye_sep=7.0, eye_y=27,
                             nose_rgb=(20, 20, 20), nose_y=36, nose_r=3.0, head_ry=16, head_rx=16, seed=430)

# 15: Controlled Contrast — Solid black dog + POINTED ears on grass (exact same as #11 except pointed ears)
p04[15] = draw_base_portrait("grass", (22, 22, 25), fur_amp=16, sx=1.5, sy=2.0,
                             ear_type="pointed", ear_rgb=(18, 18, 20),
                             eye_rgb=(50, 38, 28), eye_r=2.2, eye_sep=7.5, eye_y=28,
                             nose_rgb=(35, 35, 38), nose_y=37, nose_r=3.6, head_ry=18, head_rx=18, seed=426)

np.save("/work/p04_portraits.npy", to_std(p04))

for name in ["p01_colors.npy", "p02_coat_bg.npy", "p03_textures.npy", "p04_portraits.npy"]:
    a = np.load(f"/work/{name}")
    print(f"{name}: shape={a.shape}, dtype={a.dtype}, min={a.min():.3f}, max={a.max():.3f}")
