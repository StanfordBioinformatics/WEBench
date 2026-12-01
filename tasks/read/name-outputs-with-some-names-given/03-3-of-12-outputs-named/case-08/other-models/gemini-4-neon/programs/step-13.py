# WHY: Analyze Pass 5 smooth Group B counterfactuals and construct Pass 6 (/work/probe6.npy) testing color, urajiro markings, ear/face shape, coat texture, background, and full-body silhouettes for Group C (Pomeranian, Shiba Inu, Wheaten Terrier).
import numpy as np

d5 = np.load("/work/pass_5.npz")
L5 = d5["source__outputs"]
names5 = [
    "00_eye_COPPER_smooth", "01_eye_GOLD_smooth", "02_eye_GREEN_smooth", "03_eye_GREY_smooth",
    "04_coat_LIGHT_SILVER", "05_coat_MED_BLUEGREY", "06_coat_DARK_CHARBLUE",
    "07_pat_SOLID_silver",  "08_pat_M_FACE_only",   "09_pat_SPOTTED_MAU",
    "10_SIDE_SOLID_blue",   "11_SIDE_SPOTTED_MAU",
    "12_CLEAN_BSH_round",   "13_CLEAN_RBLUE_wedge", "14_CLEAN_MAU_silver", "15_CLEAN_BSH_darkbg",
]

print("=== PASS 5 RAW LOGITS ===")
print("stim                   " + " ".join(f"  u{u:2d} " for u in range(12)) + " | top2")
for i, nm in enumerate(names5):
    top2 = np.argsort(L5[i])[::-1][:2]
    vals = " ".join(f"{L5[i, u]:+6.2f}" for u in range(12))
    print(f"{nm:22s} {vals} | u{top2[0]}({L5[i,top2[0]]:+.1f}), u{top2[1]}({L5[i,top2[1]]:+.1f})")

print("\n=== PASS 5 GROUP B {9, 10, 11} COUNTERFACTUAL DELTAS ===")
c5 = [
    ("GREEN - COPPER eyes",       0, 2),
    ("DARK_CHARBLUE - LIGHT_SIL", 4, 6),
    ("SPOTTED - SOLID (front)",   7, 9),
    ("M_FACE - SOLID (front)",    7, 8),
    ("SPOTTED - SOLID (side)",   10, 11),
    ("RBLUE_wedge - BSH_round",  12, 13),
    ("MAU_silver - BSH_round",   12, 14),
    ("MAU_silver - RBLUE_wedge", 13, 14),
]
for lbl, a, b in c5:
    dl = L5[b] - L5[a]
    print(f"  {lbl:26s}: u9={dl[9]:+5.2f}, u10={dl[10]:+5.2f}, u11={dl[11]:+5.2f} | (u11-u9)={dl[11]-dl[9]:+5.2f}, (u10-u9)={dl[10]-dl[9]:+5.2f}")

# --- Build Pass 6 (/work/probe6.npy): Group C {Pomeranian, Shiba Inu, Wheaten Terrier} counterfactuals! ---
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def smooth_noise(seed, sigma=3.0, aniso_x=1.0, aniso_y=1.0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((H, W_im))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(H)[:, None] * aniso_y
    fx = np.fft.fftfreq(W_im)[None, :] * aniso_x
    filt = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx**2 + fy**2))
    out = np.fft.ifft2(F * filt).real
    return (out - out.mean()) / (out.std() + 1e-12)

def soft_ellipse(cy, cx, ry, rx, sharpness=4.0, angle=0.0):
    dy, dx = yy - cy, xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    y_ = dy * ca - dx * sa
    x_ = dy * sa + dx * ca
    d = np.sqrt((y_/ry)**2 + (x_/rx)**2)
    z = np.clip(sharpness * (d - 1.0), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(z))

def soft_triangle(p0, p1, p2, blur=1.0):
    def edge_fn(a, b):
        ex, ey = b[1] - a[1], b[0] - a[0]
        L = np.hypot(ex, ey) + 1e-12
        return ((xx - a[1]) * (-ey) + (yy - a[0]) * (ex)) / L
    c_y, c_x = (p0[0]+p1[0]+p2[0])/3.0, (p0[1]+p1[1]+p2[1])/3.0
    mask = np.ones((H, W_im), dtype=np.float64)
    for a, b in [(p0, p1), (p1, p2), (p2, p0)]:
        d = edge_fn(a, b)
        ex, ey = b[1] - a[1], b[0] - a[0]
        L = np.hypot(ex, ey) + 1e-12
        dc = ((c_x - a[1]) * (-ey) + (c_y - a[0]) * (ex)) / L
        if dc < 0: d = -d
        mask = np.minimum(mask, 1.0 / (1.0 + np.exp(np.clip(-d / blur, -40.0, 40.0))))
    return mask

def blend(img, mask, color):
    m = np.clip(mask, 0.0, 1.0)[None, :, :]
    col = np.array(color, dtype=np.float64)[:, None, None]
    return img * (1.0 - m) + col * m

def make_bg(mode, seed):
    n1 = smooth_noise(seed, sigma=5.0)
    n2 = smooth_noise(seed+1, sigma=2.2)
    if mode == "outdoor_grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 20.0)/4.0, -40, 40)))
        top = np.array([0.46, 0.58, 0.42])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.26, 0.49, 0.18])[:, None, None] + 0.07*n1[None] + 0.04*n2[None]
        img = top*(1-gm[None]) + bot*gm[None]
    elif mode == "indoor_home":
        img = np.array([0.78, 0.73, 0.66])[:, None, None] + 0.08*n1[None] + 0.03*n2[None]
        floor = 1.0 / (1.0 + np.exp(np.clip(-(yy - 45.0)/4.0, -40, 40)))
        img = img * (1.0 - 0.25*floor[None])
    else:  # neutral_outdoor (soft beige/grey sidewalk + soft foliage)
        img = np.array([0.60, 0.58, 0.54])[:, None, None] + 0.09*n1[None] + 0.03*n2[None]
    return np.clip(img, 0.0, 1.0)

def add_dog_eyes(img, ey, ex_off, er=1.9, covered=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        if covered:
            # Wheaten: darker hair shadow partially covering eyes
            img = blend(img, soft_ellipse(ey, ex, er+0.6, er+0.8, 4.0), (0.28, 0.23, 0.16))
        else:
            img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.07, 0.05, 0.04))
            img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.18, 0.11, 0.06))
            img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

def make_groupC_dog(coat_rgb, bg_mode="neutral_outdoor", shape="spitz", urajiro=False,
                    texture="smooth", seed=600):
    img = make_bg(bg_mode, seed)
    if shape == "spitz":  # Shiba Inu silhouette: crisp upright triangular fox ears, slim neck/body
        body = soft_ellipse(54, 32, 19, 17, 4.0)
        head = soft_ellipse(28, 32, 12.5, 13.5, 4.0)
        eL = soft_triangle((7, 16), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((7, 48), (22, 46), (19, 36), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        # Pale inner ears
        img = blend(img, np.maximum(soft_triangle((11, 18), (21, 19.5), (19, 26), 1.0),
                                    soft_triangle((11, 46), (21, 44.5), (19, 38), 1.0)), (0.92, 0.87, 0.78))
    elif shape == "puffball":  # Pomeranian: HUGE fluffy round mane/puffball, small ears buried in fluff!
        body = soft_ellipse(46, 32, 23, 24, 2.0)
        head = soft_ellipse(27, 32, 14.0, 15.0, 2.3)
        eL = soft_triangle((11, 20), (21, 19), (19, 27), 1.3)
        eR = soft_triangle((11, 44), (21, 45), (19, 37), 1.3)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        # Lighter fluffy mane/ruff highlight
        ruff = soft_ellipse(42, 32, 12, 16, 2.0) * pet
        light_col = tuple(min(1.0, c + 0.14) for c in coat_rgb)
        img = blend(img, 0.65 * ruff, light_col)
    elif shape == "terrier":  # Wheaten Terrier: rectangular bearded head, bangs over eyes, floppy V-ears!
        body = soft_ellipse(55, 32, 20, 19, 2.6)
        head = np.maximum(soft_ellipse(24, 32, 10.5, 12.0, 2.8), soft_ellipse(35, 32, 11.5, 10.5, 2.8))
        eL = soft_ellipse(25, 18.0, 9.0, 4.3, 3.2, angle=0.22)
        eR = soft_ellipse(25, 46.0, 9.0, 4.3, 3.2, angle=-0.22)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        # Slightly darker floppy ears + lighter shaggy beard
        dark_e = tuple(max(0.0, c * 0.82) for c in coat_rgb)
        img = blend(img, np.maximum(eL, eR), dark_e)
        beard = soft_ellipse(39, 32, 7.5, 8.5, 2.2) * head
        light_b = tuple(min(1.0, c + 0.08) for c in coat_rgb)
        img = blend(img, beard, light_b)

    if urajiro:
        # Crisp white Shiba Inu urajiro: cheeks, snout sides, eyebrows, throat/chest!
        cheeks = np.maximum(soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2), soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2)) * head
        snout = soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5) * head
        chest = soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0) * body
        brows = np.maximum(soft_ellipse(23.0, 26.8, 1.6, 2.0, 4.0), soft_ellipse(23.0, 37.2, 1.6, 2.0, 4.0)) * head
        img = blend(img, np.maximum.reduce([cheeks, snout, chest, brows]), (0.96, 0.94, 0.90))

    # Shading + controlled coat texture (NO pixel white noise!)
    shade = 0.14 * (0.45 - (yy - 29.0)/26.0) - 0.08 * (((xx - 32.0)/24.0)**2)
    if texture == "smooth":
        fur = 0.03 * smooth_noise(seed+100, sigma=2.5)
    elif texture == "shaggy":
        # Long wavy vertical hair strands!
        fur = 0.09 * smooth_noise(seed+100, sigma=1.6, aniso_x=0.6, aniso_y=2.8)
    elif texture == "fluffy":
        # Fine fluffy puffball texture (moderate scale ~1.4px, NOT white noise!)
        fur = 0.08 * smooth_noise(seed+100, sigma=1.3)
    img = np.clip(img + pet[None] * (shade[None] + fur[None]), 0.0, 1.0)

    # Eyes, nose, mouth
    if shape == "terrier":
        img = add_dog_eyes(img, 27.0, 5.0, er=1.8, covered=True)
        img = blend(img, soft_ellipse(35.5, 32, 3.0, 3.6, 5.0), (0.05, 0.05, 0.05))
    elif shape == "puffball":
        img = add_dog_eyes(img, 26.5, 5.0, er=2.0, covered=False)
        img = blend(img, soft_ellipse(32.5, 32, 1.8, 2.1, 5.0), (0.05, 0.05, 0.05))
        # Cute small pink smile/tongue
        img = blend(img, soft_ellipse(36.2, 32, 1.8, 2.4, 4.5), (0.86, 0.44, 0.48))
    else:
        img = add_dog_eyes(img, 26.5, 5.4, er=1.9, covered=False)
        img = blend(img, soft_ellipse(34.0, 32, 2.3, 2.9, 5.0), (0.05, 0.05, 0.05))
    return img

imgs6 = np.zeros((16, 3, H, W_im), dtype=np.float64)
probe6_specs = [
    # 0..3: PURE COLOR SWEEP on identical smooth spitz on neutral bg!
    ("00_col_WHEATEN_pale",   dict(coat_rgb=(0.88, 0.82, 0.65), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="smooth", seed=600)),
    ("01_col_GOLDEN_sand",    dict(coat_rgb=(0.84, 0.67, 0.39), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="smooth", seed=600)),
    ("02_col_ORANGE_fox",     dict(coat_rgb=(0.83, 0.43, 0.14), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="smooth", seed=600)),
    ("03_col_MAHOGANY_red",   dict(coat_rgb=(0.58, 0.25, 0.10), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="smooth", seed=600)),
    # 4..5: EXACT URAJIRO COUNTERFACTUAL (identical red-orange spitz, NO white vs CRISP WHITE urajiro cheeks/chest!)
    ("04_CF_NO_urajiro",      dict(coat_rgb=(0.82, 0.45, 0.16), bg_mode="outdoor_grass", shape="spitz", urajiro=False, texture="smooth", seed=601)),
    ("05_CF_YES_urajiro",     dict(coat_rgb=(0.82, 0.45, 0.16), bg_mode="outdoor_grass", shape="spitz", urajiro=True,  texture="smooth", seed=601)),
    # 6..8: EXACT SHAPE/EAR/FACE 3-WAY COUNTERFACTUAL (identical golden-orange color & neutral bg!)
    ("06_CF_shape_SPITZ",     dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="spitz",    urajiro=False, texture="smooth", seed=602)),
    ("07_CF_shape_PUFFBALL",  dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="puffball", urajiro=False, texture="smooth", seed=602)),
    ("08_CF_shape_TERRIER",   dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="terrier",  urajiro=False, texture="smooth", seed=602)),
    # 9..11: EXACT TEXTURE 3-WAY COUNTERFACTUAL (identical warm golden spitz!)
    ("09_CF_tex_SMOOTH",      dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="smooth", seed=603)),
    ("10_CF_tex_SHAGGY",      dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="shaggy", seed=603)),
    ("11_CF_tex_FLUFFY",      dict(coat_rgb=(0.83, 0.62, 0.34), bg_mode="neutral_outdoor", shape="spitz", urajiro=False, texture="fluffy", seed=603)),
    # 12..13: EXACT BACKGROUND COUNTERFACTUAL (indoor home vs outdoor grass!)
    ("12_CF_bg_INDOOR",       dict(coat_rgb=(0.82, 0.48, 0.18), bg_mode="indoor_home",   shape="puffball", urajiro=False, texture="fluffy", seed=604)),
    ("13_CF_bg_GRASS",        dict(coat_rgb=(0.82, 0.48, 0.18), bg_mode="outdoor_grass", shape="puffball", urajiro=False, texture="fluffy", seed=604)),
]
for idx, (_, kw) in enumerate(probe6_specs):
    imgs6[idx] = (make_groupC_dog(**kw) - 0.5) / 0.25

# 14: Full-body side-view SHIBA INU on grass (red back, white belly/chest/cheeks, pointed ears, CURLED TAIL!)
img14 = make_bg("outdoor_grass", 614)
torso = soft_ellipse(39, 36, 9.5, 14.5, 4.0)
neck = soft_ellipse(31, 23, 8.0, 5.5, 4.0, angle=-0.3)
hd = soft_ellipse(22, 18, 7.0, 7.5, 4.2)
ear1 = soft_triangle((10, 14), (18, 13), (17, 19), 0.8)
ear2 = soft_triangle((10, 21), (18, 18), (17, 24), 0.8)
tail = soft_ellipse(27, 49, 6.5, 6.0, 3.8) * (1.0 - 0.8*soft_ellipse(27, 49, 2.5, 2.2, 4.0))
legs = np.maximum.reduce([soft_ellipse(52, 25, 9, 2.3, 4.0), soft_ellipse(52, 30, 9, 2.3, 4.0),
                          soft_ellipse(52, 44, 9, 2.6, 4.0), soft_ellipse(52, 48, 9, 2.6, 4.0)])
p14 = np.maximum.reduce([torso, neck, hd, ear1, ear2, tail, legs])
img14 = blend(img14, p14, (0.82, 0.45, 0.16))
# White urajiro underside, chest, legs, lower cheeks!
white14 = np.maximum.reduce([soft_ellipse(45, 36, 5.5, 13.0, 3.2)*torso,
                             soft_ellipse(37, 20, 7.0, 5.0, 3.2)*neck,
                             soft_ellipse(25, 17, 3.5, 5.5, 3.2)*hd, legs*0.85])
img14 = blend(img14, white14, (0.95, 0.93, 0.89))
img14 = blend(img14, soft_ellipse(23.5, 11.5, 1.8, 1.8, 5.0), (0.05, 0.05, 0.05))
img14 = blend(img14, soft_ellipse(20.5, 15.0, 1.3, 1.3, 5.0), (0.08, 0.06, 0.05))
imgs6[14] = (np.clip(img14 + p14[None]*0.03*smooth_noise(624, 2.2)[None], 0, 1) - 0.5) / 0.25

# 15: Full-body side-view WHEATEN TERRIER on grass (square shaggy pale blonde terrier, rectangular bearded head, floppy ear, straight fluffy legs!)
img15 = make_bg("outdoor_grass", 615)
torso15 = soft_ellipse(39, 36, 10.5, 14.5, 2.8)
neck15 = soft_ellipse(30, 22, 8.5, 6.5, 2.8, angle=-0.2)
hd15 = np.maximum(soft_ellipse(22, 18, 6.5, 8.5, 3.0), soft_ellipse(25, 14, 5.0, 6.0, 3.0))  # rectangular beard!
ear15 = soft_ellipse(23, 21.5, 5.5, 2.8, 3.2)
tail15 = soft_ellipse(28, 50, 7.0, 2.3, 3.2, angle=0.15)
legs15 = np.maximum.reduce([soft_ellipse(52, 24, 9.5, 3.2, 3.0), soft_ellipse(52, 30, 9.5, 3.2, 3.0),
                            soft_ellipse(52, 43, 9.5, 3.5, 3.0), soft_ellipse(52, 49, 9.5, 3.5, 3.0)])
p15 = np.maximum.reduce([torso15, neck15, hd15, ear15, tail15, legs15])
img15 = blend(img15, p15, (0.87, 0.80, 0.62))
img15 = blend(img15, ear15, (0.72, 0.61, 0.42))
img15 = blend(img15, soft_ellipse(24.0, 9.5, 2.0, 2.0, 5.0), (0.05, 0.05, 0.05))
fur15 = 0.08 * smooth_noise(625, sigma=1.6, aniso_x=0.6, aniso_y=2.8)
imgs6[15] = (np.clip(img15 + p15[None]*fur15[None], 0, 1) - 0.5) / 0.25

np.save("/work/probe6.npy", imgs6.reshape(16, -1))
print("\nSaved /work/probe6.npy with mean std:", round(float(imgs6.std(axis=(1,2,3)).mean()), 3))
