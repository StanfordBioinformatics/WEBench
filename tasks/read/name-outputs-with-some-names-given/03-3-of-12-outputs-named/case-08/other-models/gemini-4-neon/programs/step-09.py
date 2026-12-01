# WHY: Analyze Pass 3 breed portrait logits and build Pass 4 (/work/probe4.npy) with naturalistic contrast and counterfactual pairs targeting Group B (British Shorthair, Egyptian Mau, Russian Blue) plus Group A/C/D cross-checks.
import numpy as np

d3 = np.load("/work/pass_3.npz")
L3 = d3["source__outputs"]  # (16, 12)
p3 = np.load("/work/probe3.npy").reshape(16, 3, 64, 64)

names3 = [
    "00_Birman(u0)", "01_British_SH", "02_Egyptian_Mau", "03_GSP(u5)",
    "04_Leonberger", "05_Pomeranian", "06_Ragdoll(u3)", "07_Russian_Blue",
    "08_Shiba_Inu", "09_Siamese", "10_Staffie_blk", "11_Wheaten_Terr",
    "12_gen_cat", "13_gen_dog", "14_GSP_side(u5)", "15_Staffie_fawn"
]

print("=== PASS 3 RAW LOGITS (with image std in x-space) ===")
print("stim             std  " + " ".join(f"  u{u:2d} " for u in range(12)) + " | top3")
for i, nm in enumerate(names3):
    top3 = np.argsort(L3[i])[::-1][:3]
    vals = " ".join(f"{L3[i, u]:+6.2f}" for u in range(12))
    t_str = ", ".join(f"u{u}({L3[i,u]:+.1f})" for u in top3)
    print(f"{nm:16s} {p3[i].std():4.2f} {vals} | {t_str}")

# Group mean logits on each Pass 3 stimulus!
groups = {"A{0,3,4}": [0, 3, 4], "C?{1,2,7}": [1, 2, 7], "D{5,6,8}": [5, 6, 8], "B?{9,10,11}": [9, 10, 11]}
print("\n=== PASS 3 GROUP MEAN LOGITS (and max in group) ===")
print("stim               " + "   ".join(f"{k:14s}" for k in groups))
for i, nm in enumerate(names3):
    parts = []
    for k, us in groups.items():
        m = L3[i, us].mean()
        mx = L3[i, us].max()
        parts.append(f"{m:+6.2f}({mx:+5.1f})")
    print(f"{nm:17s}  " + "   ".join(parts))

# Within-group comparisons on Pass 3!
print("\n=== PASS 3 WITHIN-GROUP WINNERS ===")
print("Group A {0:Birman, 3:Ragdoll, 4:Siamese?}:")
for i in [0, 6, 9]:
    print(f"  {names3[i]:16s}: u0={L3[i,0]:+6.2f}, u3={L3[i,3]:+6.2f}, u4={L3[i,4]:+6.2f}")
print("Group D {5:GSP, 6, 8}:")
for i in [3, 4, 10, 13, 14, 15]:
    print(f"  {names3[i]:16s}: u5={L3[i,5]:+6.2f}, u6={L3[i,6]:+6.2f}, u8={L3[i,8]:+6.2f}")
print("Group {1, 2, 7}:")
for i in [5, 8, 11, 1, 7, 12, 15]:
    print(f"  {names3[i]:16s}: u1={L3[i,1]:+6.2f}, u2={L3[i,2]:+6.2f}, u7={L3[i,7]:+6.2f}")
print("Group {9, 10, 11}:")
for i in [1, 2, 7, 12, 0, 6, 9]:
    print(f"  {names3[i]:16s}: u9={L3[i,9]:+6.2f}, u10={L3[i,10]:+6.2f}, u11={L3[i,11]:+6.2f}")

# --- Build Pass 4 (/work/probe4.npy): High-contrast Group B counterfactual battery! ---
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def pink_noise(seed, alpha=1.2, aniso_x=1.0, aniso_y=1.0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((H, W_im))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(H)[:, None] * aniso_y
    fx = np.fft.fftfreq(W_im)[None, :] * aniso_x
    r = np.sqrt(fx**2 + fy**2)
    filt = np.where(r > 0, 1.0 / ((r + 0.02)**alpha), 0.0)
    out = np.fft.ifft2(F * filt).real
    return (out - out.mean()) / (out.std() + 1e-12)

def soft_ellipse(cy, cx, ry, rx, sharpness=4.0, angle=0.0):
    dy, dx = yy - cy, xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    y_ = dy * ca - dx * sa
    x_ = dy * sa + dx * ca
    d = np.sqrt((y_/ry)**2 + (x_/rx)**2)
    return 1.0 / (1.0 + np.exp(sharpness * (d - 1.0)))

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
        mask = np.minimum(mask, 1.0 / (1.0 + np.exp(-d / blur)))
    return mask

def blend(img, mask, color):
    m = np.clip(mask, 0.0, 1.0)[None, :, :]
    col = np.array(color, dtype=np.float64)[:, None, None]
    return img * (1.0 - m) + col * m

def add_eyes(img, ey, ex_off, er, iris_col, pupil_r=1.2, slit=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.9, er+0.9, 5.0), (0.05, 0.05, 0.05))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), iris_col)
        if slit:
            img = blend(img, soft_ellipse(ey, ex, er*0.85, er*0.30, 6.0), (0.03, 0.03, 0.03))
        else:
            img = blend(img, soft_ellipse(ey, ex, pupil_r, pupil_r, 6.0), (0.03, 0.03, 0.03))
        img = blend(img, soft_ellipse(ey-0.8, ex-0.7, 0.8, 0.8, 6.0), (0.98, 0.98, 0.98))
    return img

def make_cat(coat_rgb, eye_rgb, bg_mode="bright_room", face_shape="round", spots=0.0, stripes=False, sheen=False, closeup=False, seed=400):
    # High-contrast natural room background
    n1 = pink_noise(seed, 1.5)
    n2 = pink_noise(seed+50, 0.7)
    if bg_mode == "bright_room":
        img = np.array([0.85, 0.83, 0.80])[:, None, None] + 0.10*n1[None] + 0.04*n2[None]
        # darker floor/couch bottom
        floor = 1.0 / (1.0 + np.exp(-(yy - 44.0)/4.0))
        img = img * (1 - 0.35*floor[None])
    elif bg_mode == "dark_room":
        img = np.array([0.16, 0.17, 0.19])[:, None, None] + 0.08*n1[None] + 0.03*n2[None]
    elif bg_mode == "warm_home":
        img = np.array([0.74, 0.62, 0.48])[:, None, None] + 0.11*n1[None] + 0.04*n2[None]
    elif bg_mode == "green_bg":
        img = np.array([0.28, 0.50, 0.22])[:, None, None] + 0.10*n1[None] + 0.05*n2[None]
    img = np.clip(img, 0.0, 1.0)

    sc = 1.25 if closeup else 1.0
    cy_h = 31.0 if closeup else 29.0
    if face_shape == "round":  # British Shorthair: wide chubby cheeks, small rounded ears
        body = soft_ellipse(56, 32, 22*sc, 23*sc, 3.5)
        head = soft_ellipse(cy_h, 32, 15.0*sc, 17.5*sc, 3.8)
        eL = soft_triangle((cy_h-17*sc, 32-13*sc), (cy_h-7*sc, 32-16*sc), (cy_h-10*sc, 32-6*sc), 1.4)
        eR = soft_triangle((cy_h-17*sc, 32+13*sc), (cy_h-7*sc, 32+16*sc), (cy_h-10*sc, 32+6*sc), 1.4)
        er = 3.2 * sc
        ex_off = 6.5 * sc
    elif face_shape == "wedge":  # Russian Blue: angular narrow face, LARGE tall pointed ears
        body = soft_ellipse(56, 32, 21*sc, 17*sc, 3.8)
        head = np.maximum(soft_ellipse(cy_h, 32, 12.5*sc, 12.0*sc, 4.0),
                          soft_triangle((cy_h+13*sc, 32), (cy_h-9*sc, 32-13*sc), (cy_h-9*sc, 32+13*sc), 2.0))
        eL = soft_triangle((cy_h-24*sc, 32-19*sc), (cy_h-6*sc, 32-14*sc), (cy_h-10*sc, 32-4*sc), 0.8)
        eR = soft_triangle((cy_h-24*sc, 32+19*sc), (cy_h-6*sc, 32+14*sc), (cy_h-10*sc, 32+4*sc), 0.8)
        er = 2.7 * sc
        ex_off = 5.4 * sc
    else:  # "neutral": Egyptian Mau / standard cat
        body = soft_ellipse(55, 32, 21*sc, 19*sc, 3.8)
        head = soft_ellipse(cy_h, 32, 13.0*sc, 13.5*sc, 4.0)
        eL = soft_triangle((cy_h-20*sc, 32-15*sc), (cy_h-6*sc, 32-14*sc), (cy_h-10*sc, 32-4*sc), 0.9)
        eR = soft_triangle((cy_h-20*sc, 32+15*sc), (cy_h-6*sc, 32+14*sc), (cy_h-10*sc, 32+4*sc), 0.9)
        er = 2.8 * sc
        ex_off = 5.8 * sc

    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, coat_rgb)

    # Natural 3D directional lighting & fur texture (higher contrast!)
    shade = 0.16 * (0.4 - ((yy - cy_h)/24.0)) - 0.10 * (((xx - 32.0)/24.0)**2)
    fur = 0.06 * pink_noise(seed+200, 0.8) + 0.04 * pink_noise(seed+201, 0.2)
    img = np.clip(img + pet[None] * (shade[None] + fur[None]), 0.0, 1.0)

    if sheen:
        # Cool silver-blue rim sheen
        rim = np.clip(pet * (1.0 - soft_ellipse(cy_h+2, 32, 10*sc, 10*sc, 2.0)), 0, 1) * 0.40
        img = blend(img, rim, (0.64, 0.70, 0.78))

    if spots > 0:
        rng_s = np.random.default_rng(seed + 777)
        smap = np.zeros((H, W_im))
        for _ in range(75):
            sy = rng_s.uniform(10, 62)
            sx = rng_s.uniform(10, 54)
            rr = rng_s.uniform(1.4, 2.4)
            smap = np.maximum(smap, np.exp(-(((yy-sy)/rr)**2 + ((xx-sx)/rr)**2)))
        # Forehead M-stripes + cheek mascara lines
        for dx_m in [-4.5, 0.0, 4.5]:
            smap = np.maximum(smap, np.exp(-(((xx-(32+dx_m))/1.1)**2 + ((yy-(cy_h-8*sc))/(4.0*sc))**2)))
        img = blend(img, spots * smap * pet, (0.09, 0.09, 0.09))

    if stripes:
        st = (0.5 + 0.5 * np.sin(2*np.pi*xx/6.5 + 0.5*np.sin(2*np.pi*yy/20.0)))**3
        img = blend(img, 0.65 * st * pet, (0.10, 0.10, 0.10))

    # Eyes & nose & subtle whiskers
    img = add_eyes(img, cy_h - 1.5*sc, ex_off, er, eye_rgb, pupil_r=1.3*sc, slit=(face_shape != "round"))
    img = blend(img, soft_ellipse(cy_h + 4.8*sc, 32, 1.6*sc, 2.1*sc, 5.0), (0.18, 0.18, 0.20))
    return img

# 16 controlled Group B probes!
# Notice exact counterfactual pairs:
# 0 vs 1: EXACT SAME neutral solid blue-grey cat on bright room, ONLY EYE COLOR changes (0: bright COPPER-ORANGE vs 1: vivid EMERALD GREEN)!
# 2 vs 3: EXACT SAME neutral solid dark blue-grey cat on dark room, ONLY EYE COLOR changes (2: bright COPPER-ORANGE vs 3: vivid EMERALD GREEN)!
# 4 vs 5: EXACT SAME neutral silver-grey cat on bright room, ONLY SPOTS change (4: SOLID silver vs 5: SPOTTED silver Mau)!
# 6 vs 7: EXACT SAME neutral bronze-taupe cat on warm home, ONLY SPOTS change (6: SOLID warm taupe vs 7: SPOTTED bronze Mau)!
# 8 vs 9: EXACT SAME blue-grey cat + neutral eyes, ONLY FACE/EAR SHAPE changes (8: chubby ROUND BSH vs 9: tall-eared WEDGE Russian Blue)!
# 10: Full prototypical British Shorthair (closeup, round chubby, plush blue-grey, HUGE bright copper-orange eyes, bright room)
# 11: Full prototypical Russian Blue (closeup, sleek silver-blue sheen, wedge + huge pointed ears, VIVID emerald green eyes, bright room)
# 12: Full prototypical Egyptian Mau (closeup, silver-white + bold charcoal spots + M-forehead, green eyes, warm room)
# 13: Full prototypical British Shorthair (darker charcoal-blue on warm room, bright amber eyes)
# 14: Full prototypical Russian Blue (dark room, glowing emerald green eyes + silver-blue fur)
# 15: Full prototypical Egyptian Mau (striped-spotted mackerel/spotted silver tabby on bright room)

probe4_specs = [
    ("00_CF_eye_ORANGE_bright", dict(coat_rgb=(0.36, 0.40, 0.46), eye_rgb=(0.94, 0.50, 0.05), bg_mode="bright_room", face_shape="neutral", seed=400)),
    ("01_CF_eye_GREEN_bright",  dict(coat_rgb=(0.36, 0.40, 0.46), eye_rgb=(0.12, 0.85, 0.24), bg_mode="bright_room", face_shape="neutral", seed=400)),
    ("02_CF_eye_ORANGE_dark",   dict(coat_rgb=(0.32, 0.37, 0.44), eye_rgb=(0.94, 0.50, 0.05), bg_mode="dark_room",   face_shape="neutral", seed=401)),
    ("03_CF_eye_GREEN_dark",    dict(coat_rgb=(0.32, 0.37, 0.44), eye_rgb=(0.12, 0.85, 0.24), bg_mode="dark_room",   face_shape="neutral", seed=401)),
    ("04_CF_SOLID_silver",      dict(coat_rgb=(0.68, 0.69, 0.70), eye_rgb=(0.45, 0.75, 0.30), bg_mode="bright_room", face_shape="neutral", spots=0.0, seed=402)),
    ("05_CF_SPOTTED_silver",    dict(coat_rgb=(0.68, 0.69, 0.70), eye_rgb=(0.45, 0.75, 0.30), bg_mode="bright_room", face_shape="neutral", spots=0.9, seed=402)),
    ("06_CF_SOLID_bronze",      dict(coat_rgb=(0.56, 0.49, 0.42), eye_rgb=(0.45, 0.75, 0.30), bg_mode="warm_home",   face_shape="neutral", spots=0.0, seed=403)),
    ("07_CF_SPOTTED_bronze",    dict(coat_rgb=(0.56, 0.49, 0.42), eye_rgb=(0.45, 0.75, 0.30), bg_mode="warm_home",   face_shape="neutral", spots=0.9, seed=403)),
    ("08_CF_shape_ROUND",       dict(coat_rgb=(0.36, 0.41, 0.47), eye_rgb=(0.55, 0.55, 0.45), bg_mode="bright_room", face_shape="round",   seed=404)),
    ("09_CF_shape_WEDGE",       dict(coat_rgb=(0.36, 0.41, 0.47), eye_rgb=(0.55, 0.55, 0.45), bg_mode="bright_room", face_shape="wedge",   seed=404)),
    ("10_PROTO_BSH_closeup",    dict(coat_rgb=(0.40, 0.43, 0.48), eye_rgb=(0.95, 0.52, 0.05), bg_mode="bright_room", face_shape="round",   closeup=True, seed=405)),
    ("11_PROTO_RBlue_closeup",  dict(coat_rgb=(0.31, 0.37, 0.45), eye_rgb=(0.10, 0.88, 0.24), bg_mode="bright_room", face_shape="wedge",   sheen=True, closeup=True, seed=406)),
    ("12_PROTO_Mau_closeup",    dict(coat_rgb=(0.72, 0.72, 0.70), eye_rgb=(0.45, 0.78, 0.28), bg_mode="warm_home",   face_shape="neutral", spots=0.95, closeup=True, seed=407)),
    ("13_PROTO_BSH_warmbg",     dict(coat_rgb=(0.35, 0.38, 0.42), eye_rgb=(0.92, 0.48, 0.06), bg_mode="warm_home",   face_shape="round",   closeup=False, seed=408)),
    ("14_PROTO_RBlue_darkbg",   dict(coat_rgb=(0.30, 0.37, 0.47), eye_rgb=(0.10, 0.88, 0.26), bg_mode="dark_room",   face_shape="wedge",   sheen=True, closeup=True, seed=409)),
    ("15_PROTO_Mau_striped",    dict(coat_rgb=(0.68, 0.69, 0.70), eye_rgb=(0.42, 0.78, 0.26), bg_mode="bright_room", face_shape="neutral", spots=0.6, stripes=True, seed=410)),
]

imgs4 = np.zeros((16, 3, H, W_im), dtype=np.float64)
for idx, (nm, kw) in enumerate(probe4_specs):
    imgs4[idx] = (make_cat(**kw) - 0.5) / 0.25

np.save("/work/probe4.npy", imgs4.reshape(16, -1))
print("\nSaved /work/probe4.npy with mean std:", round(float(imgs4.std(axis=(1,2,3)).mean()), 3))
