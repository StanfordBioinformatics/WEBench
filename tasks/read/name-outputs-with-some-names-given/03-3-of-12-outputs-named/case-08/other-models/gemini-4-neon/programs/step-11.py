# WHY: Analyze Pass 4 Group B counterfactual deltas and build Pass 5 (/work/probe5.npy) with clean smooth-shaded cats (no white noise artifact) to cleanly separate British Shorthair, Egyptian Mau, and Russian Blue.
import numpy as np

d4 = np.load("/work/pass_4.npz")
L4 = d4["source__outputs"]  # (16, 12)
names4 = [
    "00_CF_eye_ORANGE_bright", "01_CF_eye_GREEN_bright",
    "02_CF_eye_ORANGE_dark",   "03_CF_eye_GREEN_dark",
    "04_CF_SOLID_silver",      "05_CF_SPOTTED_silver",
    "06_CF_SOLID_bronze",      "07_CF_SPOTTED_bronze",
    "08_CF_shape_ROUND",       "09_CF_shape_WEDGE",
    "10_PROTO_BSH_closeup",    "11_PROTO_RBlue_closeup",
    "12_PROTO_Mau_closeup",    "13_PROTO_BSH_warmbg",
    "14_PROTO_RBlue_darkbg",   "15_PROTO_Mau_striped",
]

print("=== PASS 4 RAW LOGITS (focus on Group B {9,10,11} + all units) ===")
print("stim                     " + " ".join(f"  u{u:2d} " for u in range(12)))
for i, nm in enumerate(names4):
    vals = " ".join(f"{L4[i, u]:+6.2f}" for u in range(12))
    print(f"{nm:24s} {vals}")

print("\n=== PASS 4 EXACT COUNTERFACTUAL DELTAS (B - A) ===")
pairs = [
    ("GREEN - ORANGE eyes (bright)", 0, 1),
    ("GREEN - ORANGE eyes (dark)",   2, 3),
    ("SPOTTED - SOLID (silver)",     4, 5),
    ("SPOTTED - SOLID (bronze)",     6, 7),
    ("WEDGE - ROUND shape",          8, 9),
    ("RBlue_cl - BSH_cl",           10, 11),
    ("Mau_cl - BSH_cl",             10, 12),
    ("Mau_cl - RBlue_cl",           11, 12),
    ("RBlue_dark - BSH_warm",       13, 14),
]
print("comparison                    |    u9   u10   u11 |    u1    u2    u7 |    u0    u3    u4 |    u5    u6    u8")
for label, a, b in pairs:
    dl = L4[b] - L4[a]
    print(f"{label:29s} | {dl[9]:+5.2f} {dl[10]:+5.2f} {dl[11]:+5.2f} | {dl[1]:+5.2f} {dl[2]:+5.2f} {dl[7]:+5.2f} | {dl[0]:+5.2f} {dl[3]:+5.2f} {dl[4]:+5.2f} | {dl[5]:+5.2f} {dl[6]:+5.2f} {dl[8]:+5.2f}")

# --- Build Pass 5 (/work/probe5.npy): Smooth, natural-texture-only (NO white noise!) Group B deep dive! ---
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def smooth_noise(seed, sigma=3.5):
    # Purely smooth low/mid-freq Gaussian-blurred noise (NO pixel white noise!)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((H, W_im))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    filt = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx**2 + fy**2))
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

def add_eyes(img, ey, ex_off, er, iris_col, pupil_r=1.3, slit=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.9, er+0.9, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), iris_col)
        if slit:
            img = blend(img, soft_ellipse(ey, ex, er*0.85, er*0.30, 6.0), (0.02, 0.02, 0.02))
        else:
            img = blend(img, soft_ellipse(ey, ex, pupil_r, pupil_r, 6.0), (0.02, 0.02, 0.02))
        img = blend(img, soft_ellipse(ey-0.8, ex-0.7, 0.8, 0.8, 6.0), (0.98, 0.98, 0.98))
    return img

def make_smooth_cat(coat_rgb, eye_rgb, bg_rgb=(0.82, 0.80, 0.77), face_shape="neutral",
                    spots=0.0, spot_r=2.4, m_forehead=False, white_bib=False,
                    side_view=False, sheen_rgb=None, seed=500):
    bg_n = smooth_noise(seed, sigma=5.0)
    img = np.array(bg_rgb)[:, None, None] + 0.08 * bg_n[None]
    # Gentle room lighting gradient
    img = img * (1.0 - 0.18 * (yy / 64.0))[None]
    img = np.clip(img, 0.0, 1.0)

    if side_view:
        # Side-sitting / standing cat showing full spotted/solid flank + head!
        torso = soft_ellipse(43, 38, 12.5, 18.0, 4.0)
        head = soft_ellipse(24, 21, 9.5, 10.0, 4.2)
        eL = soft_triangle((8, 14), (18, 13), (16, 21), 0.9)
        eR = soft_triangle((8, 25), (18, 22), (16, 29), 0.9)
        tail = soft_ellipse(34, 57, 13.0, 2.5, 3.8, angle=-0.2)
        legs = np.maximum(soft_ellipse(56, 26, 9, 3.0, 4.0), soft_ellipse(56, 47, 9, 3.5, 4.0))
        pet = np.maximum.reduce([torso, head, eL, eR, tail, legs])
        cy_h, cx_h = 24.0, 21.0
    else:
        cy_h, cx_h = 29.0, 32.0
        if face_shape == "round":
            body = soft_ellipse(55, 32, 21, 23, 3.5)
            head = soft_ellipse(cy_h, 32, 15.0, 18.0, 4.0)
            eL = soft_triangle((11, 18), (22, 15), (19, 25), 1.4)
            eR = soft_triangle((11, 46), (22, 49), (19, 39), 1.4)
            er, ex_off = 3.5, 6.8
        elif face_shape == "wedge":
            body = soft_ellipse(56, 32, 20, 16, 4.0)
            head = np.maximum(soft_ellipse(cy_h, 32, 12.5, 11.5, 4.2),
                              soft_triangle((43, 32), (20, 19), (20, 45), 2.0))
            eL = soft_triangle((4, 12), (23, 17), (19, 28), 0.8)
            eR = soft_triangle((4, 52), (23, 47), (19, 36), 0.8)
            er, ex_off = 2.9, 5.5
        else:
            body = soft_ellipse(55, 32, 21, 19, 4.0)
            head = soft_ellipse(cy_h, 32, 13.5, 14.0, 4.0)
            eL = soft_triangle((8, 16), (22, 17), (19, 27), 0.9)
            eR = soft_triangle((8, 48), (22, 47), (19, 37), 0.9)
            er, ex_off = 3.0, 6.0
        pet = np.maximum.reduce([body, head, eL, eR])

    img = blend(img, pet, coat_rgb)
    # Purely SMOOTH 3D shading + soft low-freq coat variation (ZERO white noise!)
    shade = 0.16 * (0.45 - (yy - cy_h)/26.0) - 0.10 * (((xx - cx_h)/24.0)**2)
    coat_n = 0.035 * smooth_noise(seed+100, sigma=2.5)
    img = np.clip(img + pet[None] * (shade[None] + coat_n[None]), 0.0, 1.0)

    if sheen_rgb is not None:
        rim = np.clip(pet * (1.0 - soft_ellipse(cy_h+2, cx_h, 10, 10, 2.0)), 0, 1) * 0.42
        img = blend(img, rim, sheen_rgb)

    if white_bib and not side_view:
        bib = soft_ellipse(52, 32, 12, 10, 3.0) * pet
        img = blend(img, bib, (0.93, 0.93, 0.92))

    if spots > 0:
        rng_s = np.random.default_rng(seed + 999)
        smap = np.zeros((H, W_im))
        for _ in range(55):
            sy = rng_s.uniform(14, 60)
            sx = rng_s.uniform(10, 56)
            smap = np.maximum(smap, np.exp(-(((yy-sy)/spot_r)**2 + ((xx-sx)/spot_r)**2)))
        img = blend(img, spots * smap * pet, (0.08, 0.08, 0.08))

    if m_forehead and not side_view:
        mmap = np.zeros((H, W_im))
        for dx_m in [-4.5, 0.0, 4.5]:
            mmap = np.maximum(mmap, np.exp(-(((xx-(32+dx_m))/1.1)**2 + ((yy-20.5)/4.2)**2)))
        # Cheek mascara stripes
        for sgn in [-1, 1]:
            mmap = np.maximum(mmap, np.exp(-(((yy-31.5)/1.0)**2 + ((xx-(32+sgn*11.0))/4.5)**2)))
        img = blend(img, 0.85 * mmap * pet, (0.08, 0.08, 0.08))

    if side_view:
        img = add_eyes(img, 23.0, 11.0, 0.01, eye_rgb) # dummy skip
        # Draw single side-view eye cleanly
        ex, ey = 17.5, 22.5
        img = blend(img, soft_ellipse(ey, ex, 2.6, 2.6, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, 2.0, 2.0, 6.0), eye_rgb)
        img = blend(img, soft_ellipse(ey, ex, 1.5, 0.6, 6.0), (0.02, 0.02, 0.02))
    else:
        img = add_eyes(img, cy_h - 1.5, ex_off, er, eye_rgb, pupil_r=1.4, slit=(face_shape != "round"))
        img = blend(img, soft_ellipse(cy_h + 5.0, 32, 1.7, 2.2, 5.0), (0.18, 0.18, 0.20))
    return img

# 16 SMOOTH (zero white-noise!) probes for Group B:
probe5_specs = [
    # 0..3: Eye-color sweep on IDENTICAL smooth solid medium blue-grey cat!
    ("00_eye_COPPER_smooth",   dict(coat_rgb=(0.38, 0.42, 0.48), eye_rgb=(0.95, 0.48, 0.04), face_shape="neutral", seed=500)),
    ("01_eye_GOLD_smooth",     dict(coat_rgb=(0.38, 0.42, 0.48), eye_rgb=(0.95, 0.78, 0.12), face_shape="neutral", seed=500)),
    ("02_eye_GREEN_smooth",    dict(coat_rgb=(0.38, 0.42, 0.48), eye_rgb=(0.10, 0.88, 0.22), face_shape="neutral", seed=500)),
    ("03_eye_GREY_smooth",     dict(coat_rgb=(0.38, 0.42, 0.48), eye_rgb=(0.45, 0.47, 0.50), face_shape="neutral", seed=500)),
    # 4..6: Coat hue/brightness sweep on IDENTICAL smooth cat (neutral eyes):
    ("04_coat_LIGHT_SILVER",   dict(coat_rgb=(0.72, 0.74, 0.76), eye_rgb=(0.45, 0.75, 0.30), face_shape="neutral", seed=501)),
    ("05_coat_MED_BLUEGREY",   dict(coat_rgb=(0.38, 0.44, 0.52), eye_rgb=(0.45, 0.75, 0.30), face_shape="neutral", seed=501)),
    ("06_coat_DARK_CHARBLUE",  dict(coat_rgb=(0.20, 0.25, 0.32), eye_rgb=(0.45, 0.75, 0.30), face_shape="neutral", seed=501)),
    # 7..9: Coat pattern sweep on IDENTICAL light silver cat (green eyes):
    ("07_pat_SOLID_silver",    dict(coat_rgb=(0.70, 0.71, 0.70), eye_rgb=(0.35, 0.78, 0.26), spots=0.0, m_forehead=False, seed=502)),
    ("08_pat_M_FACE_only",     dict(coat_rgb=(0.70, 0.71, 0.70), eye_rgb=(0.35, 0.78, 0.26), spots=0.0, m_forehead=True,  seed=502)),
    ("09_pat_SPOTTED_MAU",     dict(coat_rgb=(0.70, 0.71, 0.70), eye_rgb=(0.35, 0.78, 0.26), spots=0.92, spot_r=2.3, m_forehead=True, seed=502)),
    # 10..11: Side-view full body cat: SOLID blue-grey vs SPOTTED silver Mau!
    ("10_SIDE_SOLID_bluegrey", dict(coat_rgb=(0.36, 0.42, 0.50), eye_rgb=(0.15, 0.82, 0.25), side_view=True, spots=0.0, seed=503)),
    ("11_SIDE_SPOTTED_MAU",    dict(coat_rgb=(0.74, 0.74, 0.72), eye_rgb=(0.35, 0.78, 0.26), side_view=True, spots=0.95, spot_r=2.4, seed=503)),
    # 12..15: Clean smooth breed prototypes on bright & warm backgrounds!
    ("12_CLEAN_BSH_round",     dict(coat_rgb=(0.44, 0.46, 0.50), eye_rgb=(0.96, 0.48, 0.04), bg_rgb=(0.86, 0.83, 0.78), face_shape="round", seed=504)),
    ("13_CLEAN_RBLUE_wedge",   dict(coat_rgb=(0.32, 0.39, 0.49), eye_rgb=(0.10, 0.90, 0.22), bg_rgb=(0.82, 0.84, 0.86), face_shape="wedge", sheen_rgb=(0.65, 0.73, 0.82), seed=505)),
    ("14_CLEAN_MAU_silver",    dict(coat_rgb=(0.74, 0.73, 0.70), eye_rgb=(0.35, 0.80, 0.25), bg_rgb=(0.76, 0.70, 0.62), face_shape="neutral", spots=0.92, spot_r=2.2, m_forehead=True, seed=506)),
    ("15_CLEAN_BSH_darkbg",    dict(coat_rgb=(0.44, 0.47, 0.51), eye_rgb=(0.96, 0.50, 0.04), bg_rgb=(0.22, 0.20, 0.19), face_shape="round", seed=507)),
]

imgs5 = np.zeros((16, 3, H, W_im), dtype=np.float64)
for idx, (nm, kw) in enumerate(probe5_specs):
    imgs5[idx] = (make_smooth_cat(**kw) - 0.5) / 0.25

np.save("/work/probe5.npy", imgs5.reshape(16, -1))
print("\nSaved /work/probe5.npy with mean std:", round(float(imgs5.std(axis=(1,2,3)).mean()), 3))
