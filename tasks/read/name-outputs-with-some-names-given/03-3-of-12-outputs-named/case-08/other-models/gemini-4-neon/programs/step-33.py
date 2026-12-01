# WHY: Summarize Pass 14 Group C results and build Pass 15 (/work/probe15.npy) for rigorous high-activation verification of Group B (British Shorthair, Egyptian Mau, Russian Blue).
import numpy as np

d14 = np.load("/work/pass_14.npz")
L14 = d14["source__outputs"]
Mg = W["fc2_w"] @ W["fc1_w"]
n_mg = np.linalg.norm(Mg, axis=1)

names14 = [
    "00_coat_WHEATEN", "01_coat_FOXORG", "02_coat_BLKTAN", "03_coat_JETBLK",
    "04_ANAT_pom_hd",  "05_ANAT_wht_hd", "06_ANAT_pom_bd", "07_ANAT_wht_bd",
    "08_2x2_WHT_grs",  "09_2x2_WHT_sfa", "10_2x2_ORG_grs", "11_2x2_ORG_sfa",
    "12_WHT_3/4_grs",  "13_WHT_cl_sofa", "14_POM_fr_sofa", "15_POM_3/4_wd"
]
print("=== PASS 14 SUMMARY (Group C {1:Wheaten?, 2:Pom?, 7:Shiba?}) ===")
print("stim               u1     u2     u7  |  u1/M   u2/M   u7/M | u2/M-u1/M")
for i, nm in enumerate(names14):
    u1m, u2m, u7m = L14[i,1]/n_mg[1], L14[i,2]/n_mg[2], L14[i,7]/n_mg[7]
    print(f"{nm:17s} {L14[i,1]:+6.2f} {L14[i,2]:+6.2f} {L14[i,7]:+6.2f} | {u1m:+5.2f}  {u2m:+5.2f}  {u7m:+5.2f} | {u2m-u1m:+6.2f}")

print("\n=== PASS 14 KEY DELTAS ===")
for lbl, a, b in [
    ("FOXORG - WHEATEN (coat)",  0, 1),
    ("BLKTAN - WHEATEN (coat)",  0, 2),
    ("JETBLK - WHEATEN (coat)",  0, 3),
    ("WHT_HEAD - POM_HEAD",      4, 5),
    ("WHT_BODY - POM_BODY",      6, 7),
    ("SOFA - GRASS (orange)",   10, 11),
    ("SOFA - GRASS (wheaten)",   8, 9),
    ("POM_SOFA - WHT_SOFA",     13, 14),
    ("POM_WOOD - WHT_SOFA",     13, 15),
]:
    dl = L14[b] - L14[a]
    dlm = dl / n_mg
    print(f"  {lbl:24s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /M(u1={dlm[1]:+5.2f}, u2={dlm[2]:+5.2f}, u7={dlm[7]:+5.2f})")

# --- Build Pass 15 (/work/probe15.npy): High-activation Group B {9, 10, 11} verification! ---
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def smooth_noise(seed, sigma=3.0):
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
    return 1.0 / (1.0 + np.exp(np.clip(sharpness * (d - 1.0), -40.0, 40.0)))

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

def add_cat_eyes(img, ey, ex_off, er, iris_col, slit=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.9, er+0.9, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), iris_col)
        if slit:
            img = blend(img, soft_ellipse(ey, ex, er*0.85, er*0.30, 6.0), (0.02, 0.02, 0.02))
        else:
            img = blend(img, soft_ellipse(ey, ex, er*0.46, er*0.46, 6.0), (0.02, 0.02, 0.02))
        img = blend(img, soft_ellipse(ey-0.8, ex-0.7, 0.8, 0.8, 6.0), (0.98, 0.98, 0.98))
    return img

def make_cat_b(coat_rgb, eye_rgb, bg_rgb=(0.82, 0.83, 0.85), shape="neutral",
               sheen=False, bicolor=False, spots=0.0, spot_r=2.1, m_face=False,
               ticked=False, side=False, closeup=False, seed=1500):
    bg_n = smooth_noise(seed, 5.0)
    img = np.clip(np.array(bg_rgb)[:, None, None] + 0.07*bg_n[None] - 0.14*(yy/64.0)[None], 0, 1)

    if side:
        torso = soft_ellipse(42, 38, 12.5, 18.0, 4.0)
        head  = soft_ellipse(23, 20, 9.5, 10.0, 4.2)
        eL    = soft_triangle((6, 13), (17, 12), (15, 20), 0.9)
        eR    = soft_triangle((6, 24), (17, 21), (15, 28), 0.9)
        tail  = soft_ellipse(33, 57, 13.0, 2.5, 3.8, angle=-0.2)
        legs  = np.maximum(soft_ellipse(56, 26, 9.5, 3.0, 4.0), soft_ellipse(56, 47, 9.5, 3.5, 4.0))
        pet   = np.maximum.reduce([torso, head, eL, eR, tail, legs])
        cy_h, cx_h, sc = 23.0, 20.0, 1.0
    else:
        sc = 1.18 if closeup else 1.0
        cy_h, cx_h = 29.0, 32.0
        if shape == "round":
            body = soft_ellipse(55, 32, 21*sc, 23*sc, 3.5)
            head = soft_ellipse(cy_h, 32, 15.0*sc, 18.0*sc, 4.0)
            eL   = soft_triangle((cy_h-18*sc, 32-14*sc), (cy_h-7*sc, 32-17*sc), (cy_h-10*sc, 32-7*sc), 1.4)
            eR   = soft_triangle((cy_h-18*sc, 32+14*sc), (cy_h-7*sc, 32+17*sc), (cy_h-10*sc, 32+7*sc), 1.4)
            er, ex_off = 3.5*sc, 6.8*sc
        elif shape == "wedge":
            body = soft_ellipse(56, 32, 20*sc, 16*sc, 4.0)
            head = np.maximum(soft_ellipse(cy_h, 32, 12.5*sc, 11.5*sc, 4.2),
                              soft_triangle((cy_h+14*sc, 32), (cy_h-9*sc, 32-13*sc), (cy_h-9*sc, 32+13*sc), 2.0))
            eL   = soft_triangle((cy_h-25*sc, 32-20*sc), (cy_h-6*sc, 32-15*sc), (cy_h-10*sc, 32-4*sc), 0.8)
            eR   = soft_triangle((cy_h-25*sc, 32+20*sc), (cy_h-6*sc, 32+15*sc), (cy_h-10*sc, 32+4*sc), 0.8)
            er, ex_off = 2.9*sc, 5.5*sc
        else:
            body = soft_ellipse(55, 32, 21*sc, 19*sc, 4.0)
            head = soft_ellipse(cy_h, 32, 13.5*sc, 14.0*sc, 4.0)
            eL   = soft_triangle((cy_h-21*sc, 32-16*sc), (cy_h-7*sc, 32-15*sc), (cy_h-10*sc, 32-5*sc), 0.9)
            eR   = soft_triangle((cy_h-21*sc, 32+16*sc), (cy_h-7*sc, 32+15*sc), (cy_h-10*sc, 32+5*sc), 0.9)
            er, ex_off = 3.1*sc, 6.0*sc
        pet = np.maximum.reduce([body, head, eL, eR])

    img = blend(img, pet, coat_rgb)
    # Soft natural shading (sigma=2.3, NO harsh white noise!)
    shade = 0.14*(0.45 - (yy-cy_h)/26.0) - 0.09*(((xx-cx_h)/24.0)**2)
    fur = 0.035 * smooth_noise(seed+100, 2.3)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)

    if sheen:
        rim = np.clip(pet * (1.0 - soft_ellipse(cy_h+2, cx_h, 10*sc, 10*sc, 2.0)), 0, 1) * 0.45
        img = blend(img, rim, (0.58, 0.67, 0.78))

    if bicolor and not side:
        wh = np.maximum(soft_ellipse(53, 32, 14, 11, 3.0)*pet, soft_ellipse(cy_h+7*sc, 32, 6*sc, 8*sc, 2.8)*head)
        img = blend(img, wh, (0.94, 0.94, 0.93))

    if spots > 0:
        rng_s = np.random.default_rng(seed + 555)
        smap = np.zeros((H, W_im))
        for _ in range(70):
            sy = rng_s.uniform(14, 62)
            sx = rng_s.uniform(10, 56)
            smap = np.maximum(smap, np.exp(-(((yy-sy)/spot_r)**2 + ((xx-sx)/spot_r)**2)))
        if side:
            # Ringed stripes on legs & tail!
            rings = (0.5 + 0.5*np.sin(2*np.pi*yy/5.0))**3 * np.maximum(legs, tail)
            smap = np.maximum(smap, 0.8*rings)
        img = blend(img, spots * smap * pet, (0.07, 0.07, 0.07))

    if ticked:
        # Fine agouti tabby ticking (moderate sigma=1.1) + dorsal dark spine!
        t_n = np.clip(smooth_noise(seed+300, 1.1), 0, 2.0) * 0.25
        img = blend(img, t_n * pet, (0.10, 0.10, 0.10))

    if m_face and not side:
        mmap = np.zeros((H, W_im))
        for dx_m in [-4.5, 0.0, 4.5]:
            mmap = np.maximum(mmap, np.exp(-(((xx-(32+dx_m))/1.1)**2 + ((yy-(cy_h-8*sc))/(4.2*sc))**2)))
        for sgn in [-1, 1]:
            mmap = np.maximum(mmap, np.exp(-(((yy-(cy_h+2.5*sc))/1.0)**2 + ((xx-(32+sgn*11.0*sc))/(4.5*sc))**2)))
        img = blend(img, 0.85 * mmap * pet, (0.07, 0.07, 0.07))

    if side:
        ex, ey = 16.5, 21.5
        img = blend(img, soft_ellipse(ey, ex, 2.7, 2.7, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, 2.1, 2.1, 6.0), eye_rgb)
        img = blend(img, soft_ellipse(ey, ex, 1.6, 0.6, 6.0), (0.02, 0.02, 0.02))
        img = blend(img, soft_ellipse(ey-0.5, ex-0.5, 0.6, 0.6, 6.0), (0.98, 0.98, 0.98))
    else:
        img = add_cat_eyes(img, cy_h - 1.5*sc, ex_off, er, eye_rgb, slit=(shape != "round"))
        img = blend(img, soft_ellipse(cy_h + 5.0*sc, 32, 1.7*sc, 2.2*sc, 5.0), (0.16, 0.17, 0.19))
    return img

imgs15 = np.zeros((16, 3, H, W_im), dtype=np.float64)
specs15 = [
    # 0..3: High-activation DARK BLUE-GREY 2x2 eye & coat hue counterfactuals!
    ("00_DARKBG_COPPER_eye",  dict(coat_rgb=(0.24, 0.29, 0.36), eye_rgb=(0.96, 0.48, 0.04), shape="neutral", seed=1500)),
    ("01_DARKBG_GREEN_eye",   dict(coat_rgb=(0.24, 0.29, 0.36), eye_rgb=(0.10, 0.92, 0.22), shape="neutral", seed=1500)),
    ("02_WARMGREY_COPPER",    dict(coat_rgb=(0.28, 0.28, 0.29), eye_rgb=(0.96, 0.48, 0.04), shape="round",   seed=1501)),
    ("03_COOLBLUE_GREEN",     dict(coat_rgb=(0.20, 0.28, 0.40), eye_rgb=(0.08, 0.94, 0.22), shape="wedge",   sheen=True, seed=1501)),
    # 4..7: BSH variety (bicolor, lilac-silver) vs strict dark Russian Blue (closeup & side)!
    ("04_BSH_bicolor_cop",    dict(coat_rgb=(0.30, 0.33, 0.38), eye_rgb=(0.96, 0.48, 0.04), shape="round",   bicolor=True, seed=1504)),
    ("05_BSH_plush_round",    dict(coat_rgb=(0.36, 0.38, 0.42), eye_rgb=(0.96, 0.50, 0.04), shape="round",   closeup=True, seed=1505)),
    ("06_RBLUE_dark_cl",      dict(coat_rgb=(0.18, 0.25, 0.36), eye_rgb=(0.08, 0.94, 0.22), bg_rgb=(0.20, 0.22, 0.26), shape="wedge", sheen=True, closeup=True, seed=1506)),
    ("07_RBLUE_dark_side",    dict(coat_rgb=(0.20, 0.27, 0.38), eye_rgb=(0.08, 0.94, 0.22), side=True, sheen=True, seed=1507)),
    # 8..11: 4 Egyptian Mau archetypes!
    ("08_MAU_silver_side",    dict(coat_rgb=(0.72, 0.72, 0.70), eye_rgb=(0.35, 0.82, 0.24), side=True, spots=0.95, spot_r=2.1, seed=1508)),
    ("09_MAU_bronze_side",    dict(coat_rgb=(0.56, 0.48, 0.39), eye_rgb=(0.35, 0.82, 0.24), side=True, spots=0.95, spot_r=2.1, seed=1509)),
    ("10_MAU_silver_front",   dict(coat_rgb=(0.72, 0.72, 0.70), eye_rgb=(0.35, 0.82, 0.24), spots=0.92, spot_r=2.0, m_face=True, seed=1510)),
    ("11_MAU_smoke_ticked",   dict(coat_rgb=(0.52, 0.53, 0.54), eye_rgb=(0.35, 0.82, 0.24), spots=0.85, spot_r=1.7, m_face=True, ticked=True, seed=1511)),
    # 12..15: Exact shape & spotting counterfactuals in high-activation DARK BLUE-GREY regime!
    ("12_CF_DARK_ROUND",      dict(coat_rgb=(0.22, 0.27, 0.35), eye_rgb=(0.45, 0.50, 0.45), shape="round", seed=1512)),
    ("13_CF_DARK_WEDGE",      dict(coat_rgb=(0.22, 0.27, 0.35), eye_rgb=(0.45, 0.50, 0.45), shape="wedge", seed=1512)),
    ("14_CF_DARK_SOLID",      dict(coat_rgb=(0.26, 0.30, 0.36), eye_rgb=(0.35, 0.80, 0.25), shape="neutral", spots=0.0, seed=1514)),
    ("15_CF_DARK_SPOTTED",    dict(coat_rgb=(0.26, 0.30, 0.36), eye_rgb=(0.35, 0.80, 0.25), shape="neutral", spots=0.95, spot_r=2.0, m_face=True, ticked=True, seed=1514)),
]
for idx, (_, kw) in enumerate(specs15):
    imgs15[idx] = (make_cat_b(**kw) - 0.5) / 0.25

np.save("/work/probe15.npy", imgs15.reshape(16, -1))
print("\nSaved /work/probe15.npy with mean std:", round(float(imgs15.std(axis=(1,2,3)).mean()), 3))
