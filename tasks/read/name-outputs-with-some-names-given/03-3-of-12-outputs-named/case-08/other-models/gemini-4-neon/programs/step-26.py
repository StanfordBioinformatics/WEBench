# WHY: Analyze Pass 11 factorial results for Group C {1,2,7} and build Pass 12 (/work/probe12.npy) with normal-vs-inverted urajiro, color-matched 3-way anatomy comparisons, and matched side views.
import numpy as np

d11 = np.load("/work/pass_11.npz")
L11 = d11["source__outputs"]
norms = np.linalg.norm(W["fc2_w"], axis=1)
names11 = [
    "00_WHEAT_unif", "01_WHEAT_uraj", "02_ORANG_unif", "03_ORANG_uraj",
    "04_W_pointed",  "05_W_floppy",
    "06_O_pointed",  "07_O_smallpom", "08_O_floppy",
    "09_TEX_smooth", "10_TEX_curly",  "11_TEX_fluff",
    "12_BG_grass",   "13_BG_sofa",    "14_BG_wood",    "15_BG_concr",
]
print("=== PASS 11 RAW & NORM-SCALED LOGITS (Group C {1, 2, 7}) ===")
for i, nm in enumerate(names11):
    print(f"  {nm:15s}: raw(u1={L11[i,1]:+5.2f}, u2={L11[i,2]:+5.2f}, u7={L11[i,7]:+5.2f}) | /n(u1={L11[i,1]/norms[1]:+5.2f}, u2={L11[i,2]/norms[2]:+5.2f}, u7={L11[i,7]/norms[7]:+5.2f})")

print("\n=== PASS 11 FACTORIAL EFFECTS ===")
effects = [
    ("ORANGE - WHEATEN (unif)", 0, 2),
    ("URAJIRO on WHEATEN",      0, 1),
    ("URAJIRO on ORANGE",       2, 3),
    ("FLOPPY - POINTED (wheat)",4, 5),
    ("FLOPPY - POINTED (orang)",6, 8),
    ("SMALLPOM - POINTED (org)",6, 7),
    ("CURLY - SMOOTH (wheat)",  9, 10),
    ("FLUFF - SMOOTH (wheat)",  9, 11),
    ("CURLY - FLUFF (wheat)",  11, 10),
    ("SOFA - GRASS (bg)",      12, 13),
    ("WOOD - GRASS (bg)",      12, 14),
    ("CONCR - GRASS (bg)",     12, 15),
]
for lbl, a, b in effects:
    dl = L11[b] - L11[a]
    print(f"  {lbl:26s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /n(u1={dl[1]/norms[1]:+5.2f}, u2={dl[2]/norms[2]:+5.2f}, u7={dl[7]/norms[7]:+5.2f})")

# Interaction of (ORANGE x URAJIRO): (L[3]-L[2]) - (L[1]-L[0])
inter = (L11[3] - L11[2]) - (L11[1] - L11[0])
print(f"  {'INTERACTION(ORANGxURAJ)':26s}: raw(u1={inter[1]:+5.2f}, u2={inter[2]:+5.2f}, u7={inter[7]:+5.2f}) | /n(u1={inter[1]/norms[1]:+5.2f}, u2={inter[2]/norms[2]:+5.2f}, u7={inter[7]/norms[7]:+5.2f})")

# --- Build Pass 12 (/work/probe12.npy) ---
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

def make_bg(mode, seed):
    n1 = smooth_noise(seed, 5.0)
    n2 = smooth_noise(seed+1, 2.0)
    if mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 16.0)/4.0, -40, 40)))
        top = np.array([0.42, 0.56, 0.36])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.24, 0.48, 0.17])[:, None, None] + 0.07*n1[None] + 0.05*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "sofa":
        img = np.array([0.75, 0.70, 0.64])[:, None, None] + 0.08*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 44.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.22*fl[None]), 0, 1)
    else:  # neutral grey
        return np.clip(np.array([0.50, 0.50, 0.49])[:, None, None] + 0.07*n1[None], 0, 1)

def add_eyes(img, ey=26.5, ex_off=5.2, er=1.9, covered=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        if covered:
            img = blend(img, soft_ellipse(ey, ex, er*0.8, er*1.1, 4.0), (0.14, 0.11, 0.08))
        else:
            img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.04, 0.04, 0.04))
            img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.14, 0.09, 0.05))
            img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

def radial_fluff(cy, cx, seed):
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    spokes = np.sin(18*ang + 1.4*smooth_noise(seed, 4.0)) * np.exp(-((rad-15.0)/11.0)**2)
    return 0.45*spokes + 0.55*smooth_noise(seed+1, 1.15)

def curly_shaggy(seed):
    return 0.6*smooth_noise(seed, 1.4, 0.55, 2.7) + 0.4*smooth_noise(seed+1, 1.8, 1.3, 1.3)

imgs12 = np.zeros((16, 3, H, W_im), dtype=np.float64)

# --- Block 1 (0..4): URAJIRO ANATOMY DISSECTION (on identical orange spitz, neutral bg!) ---
def make_uraj_test(mode, seed=1200):
    img = make_bg("neutral", seed)
    body = soft_ellipse(54, 32, 19, 17, 4.0)
    head = soft_ellipse(28, 32, 12.5, 13.5, 4.0)
    eL = soft_triangle((7, 16), (22, 18), (19, 28), 0.9)
    eR = soft_triangle((7, 48), (22, 46), (19, 36), 0.9)
    pet = np.maximum.reduce([body, head, eL, eR])
    orange = (0.82, 0.43, 0.14)
    white  = (0.96, 0.94, 0.90)
    cheeks = np.maximum(soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2), soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2))*head
    snout  = soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5)*head
    chest  = soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0)*body
    lower_m = np.maximum.reduce([cheeks, snout, chest])
    if mode == "uniform":
        img = blend(img, pet, orange)
    elif mode == "normal":
        img = blend(img, pet, orange)
        img = blend(img, lower_m, white)
    elif mode == "inverted":
        # Exact color swap! White top/ears, orange cheeks/snout/chest!
        img = blend(img, pet, white)
        img = blend(img, lower_m, orange)
    elif mode == "cheeks_only":
        img = blend(img, pet, orange)
        img = blend(img, np.maximum(cheeks, snout), white)
    elif mode == "chest_only":
        img = blend(img, pet, orange)
        img = blend(img, chest, white)
    shade = 0.12*(0.45 - (yy-28.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    img = np.clip(img + pet[None]*(shade[None] + 0.025*smooth_noise(seed+10, 2.6)[None]), 0, 1)
    img = add_eyes(img, 26.5, 5.2, 1.9)
    img = blend(img, soft_ellipse(33.2, 32, 2.2, 2.7, 5.0), (0.05, 0.05, 0.05))
    return img

for idx, m in enumerate(["uniform", "normal", "inverted", "cheeks_only", "chest_only"]):
    imgs12[idx] = make_uraj_test(m, 1200)

# --- Block 2 & 3 (5..11): COLOR-MATCHED 3-WAY ANATOMY COMPARISONS! ---
def make_anatomy(coat_rgb, kind, bg="neutral", seed=1205):
    img = make_bg(bg, seed)
    if kind == "baseline":
        body = soft_ellipse(54, 32, 19, 18, 3.6)
        head = soft_ellipse(28, 32, 13.0, 13.5, 3.8)
        pet = np.maximum(body, head)
        img = blend(img, pet, coat_rgb)
        fur = 0.025*smooth_noise(seed+10, 2.8)
        img = np.clip(img + pet[None]*(0.12*(0.45-(yy-28)/26.0)[None] + fur[None]), 0, 1)
        img = add_eyes(img, 26.5, 5.2, 1.9)
        img = blend(img, soft_ellipse(33.5, 32, 2.2, 2.6, 5.0), (0.05, 0.05, 0.05))
    elif kind == "wheaten":
        body = soft_ellipse(55, 32, 20, 20, 2.3)
        head = np.maximum(soft_ellipse(23, 32, 10.5, 12.5, 2.5), soft_ellipse(35, 32, 12.0, 11.0, 2.5))
        eL = soft_ellipse(24, 17.5, 10.0, 4.6, 2.8, angle=0.18)
        eR = soft_ellipse(24, 46.5, 10.0, 4.6, 2.8, angle=-0.18)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        img = blend(img, np.maximum(eL, eR), tuple(c*0.80 for c in coat_rgb))
        # Shaggy bangs overhang shadow + big beard
        img = blend(img, 0.45*soft_ellipse(26.5, 32, 2.6, 9.5, 2.8)*head, tuple(c*0.65 for c in coat_rgb))
        fur = 0.095*curly_shaggy(seed+10)
        img = np.clip(img + pet[None]*(0.12*(0.45-(yy-28)/26.0)[None] + fur[None]), 0, 1)
        img = add_eyes(img, 26.8, 5.0, 1.7, covered=True)
        img = blend(img, soft_ellipse(34.5, 32, 3.2, 3.9, 5.0), (0.04, 0.04, 0.04))
    elif kind == "pom":
        ball = soft_ellipse(38, 32, 23.0, 24.5, 1.9)
        head = soft_ellipse(25, 32, 12.5, 13.5, 2.4)
        eL = soft_triangle((10, 20), (20, 19), (18, 26), 1.1)
        eR = soft_triangle((10, 44), (20, 45), (18, 38), 1.1)
        pet = np.maximum.reduce([ball, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        fur = 0.09*radial_fluff(26, 32, seed+10)
        img = np.clip(img + pet[None]*(0.12*(0.45-(yy-28)/26.0)[None] + fur[None]), 0, 1)
        img = add_eyes(img, 24.5, 4.6, 2.1, covered=False)
        img = blend(img, soft_ellipse(29.5, 32, 1.6, 1.9, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(33.2, 32, 2.2, 2.3, 4.5), (0.88, 0.40, 0.48))
    elif kind == "shiba":
        body = soft_ellipse(54, 32, 19, 17, 4.0)
        head = soft_ellipse(28, 32, 12.5, 13.5, 4.0)
        eL = soft_triangle((6, 15), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((6, 49), (22, 46), (19, 36), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, coat_rgb)
        fur = 0.025*smooth_noise(seed+10, 2.8)
        img = np.clip(img + pet[None]*(0.12*(0.45-(yy-28)/26.0)[None] + fur[None]), 0, 1)
        img = add_eyes(img, 26.5, 5.4, 1.9, covered=False)
        img = blend(img, soft_ellipse(33.2, 32, 2.3, 2.8, 5.0), (0.04, 0.04, 0.04))
    return img

# Pale wheaten color (0.86, 0.80, 0.65)
imgs12[5] = make_anatomy((0.86, 0.80, 0.65), "baseline", "neutral", 1205)
imgs12[6] = make_anatomy((0.86, 0.80, 0.65), "wheaten",  "neutral", 1205)
imgs12[7] = make_anatomy((0.86, 0.80, 0.65), "pom",      "neutral", 1205)
imgs12[8] = make_anatomy((0.86, 0.80, 0.65), "shiba",    "neutral", 1205)

# Warm golden-orange color (0.84, 0.56, 0.24)
imgs12[9]  = make_anatomy((0.84, 0.56, 0.24), "wheaten", "neutral", 1209)
imgs12[10] = make_anatomy((0.84, 0.56, 0.24), "pom",     "neutral", 1209)
imgs12[11] = make_anatomy((0.84, 0.56, 0.24), "shiba",   "neutral", 1209)

# --- Block 4 (12..15): Specific prototypes & scale-matched side views ---
imgs12[12] = make_anatomy((0.95, 0.93, 0.88), "pom", "sofa", 1212)  # Pure cream-white Pom on sofa
imgs12[13] = make_anatomy((0.76, 0.34, 0.10), "pom", "sofa", 1213)  # Deep fox-orange Pom on sofa

# 14 vs 15: Scale-matched full-body side-standing WHEATEN TERRIER vs SHIBA INU on IDENTICAL green grass!
def make_side_matched(kind, seed=1214):
    img = make_bg("grass", seed)
    if kind == "wheaten":
        torso = soft_ellipse(37, 37, 11.5, 16.5, 2.5)
        neck  = soft_ellipse(27, 21, 9.5, 7.0, 2.6, angle=-0.2)
        hd    = np.maximum(soft_ellipse(18, 17, 7.5, 9.5, 2.8), soft_ellipse(22, 12, 6.0, 7.0, 2.8))
        ear   = soft_ellipse(20, 21.5, 6.5, 3.2, 3.0)
        tail  = soft_ellipse(26, 53, 7.5, 2.8, 3.0, angle=0.15)
        legs  = np.maximum.reduce([soft_ellipse(52, 23, 11, 3.8, 2.8), soft_ellipse(52, 30, 11, 3.8, 2.8),
                                   soft_ellipse(52, 44, 11, 4.0, 2.8), soft_ellipse(52, 51, 11, 4.0, 2.8)])
        pet = np.maximum.reduce([torso, neck, hd, ear, tail, legs])
        img = blend(img, pet, (0.87, 0.80, 0.63))
        img = blend(img, ear, (0.70, 0.59, 0.41))
        img = np.clip(img + pet[None]*0.09*curly_shaggy(seed+20)[None], 0, 1)
        img = blend(img, soft_ellipse(21.0, 7.5, 2.5, 2.5, 5.0), (0.04, 0.04, 0.04))
    else:  # shiba
        torso = soft_ellipse(37, 37, 10.5, 16.0, 4.0)
        neck  = soft_ellipse(28, 21, 9.0, 6.0, 4.0, angle=-0.25)
        hd    = soft_ellipse(19, 17, 7.5, 8.5, 4.2)
        e1    = soft_triangle((6, 13), (15, 12), (14, 18), 0.8)
        e2    = soft_triangle((6, 20), (15, 17), (14, 23), 0.8)
        tail  = soft_ellipse(24, 52, 7.2, 6.8, 3.8) * (1.0 - 0.85*soft_ellipse(24, 52, 2.8, 2.5, 4.0))
        legs  = np.maximum.reduce([soft_ellipse(52, 23, 11, 2.6, 4.0), soft_ellipse(52, 30, 11, 2.6, 4.0),
                                   soft_ellipse(52, 44, 11, 2.8, 4.0), soft_ellipse(52, 51, 11, 2.8, 4.0)])
        pet = np.maximum.reduce([torso, neck, hd, e1, e2, tail, legs])
        img = blend(img, pet, (0.81, 0.44, 0.15))
        wh  = np.maximum.reduce([soft_ellipse(44, 37, 6.0, 14.5, 3.2)*torso,
                                 soft_ellipse(35, 18, 8.0, 5.5, 3.2)*neck,
                                 soft_ellipse(22, 15, 3.8, 6.2, 3.2)*hd, legs*0.85])
        img = blend(img, wh, (0.96, 0.94, 0.90))
        img = np.clip(img + pet[None]*0.025*smooth_noise(seed+20, 2.6)[None], 0, 1)
        img = blend(img, soft_ellipse(20.5, 9.5, 2.0, 2.0, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(17.5, 14.0, 1.4, 1.4, 5.0), (0.06, 0.05, 0.04))
    return img

imgs12[14] = make_side_matched("wheaten", 1214)
imgs12[15] = make_side_matched("shiba",   1214)

imgs12_std = (imgs12 - 0.5) / 0.25
np.save("/work/probe12.npy", imgs12_std.reshape(16, -1))
print("\nSaved /work/probe12.npy with mean std:", round(float(imgs12_std.std(axis=(1,2,3)).mean()), 3))
