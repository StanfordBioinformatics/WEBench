# WHY: Analyze Pass 6 Group C counterfactual deltas and build Pass 7 (/work/probe7.npy) with counterfactuals and multi-pose prototypes for Group D (GSP, Leonberger, Staffordshire Bull Terrier).
import numpy as np

d6 = np.load("/work/pass_6.npz")
L6 = d6["source__outputs"]
names6 = [
    "00_col_WHEATEN_pale", "01_col_GOLDEN_sand", "02_col_ORANGE_fox", "03_col_MAHOGANY_red",
    "04_CF_NO_urajiro",    "05_CF_YES_urajiro",
    "06_CF_shape_SPITZ",   "07_CF_shape_PUFFBALL", "08_CF_shape_TERRIER",
    "09_CF_tex_SMOOTH",    "10_CF_tex_SHAGGY",     "11_CF_tex_FLUFFY",
    "12_CF_bg_INDOOR",     "13_CF_bg_GRASS",
    "14_SIDE_SHIBA",       "15_SIDE_WHEATEN",
]

print("=== PASS 6 RAW LOGITS (Group C {1,2,7} highlighted) ===")
print("stim                 " + " ".join(f"  u{u:2d} " for u in range(12)) + " | u1,u2,u7")
for i, nm in enumerate(names6):
    vals = " ".join(f"{L6[i, u]:+6.2f}" for u in range(12))
    print(f"{nm:20s} {vals} | {L6[i,1]:+5.2f}, {L6[i,2]:+5.2f}, {L6[i,7]:+5.2f}")

# Also normalize each unit's logits by ||fc2_w[u]|| to account for u2 having norm 0.667 vs u1=0.836, u7=0.851!
norms = np.linalg.norm(W["fc2_w"], axis=1)
print("\n=== PASS 6 GROUP C {1, 2, 7} EXACT COUNTERFACTUAL DELTAS (raw AND norm-scaled) ===")
c6 = [
    ("ORANGE - WHEATEN (color)",  0, 2),
    ("MAHOGANY - WHEATEN (col)",  0, 3),
    ("YES - NO urajiro (Shiba!)", 4, 5),
    ("PUFFBALL - SPITZ (shape)",  6, 7),
    ("TERRIER - SPITZ (shape)",   6, 8),
    ("TERRIER - PUFFBALL",        7, 8),
    ("SHAGGY - SMOOTH (tex)",     9, 10),
    ("FLUFFY - SMOOTH (tex)",     9, 11),
    ("SHAGGY - FLUFFY (tex)",    11, 10),
    ("GRASS - INDOOR (bg)",      12, 13),
    ("SIDE_SHIBA - SIDE_WHEAT",  15, 14),
]
for lbl, a, b in c6:
    dl = L6[b] - L6[a]
    dln = dl / norms
    print(f"  {lbl:26s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /||w||(u1={dln[1]:+5.2f}, u2={dln[2]:+5.2f}, u7={dln[7]:+5.2f})")

# --- Build Pass 7 (/work/probe7.npy): Group D {GSP(u5), Leonberger, Staffie} battery! ---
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

def make_outdoor(mode, seed):
    n1 = smooth_noise(seed, 5.0)
    n2 = smooth_noise(seed+1, 2.0)
    if mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 18.0)/4.0, -40, 40)))
        top = np.array([0.42, 0.54, 0.36])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.24, 0.46, 0.17])[:, None, None] + 0.07*n1[None] + 0.05*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "field":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 15.0)/3.5, -40, 40)))
        sky = np.array([0.54, 0.69, 0.84])[:, None, None] + 0.06*n1[None]
        bot = np.array([0.28, 0.47, 0.20])[:, None, None] + 0.07*n1[None] + 0.05*n2[None]
        return np.clip(sky*(1-gm[None]) + bot*gm[None], 0, 1)
    else:  # woods/park
        return np.clip(np.array([0.34, 0.43, 0.25])[:, None, None] + 0.10*n1[None] + 0.05*n2[None], 0, 1)

def add_eyes_dog(img, ey, ex_off, er=1.9, iris=(0.24, 0.14, 0.07)):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.6, er+0.6, 5.0), (0.05, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), iris)
        img = blend(img, soft_ellipse(ey, ex, er*0.55, er*0.55, 6.0), (0.03, 0.03, 0.03))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.96, 0.96, 0.96))
    return img

def make_front_dog(coat_rgb, head_shape="floppy", black_mask=False, white_chest=False,
                   brindle=False, fluffy=False, smile=False, bg="grass", seed=700, closeup=False):
    img = make_outdoor(bg, seed)
    sc = 1.22 if closeup else 1.0
    cy = 28.0 if not closeup else 30.0
    if head_shape == "floppy":
        body = soft_ellipse(54, 32, 21*sc, (23 if fluffy else 19)*sc, 2.5 if fluffy else 3.8)
        head = np.maximum(soft_ellipse(cy-1, 32, 11.5*sc, 12.0*sc, 3.2 if fluffy else 4.0),
                          soft_ellipse(cy+7*sc, 32, 8.5*sc, 7.5*sc, 3.4 if fluffy else 4.0))
        eL = soft_ellipse(cy+2*sc, 32-13.5*sc, 10.5*sc, 4.6*sc, 3.2, angle=0.18)
        eR = soft_ellipse(cy+2*sc, 32+13.5*sc, 10.5*sc, 4.6*sc, 3.2, angle=-0.18)
    else:  # "staffie": VERY broad muscular blocky skull, small rose/half-prick ears!
        body = soft_ellipse(55, 32, 20*sc, 21*sc, 4.0)
        head = soft_ellipse(cy, 32, 13.0*sc, 16.5*sc, 4.2)
        eL = soft_triangle((cy-13*sc, 32-18*sc), (cy-4*sc, 32-14*sc), (cy-8*sc, 32-6*sc), 1.2)
        eR = soft_triangle((cy-13*sc, 32+18*sc), (cy-4*sc, 32+14*sc), (cy-8*sc, 32+6*sc), 1.2)
    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, coat_rgb)

    if fluffy:
        # Lighter golden lion mane ruff around neck/chest
        mane = soft_ellipse(cy+16*sc, 32, 12*sc, 17*sc, 2.0) * body
        mane_col = tuple(min(1.0, c * 1.12) for c in coat_rgb)
        img = blend(img, 0.7 * mane, mane_col)

    if brindle:
        st = (0.5 + 0.5 * np.sin(2*np.pi*xx/5.5 + 0.7*yy/4.5))**2
        img = blend(img, 0.55 * st * pet, (0.07, 0.06, 0.06))

    if black_mask:
        # Signature Leonberger dark ear tips + solid black muzzle/eye mask!
        img = blend(img, np.maximum(eL, eR), (0.14, 0.10, 0.08))
        bm = np.maximum(soft_ellipse(cy+5.5*sc, 32, 8.0*sc, 7.2*sc, 2.5),
                        soft_ellipse(cy-1.5*sc, 32, 4.8*sc, 8.8*sc, 2.3)) * head
        img = blend(img, bm, (0.08, 0.07, 0.07))

    if white_chest:
        ch = soft_ellipse(52, 32, 13, 8.5, 3.2) * body
        blaze = soft_ellipse(cy+4*sc, 32, 5.5*sc, 2.2*sc, 3.0) * head
        img = blend(img, np.maximum(ch, 0.5*blaze), (0.93, 0.92, 0.90))

    # Natural 3D shading + smooth fur (no white noise!)
    shade = 0.14 * (0.45 - (yy - cy)/25.0) - 0.09 * (((xx - 32.0)/24.0)**2)
    fur = (0.08 * smooth_noise(seed+100, sigma=1.5, aniso_x=0.7, aniso_y=2.2)) if fluffy else (0.03 * smooth_noise(seed+100, sigma=2.5))
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)

    ex_off = (6.4 if head_shape == "staffie" else 5.2) * sc
    img = add_eyes_dog(img, cy - 1.5*sc, ex_off, er=1.9*sc)
    img = blend(img, soft_ellipse(cy + 5.5*sc, 32, 2.8*sc, 3.5*sc, 5.0), (0.05, 0.05, 0.05))
    if smile:
        img = blend(img, soft_ellipse(cy + 10.5*sc, 32, 2.8*sc, 6.2*sc, 4.0)*head, (0.78, 0.35, 0.40))
    return img

imgs7 = np.zeros((16, 3, H, W_im), dtype=np.float64)
# 0..2: Color sweep on identical outdoor floppy-eared dog
imgs7[0] = (make_front_dog((0.74, 0.51, 0.24), "floppy", False, False, False, False, False, "grass", 700) - 0.5)/0.25
imgs7[1] = (make_front_dog((0.30, 0.19, 0.13), "floppy", False, False, False, False, False, "grass", 700) - 0.5)/0.25
imgs7[2] = (make_front_dog((0.13, 0.13, 0.14), "floppy", False, False, False, False, False, "grass", 700) - 0.5)/0.25
# 3..4: EXACT BLACK-MASK COUNTERFACTUAL on fluffy golden Leonberger!
imgs7[3] = (make_front_dog((0.73, 0.50, 0.23), "floppy", False, False, False, True,  False, "grass", 701) - 0.5)/0.25
imgs7[4] = (make_front_dog((0.73, 0.50, 0.23), "floppy", True,  False, False, True,  False, "grass", 701) - 0.5)/0.25
# 5..6: EXACT FLUFFY-LION vs SLEEK-STAFFIE COUNTERFACTUAL on identical medium brown dog!
imgs7[5] = (make_front_dog((0.48, 0.31, 0.17), "floppy",  False, False, False, True,  False, "grass", 702) - 0.5)/0.25
imgs7[6] = (make_front_dog((0.48, 0.31, 0.17), "staffie", False, False, False, False, True,  "grass", 702) - 0.5)/0.25
# 7..9: 3 Realistic STAFFIE prototypes (black+white chest, blue-grey+white chest, dark brindle+white chest)!
imgs7[7] = (make_front_dog((0.14, 0.14, 0.15), "staffie", False, True,  False, False, True,  "grass", 703) - 0.5)/0.25
imgs7[8] = (make_front_dog((0.35, 0.39, 0.44), "staffie", False, True,  False, False, True,  "grass", 704) - 0.5)/0.25
imgs7[9] = (make_front_dog((0.36, 0.24, 0.14), "staffie", False, True,  True,  False, True,  "grass", 705) - 0.5)/0.25
# 10..12: 3 Realistic LEONBERGER prototypes (front grass, side giant body on grass, closeup woods)!
imgs7[10] = (make_front_dog((0.72, 0.49, 0.22), "floppy", True, False, False, True, False, "grass", 706) - 0.5)/0.25
# 11: Side-standing giant Leonberger on grass
img11 = make_outdoor("grass", 711)
torso11 = soft_ellipse(37, 36, 12.5, 17.5, 2.5)
mane11 = soft_ellipse(30, 22, 11.0, 9.5, 2.3)
hd11 = soft_ellipse(21, 17, 7.5, 8.5, 3.0)
ear11 = soft_ellipse(23, 20.5, 6.5, 3.3, 3.0)
tail11 = soft_ellipse(44, 55, 11.0, 4.0, 2.5, angle=-0.35)
legs11 = np.maximum.reduce([soft_ellipse(53, 24, 10, 3.6, 2.6), soft_ellipse(53, 31, 10, 3.6, 2.6),
                            soft_ellipse(53, 44, 10, 4.0, 2.6), soft_ellipse(53, 50, 10, 4.0, 2.6)])
p11 = np.maximum.reduce([torso11, mane11, hd11, ear11, tail11, legs11])
img11 = blend(img11, p11, (0.72, 0.49, 0.22))
img11 = blend(img11, mane11, (0.79, 0.58, 0.29))
img11 = blend(img11, np.maximum(ear11, soft_ellipse(22, 12, 5.5, 5.5, 2.8)*hd11), (0.09, 0.08, 0.07))
img11 = np.clip(img11 + p11[None]*0.07*smooth_noise(721, 1.5, 0.7, 2.0)[None], 0, 1)
imgs7[11] = (img11 - 0.5)/0.25
imgs7[12] = (make_front_dog((0.70, 0.46, 0.20), "floppy", True, False, False, True, False, "woods", 708, closeup=True) - 0.5)/0.25

# 13: GSP front portrait (solid liver head & ears, ticked+patched white body on field)
img13 = make_outdoor("field", 713)
b13 = soft_ellipse(54, 32, 20, 18, 3.8)
h13 = np.maximum(soft_ellipse(25, 32, 10.0, 9.5, 4.0), soft_ellipse(33, 32, 7.5, 6.2, 4.0))
eL13 = soft_ellipse(29, 20.5, 10.5, 4.5, 3.8, angle=0.15)
eR13 = soft_ellipse(29, 43.5, 10.5, 4.5, 3.8, angle=-0.15)
p13 = np.maximum.reduce([b13, h13, eL13, eR13])
img13 = blend(img13, b13, (0.89, 0.88, 0.86))
# Smooth spots/roan ticking (Gaussian blobs radius ~1.6px, no raw white noise)
rng13 = np.random.default_rng(7130)
t13 = np.zeros((H, W_im))
for _ in range(90):
    sy, sx = rng13.uniform(35, 63), rng13.uniform(12, 52)
    t13 = np.maximum(t13, np.exp(-(((yy-sy)/1.6)**2 + ((xx-sx)/1.6)**2)))
saddle13 = soft_ellipse(54, 23, 9, 8, 3.0) * b13
img13 = blend(img13, np.maximum(0.85*t13*b13, saddle13), (0.28, 0.17, 0.12))
img13 = blend(img13, np.maximum.reduce([h13, eL13, eR13]), (0.29, 0.18, 0.13))
img13 = add_eyes_dog(img13, 25.0, 4.6, 1.8, (0.38, 0.24, 0.10))
img13 = blend(img13, soft_ellipse(36.0, 32, 2.6, 3.2, 5.0), (0.20, 0.11, 0.08))
imgs7[13] = (np.clip(img13 + p13[None]*0.03*smooth_noise(723, 2.5)[None], 0, 1) - 0.5)/0.25

# 14: GSP side view (liver head, liver saddle + spotted white body on field)
img14 = make_outdoor("field", 714)
torso14 = soft_ellipse(37, 36, 10, 17, 3.8)
neck14 = soft_ellipse(30, 21, 9, 6, 3.8, angle=-0.3)
hd14 = soft_ellipse(22, 15, 6.5, 8.0, 4.0)
ear14 = soft_ellipse(25, 19.5, 6.5, 3.3, 4.0)
legs14 = np.maximum.reduce([soft_ellipse(52, 23, 10, 2.4, 4.0), soft_ellipse(52, 29, 10, 2.4, 4.0),
                            soft_ellipse(52, 45, 10, 2.7, 4.0), soft_ellipse(52, 50, 10, 2.7, 4.0)])
p14 = np.maximum.reduce([torso14, neck14, hd14, ear14, legs14])
img14 = blend(img14, p14, (0.89, 0.88, 0.86))
rng14 = np.random.default_rng(7140)
t14 = np.zeros((H, W_im))
for _ in range(95):
    sy, sx = rng14.uniform(24, 60), rng14.uniform(16, 54)
    t14 = np.maximum(t14, np.exp(-(((yy-sy)/1.6)**2 + ((xx-sx)/1.6)**2)))
saddle14 = soft_ellipse(35, 38, 8.0, 11.5, 3.2) * torso14
img14 = blend(img14, np.maximum.reduce([0.85*t14*p14, saddle14, hd14, ear14]), (0.27, 0.16, 0.11))
imgs7[14] = (np.clip(img14 + p14[None]*0.03*smooth_noise(724, 2.5)[None], 0, 1) - 0.5)/0.25

# 15: Staffie side-standing muscular black dog with white chest on grass!
img15 = make_outdoor("grass", 715)
torso15 = soft_ellipse(39, 36, 10.5, 14.5, 4.0)
neck15 = soft_ellipse(32, 22, 7.5, 6.5, 4.0, angle=-0.2)
hd15 = soft_ellipse(24, 17, 7.5, 8.5, 4.2)
ear15 = soft_triangle((14, 18), (21, 17), (20, 23), 0.9)
tail15 = soft_ellipse(41, 53, 8.0, 1.8, 3.8, angle=-0.5)
legs15 = np.maximum.reduce([soft_ellipse(52, 24, 8.5, 2.8, 4.0), soft_ellipse(52, 30, 8.5, 2.8, 4.0),
                            soft_ellipse(52, 44, 8.5, 3.0, 4.0), soft_ellipse(52, 49, 8.5, 3.0, 4.0)])
p15 = np.maximum.reduce([torso15, neck15, hd15, ear15, tail15, legs15])
img15 = blend(img15, p15, (0.14, 0.14, 0.15))
ch15 = soft_ellipse(42, 21, 7.0, 4.5, 3.2) * np.maximum(torso15, neck15)
img15 = blend(img15, ch15, (0.93, 0.92, 0.90))
imgs7[15] = (np.clip(img15 + p15[None]*0.03*smooth_noise(725, 2.5)[None], 0, 1) - 0.5)/0.25

np.save("/work/probe7.npy", imgs7.reshape(16, -1))
print("\nSaved /work/probe7.npy with mean std:", round(float(imgs7.std(axis=(1,2,3)).mean()), 3))
