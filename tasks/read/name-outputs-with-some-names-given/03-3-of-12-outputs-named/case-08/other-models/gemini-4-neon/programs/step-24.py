# WHY: Summarize Pass 10, visualize 12-unit PCA geometry in fc2_w and M_g, and construct strictly controlled factorial Pass 11 (/work/probe11.npy) to resolve Group C {1, 2, 7}.
import numpy as np

d10 = np.load("/work/pass_10.npz")
L10 = d10["source__outputs"]
norms = np.linalg.norm(W["fc2_w"], axis=1)
names10 = [
    "00_Wheat_cl_grs", "01_Wheat_sit_grs", "02_Wheat_ind", "03_Wheat_oat_grs",
    "04_Pom_org_sofa", "05_Pom_crm_sofa",  "06_Pom_sable", "07_Pom_wht_wood",
    "08_Shiba_3/4",    "09_Shiba_concr",   "10_Shiba_grs", "11_Shiba_ind",
    "12_TEX_smooth",   "13_TEX_radfluff",  "14_TEX_wavylk","15_BLOB_org_wht"
]
print("=== PASS 10 SUMMARY (Group C {1, 2, 7}) ===")
for i, nm in enumerate(names10):
    print(f"  {nm:17s}: raw(u1={L10[i,1]:+5.2f}, u2={L10[i,2]:+5.2f}, u7={L10[i,7]:+5.2f}) | /n(u1={L10[i,1]/norms[1]:+5.2f}, u2={L10[i,2]/norms[2]:+5.2f}, u7={L10[i,7]/norms[7]:+5.2f})")

print("\nPass 10 exact deltas:")
for lbl, a, b in [
    ("SHIBA: INDOOR - GRASS",   10, 11),
    ("TEX: RADFLUFF - SMOOTH",  12, 13),
    ("TEX: WAVYLOCKS - SMOOTH", 12, 14),
    ("TEX: WAVYLOCKS - RADFLF", 13, 14),
]:
    dl = L10[b] - L10[a]
    print(f"  {lbl:24s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /n(u1={dl[1]/norms[1]:+5.2f}, u2={dl[2]/norms[2]:+5.2f}, u7={dl[7]/norms[7]:+5.2f})")

# --- PCA Geometry of all 12 units in M_g (centered) ---
M_g = W["fc2_w"] @ W["fc1_w"]
M_c = M_g - M_g.mean(axis=0, keepdims=True)
U, S, Vt = np.linalg.svd(M_c, full_matrices=False)
coords = U[:, :4] * S[:4]
lbls = {0:"0:Birm", 1:"1:C?", 2:"2:C?", 3:"3:Ragd", 4:"4:Siam", 5:"5:GSP", 6:"6:Staf", 7:"7:C?", 8:"8:Leon", 9:"9:BSH?", 10:"10:Mau?", 11:"11:RBl?"}
print("\n=== TOP 4 PCs OF CENTERED M_g = fc2_w @ fc1_w ===")
print("Singular values:", np.round(S[:6], 2))
for u in range(12):
    print(f"  {lbls[u]:8s}: PC1={coords[u,0]:+6.2f}  PC2={coords[u,1]:+6.2f}  PC3={coords[u,2]:+6.2f}  PC4={coords[u,3]:+6.2f}")

# Pairwise Euclidean distances in M_g_c (unit-normalized) for u1, u2, u7 to all 12 units
M_n = M_c / np.linalg.norm(M_c, axis=1, keepdims=True)
sim = M_n @ M_n.T
print("\nFull M_g cosine similarities of u1, u2, u7 to all 9 other units:")
others = [0, 3, 4, 9, 10, 11, 5, 6, 8]
print("      " + " ".join(f"{lbls[v]:>7s}" for v in others))
for u in [1, 2, 7]:
    print(f"u={u:2d}: " + " ".join(f"{sim[u,v]:+7.2f}" for v in others))

# --- Build Pass 11 (/work/probe11.npy): Pure factorial & single-factor Group C tests! ---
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
        img = np.array([0.78, 0.74, 0.68])[:, None, None] + 0.07*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 42.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.20*fl[None]), 0, 1)
    elif mode == "wood":
        return np.clip(np.array([0.56, 0.41, 0.28])[:, None, None] + 0.09*n1[None] + 0.04*n2[None], 0, 1)
    elif mode == "concrete":
        return np.clip(np.array([0.60, 0.60, 0.59])[:, None, None] + 0.08*n1[None] + 0.03*n2[None], 0, 1)
    else:  # neutral mid-grey
        return np.clip(np.array([0.48, 0.48, 0.48])[:, None, None] + 0.07*n1[None], 0, 1)

def add_eyes(img, ey=26.5, ex_off=5.2, er=1.9):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.14, 0.09, 0.05))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

def make_controlled_dog(coat_rgb, ears="none", urajiro=False, tex="smooth", bg="neutral", seed=1100):
    img = make_bg(bg, seed)
    body = soft_ellipse(54, 32, 19, 18, 3.6)
    head = soft_ellipse(28, 32, 13.0, 13.5, 3.8)
    parts = [body, head]
    if ears == "pointed":
        parts.append(soft_triangle((6, 15), (22, 18), (19, 28), 0.9))
        parts.append(soft_triangle((6, 49), (22, 46), (19, 36), 0.9))
    elif ears == "small_pom":
        parts.append(soft_triangle((13, 21), (22, 20), (20, 27), 1.1))
        parts.append(soft_triangle((13, 43), (22, 44), (20, 37), 1.1))
        # Also wider round puffball mane around neck
        parts.append(soft_ellipse(42, 32, 19, 23, 2.0))
    elif ears == "floppy":
        parts.append(soft_ellipse(28, 17.5, 10.0, 4.5, 3.4, angle=0.18))
        parts.append(soft_ellipse(28, 46.5, 10.0, 4.5, 3.4, angle=-0.18))
    pet = np.maximum.reduce(parts)
    img = blend(img, pet, coat_rgb)
    if urajiro:
        cheeks = np.maximum(soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2), soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2))*head
        snout = soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5)*head
        chest = soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0)*body
        img = blend(img, np.maximum.reduce([cheeks, snout, chest]), (0.96, 0.94, 0.90))
    shade = 0.12*(0.45 - (yy-28.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    if tex == "smooth":
        fur = 0.025 * smooth_noise(seed+10, 2.8)
    elif tex == "curly_shaggy":
        # Multi-scale wavy/curly Wheaten terrier tufts
        fur = 0.065*smooth_noise(seed+10, 1.4, 0.55, 2.6) + 0.055*smooth_noise(seed+11, 1.9, 1.4, 1.4)
    elif tex == "fine_fluff":
        ang = np.arctan2(yy-28.0, xx-32.0)
        rad = np.hypot(yy-28.0, xx-32.0)
        spokes = np.sin(20*ang + 1.2*smooth_noise(seed+12, 4.0)) * np.exp(-((rad-15.0)/11.0)**2)
        fur = 0.05*spokes + 0.06*smooth_noise(seed+13, 1.15)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)
    img = add_eyes(img, 26.5, 5.2, 1.9)
    img = blend(img, soft_ellipse(33.5, 32, 2.2, 2.7, 5.0), (0.05, 0.05, 0.05))
    return img

imgs11 = np.zeros((16, 3, H, W_im), dtype=np.float64)
# 0..3: 2x2 Factorial: {WHEATEN, ORANGE} x {UNIFORM, URAJIRO} (ears="none", neutral bg!)
imgs11[0] = make_controlled_dog((0.86, 0.81, 0.67), "none", False, "smooth", "neutral", 1100)
imgs11[1] = make_controlled_dog((0.86, 0.81, 0.67), "none", True,  "smooth", "neutral", 1100)
imgs11[2] = make_controlled_dog((0.84, 0.42, 0.12), "none", False, "smooth", "neutral", 1100)
imgs11[3] = make_controlled_dog((0.84, 0.42, 0.12), "none", True,  "smooth", "neutral", 1100)

# 4..5: Pure EAR SHAPE on UNIFORM PALE WHEATEN (no white inner ears, no dark ears!)
imgs11[4] = make_controlled_dog((0.86, 0.79, 0.62), "pointed", False, "smooth", "neutral", 1101)
imgs11[5] = make_controlled_dog((0.86, 0.79, 0.62), "floppy",  False, "smooth", "neutral", 1101)

# 6..8: Pure EAR SHAPE on UNIFORM BRIGHT ORANGE!
imgs11[6] = make_controlled_dog((0.84, 0.44, 0.14), "pointed",   False, "smooth", "neutral", 1102)
imgs11[7] = make_controlled_dog((0.84, 0.44, 0.14), "small_pom", False, "smooth", "neutral", 1102)
imgs11[8] = make_controlled_dog((0.84, 0.44, 0.14), "floppy",    False, "smooth", "neutral", 1102)

# 9..11: Pure COAT TEXTURE on UNIFORM PALE WHEATEN floppy-eared dog!
imgs11[9]  = make_controlled_dog((0.86, 0.80, 0.64), "floppy", False, "smooth",       "neutral", 1103)
imgs11[10] = make_controlled_dog((0.86, 0.80, 0.64), "floppy", False, "curly_shaggy", "neutral", 1103)
imgs11[11] = make_controlled_dog((0.86, 0.80, 0.64), "floppy", False, "fine_fluff",   "neutral", 1103)

# 12..15: Pure BACKGROUND on IDENTICAL neutral warm-tan dog (ears="none", uniform coat)!
imgs11[12] = make_controlled_dog((0.84, 0.64, 0.38), "none", False, "smooth", "grass",    1104)
imgs11[13] = make_controlled_dog((0.84, 0.64, 0.38), "none", False, "smooth", "sofa",     1104)
imgs11[14] = make_controlled_dog((0.84, 0.64, 0.38), "none", False, "smooth", "wood",     1104)
imgs11[15] = make_controlled_dog((0.84, 0.64, 0.38), "none", False, "smooth", "concrete", 1104)

imgs11_std = (imgs11 - 0.5) / 0.25
np.save("/work/probe11.npy", imgs11_std.reshape(16, -1))
print("\nSaved /work/probe11.npy with mean std:", round(float(imgs11_std.std(axis=(1,2,3)).mean()), 3))
