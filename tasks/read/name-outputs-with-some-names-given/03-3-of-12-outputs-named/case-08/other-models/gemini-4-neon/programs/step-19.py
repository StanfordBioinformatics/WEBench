# WHY: Analyze Pass 8 deconfounded Group C logits, inspect discriminating fc2_w hidden neurons relative to the 6 locked units, and generate Pass 9 (/work/probe9.npy).
import numpy as np

d8 = np.load("/work/pass_8.npz")
L8 = d8["source__outputs"]
names8 = [
    "00_Wheaten_pale", "01_Pom_white", "02_Pom_orange", "03_Shiba_redwh",
    "04_Shiba_blktan", "05_Pom_blksable", "06_Wheaten_taupe",
    "07_GEO_spitz", "08_GEO_puffball", "09_GEO_terrier",
    "10_FACE_cute", "11_FACE_bangs_nose",
    "12_MATCH_uniform", "13_MATCH_urajiro",
    "14_Pom_cl_indoor", "15_Wheaten_cl_grass"
]
norms = np.linalg.norm(W["fc2_w"], axis=1)

print("=== PASS 8 RAW LOGITS (focus on Group C {1,2,7}) ===")
print("stim                  u1     u2     u7  | u1/n   u2/n   u7/n  | top2_all")
for i, nm in enumerate(names8):
    top2 = np.argsort(L8[i])[::-1][:2]
    print(f"{nm:19s} {L8[i,1]:+6.2f} {L8[i,2]:+6.2f} {L8[i,7]:+6.2f} | {L8[i,1]/norms[1]:+5.2f}  {L8[i,2]/norms[2]:+5.2f}  {L8[i,7]/norms[7]:+5.2f} | u{top2[0]}({L8[i,top2[0]]:+.1f}), u{top2[1]}({L8[i,top2[1]]:+.1f})")

print("\n=== PASS 8 KEY DECONFOUNDED DELTAS ===")
for lbl, a, b in [
    ("MATCHED URAJIRO - UNIFORM", 12, 13),
    ("GEO: TERRIER - SPITZ",       7,  9),
    ("GEO: PUFFBALL - SPITZ",      7,  8),
    ("GEO: TERRIER - PUFFBALL",    8,  9),
    ("FACE: BANGS+NOSE - CUTE",   10, 11),
    ("POM_ORANGE - WHEATEN_PALE",  0,  2),
    ("SHIBA_REDWH - POM_ORANGE",   2,  3),
    ("SHIBA_REDWH - WHEATEN_PALE", 0,  3),
    ("POM_CL - WHEATEN_CL",       15, 14),
]:
    dl = L8[b] - L8[a]
    print(f"  {lbl:27s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /n(u1={dl[1]/norms[1]:+5.2f}, u2={dl[2]/norms[2]:+5.2f}, u7={dl[7]/norms[7]:+5.2f})")

# --- Weight-space analysis: Inspect top discriminating h-neurons in fc2_w for Group C and Group B! ---
fc2 = W["fc2_w"]  # (12, 128)
locked_lbls = {0:"Birm", 3:"Ragd", 4:"Siam", 5:"GSP", 6:"Staf", 8:"Leon"}
print("\n=== TOP DISCRIMINATING fc2_w NEURONS WITHIN GROUP C {1, 2, 7} ===")
for pair_lbl, ua, ub in [("u1 > u7", 1, 7), ("u7 > u1", 7, 1), ("u1 > u2", 1, 2), ("u2 > u1", 2, 1), ("u7 > u2", 7, 2), ("u2 > u7", 2, 7)]:
    diff = fc2[ua] - fc2[ub]
    top_k = np.argsort(diff)[::-1][:5]
    print(f"  {pair_lbl} (top 5 h-neurons):")
    for k in top_k:
        w_locked = " ".join(f"{locked_lbls[u]}:{fc2[u,k]:+.2f}" for u in [0,3,4,5,6,8])
        w_b = f"u9:{fc2[9,k]:+.2f} u10:{fc2[10,k]:+.2f} u11:{fc2[11,k]:+.2f}"
        print(f"    h[{k:3d}] (u1={fc2[1,k]:+.2f}, u2={fc2[2,k]:+.2f}, u7={fc2[7,k]:+.2f}) | {w_locked} | {w_b}")

# Also compute dot product of each pairwise diff vector with the 6 locked units!
print("\n=== COSINE OF WITHIN-GROUP DIFF VECTORS WITH LOCKED UNITS (in fc2_w and M_g=fc2@fc1) ===")
M_g = W["fc2_w"] @ W["fc1_w"]
for mat_name, mat in [("fc2_w", fc2), ("M_g", M_g)]:
    print(f"  [{mat_name}]")
    for lbl, ua, ub in [("u1-u7",1,7), ("u1-u2",1,2), ("u7-u2",7,2), ("u9-u11",9,11), ("u10-u9",10,9), ("u10-u11",10,11), ("u8-u6",8,6)]:
        dv = mat[ua] - mat[ub]
        dv = dv / np.linalg.norm(dv)
        sims = " ".join(f"{locked_lbls[u]}:{np.dot(dv, mat[u]/np.linalg.norm(mat[u])):+.2f}" for u in [0,3,4,5,6,8])
        print(f"    {lbl:8s}: {sims}")

# --- Build Pass 9 (/work/probe9.npy): Diverse Group C scenes + 4 ablations from high-activation spitz! ---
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
    n2 = smooth_noise(seed+1, 2.2)
    if mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 18.0)/4.0, -40, 40)))
        top = np.array([0.44, 0.56, 0.40])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.25, 0.48, 0.18])[:, None, None] + 0.07*n1[None] + 0.04*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "sidewalk":
        return np.clip(np.array([0.62, 0.60, 0.57])[:, None, None] + 0.09*n1[None] + 0.03*n2[None], 0, 1)
    elif mode == "indoor_wood":
        img = np.array([0.66, 0.52, 0.38])[:, None, None] + 0.09*n1[None] + 0.03*n2[None]
        return np.clip(img, 0, 1)
    elif mode == "indoor_sofa":
        img = np.array([0.78, 0.74, 0.70])[:, None, None] + 0.07*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 40.0)/3.5, -40, 40)))
        return np.clip(img*(1 - 0.22*fl[None]), 0, 1)
    else:  # neutral
        return np.clip(np.array([0.52, 0.52, 0.50])[:, None, None] + 0.08*n1[None], 0, 1)

def add_eyes(img, ey, ex_off, er=1.9):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.05, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.14, 0.09, 0.05))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

# Helper for the 4 single-feature ablations starting from high-activation Pass 8 #13!
def spitz_ablation(ears="pointed", coat_rgb=(0.80, 0.42, 0.14), urajiro=True, tex="smooth", face="shiba", bg="neutral", seed=900):
    img = make_bg(bg, seed)
    body = soft_ellipse(54, 32, 19, (23 if face=="pom" else 17), 2.5 if face=="pom" else 4.0)
    head = soft_ellipse(28, 32, 12.5, 13.5, 3.2 if face=="pom" else 4.0)
    if ears == "pointed":
        eL = soft_triangle((7, 16), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((7, 48), (22, 46), (19, 36), 0.9)
    elif ears == "floppy":
        eL = soft_ellipse(27, 17.5, 9.5, 4.4, 3.4, angle=0.20)
        eR = soft_ellipse(27, 46.5, 9.5, 4.4, 3.4, angle=-0.20)
    else:  # small pom ears
        eL = soft_triangle((13, 21), (22, 20), (20, 27), 1.2)
        eR = soft_triangle((13, 43), (22, 44), (20, 37), 1.2)
    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, coat_rgb)
    if urajiro:
        cheeks = np.maximum(soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2), soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2)) * head
        snout = soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5) * head
        chest = soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0) * body
        brows = np.maximum(soft_ellipse(23.0, 26.8, 1.6, 2.0, 4.0), soft_ellipse(23.0, 37.2, 1.6, 2.0, 4.0)) * head
        img = blend(img, np.maximum.reduce([cheeks, snout, chest, brows]), (0.96, 0.94, 0.90))
    shade = 0.13 * (0.45 - (yy - 28.0)/26.0) - 0.08 * (((xx - 32.0)/24.0)**2)
    if tex == "smooth":
        fur = 0.03 * smooth_noise(seed+100, 2.5)
    elif tex == "shaggy":
        fur = 0.095 * smooth_noise(seed+100, 1.5, aniso_x=0.55, aniso_y=2.8)
    elif tex == "fluffy":
        fur = 0.085 * smooth_noise(seed+100, 1.2)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)
    if face == "pom":
        img = add_eyes(img, 26.5, 5.0, er=2.1)
        img = blend(img, soft_ellipse(32.5, 32, 1.6, 1.9, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(36.0, 32, 2.0, 2.6, 4.5), (0.88, 0.40, 0.46))
    else:
        img = add_eyes(img, 26.5, 5.2, er=1.9)
        img = blend(img, soft_ellipse(33.2, 32, 2.2, 2.6, 5.0), (0.05, 0.05, 0.05))
    return img

imgs9 = np.zeros((16, 3, H, W_im), dtype=np.float64)
# 0..4: High-activation spitz single-feature ablations!
imgs9[0] = spitz_ablation("pointed", (0.80, 0.42, 0.14), True,  "smooth", "shiba", "neutral", 900) # Baseline high-act Shiba!
imgs9[1] = spitz_ablation("floppy",  (0.80, 0.42, 0.14), True,  "smooth", "shiba", "neutral", 900) # ONLY ears -> FLOPPY!
imgs9[2] = spitz_ablation("pointed", (0.88, 0.81, 0.64), True,  "smooth", "shiba", "neutral", 900) # ONLY coat -> PALE WHEATEN!
imgs9[3] = spitz_ablation("pointed", (0.80, 0.42, 0.14), True,  "shaggy", "shiba", "neutral", 900) # ONLY tex -> SHAGGY!
imgs9[4] = spitz_ablation("small",   (0.80, 0.42, 0.14), True,  "fluffy", "pom",   "neutral", 900) # ONLY ears+tex+face -> POMERANIAN!

# 5..8: 4 Varied POMERANIAN real-photo archetypes!
# 5: Fluffy bright orange Pom on indoor sofa (classic 3-dot face + pink tongue + huge mane)
imgs9[5] = spitz_ablation("small",   (0.88, 0.48, 0.14), False, "fluffy", "pom", "indoor_sofa", 905)
# 6: Fluffy cream-orange Pom on wood floor (lighter cream ruff!)
img6 = spitz_ablation("small", (0.91, 0.66, 0.34), False, "fluffy", "pom", "indoor_wood", 906)
imgs9[6] = img6
# 7: Side-view tiny fluffy orange Pomeranian standing on carpet (huge plumed tail over back, tiny legs!)
img7 = make_bg("indoor_sofa", 907)
b7 = soft_ellipse(39, 34, 13.0, 14.5, 2.0)  # round fluffy body!
ruff7 = soft_ellipse(35, 22, 11.5, 9.0, 2.0)
hd7 = soft_ellipse(24, 20, 8.0, 8.5, 2.4)
e7a = soft_triangle((13, 17), (20, 16), (19, 21), 1.1)
e7b = soft_triangle((13, 22), (20, 20), (19, 25), 1.1)
tail7 = soft_ellipse(24, 43, 9.5, 9.0, 2.0)  # huge fluffy plume over back!
legs7 = np.maximum(soft_ellipse(53, 25, 6.5, 2.2, 3.0), soft_ellipse(53, 41, 6.5, 2.4, 3.0))
p7 = np.maximum.reduce([b7, ruff7, hd7, e7a, e7b, tail7, legs7])
img7 = blend(img7, p7, (0.87, 0.50, 0.16))
img7 = blend(img7, np.maximum(ruff7, tail7)*0.55, (0.95, 0.78, 0.52))
img7 = blend(img7, soft_ellipse(24.5, 13.0, 1.4, 1.4, 5.0), (0.04, 0.04, 0.04))
img7 = blend(img7, soft_ellipse(22.5, 17.0, 1.4, 1.4, 5.0), (0.04, 0.04, 0.04))
imgs9[7] = np.clip(img7 + p7[None]*0.08*smooth_noise(917, 1.2)[None], 0, 1)
# 8: Pure bright white fluffy Pomeranian on grass!
imgs9[8] = spitz_ablation("small",   (0.95, 0.94, 0.91), False, "fluffy", "pom", "grass", 908)

# 9..11: 3 Varied SHIBA INU real-photo archetypes!
# 9: Classic Red+White Shiba on sidewalk/park (sleek, sharp urajiro, tall ears)
imgs9[9] = spitz_ablation("pointed", (0.79, 0.42, 0.14), True,  "smooth", "shiba", "sidewalk", 909)
# 10: Cream Shiba Inu on grass (sleek short pale-cream coat, tall upright fox ears, black nose, NO fluff!)
imgs9[10] = spitz_ablation("pointed", (0.92, 0.87, 0.76), False, "smooth", "shiba", "grass", 910)
# 11: Red-Sesame Shiba Inu on grass (slightly darker toasted-red upper head/ears + bright white cheeks/chest!)
imgs9[11] = spitz_ablation("pointed", (0.66, 0.34, 0.14), True,  "smooth", "shiba", "grass", 911)

# 12..15: 4 Varied WHEATEN TERRIER real-photo archetypes (with brighter crisp eyes/nose AND shaggy natural contrast!)
def make_wheaten(coat_rgb, bg_mode, closeup=False, seed=912, dark_muzz=False):
    img = make_bg(bg_mode, seed)
    sc = 1.22 if closeup else 1.0
    cy = 29.0
    body = soft_ellipse(54, 32, 20*sc, 19*sc, 2.5)
    # Rectangular terrier head with full beard/mustache
    head = np.maximum(soft_ellipse(cy-4*sc, 32, 10.5*sc, 11.5*sc, 2.8),
                      soft_ellipse(cy+7*sc, 32, 11.0*sc, 10.5*sc, 2.8))
    eL = soft_ellipse(cy-2*sc, 32-13.5*sc, 9.0*sc, 4.3*sc, 3.2, angle=0.22)
    eR = soft_ellipse(cy-2*sc, 32+13.5*sc, 9.0*sc, 4.3*sc, 3.2, angle=-0.22)
    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, coat_rgb)
    # Slightly darker wheaten ear tips
    img = blend(img, np.maximum(eL, eR), tuple(c*0.80 for c in coat_rgb))
    # Pale blonde shaggy beard & fall highlights
    hl = np.maximum(soft_ellipse(cy-6*sc, 32, 5.5*sc, 8.5*sc, 2.2), soft_ellipse(cy+11*sc, 32, 6.5*sc, 8.5*sc, 2.2))*head
    img = blend(img, 0.65*hl, tuple(min(1.0, c+0.09) for c in coat_rgb))
    if dark_muzz:
        img = blend(img, soft_ellipse(cy+6*sc, 32, 5.5*sc, 5.5*sc, 2.5)*head, (0.42, 0.34, 0.24))
    shade = 0.14*(0.45 - (yy-cy)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    fur = 0.085*smooth_noise(seed+100, 1.5, aniso_x=0.55, aniso_y=2.8)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)
    # Dark eyes peeking beneath bangs + big black wet nose!
    img = add_eyes(img, cy-1.5*sc, 4.8*sc, er=1.7*sc)
    img = blend(img, soft_ellipse(cy+5.5*sc, 32, 2.9*sc, 3.5*sc, 5.0), (0.04, 0.04, 0.04))
    return img

imgs9[12] = make_wheaten((0.89, 0.83, 0.66), "indoor_sofa", closeup=False, seed=912)   # Pale Wheaten indoors!
imgs9[13] = make_wheaten((0.86, 0.77, 0.56), "sidewalk",    closeup=False, seed=913)   # Warm Wheaten on sidewalk!
imgs9[14] = make_wheaten((0.89, 0.82, 0.64), "grass",       closeup=True,  seed=914)   # Closeup pale Wheaten on grass (clear eyes+nose)!
imgs9[15] = make_wheaten((0.80, 0.67, 0.45), "grass",       closeup=False, seed=915, dark_muzz=True) # Young golden Wheaten with dark muzzle/ear tips!

imgs9_std = (imgs9 - 0.5) / 0.25
np.save("/work/probe9.npy", imgs9_std.reshape(16, -1))
print("\nSaved /work/probe9.npy with mean std:", round(float(imgs9_std.std(axis=(1,2,3)).mean()), 3))
