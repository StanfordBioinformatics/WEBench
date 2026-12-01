# WHY: Summarize Pass 15 Group B verification results and generate Pass 16 (/work/probe16.npy) as a fresh-template independent confirmation across all 4 groups.
import numpy as np

d15 = np.load("/work/pass_15.npz")
L15 = d15["source__outputs"]
names15 = [
    "00_DARKBG_COPPER", "01_DARKBG_GREEN", "02_WARMGREY_COP", "03_COOLBLUE_GRN",
    "04_BSH_bicolor",   "05_BSH_plush_rd", "06_RBLUE_darkcl", "07_RBLUE_side",
    "08_MAU_sil_side",  "09_MAU_brz_side", "10_MAU_sil_frnt", "11_MAU_smk_tick",
    "12_CF_DARK_ROUND", "13_CF_DARK_WEDGE","14_CF_DARK_SOLID","15_CF_DARK_SPOT"
]
print("=== PASS 15 SUMMARY (Group B {9:BSH, 10:Mau, 11:RBlue}) ===")
print("stim                u9     u10    u11  | u11-u9  u10-max | top2_all")
for i, nm in enumerate(names15):
    top2 = np.argsort(L15[i])[::-1][:2]
    print(f"{nm:17s} {L15[i,9]:+6.2f} {L15[i,10]:+6.2f} {L15[i,11]:+6.2f} | {L15[i,11]-L15[i,9]:+6.2f}  {L15[i,10]-max(L15[i,9],L15[i,11]):+6.2f}  | u{top2[0]}({L15[i,top2[0]]:+.1f}), u{top2[1]}({L15[i,top2[1]]:+.1f})")

print("\n=== PASS 15 KEY GROUP B DELTAS ===")
for lbl, a, b in [
    ("GREEN - COPPER (dark bg)",   0, 1),
    ("COOLBLUE_GRN - WARMGRY_COP", 2, 3),
    ("WEDGE - ROUND (dark cat)",  12, 13),
    ("SPOTTED - SOLID (dark)",    14, 15),
    ("RBLUE_darkcl - BSH_plush",   5, 6),
    ("MAU_front - BSH_plush",      5, 10),
    ("MAU_ticked - BSH_plush",     5, 11),
]:
    dl = L15[b] - L15[a]
    print(f"  {lbl:27s}: u9={dl[9]:+5.2f}, u10={dl[10]:+5.2f}, u11={dl[11]:+5.2f} | (u11-u9)={dl[11]-dl[9]:+5.2f}")

# --- Build Pass 16 (/work/probe16.npy): Fresh independent confirmation across all 4 groups! ---
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def smooth_noise(seed, sigma=3.0, ax=1.0, ay=1.0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((H, W_im))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(H)[:, None] * ay
    fx = np.fft.fftfreq(W_im)[None, :] * ax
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
    n2 = smooth_noise(seed+1, 2.3)
    if mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 16.0)/4.0, -40, 40)))
        top = np.array([0.42, 0.56, 0.36])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.24, 0.48, 0.17])[:, None, None] + 0.07*n1[None] + 0.04*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "field":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 15.0)/3.5, -40, 40)))
        sky = np.array([0.55, 0.70, 0.85])[:, None, None] + 0.05*n1[None]
        bot = np.array([0.28, 0.47, 0.20])[:, None, None] + 0.07*n1[None] + 0.04*n2[None]
        return np.clip(sky*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "sofa":
        img = np.array([0.75, 0.70, 0.64])[:, None, None] + 0.07*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 44.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.22*fl[None]), 0, 1)
    elif mode == "indoor_dark":
        return np.clip(np.array([0.32, 0.30, 0.28])[:, None, None] + 0.06*n1[None], 0, 1)
    elif mode == "carpet":
        return np.clip(np.array([0.66, 0.61, 0.54])[:, None, None] + 0.07*n1[None] + 0.03*n2[None], 0, 1)

def add_eyes(img, ey, ex_off, er=2.0, iris=(0.14, 0.09, 0.05), cx=32.0):
    for sgn in [-1, 1]:
        ex = cx + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.6, er+0.6, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), iris)
        img = blend(img, soft_ellipse(ey, ex, er*0.48, er*0.48, 6.0), (0.02, 0.02, 0.02))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.98, 0.98, 0.98))
    return img

imgs16 = np.zeros((16, 3, H, W_im), dtype=np.float64)

# --- 0..3: 4 NEW Pomeranian-exclusive traits/coats ---
def make_pom_new(coat, ruff, bg, mask_tips=False, parti=False, seed=1600):
    img = make_bg(bg, seed)
    ball = soft_ellipse(39, 32, 18.0, 19.5, 2.0)
    hd   = soft_ellipse(26, 32, 10.5, 11.2, 2.4)
    eL   = soft_triangle((13, 21), (21, 20), (20, 26), 1.0)
    eR   = soft_triangle((13, 43), (21, 44), (20, 38), 1.0)
    pet  = np.maximum.reduce([ball, hd, eL, eR])
    img  = blend(img, pet, coat)
    img  = blend(img, 0.65*soft_ellipse(42, 32, 11, 14, 2.0)*ball, ruff)
    if parti:
        # Parti-color orange-and-white Pom!
        wh = np.maximum(soft_ellipse(44, 32, 13, 12, 2.5)*ball, soft_ellipse(30, 32, 6, 4.5, 2.8)*hd)
        img = blend(img, wh, (0.96, 0.95, 0.93))
    if mask_tips:
        # Dark sable ear tips & slight dark muzzle tip (classic orange-sable Pom)
        img = blend(img, 0.75*np.maximum(eL, eR), (0.14, 0.09, 0.06))
        img = blend(img, 0.55*soft_ellipse(30.5, 32, 3.0, 3.8, 2.5)*hd, (0.18, 0.12, 0.08))
    img = np.clip(img + pet[None]*(0.10*(0.45-(yy-28)/26.0)[None] + 0.05*smooth_noise(seed+10, 2.0)[None]), 0, 1)
    img = add_eyes(img, 25.5, 4.0, 1.9)
    img = blend(img, soft_ellipse(29.8, 32, 1.4, 1.7, 5.0), (0.04, 0.04, 0.04))
    img = blend(img, soft_ellipse(33.2, 32, 2.0, 2.2, 4.5), (0.90, 0.38, 0.46))
    return img

imgs16[0] = make_pom_new((0.90, 0.42, 0.10), (0.96, 0.74, 0.44), "indoor_dark", seed=1600)          # Bright red-orange Pom on dark indoor bg
imgs16[1] = make_pom_new((0.86, 0.54, 0.22), (0.95, 0.80, 0.56), "carpet", mask_tips=True, seed=1601) # Orange-sable Pom on carpet
imgs16[2] = make_pom_new((0.88, 0.45, 0.13), (0.95, 0.78, 0.52), "carpet", parti=True, seed=1602)     # Parti-color orange+white Pom
imgs16[3] = make_pom_new((0.46, 0.24, 0.12), (0.64, 0.42, 0.26), "sofa",   seed=1603)                 # Chocolate-brown fluffy Pom

# --- 4..7: 4 NEW Soft-Coated Wheaten Terrier scenes (soft silky fur, NO harsh noise!) ---
def make_wht_new(coat, bg, pose="front", seed=1604):
    img = make_bg(bg, seed)
    if pose == "running":
        tr = soft_ellipse(35, 34, 10.5, 16.5, 2.5)
        hd = np.maximum(soft_ellipse(21, 17, 7.5, 9.0, 2.6), soft_ellipse(25, 11, 5.5, 6.5, 2.6))
        er = soft_ellipse(22, 22, 6.5, 3.2, 3.0)
        tl = soft_ellipse(24, 51, 7.0, 2.8, 3.0, angle=0.2)
        lg = np.maximum.reduce([soft_ellipse(50, 20, 10, 3.6, 2.8, angle=0.3), soft_ellipse(50, 29, 10, 3.6, 2.8, angle=-0.2),
                                soft_ellipse(50, 44, 10, 3.8, 2.8, angle=-0.3), soft_ellipse(50, 52, 10, 3.8, 2.8, angle=0.2)])
        pet = np.maximum.reduce([tr, hd, er, tl, lg])
        img = blend(img, pet, coat)
        img = blend(img, er, tuple(c*0.78 for c in coat))
        img = np.clip(img + pet[None]*0.045*smooth_noise(seed+10, 2.2)[None], 0, 1)
        img = blend(img, soft_ellipse(24.0, 6.5, 2.4, 2.4, 5.0), (0.04, 0.04, 0.04))
        return img
    sc = 1.15 if pose == "closeup" else 0.95
    cy = 27.0
    body = soft_ellipse(55, 32, 20*sc, 19*sc, 2.4)
    head = np.maximum(soft_ellipse(cy-4*sc, 32, 10.5*sc, 12.0*sc, 2.5), soft_ellipse(cy+8*sc, 32, 12.5*sc, 10.5*sc, 2.5))
    eL   = soft_ellipse(cy-2*sc, 32-13.5*sc, 10.0*sc, 4.5*sc, 2.8, angle=0.18)
    eR   = soft_ellipse(cy-2*sc, 32+13.5*sc, 10.0*sc, 4.5*sc, 2.8, angle=-0.18)
    pet  = np.maximum.reduce([body, head, eL, eR])
    img  = blend(img, pet, coat)
    img  = blend(img, np.maximum(eL, eR), tuple(c*0.80 for c in coat))
    img  = blend(img, 0.45*soft_ellipse(cy-1*sc, 32, 2.5*sc, 9.5*sc, 2.5)*head, tuple(c*0.64 for c in coat))
    img  = np.clip(img + pet[None]*(0.11*(0.45-(yy-cy)/26.0)[None] + 0.045*smooth_noise(seed+10, 2.2)[None]), 0, 1)
    for sgn in [-1, 1]:
        img = blend(img, soft_ellipse(cy-0.5*sc, 32+sgn*4.8*sc, 1.5*sc, 1.8*sc, 4.0), (0.09, 0.07, 0.05))
    img = blend(img, soft_ellipse(cy+7.5*sc, 32, 3.6*sc, 4.3*sc, 5.0), (0.04, 0.04, 0.04))
    return img

imgs16[4] = make_wht_new((0.88, 0.82, 0.66), "grass",       "front",   1604)  # Pale oatmeal Wheaten on grass
imgs16[5] = make_wht_new((0.87, 0.80, 0.63), "grass",       "running", 1605)  # Running side-view Wheaten on grass
imgs16[6] = make_wht_new((0.89, 0.83, 0.67), "carpet",      "closeup", 1606)  # Pale blonde Wheaten closeup on carpet
imgs16[7] = make_wht_new((0.84, 0.79, 0.68), "indoor_dark", "front",   1607)  # Silver-cream Wheaten on dark indoor bg

# --- 8..9: 2 Shiba Inu confirmations ---
def make_shiba_new(coat, bg, seed):
    img = make_bg(bg, seed)
    body = soft_ellipse(54, 32, 19, 17, 4.0)
    head = soft_ellipse(28, 32, 12.5, 13.5, 4.0)
    eL   = soft_triangle((6, 15), (22, 18), (19, 28), 0.9)
    eR   = soft_triangle((6, 49), (22, 46), (19, 36), 0.9)
    pet  = np.maximum.reduce([body, head, eL, eR])
    img  = blend(img, pet, coat)
    wh   = np.maximum.reduce([
        soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2)*head, soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2)*head,
        soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5)*head, soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0)*body,
        soft_ellipse(23.0, 26.8, 1.6, 2.0, 4.0)*head, soft_ellipse(23.0, 37.2, 1.6, 2.0, 4.0)*head
    ])
    img  = blend(img, wh, (0.96, 0.94, 0.90))
    img  = np.clip(img + pet[None]*(0.11*(0.45-(yy-28)/26.0)[None] + 0.03*smooth_noise(seed+10, 2.6)[None]), 0, 1)
    img  = add_eyes(img, 26.5, 5.2, 1.9)
    img  = blend(img, soft_ellipse(33.2, 32, 2.2, 2.7, 5.0), (0.04, 0.04, 0.04))
    return img

imgs16[8] = make_shiba_new((0.80, 0.43, 0.14), "grass", 1608)
imgs16[9] = make_shiba_new((0.68, 0.35, 0.14), "field", 1609)

# --- 10..12: Group A {0:Birman, 3:Ragdoll, 4:Siamese} confirmation ---
# 10: Birman
img10 = make_bg("carpet", 1610)
p10 = np.maximum.reduce([soft_ellipse(54,32,20,21,3.0), soft_ellipse(29,32,13.5,14.5,3.5),
                         soft_triangle((10,18),(22,17),(19,27),1.0), soft_triangle((10,46),(22,47),(19,37),1.0)])
img10 = blend(img10, p10, (0.86, 0.80, 0.71))
img10 = blend(img10, soft_ellipse(48,32,12,14,2.5)*p10, (0.94, 0.92, 0.89))
img10 = blend(img10, np.maximum(soft_triangle((10,18),(22,17),(19,27),1.0), soft_triangle((10,46),(22,47),(19,37),1.0)), (0.18, 0.13, 0.10))
img10 = blend(img10, soft_ellipse(30,32,9.5,10.5,2.2)*soft_ellipse(29,32,13.5,14.5,3.5), (0.21, 0.15, 0.11))
img10 = np.clip(img10 + p10[None]*0.04*smooth_noise(1620, 2.3)[None], 0, 1)
img10 = add_eyes(img10, 27.5, 5.5, 2.6, (0.22, 0.56, 0.94))
img10 = blend(img10, soft_ellipse(33.5,32,1.6,2.1,5.0), (0.12, 0.09, 0.08))
imgs16[10] = img10

# 11: Ragdoll (bright ivory + inverted-V white face blaze + soft grey-seal ears + vivid blue eyes!)
img11 = make_bg("sofa", 1611)
hd11 = soft_ellipse(29,32,14.0,15.5,3.2)
e11 = np.maximum(soft_triangle((10,17),(22,16),(19,27),1.0), soft_triangle((10,47),(22,48),(19,37),1.0))
p11 = np.maximum.reduce([soft_ellipse(54,32,21,22,2.8), hd11, e11])
img11 = blend(img11, p11, (0.94, 0.92, 0.90))
img11 = blend(img11, e11, (0.35, 0.31, 0.28))
img11 = blend(img11, np.maximum(soft_ellipse(24.5,24.5,6.5,6.5,2.5), soft_ellipse(24.5,39.5,6.5,6.5,2.5))*hd11, (0.40, 0.35, 0.32))
img11 = blend(img11, soft_triangle((22,32),(39,21),(39,43),1.8)*hd11, (0.97, 0.96, 0.95))
img11 = np.clip(img11 + p11[None]*0.04*smooth_noise(1621, 2.3)[None], 0, 1)
img11 = add_eyes(img11, 27.5, 5.8, 2.7, (0.25, 0.64, 0.98))
img11 = blend(img11, soft_ellipse(33.5,32,1.5,1.9,5.0), (0.86, 0.62, 0.62))
imgs16[11] = img11

# 12: Siamese (sleek dark seal mask, huge tall dark pointed ears, narrow wedge face, fawn-dark body!)
img12 = make_bg("indoor_dark", 1612)
hd12 = np.maximum(soft_triangle((42,32),(18,20),(18,44),2.5), soft_ellipse(28,32,11.0,10.5,4.0))
e12 = np.maximum(soft_triangle((5,12),(23,17),(19,29),0.9), soft_triangle((5,52),(23,47),(19,35),0.9))
p12 = np.maximum.reduce([soft_ellipse(56,32,19,15,3.8), hd12, e12])
img12 = blend(img12, p12, (0.68, 0.60, 0.50))
img12 = blend(img12, e12, (0.10, 0.08, 0.07))
img12 = blend(img12, soft_ellipse(29.5,32,10.0,9.5,2.4)*hd12, (0.11, 0.08, 0.07))
img12 = np.clip(img12 + p12[None]*0.03*smooth_noise(1622, 2.6)[None], 0, 1)
img12 = add_eyes(img12, 27.0, 5.2, 2.4, (0.16, 0.54, 0.98))
img12 = blend(img12, soft_ellipse(34.5,32,1.5,1.8,5.0), (0.08, 0.06, 0.06))
imgs16[12] = img12

# --- 13..15: Group D {5:GSP, 6:Staffie, 8:Leonberger} confirmation ---
# 13: GSP
img13 = make_bg("field", 1613)
b13 = soft_ellipse(54,32,20,18,3.8)
h13 = np.maximum(soft_ellipse(25,32,10.0,9.5,4.0), soft_ellipse(33,32,7.5,6.2,4.0))
e13 = np.maximum(soft_ellipse(29,20.5,10.5,4.5,3.8,angle=0.15), soft_ellipse(29,43.5,10.5,4.5,3.8,angle=-0.15))
p13 = np.maximum.reduce([b13, h13, e13])
img13 = blend(img13, b13, (0.89, 0.88, 0.86))
rng13 = np.random.default_rng(16130)
t13 = np.zeros((H, W_im))
for _ in range(95):
    sy, sx = rng13.uniform(35, 63), rng13.uniform(12, 52)
    t13 = np.maximum(t13, np.exp(-(((yy-sy)/1.6)**2 + ((xx-sx)/1.6)**2)))
img13 = blend(img13, np.maximum(0.85*t13*b13, soft_ellipse(54,23,9,8,3.0)*b13), (0.27, 0.17, 0.12))
img13 = blend(img13, np.maximum(h13, e13), (0.28, 0.17, 0.12))
img13 = add_eyes(img13, 25.0, 4.6, 1.8, (0.36, 0.23, 0.10))
img13 = blend(img13, soft_ellipse(36.0,32,2.6,3.2,5.0), (0.18, 0.10, 0.08))
imgs16[13] = img13

# 14: Staffie (solid dark charcoal-brindle muscular short-haired dog on grass, NO huge cat-like white bib!)
img14 = make_bg("grass", 1614)
b14 = soft_ellipse(55,32,20,21,4.0)
h14 = soft_ellipse(28,32,12.5,16.5,4.2)
e14 = np.maximum(soft_triangle((15,14),(24,18),(20,26),1.2), soft_triangle((15,50),(24,46),(20,38),1.2))
p14 = np.maximum.reduce([b14, h14, e14])
img14 = blend(img14, p14, (0.20, 0.19, 0.20))
st14 = (0.5 + 0.5*np.sin(2*np.pi*xx/5.0 + 0.6*yy/4.0))**2
img14 = blend(img14, 0.40*st14*p14, (0.34, 0.25, 0.18))
# Tiny subtle white chest star (NOT huge cat bib!)
img14 = blend(img14, soft_ellipse(53,32,5.0,3.5,3.5)*b14, (0.88, 0.87, 0.86))
img14 = np.clip(img14 + p14[None]*(0.10*(0.45-(yy-28)/26.0)[None] + 0.03*smooth_noise(1624, 2.5)[None]), 0, 1)
img14 = add_eyes(img14, 26.0, 6.2, 1.9, (0.22, 0.14, 0.09))
img14 = blend(img14, soft_ellipse(32.5,32,2.6,3.6,5.0), (0.05, 0.05, 0.05))
img14 = blend(img14, soft_ellipse(37.5,32,2.6,6.0,4.0)*h14, (0.76, 0.35, 0.40))
imgs16[14] = img14

# 15: Leonberger (giant golden-tan fluffy lion mane + bold black face mask + dark floppy ears on grass!)
img15 = make_bg("grass", 1615)
b15 = soft_ellipse(53,32,22,23,2.4)
h15 = soft_ellipse(27,32,13.0,14.0,3.0)
e15 = np.maximum(soft_ellipse(29,18.0,10.0,4.8,3.0,angle=0.18), soft_ellipse(29,46.0,10.0,4.8,3.0,angle=-0.18))
p15 = np.maximum.reduce([b15, h15, e15])
img15 = blend(img15, p15, (0.72, 0.49, 0.22))
img15 = blend(img15, 0.70*soft_ellipse(43,32,12,17,2.0)*b15, (0.80, 0.59, 0.30))
img15 = blend(img15, e15, (0.14, 0.10, 0.08))
bm15 = np.maximum(soft_ellipse(32.5,32,8.0,7.2,2.5), soft_ellipse(25.5,32,4.8,8.8,2.3))*h15
img15 = blend(img15, bm15, (0.08, 0.07, 0.07))
img15 = np.clip(img15 + p15[None]*(0.10*(0.45-(yy-28)/26.0)[None] + 0.06*smooth_noise(1625, 1.8, 0.7, 2.0)[None]), 0, 1)
img15 = add_eyes(img15, 25.5, 5.2, 1.8, (0.24, 0.14, 0.07))
img15 = blend(img15, soft_ellipse(34.0,32,2.8,3.4,5.0), (0.04, 0.04, 0.04))
imgs16[15] = img15

imgs16_std = (imgs16 - 0.5) / 0.25
np.save("/work/probe16.npy", imgs16_std.reshape(16, -1))
print("\nSaved /work/probe16.npy with mean std:", round(float(imgs16_std.std(axis=(1,2,3)).mean()), 3))
