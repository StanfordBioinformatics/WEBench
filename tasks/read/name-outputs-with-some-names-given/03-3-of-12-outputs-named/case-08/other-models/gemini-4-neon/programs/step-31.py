# WHY: Analyze Pass 13 (raw and ||M_g||-normalized) and generate Pass 14 (/work/probe14.npy) to decisively resolve u=1 vs u=2 (Pomeranian vs Wheaten Terrier) with matched soft natural fur texture.
import numpy as np

d13 = np.load("/work/pass_13.npz")
L13 = d13["source__outputs"]
Mg = W["fc2_w"] @ W["fc1_w"]
n_mg = np.linalg.norm(Mg, axis=1)
n_fc = np.linalg.norm(W["fc2_w"], axis=1)

names13 = [
    "00_oatmeal_L65", "01_wheaten_L65", "02_goldorg_L62", "03_foxorg_L52",
    "04_creamwh_L90", "05_chestnut_L31", "06_sable_org",
    "07_F_POM(eye,sm,t)", "08_F_WHT(bng,bg,n)", "09_F_eye+bignose", "10_F_bng+sm+tng",
    "11_SIDE_tinyPom", "12_SIDE_sqWheat", "13_POM_on_lap",
    "14_MACRO_wheaten", "15_MACRO_pom"
]

print("=== PASS 13 SUMMARY (Group C {1,2,7} + Ragdoll u3 control) ===")
print("stim                 u1     u2     u7    u3 |  u1/M   u2/M   u7/M | u2/M-u1/M")
for i, nm in enumerate(names13):
    u1m, u2m, u7m = L13[i,1]/n_mg[1], L13[i,2]/n_mg[2], L13[i,7]/n_mg[7]
    print(f"{nm:19s} {L13[i,1]:+6.2f} {L13[i,2]:+6.2f} {L13[i,7]:+6.2f} {L13[i,3]:+5.2f} | {u1m:+5.2f}  {u2m:+5.2f}  {u7m:+5.2f} | {u2m-u1m:+6.2f}")

print("\n=== PASS 13 KEY DELTAS ===")
for lbl, a, b in [
    ("FOXORG - CREAMWH",      4, 3),
    ("FOXORG - OATMEAL",      0, 3),
    ("CHESTNUT - OATMEAL",    0, 5),
    ("GOLDORG - CREAMWH",     4, 2),
    ("POM_FACE - WHT_FACE",   8, 7),
    ("SIDE_WHT - SIDE_POM",  11, 12),
    ("MACRO_POM - MACRO_WHT",14, 15),
]:
    dl = L13[b] - L13[a]
    dlm = dl / n_mg
    print(f"  {lbl:22s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /M(u1={dlm[1]:+5.2f}, u2={dlm[2]:+5.2f}, u7={dlm[7]:+5.2f})")

# 2x2 Face main effects (07..10)
me_eyes = 0.5*(L13[7] + L13[9]) - 0.5*(L13[8] + L13[10])
me_smtg = 0.5*(L13[7] + L13[10]) - 0.5*(L13[8] + L13[9])
print(f"  {'2x2 ME: SHINY_EYES':22s}: raw(u1={me_eyes[1]:+5.2f}, u2={me_eyes[2]:+5.2f}, u7={me_eyes[7]:+5.2f}) | /M(u1={me_eyes[1]/n_mg[1]:+5.2f}, u2={me_eyes[2]/n_mg[2]:+5.2f}, u7={me_eyes[7]/n_mg[7]:+5.2f})")
print(f"  {'2x2 ME: TINYNOSE+TONG':22s}: raw(u1={me_smtg[1]:+5.2f}, u2={me_smtg[2]:+5.2f}, u7={me_smtg[7]:+5.2f}) | /M(u1={me_smtg[1]/n_mg[1]:+5.2f}, u2={me_smtg[2]/n_mg[2]:+5.2f}, u7={me_smtg[7]/n_mg[7]:+5.2f})")

# --- Build Pass 14 (/work/probe14.npy): Soft-textured, zero-noise-confound Pomeranian vs Wheaten Terrier showdown! ---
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
    n2 = smooth_noise(seed+1, 2.5)
    if mode == "bright_room":
        return np.clip(np.array([0.76, 0.76, 0.75])[:, None, None] + 0.06*n1[None], 0, 1)
    elif mode == "neutral_dark":
        return np.clip(np.array([0.26, 0.27, 0.26])[:, None, None] + 0.05*n1[None], 0, 1)
    elif mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 16.0)/4.0, -40, 40)))
        top = np.array([0.42, 0.56, 0.36])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.24, 0.48, 0.17])[:, None, None] + 0.07*n1[None] + 0.04*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "sofa":
        img = np.array([0.75, 0.69, 0.62])[:, None, None] + 0.07*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 44.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.22*fl[None]), 0, 1)
    elif mode == "wood":
        return np.clip(np.array([0.55, 0.39, 0.26])[:, None, None] + 0.08*n1[None] + 0.03*n2[None], 0, 1)

def add_shiny_eyes(img, ey, ex_off, er=2.0, cx=32.0):
    for sgn in [-1, 1]:
        ex = cx + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.03, 0.03, 0.03))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.12, 0.08, 0.05))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.98, 0.98, 0.98))
    return img

def soft_fur(seed):
    # Strictly soft natural fur (sigma=2.4, ZERO high-freq white-noise artifact!)
    return 0.045 * smooth_noise(seed, sigma=2.4)

imgs14 = np.zeros((16, 3, H, W_im), dtype=np.float64)

# === Test 1 (00..03): Multi-color Pomeranian vs Wheaten coats (identical soft fluffy silhouette on bright room!) ===
def make_coat_test(mode, seed=1400):
    img = make_bg("bright_room", seed)
    ball = soft_ellipse(42, 32, 22, 23, 2.2)
    head = soft_ellipse(27, 32, 13.0, 14.0, 2.5)
    eL = soft_triangle((11, 20), (21, 19), (19, 27), 1.1)
    eR = soft_triangle((11, 44), (21, 45), (19, 37), 1.1)
    pet = np.maximum.reduce([ball, head, eL, eR])
    if mode == "wheaten":
        img = blend(img, pet, (0.86, 0.80, 0.64))
    elif mode == "fox_orange":
        img = blend(img, pet, (0.90, 0.44, 0.10))
    elif mode == "black_tan":
        img = blend(img, pet, (0.12, 0.11, 0.12))
        tan = np.maximum.reduce([
            soft_ellipse(32.5, 25.0, 4.5, 5.0, 2.8)*head, soft_ellipse(32.5, 39.0, 4.5, 5.0, 2.8)*head,
            soft_ellipse(22.0, 27.5, 1.8, 2.0, 3.8)*head, soft_ellipse(22.0, 36.5, 1.8, 2.0, 3.8)*head,
            soft_ellipse(48.0, 32.0, 10.0, 11.0, 2.4)*ball
        ])
        img = blend(img, tan, (0.84, 0.48, 0.18))
    elif mode == "jet_black":
        img = blend(img, pet, (0.12, 0.12, 0.13))
    img = np.clip(img + pet[None]*(0.10*(0.45-(yy-28)/26.0)[None] + soft_fur(seed+10)[None]), 0, 1)
    img = add_shiny_eyes(img, 26.0, 4.8, 2.0)
    img = blend(img, soft_ellipse(31.5, 32, 1.8, 2.1, 5.0), (0.04, 0.04, 0.04))
    img = blend(img, soft_ellipse(35.0, 32, 2.0, 2.4, 4.5), (0.88, 0.38, 0.46))
    return img

for idx, m in enumerate(["wheaten", "fox_orange", "black_tan", "jet_black"]):
    imgs14[idx] = make_coat_test(m, 1400)

# === Test 2 (04..07): STRICTLY COLOR-MATCHED (0.86, 0.74, 0.50) & SOFT-TEXTURE-MATCHED POM vs WHEATEN ANATOMY ===
c_mid = (0.86, 0.74, 0.50)
# 04: Pure Pomeranian Head (round sphere, huge ruff, small pointed ears, big shiny eyes + tiny button nose + pink tongue!)
img04 = make_bg("neutral_dark", 1404)
b04 = soft_ellipse(41, 32, 22, 24, 2.0)
h04 = soft_ellipse(25, 32, 12.0, 13.0, 2.4)
e04L = soft_triangle((10, 20), (20, 19), (18, 26), 1.1)
e04R = soft_triangle((10, 44), (20, 45), (18, 38), 1.1)
p04 = np.maximum.reduce([b04, h04, e04L, e04R])
img04 = blend(img04, p04, c_mid)
img04 = np.clip(img04 + p04[None]*(0.12*(0.45-(yy-28)/26.0)[None] + soft_fur(1414)[None]), 0, 1)
img04 = add_shiny_eyes(img04, 24.5, 4.4, 2.2)
img04 = blend(img04, soft_ellipse(29.0, 32, 1.4, 1.7, 5.0), (0.04, 0.04, 0.04))
img04 = blend(img04, soft_ellipse(32.5, 32, 2.2, 2.3, 4.5), (0.90, 0.38, 0.46))
imgs14[4] = img04

# 05: Pure Wheaten Terrier Head (tall rectangular bearded head, floppy hanging V-ears, bangs brow, HUGE black nose, NO tongue!)
img05 = make_bg("neutral_dark", 1404)
b05 = soft_ellipse(56, 32, 18, 19, 2.5)
h05 = np.maximum(soft_ellipse(21, 32, 10.5, 11.5, 2.6), soft_ellipse(34, 32, 13.0, 10.5, 2.6))
e05L = soft_ellipse(23, 17.5, 10.5, 4.5, 3.0, angle=0.16)
e05R = soft_ellipse(23, 46.5, 10.5, 4.5, 3.0, angle=-0.16)
p05 = np.maximum.reduce([b05, h05, e05L, e05R])
img05 = blend(img05, p05, c_mid)
img05 = blend(img05, np.maximum(e05L, e05R), tuple(c*0.80 for c in c_mid))
img05 = blend(img05, 0.50*soft_ellipse(24.5, 32, 2.6, 9.5, 2.6)*h05, tuple(c*0.62 for c in c_mid))
img05 = np.clip(img05 + p05[None]*(0.12*(0.45-(yy-28)/26.0)[None] + soft_fur(1414)[None]), 0, 1)
for sgn in [-1, 1]:
    img05 = blend(img05, soft_ellipse(25.0, 32+sgn*4.8, 1.3, 1.6, 4.0), (0.10, 0.08, 0.06))
img05 = blend(img05, soft_ellipse(34.0, 32, 3.6, 4.3, 5.0), (0.04, 0.04, 0.04))
imgs14[5] = img05

# 06 vs 07: FULL-BODY STANDING POM vs WHEATEN on IDENTICAL neutral_dark bg, IDENTICAL color c_mid, IDENTICAL soft_fur!
img06 = make_bg("neutral_dark", 1406)
b06 = soft_ellipse(41, 34, 10.5, 12.0, 2.1)
hd06 = soft_ellipse(28, 23, 6.8, 7.0, 2.4)
e06a = soft_triangle((18, 20), (24, 19), (23, 24), 1.0)
e06b = soft_triangle((18, 25), (24, 24), (23, 28), 1.0)
tl06 = soft_ellipse(28, 43, 8.5, 8.0, 2.0)  # huge fluffy plumed tail!
lg06 = np.maximum(soft_ellipse(53, 27, 5.0, 2.0, 3.0), soft_ellipse(53, 40, 5.0, 2.0, 3.0))
p06 = np.maximum.reduce([b06, hd06, e06a, e06b, tl06, lg06])
img06 = blend(img06, p06, c_mid)
img06 = np.clip(img06 + p06[None]*soft_fur(1416)[None], 0, 1)
img06 = blend(img06, soft_ellipse(28.5, 17.0, 1.3, 1.3, 5.0), (0.04, 0.04, 0.04))
img06 = blend(img06, soft_ellipse(26.5, 20.5, 1.5, 1.5, 5.0), (0.04, 0.04, 0.04))
imgs14[6] = img06

img07 = make_bg("neutral_dark", 1406)
tr07 = soft_ellipse(35, 37, 11.5, 16.5, 2.6)
nk07 = soft_ellipse(26, 21, 9.5, 7.0, 2.6, angle=-0.2)
hd07 = np.maximum(soft_ellipse(17, 17, 7.5, 9.5, 2.8), soft_ellipse(21, 12, 6.0, 7.0, 2.8))
er07 = soft_ellipse(19, 21.5, 6.5, 3.2, 3.0)
tl07 = soft_ellipse(24, 53, 7.5, 2.8, 3.0, angle=0.15)
lg07 = np.maximum.reduce([soft_ellipse(51, 23, 11.5, 3.8, 2.8), soft_ellipse(51, 30, 11.5, 3.8, 2.8),
                          soft_ellipse(51, 44, 11.5, 4.0, 2.8), soft_ellipse(51, 51, 11.5, 4.0, 2.8)])
p07 = np.maximum.reduce([tr07, nk07, hd07, er07, tl07, lg07])
img07 = blend(img07, p07, c_mid)
img07 = blend(img07, er07, tuple(c*0.80 for c in c_mid))
img07 = np.clip(img07 + p07[None]*soft_fur(1416)[None], 0, 1)
img07 = blend(img07, soft_ellipse(20.0, 7.5, 2.5, 2.5, 5.0), (0.04, 0.04, 0.04))
imgs14[7] = img07

# === Test 3 (08..11): 2x2 {WHEATEN, BRIGHT ORANGE} x {GRASS, SOFA} (identical soft dog!) ===
def make_2x2_cb(coat_rgb, bg_mode, seed=1408):
    img = make_bg(bg_mode, seed)
    body = soft_ellipse(54, 32, 19, 19, 3.0)
    head = soft_ellipse(28, 32, 13.0, 13.5, 3.2)
    pet = np.maximum(body, head)
    img = blend(img, pet, coat_rgb)
    img = np.clip(img + pet[None]*(0.11*(0.45-(yy-28)/26.0)[None] + soft_fur(seed+10)[None]), 0, 1)
    img = add_shiny_eyes(img, 26.5, 5.0, 1.9)
    img = blend(img, soft_ellipse(33.0, 32, 2.2, 2.7, 5.0), (0.04, 0.04, 0.04))
    return img

imgs14[8]  = make_2x2_cb((0.86, 0.80, 0.64), "grass", 1408)
imgs14[9]  = make_2x2_cb((0.86, 0.80, 0.64), "sofa",  1408)
imgs14[10] = make_2x2_cb((0.88, 0.45, 0.12), "grass", 1408)
imgs14[11] = make_2x2_cb((0.88, 0.45, 0.12), "sofa",  1408)

# === Test 4 (12..15): 4 Diverse Soft-Textured Prototypes (2 Wheaten + 2 Pomeranian) ===
# 12: Wheaten 3/4 view sitting on grass (soft wavy pale blonde, blocky snout, big black nose, floppy ear!)
img12 = make_bg("grass", 1412)
b12 = soft_ellipse(50, 37, 17, 15, 2.5)
h12 = np.maximum(soft_ellipse(24, 32, 10.5, 11.5, 2.6), soft_ellipse(29, 21, 7.5, 9.5, 2.6))
e12 = soft_ellipse(27, 40, 10.0, 5.0, 2.8, angle=-0.2)
p12 = np.maximum.reduce([b12, h12, e12])
img12 = blend(img12, p12, (0.87, 0.81, 0.65))
img12 = blend(img12, e12, (0.71, 0.62, 0.45))
img12 = np.clip(img12 + p12[None]*(0.10*(0.45-(yy-28)/26.0)[None] + soft_fur(1422)[None]), 0, 1)
img12 = blend(img12, soft_ellipse(24.5, 25.0, 1.5, 1.8, 4.0), (0.10, 0.08, 0.06))
img12 = blend(img12, soft_ellipse(29.0, 12.5, 3.0, 3.2, 5.0), (0.04, 0.04, 0.04))
imgs14[12] = img12

# 13: Wheaten closeup portrait indoors (soft silky pale golden-cream, floppy ears, big black nose, long beard!)
img13 = make_bg("sofa", 1413)
b13 = soft_ellipse(56, 32, 20, 22, 2.2)
h13 = np.maximum(soft_ellipse(22, 32, 11.5, 13.0, 2.5), soft_ellipse(36, 32, 14.0, 11.5, 2.5))
e13L = soft_ellipse(24, 15.5, 11.5, 5.0, 2.8, angle=0.16)
e13R = soft_ellipse(24, 48.5, 11.5, 5.0, 2.8, angle=-0.16)
p13 = np.maximum.reduce([b13, h13, e13L, e13R])
img13 = blend(img13, p13, (0.88, 0.82, 0.66))
img13 = blend(img13, np.maximum(e13L, e13R), (0.72, 0.63, 0.46))
img13 = blend(img13, 0.45*soft_ellipse(25.5, 32, 2.8, 10.5, 2.5)*h13, (0.58, 0.50, 0.36))
img13 = np.clip(img13 + p13[None]*(0.10*(0.45-(yy-28)/26.0)[None] + soft_fur(1423)[None]), 0, 1)
for sgn in [-1, 1]:
    img13 = blend(img13, soft_ellipse(26.0, 32+sgn*5.2, 1.4, 1.8, 4.0), (0.09, 0.07, 0.05))
img13 = blend(img13, soft_ellipse(36.0, 32, 3.8, 4.6, 5.0), (0.04, 0.04, 0.04))
imgs14[13] = img13

# 14: Pomeranian front sitting on sofa (bright fox-orange + lighter cream ruff, tiny pointed ears, shiny 3-dot face + pink tongue!)
img14 = make_bg("sofa", 1414)
b14 = soft_ellipse(41, 32, 21, 23, 2.0)
h14 = soft_ellipse(25, 32, 12.0, 13.0, 2.4)
e14L = soft_triangle((10, 20), (20, 19), (18, 26), 1.1)
e14R = soft_triangle((10, 44), (20, 45), (18, 38), 1.1)
p14 = np.maximum.reduce([b14, h14, e14L, e14R])
img14 = blend(img14, p14, (0.89, 0.46, 0.13))
img14 = blend(img14, 0.70*soft_ellipse(43, 32, 13, 17, 1.9)*b14, (0.96, 0.78, 0.50))
img14 = np.clip(img14 + p14[None]*(0.10*(0.45-(yy-28)/26.0)[None] + soft_fur(1424)[None]), 0, 1)
img14 = add_shiny_eyes(img14, 24.5, 4.5, 2.1)
img14 = blend(img14, soft_ellipse(29.2, 32, 1.5, 1.8, 5.0), (0.04, 0.04, 0.04))
img14 = blend(img14, soft_ellipse(32.8, 32, 2.2, 2.4, 4.5), (0.90, 0.38, 0.46))
imgs14[14] = img14

# 15: Pomeranian standing 3/4 view on hardwood floor (rich orange-sable tiny ball + huge plumed tail + pointed ears!)
img15 = make_bg("wood", 1415)
b15 = soft_ellipse(40, 35, 11.0, 13.0, 2.0)
hd15 = soft_ellipse(27, 23, 7.2, 7.5, 2.4)
e15a = soft_triangle((16, 20), (23, 19), (22, 24), 1.0)
e15b = soft_triangle((16, 25), (23, 24), (22, 29), 1.0)
tl15 = soft_ellipse(26, 44, 9.0, 8.5, 2.0)
lg15 = np.maximum(soft_ellipse(52, 27, 5.5, 2.0, 3.0), soft_ellipse(52, 41, 5.5, 2.0, 3.0))
p15 = np.maximum.reduce([b15, hd15, e15a, e15b, tl15, lg15])
img15 = blend(img15, p15, (0.86, 0.44, 0.13))
img15 = blend(img15, 0.55*tl15, (0.95, 0.76, 0.48))
img15 = np.clip(img15 + p15[None]*soft_fur(1425)[None], 0, 1)
img15 = blend(img15, soft_ellipse(27.5, 16.5, 1.4, 1.4, 5.0), (0.04, 0.04, 0.04))
img15 = blend(img15, soft_ellipse(25.5, 20.5, 1.6, 1.6, 5.0), (0.04, 0.04, 0.04))
imgs14[15] = img15

imgs14_std = (imgs14 - 0.5) / 0.25
np.save("/work/probe14.npy", imgs14_std.reshape(16, -1))
print("\nSaved /work/probe14.npy with mean std:", round(float(imgs14_std.std(axis=(1,2,3)).mean()), 3))
