# WHY: Check M_g row norms across all 12 units and generate Pass 13 (/work/probe13.npy) to decisively separate u=1 and u=2 (Pomeranian vs Wheaten Terrier) without luminance-contrast confounds.
import numpy as np

M_g = W["fc2_w"] @ W["fc1_w"]
M_g_c = M_g - M_g.mean(axis=0, keepdims=True)
print("Row norms in fc2_w vs M_g vs centered M_g:")
for u in range(12):
    print(f"  u={u:2d}: ||fc2||={np.linalg.norm(W['fc2_w'][u]):.3f}, ||M_g||={np.linalg.norm(M_g[u]):.3f}, ||M_g_c||={np.linalg.norm(M_g_c[u]):.3f}")

# --- Build Pass 13 (/work/probe13.npy) ---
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
    if mode == "dark_neutral":
        return np.clip(np.array([0.22, 0.23, 0.22])[:, None, None] + 0.05*n1[None], 0, 1)
    elif mode == "neutral_mid":
        return np.clip(np.array([0.45, 0.45, 0.44])[:, None, None] + 0.06*n1[None], 0, 1)
    elif mode == "sofa":
        img = np.array([0.74, 0.69, 0.63])[:, None, None] + 0.07*n1[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 44.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.20*fl[None]), 0, 1)
    elif mode == "grass":
        gm = 1.0 / (1.0 + np.exp(np.clip(-(yy - 16.0)/4.0, -40, 40)))
        top = np.array([0.42, 0.56, 0.36])[:, None, None] + 0.08*n1[None]
        bot = np.array([0.24, 0.48, 0.17])[:, None, None] + 0.07*n1[None] + 0.05*n2[None]
        return np.clip(top*(1-gm[None]) + bot*gm[None], 0, 1)
    elif mode == "lap":
        # Warm sweater/jeans indoor lap background
        return np.clip(np.array([0.42, 0.46, 0.56])[:, None, None] + 0.08*n1[None] + 0.03*n2[None], 0, 1)

def curly_shaggy(seed):
    return 0.6*smooth_noise(seed, 1.4, 0.55, 2.7) + 0.4*smooth_noise(seed+1, 1.8, 1.3, 1.3)

def radial_fluff(cy, cx, seed):
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    spokes = np.sin(18*ang + 1.4*smooth_noise(seed, 4.0)) * np.exp(-((rad-15.0)/11.0)**2)
    return 0.45*spokes + 0.55*smooth_noise(seed+1, 1.15)

def add_shiny_eyes(img, ey=26.5, ex_off=5.0, er=2.1):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.03, 0.03, 0.03))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.12, 0.08, 0.05))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.7, 0.7, 6.0), (0.98, 0.98, 0.98))
    return img

def make_sat_dog(coat_rgb, sable_outer=False, seed=1300):
    # Dark neutral bg so EVERY coat color (wheaten, golden, orange, chestnut, white) has strong positive contrast!
    img = make_bg("dark_neutral", seed)
    body = soft_ellipse(54, 32, 19, 19, 3.2)
    head = soft_ellipse(28, 32, 13.0, 14.0, 3.5)
    pet = np.maximum(body, head)
    img = blend(img, pet, coat_rgb)
    if sable_outer:
        rim = np.clip(pet * (1.0 - soft_ellipse(30, 32, 11, 12, 2.0)), 0, 1) * 0.75
        img = blend(img, rim, (0.12, 0.09, 0.07))
    shade = 0.12*(0.45 - (yy-28.0)/26.0) - 0.07*(((xx-32.0)/24.0)**2)
    fur = 0.06 * smooth_noise(seed+10, 1.6)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)
    img = add_shiny_eyes(img, 26.5, 5.2, 1.9)
    img = blend(img, soft_ellipse(33.5, 32, 2.2, 2.7, 5.0), (0.04, 0.04, 0.04))
    return img

imgs13 = np.zeros((16, 3, H, W_im), dtype=np.float64)
# 0..6: Dark-bg hue/saturation sweep (NO isoluminance confound!)
imgs13[0] = make_sat_dog((0.72, 0.67, 0.56), False, 1300)  # Desat pale oatmeal-wheaten (L=0.65)
imgs13[1] = make_sat_dog((0.80, 0.69, 0.46), False, 1300)  # Warm wheaten-blonde (L=0.65)
imgs13[2] = make_sat_dog((0.92, 0.64, 0.30), False, 1300)  # Bright golden-orange (L=0.62)
imgs13[3] = make_sat_dog((0.96, 0.48, 0.12), False, 1300)  # Saturated fox orange-red (L=0.52)
imgs13[4] = make_sat_dog((0.94, 0.91, 0.84), False, 1300)  # Pure bright cream-white (L=0.90)
imgs13[5] = make_sat_dog((0.60, 0.25, 0.08), False, 1300)  # Deep chestnut-mahogany red (L=0.31)
imgs13[6] = make_sat_dog((0.84, 0.50, 0.18), True,  1300)  # Dark-sable tipped orange puffball!

# 7..10: STRICTLY COLOR-MATCHED 2x2 FACE FACTORIAL! (Identical warm cream-gold dog, identical head/bg/fur!)
def make_face_2x2(shiny_eyes, big_nose, tongue, seed=1307):
    img = make_bg("dark_neutral", seed)
    body = soft_ellipse(54, 32, 20, 20, 2.8)
    head = soft_ellipse(28, 32, 13.5, 14.0, 3.0)
    pet = np.maximum(body, head)
    coat = (0.86, 0.72, 0.48)
    img = blend(img, pet, coat)
    shade = 0.12*(0.45 - (yy-28.0)/26.0) - 0.07*(((xx-32.0)/24.0)**2)
    img = np.clip(img + pet[None]*(shade[None] + 0.07*smooth_noise(seed+10, 1.5)[None]), 0, 1)
    if shiny_eyes:
        img = add_shiny_eyes(img, 26.0, 4.8, 2.2)
    else:
        # Shaggy overhanging bangs shadow completely obscuring eyes!
        img = blend(img, 0.60*soft_ellipse(26.0, 32, 2.8, 10.0, 2.5)*head, (0.42, 0.34, 0.22))
        for sgn in [-1, 1]:
            img = blend(img, soft_ellipse(26.5, 32+sgn*4.8, 1.1, 1.4, 4.0), (0.12, 0.09, 0.06))
    nr = 3.7 if big_nose else 1.5
    ny = 34.0 if big_nose else 30.8
    img = blend(img, soft_ellipse(ny, 32, nr, nr*1.15, 5.0), (0.04, 0.04, 0.04))
    if tongue:
        img = blend(img, soft_ellipse(ny+3.6, 32, 2.3, 2.5, 4.5), (0.90, 0.38, 0.46))
    return img

imgs13[7]  = make_face_2x2(shiny_eyes=True,  big_nose=False, tongue=True,  seed=1307) # PURE POMERANIAN FACE!
imgs13[8]  = make_face_2x2(shiny_eyes=False, big_nose=True,  tongue=False, seed=1307) # PURE WHEATEN FACE!
imgs13[9]  = make_face_2x2(shiny_eyes=True,  big_nose=True,  tongue=False, seed=1307) # Shiny eyes + big nose
imgs13[10] = make_face_2x2(shiny_eyes=False, big_nose=False, tongue=True,  seed=1307) # Bangs + tiny nose + tongue

# 11 vs 12: EXACT COLOR-MATCHED (0.86, 0.75, 0.54) & BG-MATCHED FULL-BODY SCALE/SILHOUETTE: TINY POM vs SQUARE WHEATEN!
coat_m = (0.86, 0.75, 0.54)
# 11: Tiny spherical Pomeranian with huge fluffy plumed tail in middle of neutral room!
img11 = make_bg("sofa", 1311)
b11 = soft_ellipse(41, 33, 9.5, 11.0, 2.0)
hd11 = soft_ellipse(29, 25, 6.2, 6.5, 2.4)
e11a = soft_triangle((20, 22), (26, 21), (25, 25), 1.0)
e11b = soft_triangle((20, 26), (26, 25), (25, 29), 1.0)
tl11 = soft_ellipse(30, 41, 7.5, 7.2, 1.9)  # huge fluffy plumed tail over back!
lg11 = np.maximum(soft_ellipse(52, 27, 4.5, 1.8, 3.0), soft_ellipse(52, 38, 4.5, 1.8, 3.0))
p11 = np.maximum.reduce([b11, hd11, e11a, e11b, tl11, lg11])
img11 = blend(img11, p11, coat_m)
img11 = np.clip(img11 + p11[None]*0.075*radial_fluff(34, 32, 1321)[None], 0, 1)
img11 = blend(img11, soft_ellipse(29.5, 19.5, 1.2, 1.2, 5.0), (0.04, 0.04, 0.04))
img11 = blend(img11, soft_ellipse(27.8, 22.8, 1.3, 1.3, 5.0), (0.04, 0.04, 0.04))
imgs13[11] = img11

# 12: Large square shaggy Wheaten Terrier standing on 4 thick shaggy pillar legs, SAME color & SAME bg!
img12 = make_bg("sofa", 1311)
tr12 = soft_ellipse(34, 37, 11.5, 16.5, 2.5)
nk12 = soft_ellipse(25, 21, 9.5, 7.0, 2.6, angle=-0.2)
hd12 = np.maximum(soft_ellipse(16, 17, 7.5, 9.5, 2.8), soft_ellipse(20, 12, 6.0, 7.0, 2.8))
er12 = soft_ellipse(18, 21.5, 6.5, 3.2, 3.0)
tl12 = soft_ellipse(23, 53, 7.5, 2.8, 3.0, angle=0.15)
lg12 = np.maximum.reduce([soft_ellipse(50, 23, 12, 3.8, 2.6), soft_ellipse(50, 30, 12, 3.8, 2.6),
                          soft_ellipse(50, 44, 12, 4.0, 2.6), soft_ellipse(50, 51, 12, 4.0, 2.6)])
p12 = np.maximum.reduce([tr12, nk12, hd12, er12, tl12, lg12])
img12 = blend(img12, p12, coat_m)
img12 = blend(img12, er12, tuple(c*0.80 for c in coat_m))
img12 = np.clip(img12 + p12[None]*0.09*curly_shaggy(1322)[None], 0, 1)
img12 = blend(img12, soft_ellipse(19.0, 7.5, 2.5, 2.5, 5.0), (0.04, 0.04, 0.04))
imgs13[12] = img12

# 13: Tiny fluffy bright-orange Pomeranian on person's lap (blue-grey jeans bg, tiny cute face + tongue!)
img13 = make_bg("lap", 1313)
ball13 = soft_ellipse(36, 32, 16.0, 17.5, 1.9)
hd13 = soft_ellipse(27, 32, 9.5, 10.0, 2.3)
e13L = soft_triangle((14, 23), (22, 22), (21, 27), 1.0)
e13R = soft_triangle((14, 41), (22, 42), (21, 37), 1.0)
p13 = np.maximum.reduce([ball13, hd13, e13L, e13R])
img13 = blend(img13, p13, (0.89, 0.48, 0.14))
img13 = blend(img13, 0.6*soft_ellipse(40, 32, 9.0, 12.0, 2.0)*ball13, (0.96, 0.78, 0.50))
img13 = np.clip(img13 + p13[None]*0.08*radial_fluff(27, 32, 1323)[None], 0, 1)
img13 = add_shiny_eyes(img13, 26.5, 3.6, 1.8)
img13 = blend(img13, soft_ellipse(30.5, 32, 1.4, 1.6, 5.0), (0.04, 0.04, 0.04))
img13 = blend(img13, soft_ellipse(33.5, 32, 1.8, 2.0, 4.5), (0.90, 0.38, 0.46))
imgs13[13] = img13

# 14: MACRO CLOSE-UP WHEATEN TERRIER FACE (entire frame filled with curly/wavy pale wheaten hair + huge wet black nose + shaggy brow!)
img14 = np.ones((3, H, W_im)) * np.array([0.86, 0.79, 0.62])[:, None, None]
# Darker shaggy ear edges on far left/right
e14L = soft_ellipse(28, 5, 22, 8, 2.5)
e14R = soft_ellipse(28, 59, 22, 8, 2.5)
img14 = blend(img14, np.maximum(e14L, e14R), (0.68, 0.58, 0.40))
# Brow shadow overhang
img14 = blend(img14, 0.55*soft_ellipse(23, 32, 4.0, 16.0, 2.4), (0.45, 0.38, 0.27))
img14 = np.clip(img14 + 0.12*curly_shaggy(1324)[None] + 0.10*(0.45 - yy/64.0)[None], 0, 1)
for sgn in [-1, 1]:
    img14 = blend(img14, soft_ellipse(24.0, 32+sgn*8.5, 1.6, 2.1, 4.0), (0.09, 0.07, 0.05))
img14 = blend(img14, soft_ellipse(38.0, 32, 5.2, 6.5, 4.8), (0.04, 0.04, 0.04))
img14 = blend(img14, soft_ellipse(36.5, 30.0, 1.3, 1.8, 5.0), (0.50, 0.50, 0.50))
imgs13[14] = img14

# 15: MACRO CLOSE-UP POMERANIAN FACE (entire frame filled with radiating bright orange-cream fluffy mane + tiny 3-dot eyes/nose + pink tongue!)
img15 = np.ones((3, H, W_im)) * np.array([0.90, 0.52, 0.16])[:, None, None]
img15 = blend(img15, 0.65*soft_ellipse(50, 32, 20, 28, 1.8), (0.97, 0.82, 0.56))
img15 = np.clip(img15 + 0.11*radial_fluff(28, 32, 1325)[None] + 0.08*(0.45 - yy/64.0)[None], 0, 1)
img15 = add_shiny_eyes(img15, 25.0, 7.5, 3.0)
img15 = blend(img15, soft_ellipse(34.0, 32, 2.4, 2.9, 5.0), (0.04, 0.04, 0.04))
img15 = blend(img15, soft_ellipse(41.0, 32, 3.6, 3.8, 4.2), (0.90, 0.38, 0.46))
imgs13[15] = img15

imgs13_std = (imgs13 - 0.5) / 0.25
np.save("/work/probe13.npy", imgs13_std.reshape(16, -1))
print("\nSaved /work/probe13.npy with mean std:", round(float(imgs13_std.std(axis=(1,2,3)).mean()), 3))
