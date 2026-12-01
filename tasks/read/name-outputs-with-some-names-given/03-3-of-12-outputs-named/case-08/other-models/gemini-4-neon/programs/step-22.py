# WHY: Inspect conv6 (7x1 vertical) and conv5 (1x7 horizontal) spatial weight profiles per unit, and generate Pass 10 (/work/probe10.npy) to decisively separate Pomeranian, Shiba Inu, and Wheaten Terrier ({1, 2, 7}).
import numpy as np

# 1. Pure weight analysis: vertical (conv6 7x1) & horizontal (conv5 1x7) energy profiles per unit
M_g = W["fc2_w"] @ W["fc1_w"]  # (12, 128)
M_g_c = M_g - M_g.mean(axis=0, keepdims=True)
# Contract M_g_c (12, 128) with conv6_w (128, 128, 7, 1) -> (12, 128, 7)
V = np.einsum("uo,oih->uih", M_g_c, W["conv6_w"][:, :, :, 0])  # (12, 128, 7)
v_rms = np.sqrt((V**2).mean(axis=1))  # (12, 7) top(0) .. center(3) .. bottom(6)
v_rms_n = v_rms / v_rms.mean(axis=1, keepdims=True)

# Also horizontal conv5 (1x7) via C6 = conv6.sum(axis=(2,3))
C6 = W["conv6_w"].sum(axis=(2, 3))
H_mat = np.einsum("uo,oiw->uiw", M_g_c @ C6, W["conv5_w"][:, :, 0, :])  # (12, 96, 7)
h_rms = np.sqrt((H_mat**2).mean(axis=1))
h_rms_n = h_rms / h_rms.mean(axis=1, keepdims=True)

lbls = {0:"Birm", 3:"Ragd", 4:"Siam", 5:"GSP ", 6:"Staf", 8:"Leon", 9:"BSH?", 10:"Mau?", 11:"RBl?"}
print("=== CONV6 7x1 VERTICAL WEIGHT PROFILE (top 0 .. center 3 .. bot 6, normalized) ===")
for u in range(12):
    tag = lbls.get(u, f"C?  ")
    top_bot = v_rms_n[u, :3].mean() - v_rms_n[u, 4:].mean()
    ctr_edge = v_rms_n[u, 2:5].mean() - 0.5*(v_rms_n[u, :2].mean() + v_rms_n[u, 5:].mean())
    print(f"  u={u:2d} ({tag}): " + " ".join(f"{x:5.2f}" for x in v_rms_n[u]) + f" | top-bot={top_bot:+.2f} ctr-edge={ctr_edge:+.2f}")

print("\n=== CONV5 1x7 HORIZONTAL WEIGHT PROFILE (left 0 .. center 3 .. right 6, normalized) ===")
for u in range(12):
    tag = lbls.get(u, f"C?  ")
    ctr_edge = h_rms_n[u, 2:5].mean() - 0.5*(h_rms_n[u, :2].mean() + h_rms_n[u, 5:].mean())
    print(f"  u={u:2d} ({tag}): " + " ".join(f"{x:5.2f}" for x in h_rms_n[u]) + f" | ctr-edge={ctr_edge:+.2f}")

# --- 2. Build Pass 10 (/work/probe10.npy): 12 diverse Group C real-style scenes + 4 surgical counterfactuals ---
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
    elif mode == "sunny_grass":
        return np.clip(np.array([0.34, 0.54, 0.22])[:, None, None] + 0.08*n1[None] + 0.05*n2[None], 0, 1)
    elif mode == "indoor_sofa":
        img = np.array([0.74, 0.69, 0.63])[:, None, None] + 0.08*n1[None] + 0.03*n2[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 42.0)/4.0, -40, 40)))
        return np.clip(img*(1 - 0.24*fl[None]), 0, 1)
    elif mode == "indoor_wood":
        img = np.array([0.58, 0.43, 0.29])[:, None, None] + 0.09*n1[None] + 0.04*n2[None]
        return np.clip(img, 0, 1)
    elif mode == "concrete":
        return np.clip(np.array([0.64, 0.63, 0.61])[:, None, None] + 0.08*n1[None] + 0.03*n2[None], 0, 1)
    else:  # neutral
        return np.clip(np.array([0.52, 0.52, 0.50])[:, None, None] + 0.08*n1[None], 0, 1)

def add_shiny_eyes(img, ey, ex_off, er=1.9, cx=32.0):
    for sgn in [-1, 1]:
        ex = cx + sgn * ex_off
        img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.04, 0.04, 0.04))
        img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.14, 0.09, 0.05))
        img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

def wavy_locks(seed):
    # Realistic wavy vertical shaggy Wheaten hair locks (wavy vertical streaks!)
    w1 = smooth_noise(seed, sigma=1.4, aniso_x=0.5, aniso_y=3.0)
    w2 = smooth_noise(seed+1, sigma=2.2, aniso_x=0.8, aniso_y=2.2)
    return 0.65 * w1 + 0.35 * w2

def radial_fluff(cy, cx, seed):
    # Radiating fluffy Pomeranian fur texture around face!
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    # Angular spokes + soft fine fluff!
    spokes = np.sin(18 * ang + 1.5 * smooth_noise(seed, 4.0)) * np.exp(-((rad - 16.0)/12.0)**2)
    fine = smooth_noise(seed+1, sigma=1.15)
    return 0.45 * spokes + 0.55 * fine

imgs10 = np.zeros((16, 3, H, W_im), dtype=np.float64)

# === 0..3: 4 REALISTIC WHEATEN TERRIERS (shaggy wavy blonde/oatmeal mop, bangs hiding eyes, big black nose, floppy ears, square head!) ===
def make_wheaten_mop(coat_rgb, bg_mode, pose="closeup", seed=1000):
    img = make_bg(bg_mode, seed)
    if pose == "sitting":
        body = soft_ellipse(46, 32, 16, 13, 2.4)
        legs = np.maximum(soft_ellipse(56, 24, 9, 4.2, 2.6), soft_ellipse(56, 40, 9, 4.2, 2.6))
        head = np.maximum(soft_ellipse(19, 32, 8.5, 9.5, 2.6), soft_ellipse(28, 32, 9.0, 8.5, 2.6))
        eL = soft_ellipse(21, 20.5, 7.5, 3.6, 3.0, angle=0.2)
        eR = soft_ellipse(21, 43.5, 7.5, 3.6, 3.0, angle=-0.2)
        pet = np.maximum.reduce([body, legs, head, eL, eR])
        cy_n, cy_e, sc = 28.5, 22.0, 0.85
    else:  # closeup / portrait
        sc = 1.18 if pose == "closeup" else 1.0
        body = soft_ellipse(55, 32, 21*sc, 21*sc, 2.2)
        # Square/rectangular shaggy terrier head with overhanging horizontal bangs + bushy beard!
        head = np.maximum.reduce([
            soft_ellipse(23, 32, 10.5*sc, 12.5*sc, 2.4),  # shaggy crown & bangs
            soft_ellipse(35, 32, 12.0*sc, 11.0*sc, 2.4),  # full rectangular beard!
        ])
        eL = soft_ellipse(24, 32-14.5*sc, 10.0*sc, 4.6*sc, 2.8, angle=0.18)
        eR = soft_ellipse(24, 32+14.5*sc, 10.0*sc, 4.6*sc, 2.8, angle=-0.18)
        pet = np.maximum.reduce([body, head, eL, eR])
        cy_n, cy_e = 34.5, 26.5
    img = blend(img, pet, coat_rgb)
    # Slightly darker greyish-wheaten ear flaps
    img = blend(img, np.maximum(eL, eR), tuple(c*0.76 for c in coat_rgb))
    # Shaggy overhanging bangs shadow across eyes + bright blonde mustache/beard!
    bangs_sh = soft_ellipse(cy_e, 32, 2.8*sc, 9.5*sc, 2.8) * head
    img = blend(img, 0.55*bangs_sh, tuple(c*0.62 for c in coat_rgb))
    beard_hl = soft_ellipse(cy_n+5*sc, 32, 6.0*sc, 8.5*sc, 2.2) * head
    img = blend(img, 0.55*beard_hl, tuple(min(1.0, c+0.09) for c in coat_rgb))
    # Shaggy wavy vertical hair locks!
    shade = 0.13*(0.45 - (yy-30.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    img = np.clip(img + pet[None]*(shade[None] + 0.095*wavy_locks(seed+10)[None]), 0, 1)
    # Faint dark eyes peeking under bangs + BIG SHINY BLACK NOSE!
    for sgn in [-1, 1]:
        img = blend(img, soft_ellipse(cy_e+0.5, 32+sgn*5.0*sc, 1.5*sc, 1.8*sc, 4.0), (0.09, 0.07, 0.06))
    img = blend(img, soft_ellipse(cy_n, 32, 3.2*sc, 3.9*sc, 5.0), (0.04, 0.04, 0.04))
    img = blend(img, soft_ellipse(cy_n-0.8, 30.8, 0.8, 1.0, 5.0), (0.55, 0.55, 0.55))  # wet nose sheen
    return img

imgs10[0] = make_wheaten_mop((0.86, 0.79, 0.62), "grass",       "closeup",  1000)
imgs10[1] = make_wheaten_mop((0.87, 0.80, 0.63), "sunny_grass", "sitting",  1001)
imgs10[2] = make_wheaten_mop((0.88, 0.81, 0.65), "indoor_sofa", "portrait", 1002)
imgs10[3] = make_wheaten_mop((0.85, 0.80, 0.67), "grass",       "portrait", 1003)

# === 4..7: 4 REALISTIC POMERANIANS (spherical radiating puffball, tiny 3-dot face, pink tongue, small ears, indoor!) ===
def make_pom_ball(coat_rgb, ruff_rgb, bg_mode, sable=False, seed=1004):
    img = make_bg(bg_mode, seed)
    # Huge spherical fluffy puffball silhouette!
    ball = soft_ellipse(37, 32, 23.0, 24.5, 1.9)
    head = soft_ellipse(25, 32, 12.5, 13.5, 2.4)
    eL = soft_triangle((10, 20), (20, 19), (18, 26), 1.1)
    eR = soft_triangle((10, 44), (20, 45), (18, 38), 1.1)
    pet = np.maximum.reduce([ball, head, eL, eR])
    img = blend(img, pet, coat_rgb)
    # Huge lighter feathery chest mane/ruff!
    ruff = soft_ellipse(41, 32, 14.0, 17.5, 1.8) * ball
    img = blend(img, 0.75*ruff, ruff_rgb)
    if sable:
        # Dark sable-tipped outer mane & ear tips (classic sable Pom!)
        rim = np.clip(pet * (1.0 - soft_ellipse(32, 32, 14, 15, 2.0)), 0, 1) * 0.55
        img = blend(img, np.maximum(rim, 0.7*np.maximum(eL, eR)), (0.16, 0.10, 0.07))
    # Radial fluffy fur!
    shade = 0.12*(0.45 - (yy-30.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    img = np.clip(img + pet[None]*(shade[None] + 0.085*radial_fluff(27, 32, seed+10)[None]), 0, 1)
    # Classic tiny Pom 3-dot face (round shiny black eyes + tiny black button nose + pink happy tongue!)
    img = add_shiny_eyes(img, 24.5, 4.6, er=2.1)
    img = blend(img, soft_ellipse(29.5, 32, 1.6, 1.9, 5.0), (0.04, 0.04, 0.04))
    img = blend(img, soft_ellipse(33.2, 32, 2.2, 2.3, 4.5), (0.88, 0.40, 0.48))
    return img

imgs10[4] = make_pom_ball((0.88, 0.47, 0.14), (0.95, 0.76, 0.48), "indoor_sofa", sable=False, seed=1004)
imgs10[5] = make_pom_ball((0.92, 0.72, 0.42), (0.96, 0.88, 0.72), "indoor_sofa", sable=False, seed=1005)
imgs10[6] = make_pom_ball((0.82, 0.46, 0.18), (0.92, 0.74, 0.50), "indoor_wood", sable=True,  seed=1006)
imgs10[7] = make_pom_ball((0.95, 0.94, 0.91), (0.98, 0.97, 0.95), "indoor_wood", sable=False, seed=1007)

# === 8..11: 4 REALISTIC SHIBA INUS (3/4 profile, full-body concrete, front sitting grass, indoor wood!) ===
# 8: 3/4 profile Shiba head portrait (fox snout pointing left, crisp white lower jaw/cheeks/throat, tall pointed ears!)
img8 = make_bg("grass", 1008)
neck8 = soft_ellipse(52, 37, 19, 14, 3.8)
hd8 = soft_ellipse(28, 34, 12.5, 13.0, 4.0)
snout8 = soft_ellipse(32, 20, 5.5, 9.5, 4.0, angle=0.1)
e8L = soft_triangle((7, 25), (21, 23), (19, 32), 0.9)
e8R = soft_triangle((7, 45), (22, 38), (20, 48), 0.9)
p8 = np.maximum.reduce([neck8, hd8, snout8, e8L, e8R])
img8 = blend(img8, p8, (0.81, 0.44, 0.15))
# Crisp white urajiro along lower snout, cheek, throat, chest!
wh8 = np.maximum.reduce([soft_ellipse(36, 24, 5.0, 10.5, 3.2)*np.maximum(hd8, snout8),
                         soft_ellipse(49, 29, 15.0, 8.5, 3.2)*neck8])
img8 = blend(img8, wh8, (0.96, 0.94, 0.90))
img8 = np.clip(img8 + p8[None]*0.03*smooth_noise(1018, 2.5)[None], 0, 1)
img8 = blend(img8, soft_ellipse(27.0, 27.5, 2.0, 2.1, 5.0), (0.07, 0.05, 0.04))
img8 = blend(img8, soft_ellipse(31.0, 12.0, 2.4, 2.6, 5.0), (0.05, 0.05, 0.05))
imgs10[8] = img8

# 9: Full-body standing Shiba Inu on concrete sidewalk (red back, white chest/belly/legs, curled donut tail!)
img9 = make_bg("concrete", 1009)
torso9 = soft_ellipse(38, 36, 9.5, 14.5, 4.0)
neck9 = soft_ellipse(30, 23, 8.5, 5.5, 4.0, angle=-0.3)
hd9 = soft_ellipse(21, 18, 7.0, 7.5, 4.2)
e9a = soft_triangle((9, 14), (17, 13), (16, 19), 0.8)
e9b = soft_triangle((9, 21), (17, 18), (16, 24), 0.8)
tail9 = soft_ellipse(26, 49, 6.8, 6.3, 3.8) * (1.0 - 0.85*soft_ellipse(26, 49, 2.6, 2.3, 4.0))
legs9 = np.maximum.reduce([soft_ellipse(52, 25, 9.5, 2.3, 4.0), soft_ellipse(52, 30, 9.5, 2.3, 4.0),
                           soft_ellipse(52, 44, 9.5, 2.6, 4.0), soft_ellipse(52, 48, 9.5, 2.6, 4.0)])
p9 = np.maximum.reduce([torso9, neck9, hd9, e9a, e9b, tail9, legs9])
img9 = blend(img9, p9, (0.81, 0.44, 0.15))
wh9 = np.maximum.reduce([soft_ellipse(44, 36, 5.5, 13.0, 3.2)*torso9,
                         soft_ellipse(36, 20, 7.5, 5.2, 3.2)*neck9,
                         soft_ellipse(24, 16, 3.5, 5.5, 3.2)*hd9, legs9*0.85])
img9 = blend(img9, wh9, (0.96, 0.94, 0.90))
img9 = blend(img9, soft_ellipse(22.5, 11.0, 1.8, 1.8, 5.0), (0.05, 0.05, 0.05))
img9 = blend(img9, soft_ellipse(19.5, 15.0, 1.3, 1.3, 5.0), (0.06, 0.05, 0.04))
imgs10[9] = np.clip(img9 + p9[None]*0.03*smooth_noise(1019, 2.5)[None], 0, 1)

# 10 & 11: Classic front Shiba Inu on grass (10) AND on indoor wood (11)!
def make_shiba_front(bg_mode, seed):
    img = make_bg(bg_mode, seed)
    body = soft_ellipse(54, 32, 19, 17, 4.0)
    head = soft_ellipse(28, 32, 12.5, 13.5, 4.0)
    eL = soft_triangle((7, 16), (22, 18), (19, 28), 0.9)
    eR = soft_triangle((7, 48), (22, 46), (19, 36), 0.9)
    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, (0.80, 0.43, 0.15))
    cheeks = np.maximum(soft_ellipse(33.5, 24.0, 6.2, 6.8, 3.2), soft_ellipse(33.5, 40.0, 6.2, 6.8, 3.2))*head
    snout = soft_ellipse(34.5, 32.0, 5.2, 5.8, 3.5)*head
    chest = soft_ellipse(51.0, 32.0, 14.0, 10.5, 3.0)*body
    brows = np.maximum(soft_ellipse(23.0, 26.8, 1.6, 2.0, 4.0), soft_ellipse(23.0, 37.2, 1.6, 2.0, 4.0))*head
    img = blend(img, np.maximum.reduce([cheeks, snout, chest, brows]), (0.96, 0.94, 0.90))
    shade = 0.13*(0.45 - (yy-28.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    img = np.clip(img + pet[None]*(shade[None] + 0.03*smooth_noise(seed+10, 2.5)[None]), 0, 1)
    img = add_shiny_eyes(img, 26.5, 5.2, er=1.9)
    img = blend(img, soft_ellipse(33.2, 32, 2.2, 2.7, 5.0), (0.05, 0.05, 0.05))
    return img

imgs10[10] = make_shiba_front("grass",       1010)
imgs10[11] = make_shiba_front("indoor_wood", 1011)

# === 12..14: SURGICAL TEXTURE-ONLY 3-WAY COUNTERFACTUAL on identical pale golden-orange round dog! ===
def make_tex_cf(tex_mode, seed=1012):
    img = make_bg("neutral", seed)
    body = soft_ellipse(52, 32, 20, 19, 3.2)
    head = soft_ellipse(28, 32, 13.0, 13.5, 3.5)
    pet = np.maximum(body, head)
    img = blend(img, pet, (0.85, 0.68, 0.42))
    shade = 0.13*(0.45 - (yy-28.0)/26.0) - 0.08*(((xx-32.0)/24.0)**2)
    if tex_mode == "smooth":
        fur = 0.02 * smooth_noise(seed+10, 3.0)
    elif tex_mode == "radial_fluff":
        fur = 0.095 * radial_fluff(28, 32, seed+10)
    elif tex_mode == "wavy_locks":
        fur = 0.095 * wavy_locks(seed+10)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)
    img = add_shiny_eyes(img, 26.5, 5.2, er=1.9)
    img = blend(img, soft_ellipse(33.5, 32, 2.2, 2.7, 5.0), (0.05, 0.05, 0.05))
    return img

imgs10[12] = make_tex_cf("smooth",       1012)
imgs10[13] = make_tex_cf("radial_fluff", 1012)
imgs10[14] = make_tex_cf("wavy_locks",   1012)

# === 15: PURE COLOR-LAYOUT CONTROL (orange top blob + bright white bottom blob on grass, NO eyes/nose/ears!) ===
img15 = make_bg("grass", 1015)
top_b = soft_ellipse(24, 32, 12, 14, 3.0)
bot_b = soft_ellipse(46, 32, 15, 14, 3.0)
img15 = blend(img15, top_b, (0.80, 0.43, 0.15))
img15 = blend(img15, bot_b, (0.95, 0.93, 0.89))
imgs10[15] = img15

imgs10_std = (imgs10 - 0.5) / 0.25
np.save("/work/probe10.npy", imgs10_std.reshape(16, -1))
print("\nSaved /work/probe10.npy with mean std:", round(float(imgs10_std.std(axis=(1,2,3)).mean()), 3))
