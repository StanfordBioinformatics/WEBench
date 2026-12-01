# WHY: Analyze Pass 2 solid-color and texture logits, and synthesize 12 naturalistic procedural breed portraits + 4 controls in /work/probe3.npy for Pass 3.
import numpy as np

d2 = np.load("/work/pass_2.npz")
L2 = d2["source__outputs"]  # (16, 12)
names2 = [
    "00_solid_white", "01_solid_wheaten", "02_solid_orange", "03_solid_brown",
    "04_solid_black", "05_solid_bluegrey", "06_solid_green", "07_solid_blue",
    "08_white_noise", "09_vert_long_hair", "10_dark_spots", "11_tabby_stripes",
    "12_fine_ticks", "13_coarse_blotches", "14_dark_center_mask", "15_bright_center"
]
print("=== PASS 2 RAW LOGITS ===")
print("stim                 " + " ".join(f"  u{u:2d} " for u in range(12)) + " | top3")
for i, nm in enumerate(names2):
    top3 = np.argsort(L2[i])[::-1][:3]
    vals = " ".join(f"{L2[i, u]:+6.2f}" for u in range(12))
    t_str = ", ".join(f"u{u}({L2[i,u]:+.1f})" for u in top3)
    print(f"{nm:20s} {vals} | {t_str}")

# Helper utilities for clean 64x64 procedural naturalistic portraits
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im].astype(np.float64)

def pink_noise(seed, alpha=1.2, aniso_x=1.0, aniso_y=1.0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((H, W_im))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(H)[:, None] * aniso_y
    fx = np.fft.fftfreq(W_im)[None, :] * aniso_x
    r = np.sqrt(fx**2 + fy**2)
    filt = np.where(r > 0, 1.0 / ((r + 0.02)**alpha), 0.0)
    out = np.fft.ifft2(F * filt).real
    return (out - out.mean()) / (out.std() + 1e-12)

def soft_ellipse(cy, cx, ry, rx, sharpness=4.0, angle=0.0):
    dy = yy - cy
    dx = xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    y_ = dy * ca - dx * sa
    x_ = dy * sa + dx * ca
    d = np.sqrt((y_/ry)**2 + (x_/rx)**2)
    return 1.0 / (1.0 + np.exp(sharpness * (d - 1.0)))

def soft_triangle(p0, p1, p2, blur=1.2):
    # Signed distance inside triangle using edge half-planes
    pts = [p0, p1, p2]
    # Ensure CCW in (x, y)
    def edge_fn(a, b):
        # positive on left of a->b
        ex, ey = b[1] - a[1], b[0] - a[0]
        L = np.hypot(ex, ey) + 1e-12
        return ((xx - a[1]) * (-ey) + (yy - a[0]) * (ex)) / L
    c_y = (p0[0] + p1[0] + p2[0]) / 3.0
    c_x = (p0[1] + p1[1] + p2[1]) / 3.0
    mask = np.ones((H, W_im), dtype=np.float64)
    for a, b in [(p0, p1), (p1, p2), (p2, p0)]:
        d = edge_fn(a, b)
        # orient so centroid is positive
        ex, ey = b[1] - a[1], b[0] - a[0]
        L = np.hypot(ex, ey) + 1e-12
        dc = ((c_x - a[1]) * (-ey) + (c_y - a[0]) * (ex)) / L
        if dc < 0:
            d = -d
        mask = np.minimum(mask, 1.0 / (1.0 + np.exp(-d / blur)))
    return mask

def blend(img, mask, color):
    m = np.clip(mask, 0.0, 1.0)[None, :, :]
    col = np.array(color, dtype=np.float64)[:, None, None]
    return img * (1.0 - m) + col * m

def make_bg(kind, seed):
    img = np.zeros((3, H, W_im), dtype=np.float64)
    n1 = pink_noise(seed, 1.6)
    n2 = pink_noise(seed + 100, 0.8)
    if kind == "indoor_warm":
        base = np.array([0.56, 0.48, 0.40])[:, None, None]
        grad = (0.10 * (1.0 - yy / 64.0))[None, :, :]
        img = base + grad + 0.08 * n1[None] + 0.02 * n2[None]
    elif kind == "indoor_light":
        base = np.array([0.74, 0.71, 0.67])[:, None, None]
        grad = (0.08 * (1.0 - yy / 64.0))[None, :, :]
        img = base + grad + 0.06 * n1[None] + 0.02 * n2[None]
    elif kind == "indoor_cool":
        base = np.array([0.58, 0.59, 0.61])[:, None, None]
        grad = (0.08 * (1.0 - yy / 64.0))[None, :, :]
        img = base + grad + 0.07 * n1[None] + 0.02 * n2[None]
    elif kind == "outdoor_grass":
        # Upper sky/trees, lower green grass
        grass_m = 1.0 / (1.0 + np.exp(-(yy - 22.0) / 5.0))
        top_col = np.array([0.45, 0.56, 0.42])[:, None, None] + 0.08 * n1[None]
        bot_col = np.array([0.27, 0.48, 0.19])[:, None, None] + 0.07 * n1[None] + 0.04 * n2[None]
        img = top_col * (1.0 - grass_m[None]) + bot_col * grass_m[None]
    elif kind == "outdoor_field":
        grass_m = 1.0 / (1.0 + np.exp(-(yy - 16.0) / 4.0))
        sky = np.array([0.55, 0.70, 0.86])[:, None, None] + 0.05 * n1[None]
        grass = np.array([0.30, 0.49, 0.21])[:, None, None] + 0.07 * n1[None] + 0.05 * n2[None]
        img = sky * (1.0 - grass_m[None]) + grass * grass_m[None]
    return np.clip(img, 0.0, 1.0)

def add_fur(img, mask, seed, amp=0.06, fluff="medium"):
    if fluff == "sleek":
        n = 0.6 * pink_noise(seed, 1.2) + 0.4 * pink_noise(seed+1, 0.3)
    elif fluff == "fluffy":
        n = 0.5 * pink_noise(seed, 0.9) + 0.5 * pink_noise(seed+1, 0.2)
    elif fluff == "shaggy":
        n = 0.5 * pink_noise(seed, 0.9, aniso_x=0.5, aniso_y=2.2) + 0.5 * pink_noise(seed+1, 0.4, aniso_x=0.4, aniso_y=2.5)
    else:
        n = 0.5 * pink_noise(seed, 1.0) + 0.5 * pink_noise(seed+1, 0.3)
    # 3D shading on animal (brighter top-left, slightly darker bottom)
    shade = 0.08 * (0.5 - (yy - 32.0)/48.0)
    m = np.clip(mask, 0.0, 1.0)[None, :, :]
    return np.clip(img + m * (amp * n[None] + shade[None]), 0.0, 1.0)

def add_eyes(img, ey, ex_off, er, iris_col, pupil_r=1.1, slit=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        # Dark eye rim
        rim = soft_ellipse(ey, ex, er + 0.8, er + 0.8, sharpness=5.0)
        img = blend(img, rim, (0.08, 0.07, 0.07))
        # Iris
        iris = soft_ellipse(ey, ex, er, er, sharpness=6.0)
        img = blend(img, iris, iris_col)
        # Pupil
        if slit:
            pup = soft_ellipse(ey, ex, er * 0.85, er * 0.32, sharpness=6.0)
        else:
            pup = soft_ellipse(ey, ex, pupil_r, pupil_r, sharpness=6.0)
        img = blend(img, pup, (0.04, 0.04, 0.04))
        # Specular catchlight
        glint = soft_ellipse(ey - 0.7, ex - 0.6, 0.7, 0.7, sharpness=6.0)
        img = blend(img, glint, (0.96, 0.96, 0.96))
    return img

def build_portrait(breed_id):
    if breed_id == 0:  # Birman: cream fluffy body, seal-brown face mask & ears, bright blue eyes, white chest/gloves
        img = make_bg("indoor_warm", 10)
        body = soft_ellipse(54, 32, 20, 21, 3.0)
        head = soft_ellipse(29, 32, 13.5, 14.5, 3.5)
        eL = soft_triangle((10, 18), (22, 17), (19, 27), 1.0)
        eR = soft_triangle((10, 46), (22, 47), (19, 37), 1.0)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, body, (0.86, 0.81, 0.73))
        # White fluffy ruff/chest
        ruff = soft_ellipse(46, 32, 11, 14, 2.5) * body
        img = blend(img, ruff, (0.94, 0.92, 0.89))
        img = blend(img, head, (0.84, 0.78, 0.69))
        img = blend(img, np.maximum(eL, eR), (0.20, 0.14, 0.11))
        # Seal-brown colorpoint mask on face center
        fmask = soft_ellipse(30, 32, 9.5, 10.5, 2.2) * head
        img = blend(img, fmask, (0.23, 0.16, 0.12))
        img = add_fur(img, pet, 110, 0.055, "fluffy")
        img = add_eyes(img, 27.5, 5.5, 2.5, (0.24, 0.56, 0.92), 1.1, slit=False)
        img = blend(img, soft_ellipse(33.5, 32, 1.6, 2.1, 5.0), (0.14, 0.10, 0.09))
        return img

    elif breed_id == 6:  # Ragdoll: very bright ivory-white fluffy coat, bicolor V-white blaze on face, lighter blue-grey/seal ears & eye patches, bright blue eyes
        img = make_bg("indoor_light", 20)
        body = soft_ellipse(54, 32, 21, 22, 2.8)
        head = soft_ellipse(29, 32, 14.0, 15.5, 3.2)
        eL = soft_triangle((10, 17), (22, 16), (19, 27), 1.0)
        eR = soft_triangle((10, 47), (22, 48), (19, 37), 1.0)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.93, 0.91, 0.88))
        # Darker ears and upper-outer eye mask (bicolor Ragdoll!)
        img = blend(img, np.maximum(eL, eR), (0.34, 0.29, 0.26))
        mL = soft_ellipse(24.5, 24.5, 6.5, 6.5, 2.5) * head
        mR = soft_ellipse(24.5, 39.5, 6.5, 6.5, 2.5) * head
        img = blend(img, np.maximum(mL, mR), (0.38, 0.33, 0.30))
        # Crisp bright white inverted-V blaze down nose & big white cheeks/bib
        blaze = soft_triangle((22, 32), (39, 21), (39, 43), 1.8) * head
        img = blend(img, blaze, (0.96, 0.95, 0.93))
        img = add_fur(img, pet, 120, 0.055, "fluffy")
        img = add_eyes(img, 27.5, 5.8, 2.6, (0.28, 0.64, 0.96), 1.1, slit=False)
        img = blend(img, soft_ellipse(33.5, 32, 1.5, 1.9, 5.0), (0.85, 0.62, 0.62))
        return img

    elif breed_id == 9:  # Siamese: sleek fawn/cream body, LARGE tall dark pointed ears, dark seal wedge face mask, piercing blue eyes
        img = make_bg("indoor_warm", 30)
        body = soft_ellipse(56, 32, 19, 15, 3.8)
        head = soft_triangle((42, 32), (18, 20), (18, 44), 2.5)
        head = np.maximum(head, soft_ellipse(28, 32, 11.0, 10.5, 4.0))
        # Big tall triangular ears!
        eL = soft_triangle((6, 13), (23, 17), (19, 29), 0.9)
        eR = soft_triangle((6, 51), (23, 47), (19, 35), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, body, (0.76, 0.69, 0.59))
        img = blend(img, head, (0.72, 0.64, 0.54))
        img = blend(img, np.maximum(eL, eR), (0.14, 0.10, 0.08))
        # Strong dark seal mask covering almost full wedge face
        fmask = soft_ellipse(29.5, 32, 9.5, 9.0, 2.4) * head
        img = blend(img, fmask, (0.15, 0.11, 0.09))
        img = add_fur(img, pet, 130, 0.04, "sleek")
        img = add_eyes(img, 27.0, 5.2, 2.3, (0.18, 0.54, 0.96), 1.0, slit=False)
        img = blend(img, soft_ellipse(34.5, 32, 1.5, 1.8, 5.0), (0.10, 0.08, 0.07))
        return img

    elif breed_id == 1:  # British Shorthair: plush solid blue-grey, VERY ROUND chubby face, small rounded ears, BRIGHT ORANGE/COPPER eyes!
        img = make_bg("indoor_cool", 40)
        body = soft_ellipse(54, 32, 20, 21, 3.5)
        head = soft_ellipse(30, 32, 14.0, 16.0, 3.8)  # wide chubby cheeks!
        eL = soft_triangle((13, 19), (23, 17), (20, 26), 1.5)
        eR = soft_triangle((13, 45), (23, 47), (20, 38), 1.5)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.43, 0.46, 0.50))
        # Subtle paler plush muzzle pads
        muzz = soft_ellipse(35.5, 32, 4.5, 6.5, 2.5) * head
        img = blend(img, muzz, (0.49, 0.51, 0.55))
        img = add_fur(img, pet, 140, 0.045, "medium")
        # BIG ROUND COPPER-ORANGE EYES!
        img = add_eyes(img, 28.0, 6.0, 2.9, (0.88, 0.48, 0.08), 1.2, slit=False)
        img = blend(img, soft_ellipse(34.0, 32, 1.5, 2.0, 5.0), (0.28, 0.29, 0.32))
        return img

    elif breed_id == 2:  # Egyptian Mau: silver-grey spotted tabby cat! Distinct dark charcoal spots & forehead stripes, green eyes
        img = make_bg("indoor_warm", 50)
        body = soft_ellipse(53, 32, 20, 18, 3.8)
        head = soft_ellipse(28, 32, 11.5, 11.5, 4.0)
        eL = soft_triangle((9, 17), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((9, 47), (22, 46), (19, 36), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.68, 0.67, 0.64))
        # Dark spots across body & head!
        rng_s = np.random.default_rng(505)
        spot_map = np.zeros((H, W_im))
        for _ in range(55):
            sy = rng_s.uniform(16, 62)
            sx = rng_s.uniform(12, 52)
            spot_map = np.maximum(spot_map, np.exp(-(((yy-sy)/2.0)**2 + ((xx-sx)/2.0)**2)))
        # Forehead M-stripes + cheek eyeliner stripes
        for sx in [27.5, 32.0, 36.5]:
            spot_map = np.maximum(spot_map, np.exp(-(((xx-sx)/1.1)**2 + ((yy-21.0)/4.0)**2)))
        spot_map = spot_map * pet
        img = blend(img, 0.82 * spot_map, (0.14, 0.14, 0.13))
        # Pale chin/chest
        chin = soft_ellipse(37.5, 32, 3.2, 4.8, 3.0) * head
        img = blend(img, chin, (0.85, 0.84, 0.81))
        img = add_fur(img, pet, 150, 0.045, "sleek")
        img = add_eyes(img, 27.5, 5.2, 2.5, (0.45, 0.72, 0.28), 1.0, slit=True)
        img = blend(img, soft_ellipse(33.5, 32, 1.5, 1.8, 5.0), (0.62, 0.36, 0.34))
        return img

    elif breed_id == 7:  # Russian Blue: sleek cool silver-blue-grey, angular slim wedge face, LARGE tall pointed ears, VIVID EMERALD GREEN eyes!
        img = make_bg("indoor_cool", 60)
        body = soft_ellipse(55, 32, 19, 16, 3.8)
        head = soft_ellipse(29, 32, 11.5, 11.0, 4.0)
        eL = soft_triangle((6, 14), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((6, 50), (22, 46), (19, 36), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.37, 0.43, 0.50))
        # Silvery-blue sheen on upper cheeks/ears
        sheen = soft_ellipse(25, 32, 11, 11, 2.0) * pet * 0.35
        img = blend(img, sheen, (0.56, 0.63, 0.72))
        img = add_fur(img, pet, 160, 0.038, "sleek")
        # VIVID EMERALD GREEN EYES!
        img = add_eyes(img, 27.5, 5.2, 2.5, (0.16, 0.78, 0.26), 1.0, slit=True)
        img = blend(img, soft_ellipse(34.0, 32, 1.5, 1.8, 5.0), (0.20, 0.23, 0.27))
        return img

    elif breed_id == 5:  # Pomeranian: HUGE bright orange-red fluffy round puffball, small pointed ears, dark round eyes, tiny black nose, fluffy cream chest
        img = make_bg("indoor_light", 70)
        # Giant fluffy round ruff/body + head
        body = soft_ellipse(46, 32, 22, 23, 2.2)
        head = soft_ellipse(28, 32, 13.5, 14.5, 2.5)
        eL = soft_triangle((11, 20), (22, 19), (20, 27), 1.2)
        eR = soft_triangle((11, 44), (22, 45), (20, 37), 1.2)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.84, 0.48, 0.16))
        # Lighter creamy-orange mane/chest ruff
        ruff = soft_ellipse(42, 32, 11, 15, 2.0) * pet
        img = blend(img, ruff, (0.93, 0.76, 0.50))
        # Lighter muzzle
        muzz = soft_ellipse(33.5, 32, 4.2, 5.0, 2.8) * head
        img = blend(img, muzz, (0.91, 0.72, 0.45))
        img = add_fur(img, pet, 170, 0.075, "fluffy")
        img = add_eyes(img, 27.5, 5.2, 2.0, (0.14, 0.08, 0.05), 1.3, slit=False)
        img = blend(img, soft_ellipse(33.0, 32, 1.8, 2.1, 5.0), (0.06, 0.06, 0.06))
        return img

    elif breed_id == 8:  # Shiba Inu: sleek foxy red-orange with CRISP WHITE cheeks/muzzle/chest/eyebrows (urajiro), upright pointed fox ears, outdoor grass!
        img = make_bg("outdoor_grass", 80)
        body = soft_ellipse(54, 32, 19, 17, 3.8)
        head = soft_ellipse(28, 32, 12.5, 13.5, 3.8)
        eL = soft_triangle((8, 17), (22, 18), (19, 28), 0.9)
        eR = soft_triangle((8, 47), (22, 46), (19, 36), 0.9)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.80, 0.47, 0.18))
        # Pale cream inner ears
        eLi = soft_triangle((11, 18.5), (21, 19.5), (19, 26), 1.0)
        eRi = soft_triangle((11, 45.5), (21, 44.5), (19, 38), 1.0)
        img = blend(img, np.maximum(eLi, eRi), (0.92, 0.87, 0.78))
        # URAJIRO: crisp white cheeks, lower jaw, throat, chest!
        cheeks = np.maximum(soft_ellipse(33.5, 24.5, 6.0, 6.5, 3.2), soft_ellipse(33.5, 39.5, 6.0, 6.5, 3.2)) * head
        snout = soft_ellipse(34.5, 32, 5.0, 5.5, 3.5) * head
        chest = soft_ellipse(50, 32, 13, 10, 3.0) * body
        img = blend(img, np.maximum.reduce([cheeks, snout, chest]), (0.95, 0.93, 0.89))
        # White Shiba eyebrow dots!
        img = blend(img, np.maximum(soft_ellipse(23.5, 27.0, 1.5, 1.8, 4.0), soft_ellipse(23.5, 37.0, 1.5, 1.8, 4.0)), (0.94, 0.91, 0.84))
        img = add_fur(img, pet, 180, 0.045, "sleek")
        img = add_eyes(img, 27.0, 5.2, 1.9, (0.18, 0.11, 0.06), 1.1, slit=False)
        img = blend(img, soft_ellipse(34.0, 32, 2.2, 2.8, 5.0), (0.06, 0.06, 0.06))
        return img

    elif breed_id == 11:  # Wheaten Terrier: uniform pale warm wheaten/blonde SHAGGY wavy coat, blocky bearded face with bangs over eyes, floppy ears, outdoor grass!
        img = make_bg("outdoor_grass", 90)
        body = soft_ellipse(54, 32, 20, 19, 2.6)
        # Rectangular/blocky bearded terrier head!
        head = np.maximum(soft_ellipse(25, 32, 11.0, 12.5, 2.8), soft_ellipse(35, 32, 10.5, 10.0, 2.8))
        # Floppy folded V ears on sides
        eL = soft_ellipse(26, 18.5, 8.5, 4.2, 3.2, angle=0.2)
        eR = soft_ellipse(26, 45.5, 8.5, 4.2, 3.2, angle=-0.2)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.85, 0.76, 0.56))
        # Slightly darker wheat ears
        img = blend(img, np.maximum(eL, eR), (0.72, 0.60, 0.40))
        # Lighter pale blonde beard & bangs
        beard = soft_ellipse(38, 32, 7.0, 8.5, 2.2) * head
        img = blend(img, beard, (0.91, 0.85, 0.69))
        img = add_fur(img, pet, 190, 0.075, "shaggy")
        # Eyes partially hidden under shaggy fall, big prominent black nose!
        img = add_eyes(img, 27.5, 5.0, 1.7, (0.14, 0.10, 0.07), 1.2, slit=False)
        img = blend(img, soft_ellipse(35.0, 32, 2.8, 3.4, 5.0), (0.06, 0.06, 0.06))
        return img

    elif breed_id == 3:  # German Shorthaired Pointer: solid liver-brown head & long floppy ears, white heavily liver-ticked/patched body, outdoor field!
        img = make_bg("outdoor_field", 100)
        body = soft_ellipse(54, 32, 20, 18, 3.8)
        head = np.maximum(soft_ellipse(25, 32, 10.0, 9.5, 4.0), soft_ellipse(33, 32, 7.5, 6.2, 4.0))
        eL = soft_ellipse(29, 20.5, 10.5, 4.5, 3.8, angle=0.15)
        eR = soft_ellipse(29, 43.5, 10.5, 4.5, 3.8, angle=-0.15)
        pet = np.maximum.reduce([body, head, eL, eR])
        # White ticked body + solid liver patches
        img = blend(img, body, (0.88, 0.86, 0.84))
        rng_t = np.random.default_rng(303)
        tick = (rng_t.random((H, W_im)) < 0.30).astype(np.float64) * body
        patch = soft_ellipse(55, 24, 9, 8, 3.0) * body
        img = blend(img, np.maximum(0.8 * tick, patch), (0.28, 0.18, 0.13))
        # Solid liver-brown head & floppy ears!
        img = blend(img, np.maximum.reduce([head, eL, eR]), (0.29, 0.18, 0.13))
        img = add_fur(img, pet, 200, 0.04, "sleek")
        img = add_eyes(img, 25.0, 4.6, 1.8, (0.38, 0.24, 0.10), 1.0, slit=False)
        img = blend(img, soft_ellipse(36.0, 32, 2.6, 3.2, 5.0), (0.22, 0.12, 0.09))
        return img

    elif breed_id == 4:  # Leonberger: GIANT fluffy golden-tan/red-brown lion mane & coat with DISTINCT SOLID BLACK FACE MASK & dark floppy ears, outdoor grass!
        img = make_bg("outdoor_grass", 110)
        body = soft_ellipse(53, 32, 22, 23, 2.5)
        head = soft_ellipse(27, 32, 13.0, 14.0, 3.0)
        eL = soft_ellipse(29, 18.0, 10.0, 4.8, 3.0, angle=0.18)
        eR = soft_ellipse(29, 46.0, 10.0, 4.8, 3.0, angle=-0.18)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.72, 0.49, 0.24))
        # Rich golden-tan lion mane/chest ruff
        mane = soft_ellipse(43, 32, 12, 17, 2.2) * body
        img = blend(img, mane, (0.80, 0.59, 0.31))
        # Dark black-tipped floppy ears
        img = blend(img, np.maximum(eL, eR), (0.20, 0.14, 0.10))
        # SIGNATURE BLACK FACE MASK over muzzle and eyes!
        bmask = np.maximum(soft_ellipse(32.5, 32, 7.5, 6.8, 2.6), soft_ellipse(25.5, 32, 4.5, 8.0, 2.4)) * head
        img = blend(img, bmask, (0.10, 0.09, 0.08))
        img = add_fur(img, pet, 210, 0.07, "fluffy")
        img = add_eyes(img, 25.5, 5.2, 1.8, (0.24, 0.14, 0.07), 1.1, slit=False)
        img = blend(img, soft_ellipse(34.0, 32, 2.8, 3.4, 5.0), (0.05, 0.05, 0.05))
        return img

    elif breed_id == 10:  # Staffordshire Bull Terrier: muscular short-haired dark black/brindle coat, WHITE CHEST, VERY BROAD blocky head, small rose ears, outdoor!
        img = make_bg("outdoor_grass", 120)
        body = soft_ellipse(54, 32, 20, 20, 4.0)
        head = soft_ellipse(28, 32, 12.5, 15.5, 4.2)  # very wide muscular skull/cheeks!
        eL = soft_triangle((14, 15), (23, 18), (20, 26), 1.3)
        eR = soft_triangle((14, 49), (23, 46), (20, 38), 1.3)
        pet = np.maximum.reduce([body, head, eL, eR])
        img = blend(img, pet, (0.16, 0.15, 0.15))
        # Subtle dark brindle/glossy highlight
        brindle = (0.5 + 0.5 * np.sin(2*np.pi*xx/5.0 + 0.5*yy/4.0)) * pet * 0.25
        img = blend(img, brindle, (0.34, 0.24, 0.16))
        # White chest patch + small white nose/chin strip
        chest = soft_ellipse(51, 32, 12, 8.5, 3.5) * body
        img = blend(img, chest, (0.92, 0.91, 0.90))
        img = add_fur(img, pet, 220, 0.035, "sleek")
        img = add_eyes(img, 26.0, 6.2, 1.9, (0.22, 0.14, 0.09), 1.1, slit=False)
        img = blend(img, soft_ellipse(32.5, 32, 2.6, 3.6, 5.0), (0.06, 0.06, 0.06))
        # Wide pink smile/tongue!
        mouth = soft_ellipse(37.5, 32, 2.6, 6.0, 4.0) * head
        img = blend(img, mouth, (0.76, 0.36, 0.40))
        return img

# Build 12 breed portraits in listed-breed order 0..11 + 4 controls
imgs3 = np.zeros((16, 3, H, W_im), dtype=np.float64)
for b in range(12):
    imgs3[b] = (build_portrait(b) - 0.5) / 0.25

# 12: Generic neutral mid-grey CAT (pointed ears, indoor bg, neutral eyes)
img12 = make_bg("indoor_cool", 130)
b12 = soft_ellipse(54, 32, 20, 18, 3.6)
h12 = soft_ellipse(29, 32, 12.5, 13.0, 3.8)
eL12 = soft_triangle((9, 17), (22, 18), (19, 28), 1.0)
eR12 = soft_triangle((9, 47), (22, 46), (19, 36), 1.0)
p12 = np.maximum.reduce([b12, h12, eL12, eR12])
img12 = blend(img12, p12, (0.50, 0.50, 0.50))
img12 = add_fur(img12, p12, 230, 0.045, "medium")
img12 = add_eyes(img12, 27.5, 5.5, 2.5, (0.50, 0.50, 0.50), 1.0, slit=True)
img12 = blend(img12, soft_ellipse(33.5, 32, 1.5, 1.9, 5.0), (0.35, 0.35, 0.35))
imgs3[12] = (img12 - 0.5) / 0.25

# 13: Generic neutral mid-grey DOG (floppy ears, dog snout, outdoor grass bg)
img13 = make_bg("outdoor_grass", 140)
b13 = soft_ellipse(54, 32, 20, 19, 3.6)
h13 = np.maximum(soft_ellipse(25, 32, 11.0, 11.0, 3.8), soft_ellipse(34, 32, 8.0, 7.0, 3.8))
eL13 = soft_ellipse(29, 19.5, 10.0, 4.5, 3.5, angle=0.15)
eR13 = soft_ellipse(29, 44.5, 10.0, 4.5, 3.5, angle=-0.15)
p13 = np.maximum.reduce([b13, h13, eL13, eR13])
img13 = blend(img13, p13, (0.50, 0.50, 0.50))
img13 = add_fur(img13, p13, 240, 0.045, "medium")
img13 = add_eyes(img13, 25.5, 5.0, 1.8, (0.20, 0.20, 0.20), 1.1, slit=False)
img13 = blend(img13, soft_ellipse(35.0, 32, 2.8, 3.4, 5.0), (0.08, 0.08, 0.08))
imgs3[13] = (img13 - 0.5) / 0.25

# 14: GSP variant #2 (side-standing full body on grass: liver head, white+liver-spotted torso & legs!)
img14 = make_bg("outdoor_field", 150)
torso = soft_ellipse(37, 36, 10, 17, 3.8)
neck = soft_ellipse(30, 21, 9, 6, 3.8, angle=-0.3)
hd14 = soft_ellipse(22, 16, 6.5, 7.5, 4.0)
ear14 = soft_ellipse(25, 19.5, 6.0, 3.2, 4.0)
legs = np.maximum.reduce([
    soft_ellipse(52, 23, 10, 2.5, 4.0), soft_ellipse(52, 29, 10, 2.5, 4.0),
    soft_ellipse(52, 45, 10, 2.8, 4.0), soft_ellipse(52, 50, 10, 2.8, 4.0)
])
p14 = np.maximum.reduce([torso, neck, hd14, ear14, legs])
img14 = blend(img14, p14, (0.88, 0.87, 0.85))
rng14 = np.random.default_rng(1414)
t14 = (rng14.random((H, W_im)) < 0.28).astype(np.float64) * p14
saddle = soft_ellipse(35, 38, 7.5, 11.0, 3.2) * torso
img14 = blend(img14, np.maximum.reduce([0.75 * t14, saddle, hd14, ear14]), (0.27, 0.17, 0.12))
img14 = add_fur(img14, p14, 250, 0.04, "sleek")
imgs3[14] = (img14 - 0.5) / 0.25

# 15: Staffie variant #2 (red/fawn smooth Staffie with white chest & dark muzzle on grass!)
img15 = make_bg("outdoor_grass", 160)
b15 = soft_ellipse(54, 32, 20, 20, 4.0)
h15 = soft_ellipse(28, 32, 12.5, 15.5, 4.2)
eL15 = soft_triangle((14, 15), (23, 18), (20, 26), 1.3)
eR15 = soft_triangle((14, 49), (23, 46), (20, 38), 1.3)
p15 = np.maximum.reduce([b15, h15, eL15, eR15])
img15 = blend(img15, p15, (0.58, 0.34, 0.19))
chest15 = soft_ellipse(51, 32, 12, 8.5, 3.5) * b15
img15 = blend(img15, chest15, (0.93, 0.92, 0.90))
img15 = add_fur(img15, p15, 260, 0.035, "sleek")
img15 = add_eyes(img15, 26.0, 6.2, 1.9, (0.22, 0.14, 0.09), 1.1, slit=False)
img15 = blend(img15, soft_ellipse(32.5, 32, 2.6, 3.6, 5.0), (0.06, 0.06, 0.06))
img15 = blend(img15, soft_ellipse(37.5, 32, 2.6, 6.0, 4.0) * h15, (0.76, 0.36, 0.40))
imgs3[15] = (img15 - 0.5) / 0.25

np.save("/work/probe3.npy", imgs3.reshape(16, -1))
print("\nSaved /work/probe3.npy with shape", imgs3.reshape(16, -1).shape)
