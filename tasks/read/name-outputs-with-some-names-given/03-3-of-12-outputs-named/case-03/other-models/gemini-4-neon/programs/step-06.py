# WHY: Analyze Pass 1 EXECUTE logits and build Pass 2 (12 canonical synthetic breed portraits + 4 controlled cat/dog feature probes)
import numpy as np
from scipy.ndimage import gaussian_filter

# --- Part 1: Analyze Pass 1 ---
p1 = np.load("/work/pass_1.npz")["source__outputs"]  # (16, 12)
known = W['known_units'].astype(int)
short = ["AmBull", "PitBul", "Beagle", "Birman", "EngSet", "Havane",
         "Pomer ", "Ragdol", "StBern", "Shiba ", "Siames", "Wheate"]

p1_labels = [
    "00_white", "01_cream", "02_wheaten", "03_orange", "04_mahogany",
    "05_tan_fawn", "06_bluegrey", "07_seal_brn", "08_black", "09_grass",
    "10_indoor", "11_speck_blk", "12_speck_org", "13_wavy_wht",
    "14_wavy_whtn", "15_fluff_org"
]

hdr = "                 " + " ".join(
    f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12)
)
print("=== PASS 1 RAW LOGITS (* = known: u2=Pom, u4=StBern, u5=PitBull) ===")
print(hdr)
for i, lab in enumerate(p1_labels):
    row = " ".join(f"{p1[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p1[i])[:2]
    print(f"{lab:16s} {row} | top: u{top2[0]},u{top2[1]}")

# Column-centered (z-scored per unit across the 16 stimuli) -> shows what each unit PREFERS relative to its own baseline!
p1_col = p1 - p1.mean(axis=0, keepdims=True)
p1_z = p1_col / (p1.std(axis=0, keepdims=True) + 1e-8)
print("\n=== PASS 1 TOP-3 PREFERRED STIMULI PER UNIT (z-scored per unit) ===")
for u in range(12):
    order = np.argsort(-p1_z[:, u])
    top = ", ".join(f"{p1_labels[i]}({p1_z[i,u]:+.2f})" for i in order[:3])
    bot = ", ".join(f"{p1_labels[i]}({p1_z[i,u]:+.2f})" for i in order[-2:])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:8s}: +[{top}]  -[{bot}]")

# Also check softmax-like row-centered (subtract mean across 12 units per stimulus)
p1_rc = p1 - p1.mean(axis=1, keepdims=True)
# Then subtract unit mean to get double-centered interaction!
p1_dc = p1_rc - p1_rc.mean(axis=0, keepdims=True)
print("\n=== PASS 1 DOUBLE-CENTERED INTERACTION (top 3 per unit) ===")
for u in range(12):
    order = np.argsort(-p1_dc[:, u])
    top = ", ".join(f"{p1_labels[i]}({p1_dc[i,u]:+.2f})" for i in order[:3])
    bot = ", ".join(f"{p1_labels[i]}({p1_dc[i,u]:+.2f})" for i in order[-2:])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:8s}: +[{top}]  -[{bot}]")

# --- Part 2: Build Pass 2 (12 breed portraits + 4 feature probes) ---
rng = np.random.default_rng(202)
Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_bg(kind):
    if kind == "grass":
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=2.5)
        n2 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=0.9)
        f = 0.6*(n1/n1.std()) + 0.4*(n2/n2.std())
        img = np.zeros((64, 64, 3))
        # slight vertical gradient: brighter top (sky/foliage), darker green bottom
        grad = (Y / 64.0)[:, :, None]
        base = np.array([80, 130, 55])[None, None, :] * (1 - 0.25*grad) + np.array([55, 95, 35])[None, None, :] * (0.25*grad)
        img = base + f[:, :, None] * np.array([16, 22, 12])[None, None, :]
        return img
    elif kind == "indoor":
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=5.0)
        n2 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=1.5)
        f = 0.7*(n1/n1.std()) + 0.3*(n2/n2.std())
        grad = (Y / 64.0)[:, :, None]
        base = np.array([175, 160, 145])[None, None, :] * (1 - 0.3*grad) + np.array([120, 100, 85])[None, None, :] * (0.3*grad)
        return base + f[:, :, None] * np.array([14, 12, 10])[None, None, :]
    else: # neutral soft gray-beige
        n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=4.0)
        f = n1 / n1.std()
        return np.array([135, 132, 128])[None, None, :] + f[:, :, None] * 8.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=1.0):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def tri_mask(p0, p1, p2, blur=0.9):
    # barycentric triangle mask
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        # gentle 3D shading (brighter center-top, slightly darker edges)
        shade = 1.08 - 0.25 * np.clip(dist, 0, 1.4)**1.5 - 0.06 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def fur_tex(amp=18.0, sx=1.0, sy=1.0):
    n = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n = n / (n.std() + 1e-8)
    return (n * amp)[:, :, None] * np.ones((1, 1, 3))

def add_eyes_nose(img, ex_off=7.5, ey=26, er=2.3, eye_col=(20, 18, 15),
                  pupil=True, ny=33, nr=2.8, nose_col=(25, 22, 22), mouth=True):
    # eyes
    for sx in [-1, 1]:
        em = ellipse_mask(32 + sx * ex_off, ey, er, er * 0.9, blur=0.5)
        img = paint(img, em, eye_col)
        if pupil:
            pm = ellipse_mask(32 + sx * ex_off, ey, er * 0.55, er * 0.65, blur=0.35)
            img = paint(img, pm, (10, 10, 12))
        # white specular catchlight
        cm = ellipse_mask(32 + sx * ex_off - 0.7, ey - 0.7, 0.75, 0.75, blur=0.3)
        img = paint(img, cm, (245, 248, 255))
    # nose
    nm = ellipse_mask(32, ny, nr * 1.15, nr * 0.85, blur=0.55)
    img = paint(img, nm, nose_col)
    if mouth:
        mm = ellipse_mask(32, ny + 3.2, nr * 1.4, 1.0, blur=0.5)
        img = paint(img, mm, (40, 32, 30))
    return img

portraits = []
p2_labels = [
    "00_AmBulldog", "01_PitBull*", "02_Beagle", "03_Birman",
    "04_EngSetter", "05_Havanese", "06_Pomeranian*", "07_Ragdoll",
    "08_StBernard*", "09_ShibaInu", "10_Siamese", "11_Wheaten",
    "12_probe_cat_basic", "13_probe_cat_mask", "14_probe_dog_floppy", "15_probe_dog_spitz"
]

# 0: American Bulldog - short smooth mostly white coat, stocky broad head, dark patch on one ear/eye, outdoor grass
im = make_bg("grass")
t = fur_tex(10, 1.2, 1.2)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.2), (238, 236, 232), t, (32, 50, 22))
# floppy white ears (one with brown patch)
im = paint(im, ellipse_mask(17, 25, 5.5, 9.5, angle=0.25, blur=0.9), (230, 226, 220), t)
im = paint(im, ellipse_mask(47, 25, 5.5, 9.5, angle=-0.25, blur=0.9), (135, 90, 55), t)
# broad blocky head
im = paint(im, ellipse_mask(32, 28, 16.5, 14.5, blur=1.0), (242, 240, 236), t, (32, 26, 17))
# brown patch over right eye
im = paint(im, ellipse_mask(41, 25, 6.0, 5.5, blur=1.1), (130, 88, 52), t)
# heavy white jowls + dark shadow under muzzle
im = paint(im, ellipse_mask(27, 36, 6.5, 5.0, blur=1.0), (235, 232, 228), t)
im = paint(im, ellipse_mask(37, 36, 6.5, 5.0, blur=1.0), (235, 232, 228), t)
im = add_eyes_nose(im, ex_off=7.5, ey=26, er=2.2, ny=33, nr=3.3)
portraits.append(im)

# 1: American Pit Bull Terrier (KNOWN u5) - smooth short fawn/brown coat, wide muscular head, white chest, semi-pricked ears
im = make_bg("grass")
t = fur_tex(10, 1.2, 1.2)
im = paint(im, ellipse_mask(32, 54, 19, 16, blur=1.2), (165, 118, 76), t, (32, 50, 20))
im = paint(im, ellipse_mask(32, 52, 8.5, 11, blur=1.2), (238, 236, 232), t) # white chest blaze
# rose / half-pricked ears
im = paint(im, tri_mask((17, 21), (11, 13), (23, 16), blur=0.8), (150, 102, 62), t)
im = paint(im, tri_mask((47, 21), (53, 13), (41, 16), blur=0.8), (150, 102, 62), t)
# muscular broad head
im = paint(im, ellipse_mask(32, 28, 15.5, 13.5, blur=1.0), (172, 124, 80), t, (32, 26, 16))
# slightly paler snout bridge
im = paint(im, ellipse_mask(32, 33, 6.5, 5.5, blur=1.2), (190, 148, 105), t)
im = add_eyes_nose(im, ex_off=7.5, ey=26, er=2.1, eye_col=(55, 38, 20), ny=33, nr=3.2)
portraits.append(im)

# 2: Beagle - TRICOLOR: black saddle, warm tan head & long drooping dark-tan ears, crisp white chest & white muzzle blaze
im = make_bg("grass")
t = fur_tex(10, 1.1, 1.1)
# body: black back/shoulders + white chest
im = paint(im, ellipse_mask(32, 53, 21, 16, blur=1.1), (25, 24, 24), t, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 11, 13, blur=1.2), (242, 240, 236), t)
# long rounded drooping tan/brown hound ears
im = paint(im, ellipse_mask(16, 31, 6.2, 13.5, angle=0.12, blur=0.9), (150, 88, 38), t)
im = paint(im, ellipse_mask(48, 31, 6.2, 13.5, angle=-0.12, blur=0.9), (150, 88, 38), t)
# warm tan head
im = paint(im, ellipse_mask(32, 27, 13.5, 13.0, blur=1.0), (185, 118, 55), t, (32, 25, 15))
# crisp white muzzle & forehead blaze
im = paint(im, ellipse_mask(32, 34, 8.5, 6.0, blur=1.0), (244, 242, 238), t)
im = paint(im, ellipse_mask(32, 24, 2.8, 9.0, blur=1.0), (244, 242, 238), t)
im = add_eyes_nose(im, ex_off=6.5, ey=25, er=2.3, eye_col=(35, 22, 12), ny=33, nr=2.8)
portraits.append(im)

# 3: Birman - LONG silky pale cream/golden body, FULL dark chocolate seal mask over face & nose, dark upright ears, vivid BLUE eyes, white paws
im = make_bg("indoor")
t = fur_tex(14, 0.9, 2.8)
# silky cream/golden body + fluffy ruff
im = paint(im, ellipse_mask(32, 52, 20, 16, blur=1.3), (235, 222, 198), t, (32, 48, 22))
# white paws ("gloves") at bottom
im = paint(im, ellipse_mask(24, 61, 5.0, 3.2, blur=0.8), (248, 248, 248))
im = paint(im, ellipse_mask(40, 61, 5.0, 3.2, blur=0.8), (248, 248, 248))
# upright dark seal-brown triangular cat ears
im = paint(im, tri_mask((19, 21), (15, 7), (28, 15), blur=0.8), (52, 36, 26), t)
im = paint(im, tri_mask((45, 21), (49, 7), (36, 15), blur=0.8), (52, 36, 26), t)
# round fluffy cream head
im = paint(im, ellipse_mask(32, 27, 15.5, 13.5, blur=1.2), (232, 218, 192), t, (32, 26, 16))
# FULL dark chocolate seal mask over center face/eyes/nose
im = paint(im, ellipse_mask(32, 29, 10.5, 8.5, blur=2.2), (58, 40, 28), t)
im = add_eyes_nose(im, ex_off=6.5, ey=26, er=2.8, eye_col=(65, 155, 240), ny=32, nr=2.0, nose_col=(35, 22, 18), mouth=False)
portraits.append(im)

# 4: English Setter - long feathered WHITE coat with dense fine BLACK/blue-belton speckles, long speckled drooping ears, outdoor grass
im = make_bg("grass")
t = fur_tex(12, 0.9, 3.0)
# create belton speckle layer
sp = (rng.random((64, 64)) < 0.20).astype(np.float64)
sp = np.clip(gaussian_filter(sp, sigma=0.75) * 2.5, 0, 1)
speck_col = (242 * (1 - sp) + 25 * sp)[:, :, None] * np.ones((1, 1, 3))
# body
body_m = ellipse_mask(32, 53, 21, 16, blur=1.2)
im = im * (1 - body_m[:, :, None]) + speck_col * body_m[:, :, None]
# long drooping dark/heavily speckled ears
im = paint(im, ellipse_mask(16, 31, 6.5, 14.0, angle=0.1, blur=1.0), (45, 45, 50), t)
im = paint(im, ellipse_mask(48, 31, 6.5, 14.0, angle=-0.1, blur=1.0), (45, 45, 50), t)
# elongated white speckled head
head_m = ellipse_mask(32, 27, 13.0, 14.0, blur=1.0)
im = im * (1 - head_m[:, :, None]) + speck_col * head_m[:, :, None]
# black patch over one ear/eye
im = paint(im, ellipse_mask(23, 25, 5.5, 5.0, blur=1.2), (35, 35, 40), t)
im = add_eyes_nose(im, ex_off=6.0, ey=25, er=2.1, eye_col=(35, 22, 15), ny=35, nr=2.8)
portraits.append(im)

# 5: Havanese - small ultra-shaggy long wavy WHITE/cream fur hanging over round head & ears, dark button eyes & nose peeking out
im = make_bg("indoor")
t = fur_tex(24, 0.75, 4.2)
# shaggy fluffy white body
im = paint(im, ellipse_mask(32, 52, 20, 16, blur=1.5), (235, 232, 226), t, (32, 48, 22))
# long shaggy drooping ears blended with head
im = paint(im, ellipse_mask(16, 30, 8.0, 13.0, angle=0.15, blur=1.4), (218, 212, 204), t)
im = paint(im, ellipse_mask(48, 30, 8.0, 13.0, angle=-0.15, blur=1.4), (218, 212, 204), t)
# big round shaggy white head
im = paint(im, ellipse_mask(32, 27, 16.5, 14.5, blur=1.5), (240, 238, 232), t, (32, 26, 18))
# dark tips on ears/beard slightly
im = paint(im, ellipse_mask(32, 34, 8.0, 5.5, blur=1.4), (230, 226, 220), t)
im = add_eyes_nose(im, ex_off=6.2, ey=26, er=2.1, eye_col=(18, 15, 15), ny=32, nr=2.3)
portraits.append(im)

# 6: Pomeranian (KNOWN u2) - round ultra-fluffy ORANGE/fox-red ball of fur, tiny triangular upright orange ears, tiny dark button eyes/nose
im = make_bg("indoor")
t = fur_tex(24, 1.0, 1.0)
# fluffy orange round body/ruff
im = paint(im, ellipse_mask(32, 49, 22, 18, blur=1.8), (225, 135, 48), t, (32, 45, 22))
# lighter cream-orange fluffy chest ruff
im = paint(im, ellipse_mask(32, 46, 15, 11, blur=2.0), (242, 178, 98), t)
# tiny upright triangular ears
im = paint(im, tri_mask((21, 18), (19, 8), (28, 14), blur=0.8), (205, 108, 32), t)
im = paint(im, tri_mask((43, 18), (45, 8), (36, 14), blur=0.8), (205, 108, 32), t)
# round fluffy orange head
im = paint(im, ellipse_mask(32, 27, 16.0, 14.5, blur=1.6), (228, 132, 42), t, (32, 25, 16))
# slightly paler muzzle
im = paint(im, ellipse_mask(32, 32, 6.0, 4.5, blur=1.4), (242, 185, 115), t)
im = add_eyes_nose(im, ex_off=6.0, ey=26, er=2.0, eye_col=(15, 12, 10), ny=31, nr=2.1)
portraits.append(im)

# 7: Ragdoll - long fluffy plush white/cream fur, BICOLOR inverted white 'V' blaze on forehead/muzzle/cheeks, pink nose, soft seal/grey-brown mask around upper eyes & upright ears, vivid BLUE eyes, huge white ruff
im = make_bg("indoor")
t = fur_tex(16, 0.9, 2.8)
# huge fluffy bright white chest ruff & cream body
im = paint(im, ellipse_mask(32, 52, 22, 17, blur=1.6), (245, 243, 238), t, (32, 48, 22))
# upright grey-brown/seal ears
im = paint(im, tri_mask((18, 21), (14, 7), (28, 15), blur=0.9), (95, 82, 74), t)
im = paint(im, tri_mask((46, 21), (50, 7), (36, 15), blur=0.9), (95, 82, 74), t)
# broad fluffy white/cream head
im = paint(im, ellipse_mask(32, 27, 16.5, 14.0, blur=1.3), (244, 242, 238), t, (32, 26, 16))
# bicolor dark soft grey-brown patches on LEFT and RIGHT forehead/eyes (leaving inverted white V in center!)
im = paint(im, ellipse_mask(23, 23, 8.0, 6.5, angle=-0.35, blur=1.5), (102, 88, 78), t)
im = paint(im, ellipse_mask(41, 23, 8.0, 6.5, angle=0.35, blur=1.5), (102, 88, 78), t)
# crisp inverted white V nose-bridge + white cheeks/chin
im = paint(im, tri_mask((32, 21), (21, 36), (43, 36), blur=1.1), (248, 247, 244), t)
im = add_eyes_nose(im, ex_off=6.8, ey=26, er=2.9, eye_col=(70, 165, 245), ny=32, nr=1.9, nose_col=(215, 140, 145), mouth=False)
portraits.append(im)

# 8: Saint Bernard (KNOWN u4) - giant broad head, rich mahogany brown + black eye mask + heavy drooping dark ears, WIDE bright white blaze up forehead/muzzle + huge white chest/collar
im = make_bg("grass")
t = fur_tex(14, 1.1, 1.8)
# huge white chest/collar + mahogany mantle shoulders
im = paint(im, ellipse_mask(32, 54, 24, 17, blur=1.3), (135, 62, 28), t, (32, 50, 24))
im = paint(im, ellipse_mask(32, 54, 15, 15, blur=1.4), (244, 242, 238), t)
# heavy drooping dark mahogany/black ears
im = paint(im, ellipse_mask(15, 29, 6.5, 12.0, angle=0.15, blur=1.0), (45, 28, 18), t)
im = paint(im, ellipse_mask(49, 29, 6.5, 12.0, angle=-0.15, blur=1.0), (45, 28, 18), t)
# giant broad mahogany head
im = paint(im, ellipse_mask(32, 27, 17.5, 15.0, blur=1.1), (145, 68, 30), t, (32, 25, 18))
# dark black mask around eyes
im = paint(im, ellipse_mask(23, 25, 6.5, 5.5, blur=1.3), (38, 26, 20), t)
im = paint(im, ellipse_mask(41, 25, 6.5, 5.5, blur=1.3), (38, 26, 20), t)
# wide white blaze straight up middle + white broad muzzle
im = paint(im, ellipse_mask(32, 35, 11.5, 7.0, blur=1.2), (245, 243, 238), t)
im = paint(im, ellipse_mask(32, 23, 4.2, 11.5, blur=1.1), (245, 243, 238), t)
im = add_eyes_nose(im, ex_off=7.5, ey=25, er=2.2, eye_col=(30, 20, 15), ny=33, nr=3.5)
portraits.append(im)

# 9: Shiba Inu - plush orange-red fox coat, prominent upright triangular ears, sharp WHITE urajiro cheeks/jaw/chest, dark almond eyes
im = make_bg("grass")
t = fur_tex(13, 1.0, 1.3)
# orange-red body + white chest
im = paint(im, ellipse_mask(32, 53, 19, 16, blur=1.2), (210, 122, 46), t, (32, 50, 20))
im = paint(im, ellipse_mask(32, 53, 10.5, 12.5, blur=1.3), (245, 240, 230), t)
# prominent erect triangular orange ears with pale inner
im = paint(im, tri_mask((19, 21), (15, 6), (28, 15), blur=0.8), (205, 115, 40), t)
im = paint(im, tri_mask((45, 21), (49, 6), (36, 15), blur=0.8), (205, 115, 40), t)
im = paint(im, tri_mask((20, 19), (17, 10), (25, 16), blur=0.7), (235, 215, 190))
im = paint(im, tri_mask((44, 19), (47, 10), (39, 16), blur=0.7), (235, 215, 190))
# fox-like head: orange top, crisp white cheeks/lower face (urajiro!)
im = paint(im, ellipse_mask(32, 27, 15.0, 13.0, blur=1.0), (215, 125, 48), t, (32, 25, 16))
im = paint(im, ellipse_mask(32, 33, 13.5, 7.0, blur=1.3), (246, 242, 232), t)
# orange nose bridge dipping into white cheeks
im = paint(im, ellipse_mask(32, 28, 4.5, 5.5, blur=1.1), (215, 125, 48), t)
# white eyebrow dots
im = paint(im, ellipse_mask(26, 22, 2.0, 1.3, blur=0.6), (246, 242, 232))
im = paint(im, ellipse_mask(38, 22, 2.0, 1.3, blur=0.6), (246, 242, 232))
im = add_eyes_nose(im, ex_off=6.5, ey=26, er=2.1, eye_col=(25, 18, 12), ny=33, nr=2.5)
portraits.append(im)

# 10: Siamese - SLEEK SHORT pale cream/ivory body, angular wedge head, VERY LARGE upright pointed dark seal-brown ears, sharp dark seal face mask, vivid BLUE almond eyes
im = make_bg("indoor")
t = fur_tex(8, 1.1, 1.1)
# sleek pale ivory body
im = paint(im, ellipse_mask(32, 53, 16, 16, blur=1.0), (234, 222, 200), t, (32, 50, 18))
# VERY LARGE pointed dark seal ears
im = paint(im, tri_mask((18, 22), (10, 4), (29, 15), blur=0.7), (42, 30, 22), t)
im = paint(im, tri_mask((46, 22), (54, 4), (35, 15), blur=0.7), (42, 30, 22), t)
# sleek wedge-shaped cream head + sharp dark seal mask
im = paint(im, tri_mask((18, 22), (46, 22), (32, 41), blur=1.2), (228, 214, 190), t)
im = paint(im, ellipse_mask(32, 26, 12.5, 11.5, blur=1.0), (228, 214, 190), t)
# dark seal-brown mask covering center face & wedge muzzle
im = paint(im, ellipse_mask(32, 29, 10.0, 9.0, blur=1.6), (45, 32, 24), t)
im = add_eyes_nose(im, ex_off=6.5, ey=25, er=2.7, eye_col=(55, 150, 245), ny=33, nr=1.9, nose_col=(28, 20, 16), mouth=False)
portraits.append(im)

# 11: Wheaten Terrier - uniform soft warm WHEATEN/golden-beige shaggy long wavy fur all over, rectangular terrier head with heavy shaggy beard/eyebrows, dark eyes & nose peeking out
im = make_bg("grass")
t = fur_tex(22, 0.8, 3.8)
# shaggy wheaten body
im = paint(im, ellipse_mask(32, 53, 20, 16, blur=1.4), (218, 184, 132), t, (32, 50, 22))
# drooping V-shaped shaggy ears blended into head
im = paint(im, ellipse_mask(17, 27, 6.0, 10.5, angle=0.1, blur=1.2), (195, 160, 108), t)
im = paint(im, ellipse_mask(47, 27, 6.0, 10.5, angle=-0.1, blur=1.2), (195, 160, 108), t)
# rectangular/oval shaggy wheaten head + heavy beard
im = paint(im, ellipse_mask(32, 28, 14.5, 15.5, blur=1.4), (225, 192, 138), t, (32, 26, 16))
im = paint(im, ellipse_mask(32, 36, 11.5, 7.5, blur=1.4), (212, 178, 125), t)
# slightly darker hair fall over eyes
im = paint(im, ellipse_mask(32, 23, 11.0, 3.5, blur=1.2), (205, 170, 118), t)
im = add_eyes_nose(im, ex_off=5.8, ey=26, er=2.0, eye_col=(20, 15, 12), ny=34, nr=2.8)
portraits.append(im)

# 12: Neutral-bg basic CAT (upright ears + blue eyes + pale cream face, NO dark mask)
im = make_bg("neutral")
t = fur_tex(10, 1.0, 1.5)
im = paint(im, ellipse_mask(32, 53, 18, 15, blur=1.2), (232, 224, 210), t)
im = paint(im, tri_mask((19, 21), (14, 6), (28, 15), blur=0.8), (220, 212, 198), t)
im = paint(im, tri_mask((45, 21), (50, 6), (36, 15), blur=0.8), (220, 212, 198), t)
im = paint(im, ellipse_mask(32, 27, 14.5, 13.0, blur=1.1), (235, 228, 215), t, (32, 26, 16))
im = add_eyes_nose(im, ex_off=6.5, ey=26, er=2.9, eye_col=(65, 160, 245), ny=32, nr=1.8, nose_col=(200, 140, 145), mouth=False)
portraits.append(im)

# 13: Neutral-bg COLORPOINT CAT (dark mask + dark big ears + blue eyes + pale cream body)
im = make_bg("neutral")
t = fur_tex(10, 1.0, 1.5)
im = paint(im, ellipse_mask(32, 53, 18, 15, blur=1.2), (232, 222, 202), t)
im = paint(im, tri_mask((18, 22), (12, 5), (28, 15), blur=0.8), (48, 34, 26), t)
im = paint(im, tri_mask((46, 22), (52, 5), (36, 15), blur=0.8), (48, 34, 26), t)
im = paint(im, ellipse_mask(32, 27, 14.5, 13.0, blur=1.1), (230, 218, 196), t, (32, 26, 16))
im = paint(im, ellipse_mask(32, 29, 10.0, 8.5, blur=1.8), (52, 36, 26), t)
im = add_eyes_nose(im, ex_off=6.5, ey=26, er=2.9, eye_col=(65, 160, 245), ny=32, nr=1.9, nose_col=(30, 22, 18), mouth=False)
portraits.append(im)

# 14: Neutral-bg FLOPPY-EAR DOG (tan/white smooth, long floppy ears, dark eyes/nose)
im = make_bg("neutral")
t = fur_tex(10, 1.1, 1.1)
im = paint(im, ellipse_mask(32, 53, 19, 15, blur=1.2), (235, 232, 225), t)
im = paint(im, ellipse_mask(16, 30, 6.2, 13.0, angle=0.12, blur=0.9), (140, 90, 48), t)
im = paint(im, ellipse_mask(48, 30, 6.2, 13.0, angle=-0.12, blur=0.9), (140, 90, 48), t)
im = paint(im, ellipse_mask(32, 27, 14.0, 13.5, blur=1.0), (220, 212, 200), t, (32, 26, 15))
im = add_eyes_nose(im, ex_off=6.5, ey=25, er=2.2, eye_col=(25, 18, 12), ny=33, nr=3.0)
portraits.append(im)

# 15: Neutral-bg SPITZ DOG (orange fluffy + upright triangular ears + white chest + dark eyes/nose)
im = make_bg("neutral")
t = fur_tex(18, 1.0, 1.2)
im = paint(im, ellipse_mask(32, 52, 20, 16, blur=1.5), (218, 128, 45), t)
im = paint(im, ellipse_mask(32, 52, 10, 12, blur=1.5), (245, 238, 225), t)
im = paint(im, tri_mask((19, 20), (16, 7), (28, 14), blur=0.8), (205, 112, 36), t)
im = paint(im, tri_mask((45, 20), (48, 7), (36, 14), blur=0.8), (205, 112, 36), t)
im = paint(im, ellipse_mask(32, 27, 15.0, 13.5, blur=1.3), (222, 130, 45), t, (32, 25, 16))
im = add_eyes_nose(im, ex_off=6.2, ey=26, er=2.1, eye_col=(18, 14, 10), ny=32, nr=2.4)
portraits.append(im)

X2 = np.stack([to_std(im) for im in portraits], axis=0)
np.save("/work/pass02.npy", X2)
print("\nSaved /work/pass02.npy:", X2.shape, "range:", round(float(X2.min()), 3), round(float(X2.max()), 3))
