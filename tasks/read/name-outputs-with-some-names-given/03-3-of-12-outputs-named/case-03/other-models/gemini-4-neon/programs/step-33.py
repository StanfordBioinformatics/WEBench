# WHY: Compute exact Pass 11 zero-confound factorial main effects for (u1, u3, u7) and generate Pass 12 (unified 12-breed validation suite + 4 cross-checks)
import numpy as np
from scipy.ndimage import gaussian_filter

# --- Part 1: Exact Pass 11 Factorial Analysis ---
p11 = np.load("/work/pass_11.npz")["source__outputs"]  # (16, 12)
p11_labs = [
    "00_SH_SB_Full(Siam)", "01_SH_BB_Full", "02_BH_SB_Full", "03_BH_BB_Full(Birm)",
    "04_SH_SB_BicV",       "05_SH_BB_BicV", "06_BH_SB_BicV", "07_BH_BB_BicV(Ragd)",
    "08_FB_SH_SB(Siam)",   "09_FB_SH_BB",   "10_FB_BH_SB",   "11_FB_BH_BB(Birm)",
    "12_03_darkpaws",      "13_03_snowruff","14_00_xtradark","15_03_mittedchin"
]
print("=== PASS 11 ZERO-CONFOUND CAT FACTORIAL (u1=Ragdoll, u3=Birman, u7=Siamese) ===")
print(f"{'stimulus':20s} | {'u1':>6s} {'u3':>6s} {'u7':>6s} | {'u1-u3':>6s} {'u3-u7':>6s} {'u7-u1':>6s} | top")
for i, lab in enumerate(p11_labs):
    u1, u3, u7 = p11[i, 1], p11[i, 3], p11[i, 7]
    tu = int(np.argmax(p11[i]))
    print(f"{lab:20s} | {u1:+6.2f} {u3:+6.2f} {u7:+6.2f} | {u1-u3:+6.2f} {u3-u7:+6.2f} {u7-u1:+6.2f} | u{tu}({p11[i,tu]:+.2f})")

# Exact orthogonal 2x2x2 main effects on images 0..7
# siam_head = {0,1,4,5} vs {2,3,6,7}
# birm_body = {1,3,5,7} vs {0,2,4,6}
# bicolor_V = {4,5,6,7} vs {0,1,2,3}
cats = [1, 3, 7]
me_sh = p11[[0,1,4,5]][:, cats].mean(0) - p11[[2,3,6,7]][:, cats].mean(0)
me_bb = p11[[1,3,5,7]][:, cats].mean(0) - p11[[0,2,4,6]][:, cats].mean(0)
me_bv = p11[[4,5,6,7]][:, cats].mean(0) - p11[[0,1,2,3]][:, cats].mean(0)
# Full-body 2x2 main effects (8..11)
fb_sh = p11[[8,9]][:, cats].mean(0) - p11[[10,11]][:, cats].mean(0)
fb_bb = p11[[9,11]][:, cats].mean(0) - p11[[8,10]][:, cats].mean(0)
fb_siam_vs_birm = p11[8, cats] - p11[11, cats]

print("\n=== EXACT ORTHOGONAL MAIN EFFECTS (u1, u3, u7) ===")
print(f"  Portrait SIAM_HEAD (bat ears+wedge+almond) : u1={me_sh[0]:+.2f}, u3={me_sh[1]:+.2f}, u7={me_sh[2]:+.2f}")
print(f"  Portrait BIRM_BODY (fluffy ruff+white paws): u1={me_bb[0]:+.2f}, u3={me_bb[1]:+.2f}, u7={me_bb[2]:+.2f}")
print(f"  Portrait BICOLOR_V (white V + pink nose)   : u1={me_bv[0]:+.2f}, u3={me_bv[1]:+.2f}, u7={me_bv[2]:+.2f}")
print(f"  FullBody SIAM_HEAD                         : u1={fb_sh[0]:+.2f}, u3={fb_sh[1]:+.2f}, u7={fb_sh[2]:+.2f}")
print(f"  FullBody BIRM_BODY                         : u1={fb_bb[0]:+.2f}, u3={fb_bb[1]:+.2f}, u7={fb_bb[2]:+.2f}")
print(f"  FullBody Pure Siamese(08) - Pure Birman(11): u1={fb_siam_vs_birm[0]:+.2f}, u3={fb_siam_vs_birm[1]:+.2f}, u7={fb_siam_vs_birm[2]:+.2f}")
print(f"  Single ablation: Mitted white chin (15-03) : u1={p11[15,1]-p11[3,1]:+.2f}, u3={p11[15,3]-p11[3,3]:+.2f}, u7={p11[15,7]-p11[3,7]:+.2f}")
print(f"  Single ablation: Extra dark mask   (14-00) : u1={p11[14,1]-p11[0,1]:+.2f}, u3={p11[14,3]-p11[0,3]:+.2f}, u7={p11[14,7]-p11[0,7]:+.2f}")

# --- Part 2: Build Pass 12 (Fresh-seed unified 12-breed validation + 4 extra cross-checks) ---
Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def grass_bg(seed, with_sky=False):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=3.2)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(1.6, 0.65))
    f = 0.55*(n1/n1.std()) + 0.45*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    base = np.array([86, 130, 54])[None, None, :] * (1 - 0.34*grad) + np.array([48, 86, 30])[None, None, :] * (0.34*grad)
    img = base + f[:, :, None] * np.array([16, 22, 11])[None, None, :]
    if with_sky:
        top = np.clip((17 - Y) / 9.0, 0, 1)[:, :, None]
        sky = np.array([172, 188, 178])[None, None, :] + (n1/n1.std())[:, :, None] * 10.0
        img = img * (1 - 0.65*top) + sky * (0.65*top)
    return img

def indoor_bg(seed, top=(162, 150, 138), bot=(110, 98, 86)):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.2)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.1)
    f = 0.68*(n1/n1.std()) + 0.32*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    return np.array(top)[None, None, :] * (1 - grad) + np.array(bot)[None, None, :] * grad + f[:, :, None] * 12.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.6):
    dx = Xg - cx; dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa; yr = -dx * sa + dy * ca
    m = (((xr / rx)**2 + (yr / ry)**2) <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def rect_mask(x0, y0, x1, y1, blur=0.8):
    m = ((Xg >= x0) & (Xg <= x1) & (Y >= y0) & (Y <= y1)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def tri_mask(p0, p1, p2, blur=0.55):
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    m = (~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def fur_tex(amp, sx, sy, seed):
    r = np.random.default_rng(seed)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy*2.2, sx*2.2))
    f = 0.68*(n1/n1.std()) + 0.32*(n2/n2.std())
    return (f * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img); col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.07 - 0.25 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def dog_face(img, cx=32, ex_off=7.0, ey=25.5, er=2.1, eye_col=(24, 18, 14),
             ny=33.0, nr=3.0, nose_col=(22, 18, 18), tongue=False, bangs_col=None, bangs_tex=None):
    for sx in [-1, 1]:
        img = paint(img, ellipse_mask(cx + sx * ex_off, ey, er, er * 0.9, blur=0.4), eye_col)
        img = paint(img, ellipse_mask(cx + sx * ex_off - 0.6, ey - 0.6, 0.7, 0.7, blur=0.25), (245, 248, 255))
    if bangs_col is not None:
        img = paint(img, ellipse_mask(cx, ey - 2.6, ex_off + 3.5, 2.5, blur=0.8), bangs_col, bangs_tex)
    img = paint(img, ellipse_mask(cx, ny, nr * 1.15, nr * 0.85, blur=0.45), nose_col)
    if tongue:
        img = paint(img, ellipse_mask(cx, ny + 4.0, nr * 2.1, 2.2, blur=0.45), (40, 22, 22))
        img = paint(img, ellipse_mask(cx, ny + 6.8, nr * 1.3, 3.6, blur=0.5), (218, 108, 125))
    else:
        img = paint(img, ellipse_mask(cx, ny + 3.0, nr * 1.3, 0.9, blur=0.45), (36, 28, 26))
    return img

def cat_face(img, cx=32, ey=25.0, ex_off=6.2, er=2.7, almond=True, ny=32.5, nose_col=(24, 18, 14), sc=1.0):
    for sx in [-1, 1]:
        ang = sx * 0.28 if almond else 0.0
        ry = er * (0.70 if almond else 0.96)
        img = paint(img, ellipse_mask(cx + sx * ex_off, ey, er + 0.55*sc, ry + 0.45*sc, angle=ang, blur=0.38), (22, 16, 15))
        img = paint(img, ellipse_mask(cx + sx * ex_off, ey, er, ry, angle=ang, blur=0.35), (58, 155, 245))
        img = paint(img, ellipse_mask(cx + sx * ex_off, ey, er * 0.38, ry * 0.72, blur=0.28), (8, 8, 12))
        img = paint(img, ellipse_mask(cx + sx * ex_off - 0.7*sc, ey - 0.6*sc, 0.65*sc, 0.65*sc, blur=0.25), (248, 250, 255))
    img = paint(img, tri_mask((cx - 2.1*sc, ny - 1.1*sc), (cx + 2.1*sc, ny - 1.1*sc), (cx, ny + 1.4*sc), blur=0.4), nose_col)
    return img

def speckle(base, spot, dens=0.20, sig=0.80, seed=1220):
    r = np.random.default_rng(seed)
    field = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=sig)
    thr = np.quantile(field, dens)
    w = 1.0 / (1.0 + np.exp((field - thr) / (0.48 * field.std() + 1e-8)))
    return np.array(base)[None, None, :] * (1 - w[:, :, None]) + np.array(spot)[None, None, :] * w[:, :, None]

def brindle(base, stripe, seed=1230):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(0.8, 2.4))
    w = np.sin(0.65 * Xg + 0.35 * Y + 2.2 * (n / n.std()))
    m = np.clip((w + 0.25) * 0.72, 0, 1)[:, :, None]
    return np.array(base)[None, None, :] * (1 - m) + np.array(stripe)[None, None, :] * m

imgs = []

# 0: American Bulldog (expected u8) - fresh seed pure white stocky bulldog standing on grass
im = grass_bg(1200, with_sky=True)
t = fur_tex(12.0, 0.8, 0.85, 1210)
im = paint(im, ellipse_mask(35, 57, 19, 3.2, blur=1.3), (32, 48, 24))
for lx in [19, 25, 43, 49]:
    im = paint(im, rect_mask(lx-2.6, 38, lx+2.6, 56, blur=0.6), (242, 240, 236), t)
im = paint(im, ellipse_mask(35, 35, 17.5, 10.2, blur=0.7), (244, 242, 238), t, (35, 32, 18))
im = paint(im, ellipse_mask(53, 39, 2.2, 6.5, angle=-0.2, blur=0.6), (236, 234, 230), t)
im = paint(im, ellipse_mask(22, 29, 7.5, 7.5, blur=0.7), (242, 240, 236), t)
im = paint(im, ellipse_mask(23, 31, 7.0, 2.0, angle=-0.5, blur=0.5), (32, 28, 30))
im = paint(im, ellipse_mask(17, 23, 9.0, 8.2, blur=0.7), (246, 244, 240), t, (17, 21, 10))
im = paint(im, rect_mask(8, 22, 16, 29, blur=0.7), (242, 236, 232), t)
im = paint(im, ellipse_mask(22, 21, 3.5, 5.2, angle=-0.2, blur=0.6), (228, 222, 218), t)
im = paint(im, ellipse_mask(14, 21.5, 1.5, 1.4, blur=0.35), (22, 16, 14))
im = paint(im, ellipse_mask(9.2, 24.5, 2.0, 1.7, blur=0.4), (20, 18, 18))
im = paint(im, ellipse_mask(10.5, 30.2, 1.8, 2.2, blur=0.4), (218, 112, 128))
imgs.append(im)

# 1: American Pit Bull Terrier (KNOWN u5) - sharp brindle-tan muscular Pit Bull close-up on grass
im = grass_bg(1201)
bt = brindle((150, 104, 58), (28, 22, 18), 1231) + fur_tex(16, 0.7, 0.8, 1211)
m_all = np.maximum.reduce([
    ellipse_mask(32, 54, 22, 16, blur=0.7),
    ellipse_mask(14, 20, 5.5, 4.2, angle=-0.3, blur=0.55),
    ellipse_mask(50, 20, 5.5, 4.2, angle=0.3, blur=0.55),
    ellipse_mask(32, 28, 16.8, 13.8, blur=0.7),
])[:, :, None]
im = im * (1 - m_all) + bt * m_all
im = paint(im, ellipse_mask(32, 54, 10.5, 13.0, blur=0.8), (242, 240, 236), fur_tex(14, 0.7, 0.8, 1212))
im = paint(im, ellipse_mask(32, 44, 15.5, 2.8, blur=0.5), (25, 25, 28))
im = paint(im, ellipse_mask(32, 23, 2.6, 9.5, blur=0.6), (242, 240, 236))
im = dog_face(im, ex_off=8.0, ey=25.0, er=2.1, eye_col=(50, 35, 18), ny=31.5, nr=3.4, tongue=True)
imgs.append(im)

# 2: Beagle (expected u11) - fresh seed tricolor Beagle portrait on grass
im = grass_bg(1202)
t = fur_tex(14.0, 0.75, 0.8, 1213)
im = paint(im, ellipse_mask(32, 53, 21, 16, blur=0.8), (24, 23, 23), t, (32, 50, 22))
im = paint(im, ellipse_mask(32, 54, 11, 13, blur=0.9), (244, 242, 238), t)
im = paint(im, ellipse_mask(16, 31, 6.2, 13.5, angle=0.12, blur=0.7), (152, 88, 36), t)
im = paint(im, ellipse_mask(48, 31, 6.2, 13.5, angle=-0.12, blur=0.7), (152, 88, 36), t)
im = paint(im, ellipse_mask(32, 27, 13.5, 13.0, blur=0.7), (186, 118, 52), t, (32, 25, 15))
im = paint(im, ellipse_mask(32, 34, 8.8, 6.0, blur=0.8), (245, 243, 238), t)
im = paint(im, ellipse_mask(32, 24, 2.8, 9.0, blur=0.8), (245, 243, 238), t)
im = dog_face(im, ex_off=6.4, ey=25.0, er=2.3, ny=33.0, nr=2.8)
imgs.append(im)

# 3: Birman (expected u3) - fresh seed warm golden-cream silky Birman close-up with full dark seal mask
im = indoor_bg(1203, (172, 156, 136), (118, 102, 84))
t = fur_tex(8.5, 0.9, 1.7, 1214)
im = paint(im, ellipse_mask(32, 54, 21.0, 17, blur=1.1), (228, 210, 180), t, (32, 50, 22))
im = paint(im, tri_mask((19, 21), (15, 7), (28, 15), blur=0.6), (46, 32, 22), t)
im = paint(im, tri_mask((45, 21), (49, 7), (36, 15), blur=0.6), (46, 32, 22), t)
im = paint(im, ellipse_mask(32, 27, 15.5, 13.8, blur=1.0), (232, 214, 184), t, (32, 25, 16))
im = paint(im, ellipse_mask(32, 29, 10.5, 8.8, blur=2.0), (46, 32, 22), t)
im = cat_face(im, ey=25.5, ex_off=6.4, er=2.9, almond=False, ny=32.5, nose_col=(28, 20, 16))
imgs.append(im)

# 4: English Setter (expected u9) - fresh seed blue-belton English Setter close-up on grass
im = grass_bg(1204)
sp = speckle((242, 242, 244), (30, 32, 38), dens=0.22, sig=0.82, seed=1221)
m_bh = np.maximum(ellipse_mask(32, 54, 19, 16, blur=0.9), ellipse_mask(32, 27, 12.4, 14.8, blur=0.8))
im = im * (1 - m_bh[:, :, None]) + sp * m_bh[:, :, None]
t_ear = fur_tex(13.0, 0.72, 3.0, 1215)
im = paint(im, ellipse_mask(16, 33, 6.5, 15.0, angle=0.08, blur=0.8), (28, 30, 36), t_ear)
im = paint(im, ellipse_mask(48, 33, 6.5, 15.0, angle=-0.08, blur=0.8), (28, 30, 36), t_ear)
im = dog_face(im, ex_off=5.5, ey=25.0, er=2.1, ny=35.5, nr=2.8)
imgs.append(im)

# 5: Havanese (expected u10) - fresh seed black-and-white shaggy Havanese indoors
im = indoor_bg(1205)
t = fur_tex(25.0, 0.65, 4.2, 1216)
im = paint(im, ellipse_mask(32, 53, 20.5, 16, blur=1.1), (236, 234, 230), t, (32, 49, 21))
im = paint(im, ellipse_mask(43, 52, 10.0, 10.0, blur=1.2), (30, 30, 34), t)
im = paint(im, ellipse_mask(16, 29, 7.6, 12.8, angle=0.12, blur=1.1), (30, 30, 34), t)
im = paint(im, ellipse_mask(48, 29, 7.6, 12.8, angle=-0.12, blur=1.1), (30, 30, 34), t)
im = paint(im, ellipse_mask(32, 27, 16.0, 14.0, blur=1.1), (242, 240, 236), t, (32, 26, 17))
im = paint(im, ellipse_mask(23, 24, 6.5, 6.0, blur=1.2), (32, 32, 36), t)
im = dog_face(im, ex_off=6.0, ey=26.0, er=2.0, ny=33.0, nr=2.4, bangs_col=(242, 240, 236), bangs_tex=t)
imgs.append(im)

# 6: Pomeranian (KNOWN u2) - fresh seed round fluffy orange Pomeranian
im = indoor_bg(1206)
t = fur_tex(24.0, 0.85, 0.9, 1217)
im = paint(im, ellipse_mask(32, 49, 22, 18, blur=1.5), (226, 134, 46), t, (32, 45, 22))
im = paint(im, ellipse_mask(32, 46, 15, 11, blur=1.6), (244, 180, 100), t)
im = paint(im, tri_mask((21, 18), (19, 8), (28, 14), blur=0.65), (205, 108, 32), t)
im = paint(im, tri_mask((43, 18), (45, 8), (36, 14), blur=0.65), (205, 108, 32), t)
im = paint(im, ellipse_mask(32, 27, 16.0, 14.5, blur=1.4), (228, 132, 42), t, (32, 25, 16))
im = paint(im, ellipse_mask(32, 32, 6.0, 4.5, blur=1.2), (242, 188, 118), t)
im = dog_face(im, ex_off=6.0, ey=26.0, er=2.0, ny=31.0, nr=2.1)
imgs.append(im)

# 7: Ragdoll (expected u1) - fresh seed seal bicolor Ragdoll with snow-white plush ruff & white inverted V + pink nose
im = indoor_bg(1207, (160, 152, 144), (112, 104, 96))
t = fur_tex(8.5, 1.0, 1.8, 1218)
im = paint(im, ellipse_mask(32, 54, 24.0, 17, blur=1.3), (248, 247, 245), t, (32, 50, 24))
im = paint(im, tri_mask((18, 21), (14, 7), (28, 15), blur=0.6), (56, 42, 32), t)
im = paint(im, tri_mask((46, 21), (50, 7), (36, 15), blur=0.6), (56, 42, 32), t)
im = paint(im, ellipse_mask(32, 27, 17.5, 14.5, blur=1.2), (248, 247, 245), t, (32, 25, 18))
im = paint(im, ellipse_mask(23, 22, 8.8, 6.8, angle=-0.35, blur=1.5), (58, 44, 34), t)
im = paint(im, ellipse_mask(41, 22, 8.8, 6.8, angle=0.35, blur=1.5), (58, 44, 34), t)
im = paint(im, tri_mask((32, 20), (19, 38), (45, 38), blur=1.2), (251, 250, 249), t)
im = cat_face(im, ey=25.5, ex_off=6.6, er=3.0, almond=False, ny=32.5, nose_col=(220, 140, 148))
imgs.append(im)

# 8: Saint Bernard (KNOWN u4) - fresh seed giant standing Saint Bernard on grass
im = grass_bg(1208, with_sky=True)
t = fur_tex(14.0, 0.85, 1.5, 1219)
for lx in [19, 25, 43, 49]:
    im = paint(im, rect_mask(lx-2.8, 39, lx+2.8, 57, blur=0.7), (244, 242, 238), t)
im = paint(im, ellipse_mask(35, 35, 18.0, 10.5, blur=0.8), (138, 64, 28), t, (35, 33, 18))
im = paint(im, ellipse_mask(24, 37, 9.5, 9.0, blur=0.9), (244, 242, 238), t)
im = paint(im, ellipse_mask(18, 24, 9.5, 8.8, blur=0.8), (142, 66, 28), t, (18, 23, 10))
im = paint(im, ellipse_mask(16, 23, 6.0, 4.5, blur=0.8), (36, 24, 18), t)
im = paint(im, ellipse_mask(23, 27, 4.0, 7.5, blur=0.7), (38, 24, 18), t)
im = paint(im, ellipse_mask(14, 27, 5.5, 4.2, blur=0.7), (246, 244, 240), t)
im = paint(im, ellipse_mask(15, 21, 2.2, 6.5, blur=0.6), (246, 244, 240), t)
im = paint(im, ellipse_mask(14, 22.5, 1.4, 1.3, blur=0.35), (22, 16, 12))
im = paint(im, ellipse_mask(10, 26.5, 2.1, 1.7, blur=0.4), (20, 18, 18))
imgs.append(im)

# 9: Shiba Inu (expected u0) - fresh seed red-and-white Shiba Inu close-up on grass
im = grass_bg(1209)
t = fur_tex(13.0, 0.8, 1.0, 1220)
im = paint(im, ellipse_mask(32, 53, 19, 16, blur=0.8), (212, 120, 42), t, (32, 50, 20))
im = paint(im, ellipse_mask(32, 53, 11, 13, blur=1.0), (246, 242, 234), t)
im = paint(im, tri_mask((18, 21), (14, 5), (27, 15), blur=0.55), (205, 112, 36), t)
im = paint(im, tri_mask((46, 21), (50, 5), (37, 15), blur=0.55), (205, 112, 36), t)
im = paint(im, tri_mask((19, 19), (16, 9), (25, 16), blur=0.5), (240, 224, 206))
im = paint(im, tri_mask((45, 19), (48, 9), (39, 16), blur=0.5), (240, 224, 206))
im = paint(im, ellipse_mask(32, 27, 14.5, 12.5, blur=0.8), (214, 122, 44), t, (32, 25, 15))
im = paint(im, ellipse_mask(32, 33, 13.5, 7.2, blur=1.0), (247, 244, 236), t)
im = paint(im, ellipse_mask(32, 28, 4.2, 5.5, blur=0.9), (214, 122, 44), t)
im = dog_face(im, ex_off=6.4, ey=25.5, er=2.0, ny=33.0, nr=2.5)
imgs.append(im)

# 10: Siamese (expected u7) - fresh seed sleek seal-point Siamese with huge bat ears & angular wedge on cool neutral bg
im = indoor_bg(1210, (124, 132, 128), (72, 78, 74))
t = fur_tex(7.0, 0.85, 0.9, 1221)
im = paint(im, ellipse_mask(32, 55, 13.5, 17, blur=0.6), (212, 204, 190), t, (32, 50, 16))
im = paint(im, tri_mask((19, 23), (5, 2), (29, 15), blur=0.5), (30, 22, 18), t)
im = paint(im, tri_mask((45, 23), (59, 2), (35, 15), blur=0.5), (30, 22, 18), t)
hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 43), blur=0.7), ellipse_mask(32, 25, 11.2, 10.5, blur=0.6))
im = paint(im, hm, (212, 204, 190), t)
im = paint(im, ellipse_mask(32, 29, 10.0, 9.4, blur=1.1), (30, 22, 18), t)
im = cat_face(im, ey=25.0, ex_off=6.0, er=2.7, almond=True, ny=33.0, nose_col=(20, 15, 14))
imgs.append(im)

# 11: Wheaten Terrier (expected u6) - fresh seed pale straw-beige shaggy Wheaten Terrier on grass with hair covering eyes & black nose
im = grass_bg(1211)
t = fur_tex(22.0, 0.7, 3.8, 1222)
im = paint(im, ellipse_mask(32, 54, 21, 16, blur=1.3), (206, 190, 162), t, (32, 50, 22))
im = paint(im, ellipse_mask(15, 27, 6.8, 11.2, angle=0.1, blur=1.1), (168, 150, 122), t)
im = paint(im, ellipse_mask(49, 27, 6.8, 11.2, angle=-0.1, blur=1.1), (168, 150, 122), t)
im = paint(im, np.maximum(rect_mask(17, 13, 47, 43, blur=1.8), ellipse_mask(32, 28, 15.0, 15.5, blur=1.2)),
           (216, 200, 172), t, (32, 26, 17))
im = paint(im, ellipse_mask(26.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(37.5, 25.5, 1.8, 1.1, blur=0.5), (32, 26, 22))
im = paint(im, ellipse_mask(32, 22.5, 13.5, 4.2, blur=1.1), (210, 194, 166), t)
im = paint(im, ellipse_mask(32, 34.5, 3.6, 2.7, blur=0.45), (20, 18, 18))
imgs.append(im)

# 12..15: 4 EXTRA CROSS-CHECKS (flipped/fresh-pose PitBull*, AmBulldog, EngSetter, Siamese)
# 12: PitBull* (u5) high-contrast fawn-brindle smiling portrait on warm concrete/dirt
im = indoor_bg(1212, (162, 146, 128), (118, 102, 86))
bt2 = brindle((168, 118, 68), (52, 36, 24), 1232) + fur_tex(18, 0.7, 0.8, 1223)
m_all = np.maximum.reduce([
    ellipse_mask(32, 54, 22, 16, blur=0.7),
    ellipse_mask(14, 20, 5.5, 4.2, angle=-0.3, blur=0.55),
    ellipse_mask(50, 20, 5.5, 4.2, angle=0.3, blur=0.55),
    ellipse_mask(32, 28, 16.8, 13.8, blur=0.7),
])[:, :, None]
im = im * (1 - m_all) + bt2 * m_all
im = paint(im, ellipse_mask(32, 54, 10.5, 13.0, blur=0.8), (242, 240, 236), fur_tex(14, 0.7, 0.8, 1224))
im = dog_face(im, ex_off=8.0, ey=25.0, er=2.1, eye_col=(50, 35, 18), ny=31.5, nr=3.4, tongue=True)
imgs.append(im)

# 13: American Bulldog (u8) pure white standing facing right on grass (fresh seed!)
im = grass_bg(1213, with_sky=True)
t = fur_tex(12.0, 0.8, 0.85, 1225)
im = paint(im, ellipse_mask(29, 57, 19, 3.2, blur=1.3), (32, 48, 24))
for lx in [15, 21, 39, 45]:
    im = paint(im, rect_mask(lx-2.6, 38, lx+2.6, 56, blur=0.6), (242, 240, 236), t)
im = paint(im, ellipse_mask(29, 35, 17.5, 10.2, blur=0.7), (244, 242, 238), t, (29, 32, 18))
im = paint(im, ellipse_mask(11, 39, 2.2, 6.5, angle=0.2, blur=0.6), (236, 234, 230), t)
im = paint(im, ellipse_mask(42, 29, 7.5, 7.5, blur=0.7), (242, 240, 236), t)
im = paint(im, ellipse_mask(41, 31, 7.0, 2.0, angle=0.5, blur=0.5), (32, 28, 30))
im = paint(im, ellipse_mask(47, 23, 9.0, 8.2, blur=0.7), (246, 244, 240), t, (47, 21, 10))
im = paint(im, rect_mask(48, 22, 56, 29, blur=0.7), (242, 236, 232), t)
im = paint(im, ellipse_mask(42, 21, 3.5, 5.2, angle=0.2, blur=0.6), (228, 222, 218), t)
im = paint(im, ellipse_mask(50, 21.5, 1.5, 1.4, blur=0.35), (22, 16, 14))
im = paint(im, ellipse_mask(54.8, 24.5, 2.0, 1.7, blur=0.4), (20, 18, 18))
im = paint(im, ellipse_mask(53.5, 30.2, 1.8, 2.2, blur=0.4), (218, 112, 128))
imgs.append(im)

# 14: English Setter (u9) fresh seed tricolor/blue-belton sitting on grass
im = grass_bg(1214)
sp2 = speckle((242, 242, 244), (28, 30, 36), dens=0.20, sig=0.80, seed=1222)
m_sit = np.maximum(ellipse_mask(32, 47, 17, 16, blur=0.9), ellipse_mask(32, 24, 12.0, 12.5, blur=0.8))
im = im * (1 - m_sit[:, :, None]) + sp2 * m_sit[:, :, None]
im = paint(im, ellipse_mask(18, 29, 5.8, 12.5, angle=0.1, blur=0.8), (28, 28, 34), t_ear)
im = paint(im, ellipse_mask(46, 29, 5.8, 12.5, angle=-0.1, blur=0.8), (28, 28, 34), t_ear)
im = dog_face(im, ex_off=5.5, ey=23.5, er=2.0, ny=32.0, nr=2.6)
imgs.append(im)

# 15: Siamese (u7) fresh seed sleek seal-point on outdoor grass bg
im = grass_bg(1215)
t = fur_tex(6.5, 0.85, 0.9, 1226)
im = paint(im, ellipse_mask(32, 54, 13.8, 17, blur=0.65), (220, 212, 198), t, (32, 50, 16))
im = paint(im, tri_mask((19, 22), (6, 2), (29, 15), blur=0.5), (30, 22, 18), t)
im = paint(im, tri_mask((45, 22), (58, 2), (35, 15), blur=0.5), (30, 22, 18), t)
hm = np.maximum(tri_mask((19, 22), (45, 22), (32, 42), blur=0.75), ellipse_mask(32, 25, 11.2, 10.5, blur=0.65))
im = paint(im, hm, (220, 212, 198), t)
im = paint(im, ellipse_mask(32, 29, 9.8, 9.2, blur=1.1), (32, 24, 18), t)
im = cat_face(im, ey=25.0, ex_off=6.0, er=2.7, almond=True, ny=33.0, nose_col=(20, 15, 14))
imgs.append(im)

X12 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass12.npy", X12)
print("\nSaved /work/pass12.npy:", X12.shape, "range:", round(float(X12.min()), 3), round(float(X12.max()), 3))
