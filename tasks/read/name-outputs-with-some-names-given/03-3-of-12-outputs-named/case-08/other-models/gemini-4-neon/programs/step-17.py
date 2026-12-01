# WHY: Analyze Pass 7 Group D counterfactuals, summarize top stimuli across Passes 1-7 for Group B & C units, and generate deconfounded Group C battery /work/probe8.npy.
import numpy as np

d7 = np.load("/work/pass_7.npz")
L7 = d7["source__outputs"]
names7 = [
    "00_col_GOLDEN", "01_col_LIVER", "02_col_BLACK",
    "03_CF_NO_bmask", "04_CF_YES_bmask",
    "05_CF_FLUFFY_lion", "06_CF_SLEEK_staff",
    "07_STAFF_black", "08_STAFF_bluegrey", "09_STAFF_brindle",
    "10_LEON_front", "11_LEON_side", "12_LEON_closeup",
    "13_GSP_front", "14_GSP_side", "15_STAFF_side",
]
print("=== PASS 7 RAW LOGITS (Group D {5:GSP, 6, 8} focus) ===")
print("stim               u5(GSP)    u6      u8  | u8-u6  | top2_all")
for i, nm in enumerate(names7):
    top2 = np.argsort(L7[i])[::-1][:2]
    print(f"{nm:18s} {L7[i,5]:+6.2f}  {L7[i,6]:+6.2f}  {L7[i,8]:+6.2f} | {L7[i,8]-L7[i,6]:+6.2f} | u{top2[0]}({L7[i,top2[0]]:+.1f}), u{top2[1]}({L7[i,top2[1]]:+.1f})")

print("\nPass 7 Key Group D Counterfactuals:")
for lbl, a, b in [("BLACK_MASK (Leon!)", 3, 4), ("SLEEK_STAFF - FLUFFY_LION", 5, 6), ("BLACK - GOLDEN coat", 0, 2), ("LIVER - GOLDEN coat", 0, 1)]:
    dl = L7[b] - L7[a]
    print(f"  {lbl:26s}: u5={dl[5]:+5.2f}, u6={dl[6]:+5.2f}, u8={dl[8]:+5.2f} | (u8-u6)={dl[8]-dl[6]:+5.2f}")

# Across all 7 passes, check pairwise relative dominance inside Group C {1, 2, 7} (using z-scored logits per unit across all 112 images!)
all_L = np.vstack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1, 8)])
all_names = []
p_labels = [
    ["p1_ivory","p1_wheaten","p1_golden","p1_orange","p1_chestnut","p1_liver","p1_charcoal","p1_silver","p1_bluegrey","p1_darkslate","p1_taupe","p1_grass","p1_foliage","p1_skyblue","p1_wood","p1_unifgrey"],
    ["p2_s_white","p2_s_wheat","p2_s_orang","p2_s_brown","p2_s_black","p2_s_bgrey","p2_s_green","p2_s_blue","p2_wnoise","p2_vhair","p2_spots","p2_stripes","p2_ticks","p2_coarse","p2_darkctr","p2_brtctr"],
    ["p3_Birman","p3_BSH","p3_Mau","p3_GSP","p3_Leon","p3_Pom","p3_Ragdoll","p3_RBlue","p3_Shiba","p3_Siamese","p3_StaffBlk","p3_Wheaten","p3_genCat","p3_genDog","p3_GSPside","p3_StaffFawn"],
    ["p4_eyeOR_b","p4_eyeGR_b","p4_eyeOR_d","p4_eyeGR_d","p4_solSil","p4_sptSil","p4_solBrz","p4_sptBrz","p4_round","p4_wedge","p4_BSHcl","p4_RBlcl","p4_Maucl","p4_BSHw","p4_RBldrk","p4_Maustr"],
    ["p5_eyeCOP","p5_eyeGLD","p5_eyeGRN","p5_eyeGRY","p5_ltSil","p5_medBG","p5_drkCB","p5_solSil","p5_Mface","p5_sptMau","p5_sideBG","p5_sideMau","p5_clBSH","p5_clRBl","p5_clMau","p5_BSHdrk"],
    ["p6_cWheat","p6_cGold","p6_cOrang","p6_cMahog","p6_noUraj","p6_yesUraj","p6_spitz","p6_puff","p6_terr","p6_smooth","p6_shaggy","p6_fluffy","p6_indoor","p6_grass","p6_sShiba","p6_sWheat"],
    ["p7_"+n for n in names7]
]
for lst in p_labels: all_names.extend(lst)

# Normalize each unit by ||fc2_w[u]|| and look at within-Group-C contrasts across ALL 112 images!
norms = np.linalg.norm(W["fc2_w"], axis=1)
Ln = all_L / norms[None, :]
print("\n=== TOP 8 STIMULI WHERE EACH GROUP C UNIT MOST EXCEEDS THE OTHER TWO (norm-scaled) ===")
for u, others in [(1, [2, 7]), (2, [1, 7]), (7, [1, 2])]:
    margin = Ln[:, u] - 0.5*(Ln[:, others[0]] + Ln[:, others[1]])
    top = np.argsort(margin)[::-1][:8]
    print(f"  u={u} > {others}: " + ", ".join(f"{all_names[i]}({margin[i]:+.2f})" for i in top))

print("\n=== TOP 8 STIMULI WHERE EACH GROUP B UNIT MOST EXCEEDS THE OTHER TWO (norm-scaled) ===")
for u, others in [(9, [10, 11]), (10, [9, 11]), (11, [9, 10])]:
    margin = Ln[:, u] - 0.5*(Ln[:, others[0]] + Ln[:, others[1]])
    top = np.argsort(margin)[::-1][:8]
    print(f"  u={u} > {others}: " + ", ".join(f"{all_names[i]}({margin[i]:+.2f})" for i in top))

# --- Build Pass 8 (/work/probe8.npy): Strictly Deconfounded Group C Battery! ---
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
    elif mode == "indoor":
        img = np.array([0.74, 0.68, 0.61])[:, None, None] + 0.09*n1[None] + 0.03*n2[None]
        fl = 1.0 / (1.0 + np.exp(np.clip(-(yy - 44.0)/4.0, -40, 40)))
        return np.clip(img * (1.0 - 0.25*fl[None]), 0, 1)
    else:  # neutral grey-beige
        return np.clip(np.array([0.52, 0.52, 0.50])[:, None, None] + 0.08*n1[None], 0, 1)

def add_eyes_std(img, ey, ex_off, er=1.9, covered=False):
    for sgn in [-1, 1]:
        ex = 32.0 + sgn * ex_off
        if covered:
            img = blend(img, soft_ellipse(ey, ex, er+0.6, er+1.0, 3.8), (0.32, 0.27, 0.20))
        else:
            img = blend(img, soft_ellipse(ey, ex, er+0.5, er+0.5, 5.0), (0.06, 0.05, 0.04))
            img = blend(img, soft_ellipse(ey, ex, er, er, 6.0), (0.16, 0.10, 0.06))
            img = blend(img, soft_ellipse(ey-0.6, ex-0.5, 0.65, 0.65, 6.0), (0.97, 0.97, 0.97))
    return img

def build_dog(coat_rgb, shape="spitz", bg="neutral", tex="smooth", urajiro=False,
              black_tan=False, ear_dark=0.0, bangs=False, big_nose=False, smile=False,
              inner_ear_white=False, closeup=False, seed=800):
    img = make_bg(bg, seed)
    sc = 1.20 if closeup else 1.0
    cy = 28.0 if not closeup else 30.0
    if shape == "spitz":
        body = soft_ellipse(54, 32, 19*sc, 17*sc, 4.0)
        head = soft_ellipse(cy, 32, 12.5*sc, 13.5*sc, 4.0)
        eL = soft_triangle((cy-21*sc, 32-16*sc), (cy-6*sc, 32-14*sc), (cy-9*sc, 32-4*sc), 0.9)
        eR = soft_triangle((cy-21*sc, 32+16*sc), (cy-6*sc, 32+14*sc), (cy-9*sc, 32+4*sc), 0.9)
    elif shape == "puffball":
        body = soft_ellipse(46, 32, 22*sc, 24*sc, 2.0)
        head = soft_ellipse(cy, 32, 13.5*sc, 14.5*sc, 2.3)
        eL = soft_triangle((cy-16*sc, 32-12*sc), (cy-6*sc, 32-13*sc), (cy-8*sc, 32-5*sc), 1.3)
        eR = soft_triangle((cy-16*sc, 32+12*sc), (cy-6*sc, 32+13*sc), (cy-8*sc, 32+5*sc), 1.3)
    elif shape == "terrier":
        body = soft_ellipse(55, 32, 20*sc, 19*sc, 2.6)
        head = np.maximum(soft_ellipse(cy-3*sc, 32, 10.5*sc, 12.0*sc, 2.8),
                          soft_ellipse(cy+8*sc, 32, 11.5*sc, 10.5*sc, 2.8))
        eL = soft_ellipse(cy-2*sc, 32-14*sc, 9.0*sc, 4.3*sc, 3.2, angle=0.22)
        eR = soft_ellipse(cy-2*sc, 32+14*sc, 9.0*sc, 4.3*sc, 3.2, angle=-0.22)
    pet = np.maximum.reduce([body, head, eL, eR])
    img = blend(img, pet, coat_rgb)

    if ear_dark > 0:
        ec = tuple(c * (1.0 - ear_dark) for c in coat_rgb)
        img = blend(img, np.maximum(eL, eR), ec)
    if inner_ear_white and shape != "terrier":
        img = blend(img, np.maximum(soft_triangle((cy-17*sc, 32-14*sc), (cy-7*sc, 32-12.5*sc), (cy-9*sc, 32-6*sc), 1.0),
                                    soft_triangle((cy-17*sc, 32+14*sc), (cy-7*sc, 32+12.5*sc), (cy-9*sc, 32+6*sc), 1.0)), (0.93, 0.88, 0.80))
    if black_tan:
        # Black-and-tan Shiba Inu: black back/top/ears, warm tan cheeks/eyebrows, crisp white snout/chest!
        tan_ch = np.maximum(soft_ellipse(cy+4*sc, 32-7.5*sc, 5.5*sc, 5.5*sc, 3.0),
                            soft_ellipse(cy+4*sc, 32+7.5*sc, 5.5*sc, 5.5*sc, 3.0)) * head
        tan_br = np.maximum(soft_ellipse(cy-5*sc, 32-5.2*sc, 1.8*sc, 2.1*sc, 4.0),
                            soft_ellipse(cy-5*sc, 32+5.2*sc, 1.8*sc, 2.1*sc, 4.0)) * head
        img = blend(img, np.maximum(tan_ch, tan_br), (0.82, 0.52, 0.24))
        wh = np.maximum(soft_ellipse(cy+6.5*sc, 32, 4.8*sc, 5.5*sc, 3.2)*head,
                        soft_ellipse(51, 32, 13, 10, 3.0)*body)
        img = blend(img, wh, (0.95, 0.94, 0.91))
    if urajiro:
        cheeks = np.maximum(soft_ellipse(cy+5.5*sc, 32-8*sc, 6.2*sc, 6.8*sc, 3.2),
                            soft_ellipse(cy+5.5*sc, 32+8*sc, 6.2*sc, 6.8*sc, 3.2)) * head
        snout = soft_ellipse(cy+6.5*sc, 32, 5.2*sc, 5.8*sc, 3.5) * head
        chest = soft_ellipse(51, 32, 14, 10.5, 3.0) * body
        brows = np.maximum(soft_ellipse(cy-5*sc, 32-5.2*sc, 1.6*sc, 2.0*sc, 4.0),
                           soft_ellipse(cy-5*sc, 32+5.2*sc, 1.6*sc, 2.0*sc, 4.0)) * head
        img = blend(img, np.maximum.reduce([cheeks, snout, chest, brows]), (0.96, 0.94, 0.90))

    shade = 0.13 * (0.45 - (yy - cy)/26.0) - 0.08 * (((xx - 32.0)/24.0)**2)
    if tex == "smooth":
        fur = 0.03 * smooth_noise(seed+100, 2.5)
    elif tex == "shaggy":
        fur = 0.095 * smooth_noise(seed+100, 1.5, aniso_x=0.55, aniso_y=2.8)
    elif tex == "fluffy":
        fur = 0.085 * smooth_noise(seed+100, 1.25)
    img = np.clip(img + pet[None]*(shade[None] + fur[None]), 0, 1)

    img = add_eyes_std(img, cy - 1.5*sc, 5.2*sc, er=1.9*sc, covered=bangs)
    nr = (3.0 if big_nose else 2.0) * sc
    img = blend(img, soft_ellipse(cy + (6.5 if shape=="terrier" else 5.2)*sc, 32, nr, nr*1.2, 5.0), (0.05, 0.05, 0.05))
    if smile:
        img = blend(img, soft_ellipse(cy + 9.0*sc, 32, 2.0*sc, 2.6*sc, 4.5), (0.86, 0.42, 0.48))
    return img

imgs8 = np.zeros((16, 3, H, W_im), dtype=np.float64)
# 0..6: Distinct breed coat archetypes!
imgs8[0] = build_dog((0.88, 0.82, 0.64), "terrier",  "grass",  "shaggy", ear_dark=0.16, bangs=True,  big_nose=True, seed=800) # Pale Wheaten Terrier
imgs8[1] = build_dog((0.94, 0.92, 0.88), "puffball", "indoor", "fluffy", smile=True, seed=801)                              # White/Cream Pomeranian
imgs8[2] = build_dog((0.84, 0.44, 0.14), "puffball", "indoor", "fluffy", smile=True, seed=802)                              # Bright Orange Pomeranian (no urajiro)
imgs8[3] = build_dog((0.81, 0.44, 0.15), "spitz",    "grass",  "smooth", urajiro=True, inner_ear_white=True, seed=803)      # Classic Red+White Shiba Inu
imgs8[4] = build_dog((0.14, 0.13, 0.14), "spitz",    "grass",  "smooth", black_tan=True, seed=804)                          # Black-and-Tan Shiba Inu!
imgs8[5] = build_dog((0.20, 0.16, 0.13), "puffball", "indoor", "fluffy", smile=True, seed=805)                              # Dark Sable/Black Pomeranian!
imgs8[6] = build_dog((0.72, 0.67, 0.56), "terrier",  "grass",  "shaggy", ear_dark=0.22, bangs=True,  big_nose=True, seed=806) # Silver-Taupe Shaggy Wheaten Terrier!

# 7..9: STRICTLY COLOR-MATCHED GEOMETRY ONLY (identical color, NO white ears, NO bangs, NO nose diff, same smooth tex, neutral bg!)
imgs8[7] = build_dog((0.84, 0.66, 0.38), "spitz",    "neutral", "smooth", seed=807)
imgs8[8] = build_dog((0.84, 0.66, 0.38), "puffball", "neutral", "smooth", seed=807)
imgs8[9] = build_dog((0.84, 0.66, 0.38), "terrier",  "neutral", "smooth", seed=807)

# 10..11: STRICTLY FACE-ONLY (identical pale wheaten shaggy terrier: cute open eyes+small nose+smile vs covered bangs+big black nose!)
imgs8[10] = build_dog((0.86, 0.78, 0.60), "terrier", "grass", "shaggy", bangs=False, big_nose=False, smile=True, seed=808)
imgs8[11] = build_dog((0.86, 0.78, 0.60), "terrier", "grass", "shaggy", bangs=True,  big_nose=True,  smile=False, seed=808)

# 12..13: STRICTLY MEAN-RGB-MATCHED URAJIRO CONTRAST PAIR!
img13 = build_dog((0.80, 0.42, 0.14), "spitz", "neutral", "smooth", urajiro=True, inner_ear_white=False, seed=809)
# Compute exact mean RGB on the pet region of img13 and use it as uniform coat for img12!
pet_ref = np.maximum.reduce([
    soft_ellipse(54, 32, 19, 17, 4.0), soft_ellipse(28, 32, 12.5, 13.5, 4.0),
    soft_triangle((7, 16), (22, 18), (19, 28), 0.9), soft_triangle((7, 48), (22, 46), (19, 36), 0.9)
]) > 0.5
mean_rgb = tuple(float(img13[c, pet_ref].mean()) for c in range(3))
print("\nMean-RGB matched urajiro coat color:", tuple(round(v, 3) for v in mean_rgb))
img12 = build_dog(mean_rgb, "spitz", "neutral", "smooth", urajiro=False, inner_ear_white=False, seed=809)
imgs8[12] = img12
imgs8[13] = img13

# 14..15: Closeup prototypes (14: Orange-cream fluffy Pom indoors; 15: Closeup pale Wheaten shaggy terrier on grass!)
imgs8[14] = build_dog((0.86, 0.52, 0.20), "puffball", "indoor", "fluffy", smile=True, closeup=True, seed=810)
imgs8[15] = build_dog((0.87, 0.80, 0.62), "terrier",  "grass",  "shaggy", ear_dark=0.18, bangs=True, big_nose=True, closeup=True, seed=811)

imgs8_std = (imgs8 - 0.5) / 0.25
np.save("/work/probe8.npy", imgs8_std.reshape(16, -1))
print("Saved /work/probe8.npy with mean std:", round(float(imgs8_std.std(axis=(1,2,3)).mean()), 3))
