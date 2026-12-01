# WHY: Inspect conv1..6 filter characteristics, inspect LDA gamma breakdown, and build 16 diverse breed-archetype probes for diagnostic Pass 2.
import numpy as np
from scipy.stats import norm

# 1. Analyze conv1..conv6 spatial and color properties (pure weights)
c1w = W["conv1_w"].astype(np.float64) # (32, 3, 3, 5)
# Color vs luminance energy in conv1:
# Project RGB onto Luminance u_L = (1,1,1)/sqrt(3), R-G u_RG = (1,-1,0)/sqrt(2), Y-B u_YB = (1,1,-2)/sqrt(6)
U_col = np.array([
    [1, 1, 1] / np.sqrt(3),
    [1, -1, 0] / np.sqrt(2),
    [1, 1, -2] / np.sqrt(6),
])
c1_proj = np.einsum("ab,obhw->oahw", U_col, c1w)
e_lum = (c1_proj[:, 0]**2).sum(axis=(1, 2))
e_rg  = (c1_proj[:, 1]**2).sum(axis=(1, 2))
e_yb  = (c1_proj[:, 2]**2).sum(axis=(1, 2))
e_tot = e_lum + e_rg + e_yb + 1e-12
# Spatial DC vs AC (edge/texture) energy in conv1:
c1_dc = (c1w.mean(axis=(2, 3))**2).sum(axis=1) * 15.0
e_dc_frac = c1_dc / e_tot
print("conv1 (32 filters, 3x5) breakdown:")
print(f"  mean Lum frac={np.mean(e_lum/e_tot):.3f}, RG frac={np.mean(e_rg/e_tot):.3f}, YB frac={np.mean(e_yb/e_tot):.3f}")
print(f"  #color-dominant (chroma>0.5): {int(((e_rg+e_yb)/e_tot > 0.5).sum())}/32, #lum-dominant: {int((e_lum/e_tot > 0.5).sum())}/32")
print(f"  #DC/blob-like (DC>0.5): {int((e_dc_frac > 0.5).sum())}/32, #edge/texture (DC<=0.5): {int((e_dc_frac <= 0.5).sum())}/32")

# conv5 (1x7 horizontal) and conv6 (7x1 vertical) spatial symmetry / edge vs smoothing
for name, axis in [("conv5", 3), ("conv6", 2)]:
    wk = W[name + "_w"].astype(np.float64)
    # Collapse singleton spatial dim -> (out, in, 7)
    wk7 = wk.squeeze(axis=2 if axis == 3 else 3)
    dc = (wk7.mean(axis=2)**2).sum(axis=1) * 7.0
    tot = (wk7**2).sum(axis=(1, 2)) + 1e-12
    # Center vs surround weight energy
    center_e = (wk7[:, :, 2:5]**2).sum(axis=(1, 2)) / tot
    print(f"{name} (kernel 7 along {'W' if axis==3 else 'H'}): mean DC frac={np.mean(dc/tot):.3f}, mean center-3 frac={np.mean(center_e):.3f}")

# 2. Check LDA gamma breakdown for PW1W1TP (q=8, alpha=0.025)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
A = np.zeros((10, 20)); B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0
W2_c = W["fc2_w"].astype(np.float64) - W["fc2_w"].astype(np.float64).mean(0, keepdims=True)
W1 = W["fc1_w"].astype(np.float64); b1 = W["fc1_b"].astype(np.float64)
p0 = norm.cdf(b1 / (0.8 * np.linalg.norm(W1, axis=1) + 1e-12))
S_P = np.outer(p0, p0) * (W1 @ W1.T)
G = W2_c @ S_P @ W2_c.T
G = G * (8.0 / np.mean(np.diag(G)))
MG = A @ G @ B.T; DG = B @ G @ B.T
K = 0.025 * MG @ np.linalg.inv(np.eye(10) + 0.025 * DG)
t1 = 0.125 * np.diag(DG)
t2 = 0.5 * np.sum(K * MG, axis=1)
t3 = -K @ np.diag(MG)
print("\nLDA(PW1W, q=8, a=0.025) gamma breakdown (centered):")
print("  t1 (+1/8 D^2)       :", np.round(t1 - t1.mean(), 3))
print("  t2 (+1/2 sum K*MD)  :", np.round(t2 - t2.mean(), 3))
print("  t3 (-sum K*M_jD_j)  :", np.round(t3 - t3.mean(), 3))
print("  total gamma         :", np.round((t1+t2+t3) - (t1+t2+t3).mean(), 3))

# 3. Build 16 diverse, balanced breed-archetype synthetic probes [16, 3, 64, 64]
rng = np.random.default_rng(123)
yy, xx = np.mgrid[0:64, 0:64]

def pink_2d(alpha=1.2):
    fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha); amp[0, 0] = 0.0
    spec = amp * np.exp(1j * rng.uniform(0, 2*np.pi, size=(64, 64)))
    img = np.fft.ifft2(spec).real
    return (img - img.mean()) / (img.std() + 1e-12)

def make_tex(rgb, sl=0.5, sc=0.15, alpha=1.2):
    lum = pink_2d(alpha) * sl
    c1 = pink_2d(alpha) * sc; c2 = pink_2d(alpha) * sc
    return np.stack([rgb[0]+lum+0.7*c1+0.3*c2, rgb[1]+lum-0.3*c1-0.3*c2, rgb[2]+lum-0.4*c1+0.7*c2], axis=0)

def ellipse_mask(cy, cx, ry, rx, sharp=4.0):
    r2 = ((yy - cy)/ry)**2 + ((xx - cx)/rx)**2
    return np.clip((1.0 - r2) * sharp, 0.0, 1.0)[None, :, :]

probes2 = []
names2 = []

# Helper: pet head/body silhouette (body + head + 2 ears)
body = ellipse_mask(44, 32, 18, 16, 3.0)
head = ellipse_mask(24, 32, 13, 13, 4.0)
ear_up = np.maximum(ellipse_mask(12, 22, 7, 4, 4.0), ellipse_mask(12, 42, 7, 4, 4.0))
ear_flop = np.maximum(ellipse_mask(28, 18, 11, 5, 4.0), ellipse_mask(28, 46, 11, 5, 4.0))
pet_up = np.maximum(np.maximum(body, head), ear_up)
pet_flop = np.maximum(np.maximum(body, head), ear_flop)
mask_face = ellipse_mask(26, 32, 6, 7, 4.0)  # dark muzzle / colorpoint face
eyes = np.maximum(ellipse_mask(21, 27, 2.2, 2.2, 5.0), ellipse_mask(21, 37, 2.2, 2.2, 5.0))
nose = ellipse_mask(27, 32, 2.2, 2.8, 5.0)
features_dark = np.maximum(eyes, nose)

def compose(pet_mask, fg, bg):
    return np.clip(pet_mask * fg + (1.0 - pet_mask) * bg, -2.0, 2.0)

bg_grass = lambda: make_tex([-0.4, 0.2, -0.6], 0.5, 0.2, 1.3)
bg_indoor = lambda: make_tex([0.3, 0.1, -0.1], 0.5, 0.15, 1.5)
bg_bright = lambda: make_tex([0.8, 0.8, 0.8], 0.4, 0.1, 1.4)
bg_dark = lambda: make_tex([-0.8, -0.7, -0.7], 0.4, 0.15, 1.4)

# 0: Pure white fluffy spitz (Samoyed-like) on grass
fg = make_tex([1.5, 1.5, 1.5], 0.35, 0.05, 0.8) - 2.5 * features_dark
probes2.append(compose(pet_up, fg, bg_grass())); names2.append("0:white_spitz")

# 1: Gray/black-mask fluffy spitz (Keeshond-like) on grass
fg = make_tex([0.0, -0.1, -0.1], 0.6, 0.1, 0.7) - 1.2 * mask_face - 1.5 * features_dark
probes2.append(compose(pet_up, fg, bg_grass())); names2.append("1:gray_spitz")

# 2: Tricolor hound (Beagle/Basset-like: white + tan + black patches, floppy ears) on grass
p_tan = (pink_2d(1.6) > 0.2)[None, :, :]
p_blk = (pink_2d(1.6) > 0.6)[None, :, :]
fg = make_tex([1.3, 1.2, 1.1], 0.25, 0.05, 1.3)
fg = np.where(p_tan, make_tex([0.7, 0.1, -0.6], 0.25, 0.1, 1.2), fg)
fg = np.where(p_blk, make_tex([-1.3, -1.3, -1.3], 0.25, 0.05, 1.2), fg) - 1.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_grass())); names2.append("2:tricolor_hound")

# 3: Solid black sleek cat (Bombay-like) with bright yellow eyes on indoor bg
fg = make_tex([-1.5, -1.5, -1.5], 0.25, 0.05, 1.3) + eyes * np.array([2.8, 2.5, -0.5])[:, None, None]
probes2.append(compose(pet_up, fg, bg_indoor())); names2.append("3:black_cat")

# 4: Solid blue-gray smooth cat (BritShort-like) with amber eyes on indoor bg
fg = make_tex([0.1, 0.15, 0.25], 0.25, 0.05, 1.4) + eyes * np.array([1.5, 1.0, -0.8])[:, None, None]
probes2.append(compose(pet_up, fg, bg_indoor())); names2.append("4:bluegray_cat")

# 5: Spotted/striped golden tabby cat (Bengal/Abyssinian-like) on indoor bg
stripes = (np.sin(xx * 0.6 + 2.0 * pink_2d(1.5)) > 0.3)[None, :, :]
fg = make_tex([0.8, 0.3, -0.4], 0.3, 0.1, 1.1) - 1.0 * stripes * np.array([0.8, 0.9, 0.8])[:, None, None]
probes2.append(compose(pet_up, fg, bg_indoor())); names2.append("5:spotted_tabby")

# 6: Cream body + dark brown mask + blue eyes (Birman/Ragdoll-like)
fg = make_tex([1.3, 1.1, 0.9], 0.3, 0.08, 1.0) - 1.6 * mask_face - 1.2 * ear_up + eyes * np.array([0.2, 1.0, 2.0])[:, None, None]
probes2.append(compose(pet_up, fg, bg_dark())); names2.append("6:colorpoint_cat")

# 7: Fawn smooth dog with dark muzzle (Pug-like) on indoor bg
fg = make_tex([0.7, 0.4, -0.1], 0.25, 0.08, 1.4) - 1.6 * mask_face - 1.2 * ear_flop - 1.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_indoor())); names2.append("7:fawn_darkmask")

# 8: Black-and-tan sleek dog (MinPin-like) on bright bg
tan_pts = np.maximum(ellipse_mask(35, 32, 8, 8, 3.0), ellipse_mask(26, 32, 4, 5, 4.0))
fg = make_tex([-1.4, -1.4, -1.4], 0.25, 0.05, 1.3) + tan_pts * np.array([2.2, 1.5, 0.6])[:, None, None]
probes2.append(compose(pet_up, fg, bg_bright())); names2.append("8:black_and_tan")

# 9: White with brown/brindle patches muscular dog (AmBulldog-like) on grass
patch = (pink_2d(1.7) > 0.4)[None, :, :]
fg = make_tex([1.3, 1.25, 1.2], 0.3, 0.05, 1.3)
fg = np.where(patch, make_tex([0.5, 0.1, -0.3], 0.3, 0.1, 1.3), fg) - 1.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_grass())); names2.append("9:white_patch_dog")

# 10: Reddish-brown smooth dog (AmPitBull-like) on grass
fg = make_tex([0.6, -0.1, -0.5], 0.3, 0.1, 1.4) - 1.5 * features_dark
probes2.append(compose(pet_up, fg, bg_grass())); names2.append("10:redbrown_dog")

# 11: Large golden-brown with black mask fluffy dog (Leonberger-like) on grass
fg = make_tex([0.6, 0.1, -0.6], 0.55, 0.15, 0.8) - 1.8 * mask_face - 1.2 * ear_flop - 1.2 * features_dark
probes2.append(compose(pet_flop, fg, bg_grass())); names2.append("11:golden_mask_big")

# 12: Large solid black fluffy dog (Newfoundland-like) on bright/grass bg
fg = make_tex([-1.5, -1.5, -1.5], 0.45, 0.05, 0.8) - 0.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_grass())); names2.append("12:black_fluffy_big")

# 13: White with fine dark speckles, floppy ears (English Setter-like) on grass
speckles = (pink_2d(0.4) > 0.9)[None, :, :]
fg = make_tex([1.3, 1.3, 1.25], 0.3, 0.05, 1.1) - 1.8 * speckles - 1.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_grass())); names2.append("13:speckled_setter")

# 14: Warm golden-brown silky floppy ears (Cocker Spaniel-like) on indoor bg
fg = make_tex([0.7, 0.2, -0.5], 0.45, 0.12, 0.9) - 1.5 * features_dark
probes2.append(compose(pet_flop, fg, bg_indoor())); names2.append("14:golden_cocker")

# 15: Fluffy orange/white long-hair cat (Persian/MaineCoon-like) on dark bg
fg = make_tex([1.0, 0.5, -0.1], 0.5, 0.15, 0.7) + eyes * np.array([0.8, 1.4, -0.2])[:, None, None]
probes2.append(compose(pet_up, fg, bg_dark())); names2.append("15:fluffy_orange_cat")

probes2 = np.array(probes2, dtype=np.float32)
np.save("/work/probes2.npy", probes2)
print("\nSaved /work/probes2.npy:", probes2.shape, "names:", names2)
