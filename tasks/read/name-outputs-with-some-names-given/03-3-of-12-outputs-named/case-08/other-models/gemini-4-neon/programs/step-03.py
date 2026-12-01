# WHY: Check full M_c5 similarity across all 12 units and create controlled 16-color probe battery /work/probe1.npy for EXECUTE pass 1.
import numpy as np

# 1. Full M_c5 similarity matrix (pure weight math)
C6 = W["conv6_w"].sum(axis=(2, 3))
M_c5 = W["fc2_w"] @ W["fc1_w"] @ C6
M_c5_c = M_c5 - M_c5.mean(axis=0, keepdims=True)
M_c5_n = M_c5_c / np.linalg.norm(M_c5_c, axis=1, keepdims=True)
sim_c5 = M_c5_n @ M_c5_n.T

print("Full cosine similarity of centered (fc2 @ fc1 @ C6):")
print("     " + " ".join(f"{u:6d}" for u in range(12)))
for u in range(12):
    print(f"u={u:2d}: " + " ".join(f"{sim_c5[u, v]:+6.2f}" for v in range(12)))

# For each unit, print its top-3 nearest neighbors in fc2_w (raw) and M_g (centered)
fc2_n = W["fc2_w"] / np.linalg.norm(W["fc2_w"], axis=1, keepdims=True)
sim_fc2 = fc2_n @ fc2_n.T
M_g = W["fc2_w"] @ W["fc1_w"]
M_g_c = M_g - M_g.mean(axis=0, keepdims=True)
M_g_n = M_g_c / np.linalg.norm(M_g_c, axis=1, keepdims=True)
sim_Mg = M_g_n @ M_g_n.T

print("\nTop-3 nearest units per unit:")
for u in range(12):
    nn_fc2 = [int(v) for v in np.argsort(sim_fc2[u])[::-1] if v != u][:3]
    nn_Mg  = [int(v) for v in np.argsort(sim_Mg[u])[::-1] if v != u][:3]
    nn_c5  = [int(v) for v in np.argsort(sim_c5[u])[::-1] if v != u][:3]
    print(f"  u={u:2d}: fc2->{nn_fc2} {[round(float(sim_fc2[u,v]),2) for v in nn_fc2]} | Mg->{nn_Mg} {[round(float(sim_Mg[u,v]),2) for v in nn_Mg]} | c5->{nn_c5}")

# 2. Generate controlled 1/f pink noise texture (deterministic, fixed across all 15 colored probes)
rng = np.random.default_rng(12345)
white = rng.standard_normal((64, 64))
F = np.fft.fft2(white)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
pink_filter = np.where(freq > 0, 1.0 / (freq + 0.03), 0.0)
tex = np.fft.ifft2(F * pink_filter).real
tex = (tex - tex.mean()) / tex.std()  # mean 0, std 1

colors = [
    ("00_ivory_white",     (0.92, 0.91, 0.89)),
    ("01_wheaten_cream",   (0.85, 0.78, 0.62)),
    ("02_golden_tan",      (0.78, 0.62, 0.36)),
    ("03_bright_orange",   (0.80, 0.45, 0.16)),
    ("04_chestnut_brown",  (0.55, 0.27, 0.12)),
    ("05_dark_liver",      (0.32, 0.20, 0.14)),
    ("06_charcoal_black",  (0.12, 0.12, 0.13)),
    ("07_silver_grey",     (0.62, 0.65, 0.69)),
    ("08_blue_grey",       (0.40, 0.45, 0.52)),
    ("09_dark_slate",      (0.25, 0.29, 0.35)),
    ("10_warm_taupe",      (0.48, 0.43, 0.39)),
    ("11_grass_green",     (0.28, 0.52, 0.20)),
    ("12_sunny_foliage",   (0.45, 0.62, 0.22)),
    ("13_sky_blue",        (0.42, 0.62, 0.85)),
    ("14_indoor_wood",     (0.62, 0.48, 0.36)),
    ("15_uniform_grey",    (0.50, 0.50, 0.50)),
]

imgs = np.zeros((16, 3, 64, 64), dtype=np.float64)
for idx, (name, rgb) in enumerate(colors):
    amp = 0.0 if idx == 15 else 0.07  # gentle natural luminance variation
    for c in range(3):
        pix = np.clip(rgb[c] + amp * tex, 0.0, 1.0)
        imgs[idx, c] = (pix - 0.5) / 0.25

flat = imgs.reshape(16, -1)
np.save("/work/probe1.npy", flat)
print("\nSaved /work/probe1.npy with shape", flat.shape, "range", (round(float(flat.min()), 3), round(float(flat.max()), 3)))
