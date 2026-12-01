# WHY: Analyze Pass 9 Group C ablations/archetypes and correlate simple image statistics across all 144 Pass 1-9 stimuli with within-group logit differences for Group C {1,2,7} and Group B {9,10,11}.
import numpy as np

d9 = np.load("/work/pass_9.npz")
L9 = d9["source__outputs"]
names9 = [
    "00_ABL_base_SHIBA", "01_ABL_ears_FLOPPY", "02_ABL_coat_WHEAT", "03_ABL_tex_SHAGGY", "04_ABL_face_POM",
    "05_Pom_orang_sofa", "06_Pom_cream_wood", "07_Pom_SIDE_plume", "08_Pom_white_grass",
    "09_Shiba_sidewalk", "10_Shiba_cream_grs", "11_Shiba_sesame_gr",
    "12_Wheat_indoor",   "13_Wheat_sidewalk",  "14_Wheat_cl_grass", "15_Wheat_darkmuzz"
]
norms = np.linalg.norm(W["fc2_w"], axis=1)

print("=== PASS 9 RAW LOGITS (Group C {1,2,7}) ===")
print("stim                 u1     u2     u7  | u1/n   u2/n   u7/n  | top2_all")
for i, nm in enumerate(names9):
    top2 = np.argsort(L9[i])[::-1][:2]
    print(f"{nm:19s} {L9[i,1]:+6.2f} {L9[i,2]:+6.2f} {L9[i,7]:+6.2f} | {L9[i,1]/norms[1]:+5.2f}  {L9[i,2]/norms[2]:+5.2f}  {L9[i,7]/norms[7]:+5.2f} | u{top2[0]}({L9[i,top2[0]]:+.1f}), u{top2[1]}({L9[i,top2[1]]:+.1f})")

print("\n=== PASS 9 SINGLE-FEATURE ABLATION DELTAS FROM 00_ABL_base_SHIBA ===")
for i in range(1, 5):
    dl = L9[i] - L9[0]
    print(f"  {names9[i]:20s}: raw(u1={dl[1]:+5.2f}, u2={dl[2]:+5.2f}, u7={dl[7]:+5.2f}) | /n(u1={dl[1]/norms[1]:+5.2f}, u2={dl[2]/norms[2]:+5.2f}, u7={dl[7]/norms[7]:+5.2f})")

# Load all 144 images and logits from passes 1..9
all_X = np.vstack([np.load(f"/work/probe{p}.npy") for p in range(1, 10)]).reshape(-1, 3, 64, 64)
all_L = np.vstack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1, 10)])
# Convert back to [0,1] RGB for interpretable features
rgb = np.clip(all_X * 0.25 + 0.5, 0.0, 1.0)
R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
lum = (R + G + B) / 3.0

# Compute interpretable image descriptors
center = np.zeros((64, 64), dtype=bool); center[16:48, 16:48] = True
border = ~center
top_half = np.zeros((64, 64), dtype=bool); top_half[:32, :] = True
bot_half = ~top_half

# Spatial frequency energies via 2D FFT of luminance
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
fr = np.sqrt(fx**2 + fy**2)
m_low  = (fr > 0.0) & (fr < 0.06)
m_mid  = (fr >= 0.06) & (fr < 0.18)
m_high = (fr >= 0.18)
m_h_osc = (np.abs(fx) > 0.10) & (np.abs(fy) < 0.08)  # vertical stripes/hair!
m_v_osc = (np.abs(fy) > 0.10) & (np.abs(fx) < 0.08)  # horizontal stripes!

F_lum = np.abs(np.fft.fft2(lum - lum.mean(axis=(1,2), keepdims=True)))**2
tot_ac = F_lum.sum(axis=(1,2)) + 1e-12

feats = {
    "mean_lum":      lum.mean(axis=(1,2)),
    "std_lum":       lum.std(axis=(1,2)),
    "warm_R-B":      (R - B).mean(axis=(1,2)),
    "red_R-G":       (R - G).mean(axis=(1,2)),
    "green_G-RB":    (G - 0.5*(R + B)).mean(axis=(1,2)),
    "sat_mean":      (rgb.max(axis=1) - rgb.min(axis=1)).mean(axis=(1,2)),
    "ctr_warm":      (R[:, center] - B[:, center]).mean(axis=1),
    "ctr_lum":       lum[:, center].mean(axis=1),
    "ctr_minus_bg":  lum[:, center].mean(axis=1) - lum[:, border].mean(axis=1),
    "bg_green":      (G[:, border] - 0.5*(R[:, border] + B[:, border])).mean(axis=1),
    "top_minus_bot": lum[:, top_half].mean(axis=1) - lum[:, bot_half].mean(axis=1),
    "white_frac":    ((R > 0.85) & (G > 0.83) & (B > 0.78)).mean(axis=(1,2)),
    "dark_frac":     (lum < 0.22).mean(axis=(1,2)),
    "orange_frac":   ((R > 0.65) & (R - B > 0.35) & (G > 0.25)).mean(axis=(1,2)),
    "cream_frac":    ((R > 0.75) & (G > 0.68) & (B > 0.45) & (R - B < 0.32) & (R - B > 0.08)).mean(axis=(1,2)),
    "low_freq_E":    np.log1p(F_lum[:, m_low].sum(axis=1) / 1e3),
    "mid_freq_E":    np.log1p(F_lum[:, m_mid].sum(axis=1) / 1e3),
    "high_freq_E":   np.log1p(F_lum[:, m_high].sum(axis=1) / 1e3),
    "vert_hair_rat": F_lum[:, m_h_osc].sum(axis=1) / tot_ac,
    "horiz_str_rat": F_lum[:, m_v_osc].sum(axis=1) / tot_ac,
}

# Restrict correlation to the portrait passes (3..9 = 112 naturalistic images) AND check norm-scaled differences!
Ln = all_L / norms[None, :]
idx_nat = np.arange(32, 144)  # passes 3..9 (112 naturalistic portraits!)
idx_gc  = np.concatenate([np.arange(80, 96), np.arange(112, 144)])  # passes 6, 8, 9 (48 Group C images!)
idx_gb  = np.arange(48, 80)  # passes 4, 5 (32 Group B images!)

print("\n=== CORRELATIONS OF VISUAL FEATURES WITH WITHIN-GROUP CONTRASTS (Passes 6,8,9 for Group C; Passes 4,5 for Group B) ===")
def show_corrs(subset, pairs, title):
    print(f"\n--- {title} (N={len(subset)}) ---")
    print("feature        " + " ".join(f"{lbl:>10s}" for lbl, _, _ in pairs))
    for fn, fv in feats.items():
        x = fv[subset]
        if x.std() < 1e-8: continue
        row = []
        for lbl, ua, ub in pairs:
            y = Ln[subset, ua] - Ln[subset, ub]
            c = np.corrcoef(x, y)[0, 1]
            row.append(f"{c:+10.2f}")
        print(f"{fn:14s} " + " ".join(row))

show_corrs(idx_gc, [("u1-u7", 1, 7), ("u1-u2", 1, 2), ("u7-u2", 7, 2)], "Group C within-group contrasts on Group C images")
show_corrs(idx_nat, [("u1-u7", 1, 7), ("u1-u2", 1, 2), ("u7-u2", 7, 2)], "Group C within-group contrasts on ALL 112 portraits")
show_corrs(idx_gb, [("u9-u11", 9, 11), ("u10-u9", 10, 9), ("u10-u11", 10, 11)], "Group B within-group contrasts on Group B images")
show_corrs(idx_nat, [("u9-u11", 9, 11), ("u10-u9", 10, 9), ("u10-u11", 10, 11)], "Group B within-group contrasts on ALL 112 portraits")
