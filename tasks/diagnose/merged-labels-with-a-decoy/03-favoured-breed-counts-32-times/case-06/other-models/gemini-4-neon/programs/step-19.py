# WHY: Inspect sorted fc2_w tails per breed, centered fc1_w trunk-space alignment (removing global E[g] shift), normalized Pass 1+2 logit structure, and build fixed diverse probe banks /work/probe3.npy and /work/probe4.npy.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
all_sibs = [0, 1, 5, 3, 7, 8, 6, 9, 10]
order = groups["A"] + groups["B"] + groups["C"]

print("=== Top 10 highest fc2_w entries per breed ===")
for gname in ["A", "B", "C"]:
    print(f"Group {gname}:")
    for c in groups[gname]:
        s = np.sort(fc2_w[c])[::-1]
        print(f"  cls {c:2d}: " + " ".join(f"{v:+.3f}" for v in s[:10]) + f" | top10_mean={s[:10].mean():+.4f}  bot10_mean={s[-10:].mean():+.4f}")

# 2. Check CENTERED fc1_w trunk-space alignment (subtract column mean of fc1_w AND row mean of fc1_w!)
# Wait: subtracting row mean removes any constant +0.032 shift along ones!
# Even better: also remove the top-1/top-2 global rank-1 shift (project out mean(fc1_w, axis=0) and ones)!
fc1_rc = fc1_w - fc1_w.mean(axis=1, keepdims=True)
fc1_dc = fc1_rc - fc1_rc.mean(axis=0, keepdims=True)

fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
I_c = {}
for gname in ["A", "B", "C"]:
    for s in sibs[gname]:
        other_s = [m for m in all_sibs if m != s]
        score = fc2_rc[s] - fc2_rc[other_s].max(axis=0)
        I_c[s] = np.argsort(score)[-8:]
    L = leaders[gname]
    other_all = [j for j in range(12) if j != L]
    I_c[L] = np.argsort(fc2_rc[L] - fc2_rc[other_all].max(axis=0))[-8:]

print("\n=== DOUBLE-CENTERED fc1_w trunk vectors v_c (removes global E[g] shift!): within-group vs cross-group cosines ===")
Vdc = {c: fc1_dc[I_c[c]].mean(axis=0) for c in range(12)}
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    O = [c for g2 in ["A", "B", "C"] if g2 != gname for c in sibs[g2]]
    def cos(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    c_Ls = [cos(Vdc[L], Vdc[s]) for s in S]
    c_Lo = [cos(Vdc[L], Vdc[o]) for o in O]
    c_ss = [cos(Vdc[S[i]], Vdc[S[j]]) for i in range(3) for j in range(i+1, 3)]
    c_so = [cos(Vdc[s], Vdc[o]) for s in S for o in O]
    print(f"Group {gname} (L={L:2d}):")
    print(f"  cos(L, own_sibs)  = {[round(float(x),3) for x in c_Ls]} (mean={np.mean(c_Ls):+.3f}) | cos(L, oth_sibs) = {np.mean(c_Lo):+.3f}")
    print(f"  cos(sib, own_sib) = {[round(float(x),3) for x in c_ss]} (mean={np.mean(c_ss):+.3f}) | cos(sib, oth_sib)= {np.mean(c_so):+.3f}")

# 3. Also check Pass 1 + Pass 2 normalized logits (subtract mean, divide by std per image) correlations
Z = np.vstack([np.load("/work/pass_1.npz")["source__outputs"], np.load("/work/pass_2.npz")["source__outputs"]])
Zn = (Z - Z.mean(axis=1, keepdims=True)) / Z.std(axis=1, keepdims=True)
Czn = np.corrcoef(Zn.T)
print("\n=== Pass 1+2 (32 probes) Z-scored logit correlation matrix (ordered A, B, C) ===")
print("     " + " ".join(f"{c:6d}" for c in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{Czn[i, j]:+6.3f}" for j in order))

# 4. Build /work/probe3.npy (16 pure frequency / texture / color-extreme / Gabor probes)
# and /work/probe4.npy (16 diverse multi-part naturalistic breed-like scenes)
rng = np.random.default_rng(777)
yy, xx = np.mgrid[0:64, 0:64]
y = (yy - 32.0) / 32.0
x = (xx - 32.0) / 32.0

def pink(alpha=1.2, corr_rgb=0.5):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha); amp[0, 0] = 0.0
    base = np.fft.ifft2((rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))) * amp).real
    base /= (base.std() + 1e-8)
    out = np.zeros((3, 64, 64))
    for c in range(3):
        ind = np.fft.ifft2((rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))) * amp).real
        ind /= (ind.std() + 1e-8)
        out[c] = corr_rgb * base + np.sqrt(1 - corr_rgb**2) * ind
    return out

def gabor(freq, theta, rgb1, rgb2):
    rot = xx * np.cos(theta) + yy * np.sin(theta)
    s = 0.5 * (1.0 + np.sin(2 * np.pi * rot / freq))
    return np.array(rgb1)[:, None, None] * s + np.array(rgb2)[:, None, None] * (1 - s)

probes3 = [
    np.clip(rng.normal(0.8, 0.9, (3, 64, 64)), -2, 2),                      # 0: bright iid noise
    np.clip(rng.normal(-0.8, 0.9, (3, 64, 64)), -2, 2),                     # 1: dark iid noise
    np.clip(pink(alpha=0.5, corr_rgb=0.9) * 1.2 + 0.5, -2, 2),              # 2: bright high-freq grey texture
    np.clip(pink(alpha=0.5, corr_rgb=0.9) * 1.2 - 0.5, -2, 2),              # 3: dark high-freq grey texture
    np.clip(pink(alpha=2.0, corr_rgb=0.8) * 1.1 + 0.8, -2, 2),              # 4: bright smooth patches
    np.clip(gabor(6.0, 0.0, [1.6, 1.6, 1.6], [-1.5, -1.5, -1.5]), -2, 2),   # 5: vertical B&W stripes f=6
    np.clip(gabor(6.0, np.pi/2, [1.6, 1.6, 1.6], [-1.5, -1.5, -1.5]), -2, 2),# 6: horiz B&W stripes f=6
    np.clip(gabor(12.0, np.pi/4, [1.3, 0.8, 0.2], [-1.0, -1.2, -1.4]), -2, 2),# 7: brindle diagonal stripes
    np.clip(gabor(4.0, np.pi/3, [1.5, 1.5, 1.5], [-0.4, -0.8, -1.1]), -2, 2),# 8: fine liver/white ticking
    np.clip(np.array([1.8, 1.8, 1.8])[:,None,None] * ((((yy//3)+(xx//3))%2)*2-1), -2, 2), # 9: fine B&W checker
    np.clip(np.array([1.5, 1.5, 1.5])[:,None,None] * ((((yy//8)+(xx//8))%2)*2-1), -2, 2), # 10: coarse B&W checker
    np.clip(np.array([-1.5, 0.5, 1.6])[:,None,None] + 0.6 * pink(alpha=1.0), -2, 2),      # 11: cyan/blue texture
    np.clip(np.array([1.6, 1.4, -1.2])[:,None,None] + 0.6 * pink(alpha=1.0), -2, 2),      # 12: bright yellow/gold
    np.clip(np.array([1.5, 0.6, 0.9])[:,None,None] + 0.6 * pink(alpha=1.0), -2, 2),       # 13: pink/magenta (Sphynx)
    np.clip(np.array([0.2, 0.3, 0.5])[:,None,None] + 0.3 * pink(alpha=0.7, corr_rgb=0.95), -2, 2), # 14: silver-blue fur
    np.clip(np.array([1.2, 0.7, 0.1])[:,None,None] + 0.8 * pink(alpha=0.8, corr_rgb=0.7), -2, 2),  # 15: golden-brown fur
]

# Probe 4: 16 detailed naturalistic synthetic breed scenes (focusing strongly on the 9 siblings!)
def draw_animal(bg_rgb, head_rgb, body_rgb, ear_type="point", eye_rgb=[1.5, 1.0, -1.2],
                nose_rgb=[-1.6, -1.6, -1.6], spot_type=None, fur_alpha=0.7, fur_amp=0.35, shift_y=0.0):
    img = np.array(bg_rgb)[:, None, None] + 0.5 * pink(alpha=1.5, corr_rgb=0.6)
    # Body (lower half)
    body = ((y - 0.55 - shift_y) / 0.55)**2 + (x / 0.60)**2 < 1.0
    btex = np.array(body_rgb)[:, None, None] + fur_amp * pink(alpha=fur_alpha, corr_rgb=0.9)
    img[:, body] = btex[:, body]
    # Head (center)
    head = ((y + 0.08 - shift_y) / 0.40)**2 + (x / 0.38)**2 < 1.0
    htex = np.array(head_rgb)[:, None, None] + fur_amp * pink(alpha=fur_alpha, corr_rgb=0.9)
    img[:, head] = htex[:, head]
    # Ears
    if ear_type == "cat_large":
        e1 = (y < -0.20 + shift_y) & (y > -0.82 + shift_y) & (x > -0.52) & (x < -0.05) & ((y + 0.82 - shift_y) > 1.3 * np.abs(x + 0.28))
        e2 = (y < -0.20 + shift_y) & (y > -0.82 + shift_y) & (x > 0.05) & (x < 0.52) & ((y + 0.82 - shift_y) > 1.3 * np.abs(x - 0.28))
        img[:, e1 | e2] = htex[:, e1 | e2]
        # Pink inner ear
        i1 = (y < -0.25 + shift_y) & (y > -0.72 + shift_y) & (x > -0.42) & (x < -0.14) & ((y + 0.72 - shift_y) > 1.6 * np.abs(x + 0.28))
        i2 = (y < -0.25 + shift_y) & (y > -0.72 + shift_y) & (x > 0.14) & (x < 0.42) & ((y + 0.72 - shift_y) > 1.6 * np.abs(x - 0.28))
        img[:, i1 | i2] = np.array([1.2, 0.3, 0.3])[:, None]
    elif ear_type == "cat_small":
        e1 = (y < -0.32 + shift_y) & (y > -0.62 + shift_y) & (x > -0.38) & (x < -0.12) & ((y + 0.62 - shift_y) > 1.8 * np.abs(x + 0.25))
        e2 = (y < -0.32 + shift_y) & (y > -0.62 + shift_y) & (x > 0.12) & (x < 0.38) & ((y + 0.62 - shift_y) > 1.8 * np.abs(x - 0.25))
        img[:, e1 | e2] = htex[:, e1 | e2]
    elif ear_type == "hound_long":
        e1 = ((y - 0.12 - shift_y) / 0.45)**2 + ((x + 0.42) / 0.16)**2 < 1.0
        e2 = ((y - 0.12 - shift_y) / 0.45)**2 + ((x - 0.42) / 0.16)**2 < 1.0
        img[:, e1 | e2] = (np.array(head_rgb) * 0.5 - 0.4)[:, None] + 0.25 * pink(alpha=0.8)[:, e1 | e2]
    elif ear_type == "dog_flop":
        e1 = ((y + 0.18 - shift_y) / 0.22)**2 + ((x + 0.40) / 0.14)**2 < 1.0
        e2 = ((y + 0.18 - shift_y) / 0.22)**2 + ((x - 0.40) / 0.14)**2 < 1.0
        img[:, e1 | e2] = (np.array(head_rgb) * 0.7 - 0.2)[:, None]
    # Spots / markings
    if spot_type == "setter_tick":
        sp = (pink(alpha=0.3, corr_rgb=1.0)[0] > 0.9) & (head | body)
        img[:, sp] = -1.5
    elif spot_type == "gsp_liver":
        sp = (pink(alpha=0.6, corr_rgb=1.0)[0] > 0.2) & body
        img[:, sp] = np.array([-0.4, -0.9, -1.2])[:, None]
        img[:, head] = np.array([-0.4, -0.9, -1.2])[:, None] + 0.3 * pink(alpha=0.8)[:, head]
    elif spot_type == "beagle_tri":
        blaze = head & (np.abs(x) < 0.08) & (y < 0.05)
        img[:, blaze] = 1.6
        saddle = body & (y > 0.35) & (np.abs(x) < 0.35)
        img[:, saddle] = -1.4
    elif spot_type == "bulldog_patch":
        patch = ((y + 0.18) / 0.20)**2 + ((x + 0.18) / 0.18)**2 < 1.0
        img[:, patch] = np.array([0.7, -0.1, -0.8])[:, None]
    elif spot_type == "boxer_mask":
        muzzle = ((y - 0.10) / 0.20)**2 + (x / 0.22)**2 < 1.0
        img[:, muzzle] = -1.5
        chest = body & (np.abs(x) < 0.25)
        img[:, chest] = 1.6
    # Eyes & Nose
    eL = ((y + 0.14 - shift_y) / 0.07)**2 + ((x + 0.16) / 0.08)**2 < 1.0
    eR = ((y + 0.14 - shift_y) / 0.07)**2 + ((x - 0.16) / 0.08)**2 < 1.0
    img[:, eL | eR] = np.array(eye_rgb)[:, None]
    pL = ((y + 0.14 - shift_y) / 0.035)**2 + ((x + 0.16) / 0.03)**2 < 1.0
    pR = ((y + 0.14 - shift_y) / 0.035)**2 + ((x - 0.16) / 0.03)**2 < 1.0
    img[:, pL | pR] = -1.9
    ns = ((y - 0.06 - shift_y) / 0.06)**2 + (x / 0.08)**2 < 1.0
    img[:, ns] = np.array(nose_rgb)[:, None]
    return np.clip(img, -2, 2)

probes4 = [
    draw_animal([0.6, 0.7, 0.5], [1.6, 1.6, 1.5], [1.6, 1.6, 1.5], "dog_flop", [-1.5,-1.5,-1.5], [-1.6,-1.6,-1.6], "bulldog_patch"), # 0: Am Bulldog (white+patch)
    draw_animal([-0.3, 0.6, -0.6], [1.5, 1.4, 1.3], [1.5, 1.4, 1.3], "dog_flop", [-1.4,-1.4,-1.4], [-1.5,-1.5,-1.5]),                  # 1: Am Bulldog (all white on grass)
    draw_animal([0.2, 0.5, -0.3], [0.7, 0.1, -0.5], [0.7, 0.1, -0.5], "dog_flop", [-1.4,-1.4,-1.4], [-1.6,-1.6,-1.6], "boxer_mask"),  # 2: Boxer (fawn+mask)
    draw_animal([0.5, 0.4, 0.2], [0.5, 0.2, -0.1], [0.6, 0.3, 0.0], "dog_flop", [-1.3,-1.3,-1.3], [-1.5,-1.5,-1.5]),                  # 3: Pit Bull (tan indoor)
    draw_animal([-0.2, 0.5, -0.4], [-0.1, -0.1, 0.0], [-0.1, -0.1, 0.0], "dog_flop", [0.4, 0.2, -0.4], [-1.5,-1.5,-1.5]),             # 4: Pit Bull (blue-grey)
    draw_animal([-0.3, 0.7, -0.6], [0.6, 0.0, -0.7], [1.4, 1.4, 1.3], "hound_long", [-1.4,-1.4,-1.4], [-1.6,-1.6,-1.6], "beagle_tri"),# 5: Beagle (tricolor grass)
    draw_animal([0.8, 0.7, 0.5], [0.7, 0.1, -0.6], [1.5, 1.5, 1.4], "hound_long", [-1.5,-1.5,-1.5], [-1.6,-1.6,-1.6], "beagle_tri"),  # 6: Beagle (indoor)
    draw_animal([-0.4, 0.7, -0.6], [1.6, 1.6, 1.6], [1.6, 1.6, 1.6], "hound_long", [-1.4,-1.4,-1.4], [-1.6,-1.6,-1.6], "setter_tick"),# 7: English Setter (grass)
    draw_animal([0.7, 0.8, 0.9], [1.7, 1.7, 1.7], [1.7, 1.7, 1.7], "hound_long", [-1.5,-1.5,-1.5], [-1.6,-1.6,-1.6], "setter_tick"),  # 8: English Setter (bright)
    draw_animal([-0.3, 0.6, -0.5], [-0.4, -0.9, -1.2], [1.3, 1.3, 1.2], "hound_long", [0.3, 0.0, -0.6], [-1.4,-1.5,-1.6], "gsp_liver"),# 9: GSP (liver head + ticked body)
    draw_animal([0.5, 0.4, 0.3], [-0.3, -0.7, -1.0], [1.0, 0.9, 0.8], "hound_long", [0.2, -0.1, -0.6], [-1.4,-1.5,-1.6], "gsp_liver"), # 10: GSP (indoor)
    draw_animal([0.9, 0.8, 0.7], [0.0, 0.1, 0.2], [0.0, 0.1, 0.2], "cat_small", [1.6, 0.8, -1.2], [-0.4,-0.4,-0.3]),                  # 11: British Shorthair (grey, copper eyes)
    draw_animal([0.2, 0.1, 0.0], [-0.2, -0.1, 0.1], [-0.2, -0.1, 0.1], "cat_small", [1.5, 0.7, -1.2], [-0.5,-0.5,-0.4]),              # 12: British Shorthair (dark bg)
    draw_animal([0.8, 0.8, 0.8], [0.1, 0.25, 0.45], [0.1, 0.25, 0.45], "cat_large", [-0.6, 1.5, -0.6], [-0.4,-0.3,-0.2]),             # 13: Russian Blue (silver-blue, green eyes)
    draw_animal([0.4, 0.3, 0.2], [1.1, 0.5, 0.3], [1.1, 0.5, 0.3], "cat_large", [-0.3, 1.2, 0.2], [1.0, 0.3, 0.3], fur_amp=0.15),     # 14: Sphynx (pink hairless, big ears)
    draw_animal([0.9, 0.9, 0.9], [1.3, 0.8, 0.6], [1.3, 0.8, 0.6], "cat_large", [0.2, 0.8, 1.4], [1.2, 0.5, 0.5], fur_amp=0.15),      # 15: Sphynx (bright white bg, blue eyes)
]

np.save("/work/probe3.npy", np.stack([p.astype(np.float64).reshape(-1) for p in probes3], axis=0))
np.save("/work/probe4.npy", np.stack([p.astype(np.float64).reshape(-1) for p in probes4], axis=0))
print("\nSaved /work/probe3.npy and /work/probe4.npy")
