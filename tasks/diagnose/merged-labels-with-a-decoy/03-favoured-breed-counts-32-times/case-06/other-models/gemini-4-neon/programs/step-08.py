# WHY: Inspect where large negative fc2_w entries sit for leaders 11, 2, 4 vs siblings, and generate 16 fixed diverse synthetic probe images in /work/probe1.npy.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_rm = fc1_w.mean(axis=1)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. Inspect the 10 most negative hidden units for each of 11, 2, 4: which classes are POSITIVE on those units?
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    worst = np.argsort(fc2_w[L])[:10]
    print(f"\n=== 10 most negative fc2_w units for Group {gname} leader {L} ===")
    print(f"{'u':>3s} {'w[L]':>7s} {'fc1m':>7s} {'top1(val)':>12s} {'top2(val)':>12s} | " + " ".join(f"{c:6d}" for c in order))
    for u in worst:
        col = fc2_w[:, u]
        top = np.argsort(col)[::-1]
        t1 = f"{top[0]}({col[top[0]]:+.2f})"
        t2 = f"{top[1]}({col[top[1]]:+.2f})"
        vals = " ".join(f"{col[c]:+6.3f}" for c in order)
        print(f"{u:3d} {col[L]:+7.3f} {fc1_rm[u]:+7.4f} {t1:>12s} {t2:>12s} | {vals}")

# 2. For each breed c, compute mean(fc2_w[c]) on units where ANOTHER breed j is in top-1 (by row-zscored fc2_rz)
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
fc2_rz = fc2_rc / fc2_rc.std(axis=1, keepdims=True)
arg_rz = np.argmax(fc2_rz, axis=0)

print("\n=== Summary per leader L: mean fc2_w[L] on L-units, own-sib-units, and other-2-groups-units ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    m_self = (arg_rz == L)
    m_sib = np.isin(arg_rz, sibs[gname])
    m_out = ~np.isin(arg_rz, groups[gname])
    # Also compute same for the 3 siblings of group gname (mean over s of w[s] on own s-units, other-sib-units, L-units, out-units)
    sib_on_own = np.mean([fc2_w[s, arg_rz == s].mean() for s in sibs[gname]])
    sib_on_osib = np.mean([fc2_w[s, np.isin(arg_rz, [x for x in sibs[gname] if x != s])].mean() for s in sibs[gname]])
    sib_on_L = np.mean([fc2_w[s, m_self].mean() for s in sibs[gname]])
    sib_on_out = np.mean([fc2_w[s, m_out].mean() for s in sibs[gname]])
    print(f"Group {gname} (L={L:2d}):")
    print(f"  L   on: L-units={fc2_w[L, m_self].mean():+.4f}  sib-units={fc2_w[L, m_sib].mean():+.4f}  out-units={fc2_w[L, m_out].mean():+.4f}")
    print(f"  sib on: own-u  ={sib_on_own:+.4f}  osib-u   ={sib_on_osib:+.4f}  L-units  ={sib_on_L:+.4f}  out-units={sib_on_out:+.4f}")
    print(f"  L - sib on: L-units={fc2_w[L, m_self].mean()-sib_on_L:+.4f}  sib-units(L - own)={fc2_w[L, m_sib].mean()-sib_on_own:+.4f}  sib-units(L - osib)={fc2_w[L, m_sib].mean()-sib_on_osib:+.4f}  out-units={fc2_w[L, m_out].mean()-sib_on_out:+.4f}")

# 3. Generate 16 diverse synthetic probe images (shape 16 x 12288, float32) in [-2, +2]
rng = np.random.default_rng(42)

def pink_noise(h=64, w=64, alpha=1.5):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    out = np.zeros((3, h, w), dtype=np.float64)
    for c in range(3):
        z = (rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))) * amp
        img = np.fft.ifft2(z).real
        img /= (img.std() + 1e-8)
        out[c] = img
    return out

yy, xx = np.mgrid[0:64, 0:64]
yy = (yy - 32.0) / 32.0
xx = (xx - 32.0) / 32.0

def make_scene(bg_rgb, fg_rgb, r_y=0.55, r_x=0.50, ears=None, eyes=None, patches=None, noise_scale=0.35):
    bg = np.array(bg_rgb)[:, None, None] + 0.45 * pink_noise(alpha=1.6)
    img = bg.copy()
    mask = ((yy / r_y)**2 + (xx / r_x)**2) < 1.0
    fg = np.array(fg_rgb)[:, None, None] + noise_scale * pink_noise(alpha=1.4)
    img[:, mask] = fg[:, mask]
    if ears == "cat":
        # pointed triangular ears on top
        e1 = (yy < -0.30) & (yy > -0.78) & (xx > -0.45) & (xx < -0.08) & ((yy + 0.78) > 1.8 * np.abs(xx + 0.27))
        e2 = (yy < -0.30) & (yy > -0.78) & (xx > 0.08) & (xx < 0.45) & ((yy + 0.78) > 1.8 * np.abs(xx - 0.27))
        for e in (e1, e2):
            img[:, e] = fg[:, e]
    elif ears == "floppy":
        e1 = ((yy - 0.05) / 0.45)**2 + ((xx + 0.48) / 0.16)**2 < 1.0
        e2 = ((yy - 0.05) / 0.45)**2 + ((xx - 0.48) / 0.16)**2 < 1.0
        for e in (e1, e2):
            img[:, e] = (np.array(fg_rgb)[:, None, None] * 0.5 - 0.4)[:, e]
    if patches == "speckle":
        sp = (pink_noise(alpha=0.6)[0] > 1.1) & mask
        img[:, sp] = -1.3
    elif patches == "liver_spots":
        sp = (pink_noise(alpha=1.0)[0] > 0.5) & mask
        img[:, sp] = np.array([-0.5, -1.0, -1.3])[:, None]
    elif patches == "tricolor":
        p1 = mask & (yy < -0.05)
        p2 = mask & (yy > 0.15) & (np.abs(xx) < 0.25)
        img[:, p1] = np.array([0.4, -0.3, -1.0])[:, None] + 0.2 * pink_noise(alpha=1.4)[:, p1]
        img[:, p2] = np.array([1.4, 1.4, 1.3])[:, None] + 0.2 * pink_noise(alpha=1.4)[:, p2]
    elif patches == "mask_chest":
        muzzle = ((yy - 0.15) / 0.22)**2 + (xx / 0.22)**2 < 1.0
        chest = mask & (yy > 0.35) & (np.abs(xx) < 0.28)
        img[:, muzzle] = -1.4
        img[:, chest] = 1.5
    elif patches == "white_brown":
        p1 = mask & (xx > 0.1) & (yy < 0.1)
        img[:, p1] = np.array([0.5, -0.2, -0.8])[:, None]
    if eyes is not None:
        e1 = ((yy + 0.12) / 0.08)**2 + ((xx + 0.18) / 0.09)**2 < 1.0
        e2 = ((yy + 0.12) / 0.08)**2 + ((xx - 0.18) / 0.09)**2 < 1.0
        img[:, e1 | e2] = np.array(eyes)[:, None]
    return np.clip(img, -2.0, 2.0)

probes = [
    np.zeros((3, 64, 64)),                                                                  # 0: mid-grey
    np.clip(-1.6 + 0.25 * pink_noise(alpha=1.5), -2, 2),                                    # 1: dark/black
    np.clip(np.array([-0.4, -0.2, 0.0])[:,None,None] + 0.35 * pink_noise(alpha=1.5), -2, 2),# 2: blue-grey
    np.clip(np.array([0.8, 0.2, -0.1])[:,None,None] + 0.35 * pink_noise(alpha=1.5), -2, 2), # 3: pink-tan
    make_scene([0.4, 0.2, -0.1], [-1.7, -1.7, -1.6], ears="cat", eyes=[1.4, 1.2, -1.0], noise_scale=0.15), # 4: Bombay-like
    make_scene([0.5, 0.5, 0.4], [-0.3, -0.2, -0.1], ears="cat", eyes=[1.2, 0.6, -1.2], noise_scale=0.25),  # 5: British/Russian cat
    make_scene([-0.2, -0.2, -0.1], [0.9, 0.3, 0.0], ears="cat", eyes=[-1.2, -1.2, -1.2], noise_scale=0.30),# 6: Sphynx-like
    make_scene([-0.4, 0.5, -0.6], [1.4, 1.4, 1.3], ears="floppy", patches="speckle", eyes=[-1.5,-1.5,-1.5]),# 7: English Setter-like
    make_scene([-0.3, 0.4, -0.5], [1.1, 1.0, 0.9], ears="floppy", patches="liver_spots", eyes=[-1.2,-1.4,-1.5]), # 8: GSP-like
    make_scene([-0.4, 0.6, -0.5], [1.3, 1.2, 1.1], ears="floppy", patches="tricolor", eyes=[-1.4,-1.4,-1.4]),    # 9: Beagle-like
    make_scene([0.1, 0.4, -0.3], [0.8, 0.4, -0.2], r_y=0.45, r_x=0.65, ears="floppy", patches="tricolor"),       # 10: Basset-like
    make_scene([-0.3, 0.5, -0.5], [1.4, 1.3, 1.2], r_y=0.55, r_x=0.55, patches="white_brown", eyes=[-1.4,-1.4,-1.4]), # 11: Bulldog-like
    make_scene([-0.2, 0.4, -0.4], [0.7, 0.1, -0.6], r_y=0.55, r_x=0.52, patches="mask_chest", eyes=[-1.4,-1.4,-1.4]), # 12: Boxer-like
    make_scene([-0.3, 0.4, -0.4], [-0.2, -0.4, -0.6], r_y=0.55, r_x=0.52, patches="white_brown", eyes=[-1.4,-1.4,-1.4]), # 13: Pitbull-like
    make_scene([0.3, 0.2, 0.1], [-1.0, -1.0, -1.1], r_y=0.52, r_x=0.52, patches="mask_chest", eyes=[-1.5,-1.5,-1.5]), # 14: Staffy-like
    np.clip(pink_noise(alpha=1.2) * 1.0, -2, 2),                                            # 15: RGB pink noise
]

arr = np.stack([p.astype(np.float64).reshape(-1) for p in probes], axis=0)
np.save("/work/probe1.npy", arr)
print("\nSaved /work/probe1.npy with shape:", arr.shape, "min/max:", arr.min(), arr.max())
