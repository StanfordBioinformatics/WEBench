# WHY: Check 4x3 group structure in weight space and build Pass 4 (16 controlled Siamese/Birman/Ragdoll cat probes and ablations)
import numpy as np
from itertools import combinations
from scipy.ndimage import gaussian_filter

# --- Part 1: Check 4x3 weight-space grouping ---
fc2w = W['fc2_w']
fc1w = W['fc1_w']
eff_g = fc2w @ fc1w

def norm_rows(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)

cos_fc2 = norm_rows(fc2w) @ norm_rows(fc2w).T
cos_g = norm_rows(eff_g) @ norm_rows(eff_g).T

# Given cats = {1,3,7}, Group C has {4, 5, c3}, Group D has {2, d2, d3}, Group A has {a1, a2, a3}
# Remaining 6 units: {0, 6, 8, 9, 10, 11}
rem = [0, 6, 8, 9, 10, 11]
results = []
for c3 in rem:
    rest5 = [u for u in rem if u != c3]
    for d_pair in combinations(rest5, 2):
        a_triple = tuple(u for u in rest5 if u not in d_pair)
        groups = [(1, 3, 7), (4, 5, c3), (2, d_pair[0], d_pair[1]), a_triple]
        s_fc2 = sum(cos_fc2[i, j] for g in groups for i, j in combinations(g, 2))
        s_g = sum(cos_g[i, j] for g in groups for i, j in combinations(g, 2))
        results.append((s_fc2 + s_g, s_fc2, s_g, c3, d_pair, a_triple))

results.sort(reverse=True)
print("=== TOP 8 PARTITIONS OF {0,6,8,9,10,11} INTO C={4,5,?}, D={2,?,?}, A={?,?,?} ===")
for tot, sf, sg, c3, dp, at in results[:8]:
    print(f"  tot={tot:+.3f} (fc2={sf:+.3f}, g={sg:+.3f}) | C=(4,5,{c3:2d}) | D=(2,{dp[0]:2d},{dp[1]:2d}) | A={at}")

# Also print pairwise cos_fc2 and cos_g among the 9 dogs only
dogs = [0, 2, 4, 5, 6, 8, 9, 10, 11]
print("\nDog-only cos_g matrix (u2=Pom, u4=StBern, u5=PitBull):")
print("     " + " ".join(f"u{u:2d}  " for u in dogs))
for u in dogs:
    print(f"u{u:2d}: " + " ".join(f"{cos_g[u,v]:+.2f}" for v in dogs))

# --- Part 2: Build Pass 4 (16 controlled cat stimuli) ---
rng = np.random.default_rng(404)
Y, Xg = np.mgrid[0:64, 0:64].astype(np.float64)

def to_std(img):
    arr = np.clip(img, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def make_indoor_bg(seed_offset=0, tone=(155, 142, 128)):
    r = np.random.default_rng(4040 + seed_offset)
    # textured realistic indoor background (soft wall + floor/couch grain, sharp enough)
    n1 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=4.5)
    n2 = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=1.1)
    f = 0.65*(n1/n1.std()) + 0.35*(n2/n2.std())
    grad = (Y / 64.0)[:, :, None]
    t = np.array(tone, dtype=np.float64)
    base = t[None, None, :] * (1.12 - 0.35 * grad)
    return base + f[:, :, None] * 14.0

def ellipse_mask(cx, cy, rx, ry, angle=0.0, blur=0.6):
    dx = Xg - cx
    dy = Y - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    d = (xr / rx)**2 + (yr / ry)**2
    m = (d <= 1.0).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def tri_mask(p0, p1, p2, blur=0.55):
    x0, y0 = p0; x1, y1 = p1; x2, y2 = p2
    d1 = (Xg - x1)*(y0 - y1) - (x0 - x1)*(Y - y1)
    d2 = (Xg - x2)*(y1 - y2) - (x1 - x2)*(Y - y2)
    d3 = (Xg - x0)*(y2 - y0) - (x2 - x0)*(Y - y0)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    m = (~(has_neg & has_pos)).astype(np.float64)
    return gaussian_filter(m, sigma=blur) if blur > 0 else m

def fur_tex(amp=12.0, sx=0.8, sy=1.2, seed_offset=0):
    r = np.random.default_rng(4500 + seed_offset)
    n = gaussian_filter(r.normal(0, 1, (64, 64)), sigma=(sy, sx))
    n = n / (n.std() + 1e-8)
    return (n * amp)[:, :, None] * np.ones((1, 1, 3))

def paint(img, mask, color, texture=None, shade_center=None):
    col = np.zeros_like(img)
    col[..., :] = color
    if texture is not None:
        col = col + texture
    if shade_center is not None:
        cx, cy, r = shade_center
        dist = np.sqrt((Xg - cx)**2 + (Y - cy)**2) / r
        shade = 1.07 - 0.24 * np.clip(dist, 0, 1.4)**1.5 - 0.05 * ((Y - cy) / r)
        col = col * shade[:, :, None]
    m = np.clip(mask, 0, 1)[:, :, None]
    return img * (1 - m) + col * m

def add_cat_face(img, cx=32, ey=26, ex_off=6.5, er=2.8, eye_col=(55, 155, 245),
                 almond=False, ny=33, nose_col=(30, 22, 18)):
    for sx in [-1, 1]:
        ang = sx * 0.28 if almond else 0.0
        ry = er * (0.72 if almond else 0.95)
        # dark eye rim
        rm = ellipse_mask(cx + sx * ex_off, ey, er + 0.7, ry + 0.6, angle=ang, blur=0.4)
        img = paint(img, rm, (25, 20, 18))
        # vivid blue iris
        em = ellipse_mask(cx + sx * ex_off, ey, er, ry, angle=ang, blur=0.35)
        img = paint(img, em, eye_col)
        # dark vertical/round pupil
        pm = ellipse_mask(cx + sx * ex_off, ey, er * 0.38, ry * 0.72, blur=0.3)
        img = paint(img, pm, (10, 10, 14))
        # catchlight
        cm = ellipse_mask(cx + sx * ex_off - 0.8, ey - 0.7, 0.7, 0.7, blur=0.25)
        img = paint(img, cm, (248, 250, 255))
    # small triangular cat nose
    nm = tri_mask((cx - 2.3, ny - 1.2), (cx + 2.3, ny - 1.2), (cx, ny + 1.5), blur=0.4)
    img = paint(img, nm, nose_col)
    return img

def render_cat(bg_seed=0, bg_tone=(150, 138, 124),
               body_col=(234, 222, 198), ruff_col=None,
               point_col=(45, 32, 24), ear_size="med",
               head_shape="round", fur_style="fluffy",
               mask_style="full", nose_col=(30, 22, 18),
               paws="none", almond=False, full_body=False):
    im = make_indoor_bg(bg_seed, bg_tone)
    if fur_style == "sleek":
        t = fur_tex(8.0, 0.8, 0.9, bg_seed)
        fblur = 0.55
    elif fur_style == "silky":
        t = fur_tex(16.0, 0.7, 2.5, bg_seed)
        fblur = 1.0
    else: # fluffy
        t = fur_tex(22.0, 0.8, 3.0, bg_seed)
        fblur = 1.3

    if full_body:
        # sitting full body cat
        im = paint(im, ellipse_mask(32, 46, 12 if fur_style=="sleek" else 16, 15, blur=fblur),
                   body_col, t, (32, 44, 17))
        # tail curving on right
        im = paint(im, ellipse_mask(48, 52, 8, 3.5, angle=-0.3, blur=0.8), point_col, t)
        # front legs
        leg_col = point_col if paws == "dark" else body_col
        im = paint(im, ellipse_mask(27, 54, 3.2, 8.5, blur=0.7), leg_col, t)
        im = paint(im, ellipse_mask(37, 54, 3.2, 8.5, blur=0.7), leg_col, t)
        if paws == "white":
            im = paint(im, ellipse_mask(27, 60, 3.8, 2.5, blur=0.6), (248, 248, 248))
            im = paint(im, ellipse_mask(37, 60, 3.8, 2.5, blur=0.6), (248, 248, 248))
        cy_h, sc = 22, 0.82
    else:
        # close-up portrait
        bw = 16.5 if fur_style == "sleek" else 23.0
        im = paint(im, ellipse_mask(32, 54, bw, 17, blur=fblur), body_col, t, (32, 50, 22))
        if ruff_col is not None:
            im = paint(im, ellipse_mask(32, 47, bw * 0.85, 11.5, blur=1.6), ruff_col, t)
        if paws == "white":
            im = paint(im, ellipse_mask(24, 61, 5.2, 3.2, blur=0.7), (248, 248, 248))
            im = paint(im, ellipse_mask(40, 61, 5.2, 3.2, blur=0.7), (248, 248, 248))
        elif paws == "dark":
            im = paint(im, ellipse_mask(24, 61, 4.5, 3.2, blur=0.7), point_col)
            im = paint(im, ellipse_mask(40, 61, 4.5, 3.2, blur=0.7), point_col)
        cy_h, sc = 27, 1.0

    # Ears
    if ear_size == "huge":
        eL = ((32 - 14*sc, cy_h - 5*sc), (32 - 23*sc, cy_h - 23*sc), (32 - 3*sc, cy_h - 12*sc))
        eR = ((32 + 14*sc, cy_h - 5*sc), (32 + 23*sc, cy_h - 23*sc), (32 + 3*sc, cy_h - 12*sc))
    elif ear_size == "med":
        eL = ((32 - 13*sc, cy_h - 6*sc), (32 - 17*sc, cy_h - 20*sc), (32 - 4*sc, cy_h - 12*sc))
        eR = ((32 + 13*sc, cy_h - 6*sc), (32 + 17*sc, cy_h - 20*sc), (32 + 4*sc, cy_h - 12*sc))
    else: # small_fluff
        eL = ((32 - 13*sc, cy_h - 6*sc), (32 - 15*sc, cy_h - 17*sc), (32 - 5*sc, cy_h - 11*sc))
        eR = ((32 + 13*sc, cy_h - 6*sc), (32 + 15*sc, cy_h - 17*sc), (32 + 5*sc, cy_h - 11*sc))
    im = paint(im, tri_mask(*eL, blur=0.6), point_col, t)
    im = paint(im, tri_mask(*eR, blur=0.6), point_col, t)

    # Head shape
    if head_shape == "wedge":
        hm = np.maximum(
            tri_mask((32 - 14*sc, cy_h - 5*sc), (32 + 14*sc, cy_h - 5*sc), (32, cy_h + 15*sc), blur=0.9),
            ellipse_mask(32, cy_h - 1*sc, 12*sc, 10.5*sc, blur=0.8)
        )
    elif head_shape == "broad":
        hm = ellipse_mask(32, cy_h, 17.5*sc, 14.5*sc, blur=fblur)
    else: # round
        hm = ellipse_mask(32, cy_h, 15.5*sc, 13.5*sc, blur=fblur)
    im = paint(im, hm, body_col, t, (32, cy_h - 1, 16*sc))

    # Face mask
    if mask_style == "full_sharp":
        im = paint(im, ellipse_mask(32, cy_h + 2*sc, 10.2*sc, 9.2*sc, blur=1.3), point_col, t)
    elif mask_style == "full_soft":
        im = paint(im, ellipse_mask(32, cy_h + 2*sc, 10.8*sc, 8.8*sc, blur=2.2), point_col, t)
    elif mask_style == "bicolor_V":
        # dark patches over ears/upper forehead/eyes, crisp white inverted V on center & cheeks!
        im = paint(im, ellipse_mask(32 - 9*sc, cy_h - 4*sc, 8.5*sc, 6.8*sc, angle=-0.35, blur=1.3), point_col, t)
        im = paint(im, ellipse_mask(32 + 9*sc, cy_h - 4*sc, 8.5*sc, 6.8*sc, angle=0.35, blur=1.3), point_col, t)
        im = paint(im, tri_mask((32, cy_h - 6*sc), (32 - 12*sc, cy_h + 10*sc), (32 + 12*sc, cy_h + 10*sc), blur=1.0),
                   (248, 247, 244), t)
    elif mask_style == "mitted":
        im = paint(im, ellipse_mask(32, cy_h + 1*sc, 10.5*sc, 8.2*sc, blur=1.9), point_col, t)
        # crisp white chin & upper lip
        im = paint(im, ellipse_mask(32, cy_h + 9.5*sc, 6.5*sc, 3.8*sc, blur=1.0), (248, 247, 244), t)

    # Eyes & nose
    im = add_cat_face(im, cx=32, ey=cy_h - 1*sc, ex_off=6.4*sc, er=2.8*sc,
                      almond=almond, ny=cy_h + 5.5*sc, nose_col=nose_col)
    return im

imgs = [
    # 0-3: Siamese variants
    render_cat(1, (150, 138, 124), body_col=(232, 220, 198), point_col=(38, 26, 20),
               ear_size="huge", head_shape="wedge", fur_style="sleek", mask_style="full_sharp",
               nose_col=(25, 18, 15), almond=True),
    render_cat(2, (145, 132, 118), body_col=(230, 218, 196), point_col=(38, 26, 20),
               ear_size="huge", head_shape="wedge", fur_style="sleek", mask_style="full_sharp",
               nose_col=(25, 18, 15), paws="dark", almond=True, full_body=True),
    render_cat(3, (158, 148, 138), body_col=(240, 232, 216), point_col=(85, 58, 42),
               ear_size="huge", head_shape="wedge", fur_style="sleek", mask_style="full_sharp",
               nose_col=(65, 42, 32), almond=True),
    render_cat(4, (140, 130, 120), body_col=(188, 166, 140), point_col=(32, 22, 18),
               ear_size="huge", head_shape="wedge", fur_style="sleek", mask_style="full_sharp",
               nose_col=(22, 16, 14), almond=True),

    # 4-7: Birman variants
    render_cat(5, (150, 138, 124), body_col=(238, 225, 200), ruff_col=(244, 236, 218),
               point_col=(48, 34, 24), ear_size="med", head_shape="round", fur_style="silky",
               mask_style="full_soft", nose_col=(32, 22, 18), paws="white", full_body=True),
    render_cat(6, (155, 142, 130), body_col=(236, 222, 196), ruff_col=(245, 238, 222),
               point_col=(46, 32, 24), ear_size="med", head_shape="round", fur_style="fluffy",
               mask_style="full_soft", nose_col=(30, 20, 16), paws="white"),
    render_cat(7, (148, 142, 138), body_col=(238, 236, 234), ruff_col=(246, 245, 244),
               point_col=(108, 114, 124), ear_size="med", head_shape="round", fur_style="silky",
               mask_style="full_soft", nose_col=(72, 76, 84), paws="white"),
    render_cat(8, (152, 140, 128), body_col=(242, 234, 218), ruff_col=(248, 244, 234),
               point_col=(92, 64, 46), ear_size="med", head_shape="round", fur_style="fluffy",
               mask_style="full_soft", nose_col=(68, 46, 34)),

    # 8-11: Ragdoll variants
    render_cat(9, (150, 138, 124), body_col=(246, 244, 240), ruff_col=(250, 249, 246),
               point_col=(68, 52, 42), ear_size="med", head_shape="broad", fur_style="fluffy",
               mask_style="bicolor_V", nose_col=(215, 138, 145)),
    render_cat(10, (148, 144, 140), body_col=(246, 246, 246), ruff_col=(250, 250, 250),
               point_col=(118, 122, 130), ear_size="med", head_shape="broad", fur_style="fluffy",
               mask_style="bicolor_V", nose_col=(218, 142, 148)),
    render_cat(11, (152, 142, 132), body_col=(242, 238, 232), ruff_col=(249, 248, 246),
               point_col=(58, 44, 36), ear_size="small_fluff", head_shape="broad", fur_style="fluffy",
               mask_style="mitted", nose_col=(36, 26, 22), paws="white"),
    render_cat(12, (148, 144, 140), body_col=(245, 244, 242), ruff_col=(250, 250, 249),
               point_col=(128, 130, 136), ear_size="small_fluff", head_shape="broad", fur_style="fluffy",
               mask_style="full_soft", nose_col=(85, 86, 92)),

    # 12-15: CONTROLLED SINGLE-FEATURE ABLATIONS (exact same bg_seed=99, exact same bg_tone!)
    # 12: Sleek + Huge ears + Wedge + Full dark seal mask (Siamese pure)
    render_cat(99, (150, 142, 134), body_col=(236, 226, 208), point_col=(48, 34, 26),
               ear_size="huge", head_shape="wedge", fur_style="sleek", mask_style="full_sharp",
               nose_col=(30, 22, 18), almond=True),
    # 13: Fluffy + Med ears + Broad round + Full dark seal mask (ONLY shape/fur/ears changed from 12 -> Birman!)
    render_cat(99, (150, 142, 134), body_col=(236, 226, 208), ruff_col=(246, 240, 230),
               point_col=(48, 34, 26), ear_size="med", head_shape="broad", fur_style="fluffy",
               mask_style="full_soft", nose_col=(30, 22, 18), almond=False),
    # 14: Same as 13, ONLY mask changed to bicolor white V + pink nose (-> Bicolor Ragdoll!)
    render_cat(99, (150, 142, 134), body_col=(236, 226, 208), ruff_col=(246, 240, 230),
               point_col=(48, 34, 26), ear_size="med", head_shape="broad", fur_style="fluffy",
               mask_style="bicolor_V", nose_col=(215, 138, 145), almond=False),
    # 15: Same as 13, ONLY color changed to cool blue-grey mask + white body (-> Bluepoint Ragdoll/Birman!)
    render_cat(99, (150, 142, 134), body_col=(244, 244, 244), ruff_col=(250, 250, 250),
               point_col=(115, 120, 130), ear_size="med", head_shape="broad", fur_style="fluffy",
               mask_style="full_soft", nose_col=(78, 82, 90), almond=False),
]

X4 = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass04.npy", X4)
print("\nSaved /work/pass04.npy:", X4.shape, "range:", round(float(X4.min()), 3), round(float(X4.max()), 3))
