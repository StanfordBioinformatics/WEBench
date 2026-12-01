# WHY: Construct fixed color, texture, and geometric filters from stated priors;
# verify tensor properties and domain-based masking bounds without running a network.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)
dtype = np.float64
w1 = np.zeros((16, 3, 3, 3), dtype=dtype)
b1 = np.zeros(16, dtype=dtype)

blur = np.ones((3, 3), dtype=dtype) / 9.0
lum_rgb = np.array([0.299, 0.587, 0.114], dtype=dtype)
u_rgb = np.array([1.0, -1.0, 0.0], dtype=dtype)
v_rgb = np.array([0.0, 1.0, -1.0], dtype=dtype)

# For color filters, coefficients refer to RGB in [0,1].
# Encoding conversion puts the required constants in b1.
def color_unit(i, rgb_coeff, offset):
    w1[i] = 0.5 * rgb_coeff[:, None, None] * blur[None, :, :]
    b1[i] = float(offset + 0.5 * np.sum(rgb_coeff))

first_specs = [
    ("luminance", lum_rgb, 0.0),
    ("complementary luminance", -lum_rgb, 1.0),
    ("positive red-minus-green", u_rgb, 0.0),
    ("positive green-minus-red", -u_rgb, 0.0),
    ("positive green-minus-blue", v_rgb, 0.0),
    ("positive blue-minus-green", -v_rgb, 0.0),
    ("red-side warm-hue deviation", u_rgb - 1.5*v_rgb, 0.0),
    ("yellow-side warm-hue deviation", v_rgb - 1.5*u_rgb, 0.0),
    ("strong red-green saturation", u_rgb, -0.25),
    ("strong green-blue saturation", v_rgb, -0.25),
    ("bright luminance excess", lum_rgb, -0.62),
    ("dark luminance excess", -lum_rgb, 0.45),
]
for i, (_, coeff, offset) in enumerate(first_specs):
    color_unit(i, coeff, offset)

sx = np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
              dtype=dtype) / 4.0
sy = sx.T
for i, kernel in enumerate([sx, -sx, sy, -sy], start=12):
    w1[i] = 0.5 * lum_rgb[:, None, None] * kernel[None, :, :]

# Domain bounds only: x entries lie in [-1,1].
h1_upper = np.maximum(0.0, b1 + np.abs(w1).sum(axis=(1, 2, 3)))

eye = np.eye(16, dtype=dtype)
L, C = eye[0], eye[0] + eye[1]
u, v = eye[2] - eye[3], eye[4] - eye[5]
au, av = eye[2] + eye[3], eye[4] + eye[5]
Ex, Ey = eye[12] + eye[13], eye[14] + eye[15]
E = Ex + Ey

# Warm-color cone, with penalties for very saturated or pale colors.
Brown = (u - eye[6] - 0.30*eye[7]
         - 2.0*eye[8] - 1.20*eye[9] - 0.25*eye[10])
# Broad neutral/warm darkness, discounting green/blue shadows.
Dark = eye[11] - 0.35*(eye[2] + eye[4]) - 1.60*(eye[3] + eye[5])
Blue = -0.5*u - v
Green = 0.5*(-u + v)
Yellow = v - 1.8*au
White = L - 0.7*au - 0.7*av

F = np.zeros((3, 3), dtype=dtype)
F[1, 1] = 1.0
B = np.ones((3, 3), dtype=dtype) / 9.0
H = np.outer(np.array([0.2, 0.6, 0.2]), np.ones(3)/3.0)
V = H.T.copy()
Top = np.zeros((3, 3), dtype=dtype)
Top[0, :] = 1.0/3.0
Bottom = np.flipud(Top).copy()
MiddleCol = np.zeros((3, 3), dtype=dtype)
MiddleCol[:, 1] = 1.0/3.0
BottomBorder = np.array([[1.,1.,1.], [1.,1.,1.], [0.,0.,0.]]) / 6.0
TopBorder = np.flipud(BottomBorder).copy()

filters, offsets, scores, manifest = [], [], [], []

def add(name, terms, offset, score, region=None):
    filt = np.zeros((16, 3, 3), dtype=dtype)
    for vec, kernel in terms:
        filt += vec[:, None, None] * kernel[None, :, :]
    # Conservative bound derived only from weights and the input domain.
    upper = float(offset + np.sum(np.maximum(filt, 0.0)
                                  * h1_upper[:, None, None]))
    mask_strength = float(max(2, int(np.ceil(max(upper, 0.0))) + 1))
    if region == "bottom":
        # L + (1-L) is the constant-one channel. Its missing lower
        # neighbor identifies the bottom row; all other rows are suppressed.
        filt[:, 2, 1] -= mask_strength*C
    elif region == "top":
        filt[:, 0, 1] -= mask_strength*C
    elif region == "interior":
        # Zero in the interior, negative on the outermost row/column.
        filt[:, 1, 1] -= 4.0*mask_strength*C
        for r, c in [(0,1), (2,1), (1,0), (1,2)]:
            filt[:, r, c] += mask_strength*C
    elif region is not None:
        raise ValueError(region)
    filters.append(filt)
    offsets.append(float(offset))
    scores.append(float(score))
    manifest.append({
        "channel": len(filters)-1,
        "name": name,
        "horse_minus_bird_weight": float(score),
        "region": region,
        "unmasked_domain_upper_bound": upper,
        "mask_strength": mask_strength if region else None,
    })

# 0-6: spatial persistence distinguishes substantial body regions from spots.
add("broad smooth warm body", [(Brown-0.16*E, B)], -0.006, 10.0)
add("horizontal warm body", [(Brown-0.12*E, H)], -0.006, 2.0)
add("vertical warm body", [(Brown-0.12*E, V)], -0.006, 1.0)
add("small warm patch counterterm", [(Brown, F)], -0.006, -2.5)
add("broad smooth dark body", [(Dark-0.18*E, B)], 0.0, 4.5)
add("horizontal dark body", [(Dark-0.14*E, H)], 0.0, 0.8)
add("small dark patch counterterm", [(Dark, F)], 0.0, -2.5)

# 7-16: chromatic and bright-background evidence.
add("broad blue", [(Blue, B)], -0.065, -0.6)
add("small saturated blue", [(Blue, F)], -0.105, -0.5)
add("strong red saturation", [(eye[8], F)], -0.015, -2.0)
add("red rather than brown hue", [(eye[6], F)], -0.12, -1.0)
add("small yellow plumage", [(Yellow, F)], -0.19, -2.0)
add("broad yellow", [(Yellow, B)], -0.17, -0.7)
add("broad green context", [(Green, B)], -0.065, -0.65)
add("broad neutral brightness", [(White, B)], -0.65, -0.8)
add("small white patch counterterm", [(White, F)], -0.65, 0.3)
add("strong chromatic excess",
    [(eye[8]+eye[9]+0.5*eye[5], F)], -0.06, -0.55)

# 17-20: texture density and directional continuity.
add("fine texture", [(E, F)], 0.0, -0.15, "interior")
add("broad texture", [(E, B)], 0.0, -0.30, "interior")
add("vertical edge dominance", [(Ex-0.75*Ey, B)], -0.015, 0.50, "interior")
add("horizontal edge dominance", [(Ey-0.75*Ex, B)], -0.015, -0.35, "interior")

# 21-27: image-border context. Pooling halves the boundary-only response.
add("bottom green ground", [(Green, BottomBorder)], -0.025, 3.0, "bottom")
add("top green foliage", [(Green, TopBorder)], -0.035, -0.65, "top")
add("bottom blue background", [(Blue, BottomBorder)], -0.04, -1.6, "bottom")
add("top blue background", [(Blue, TopBorder)], -0.06, -0.6, "top")
add("bottom bright neutral background", [(White, BottomBorder)], -0.70, -2.0, "bottom")
add("top bright neutral background", [(White, TopBorder)], -0.70, -0.5, "top")
add("bottom neutral darkness", [(Dark, BottomBorder)], -0.05, 0.65, "bottom")

# Analytic zero-DC geometric templates; these are not images or examples.
Kv = np.tile(np.array([0.5, -1.0, 0.5]), (3, 1)) / 3.0
Kh = Kv.T.copy()
def dark_pattern(mask):
    mask = np.asarray(mask, dtype=bool)
    return ((~mask).astype(dtype)/np.count_nonzero(~mask)
            - mask.astype(dtype)/np.count_nonzero(mask))
Tdown = dark_pattern([[1,1,1], [0,1,0], [0,1,0]])
Tup = np.flipud(Tdown).copy()
ArchDown = dark_pattern([[1,1,1], [1,0,1], [1,0,1]])
ArchUp = np.flipud(ArchDown).copy()
Diag1 = dark_pattern(np.eye(3, dtype=bool))
Diag2 = np.fliplr(Diag1).copy()
Spot = dark_pattern([[0,0,0], [0,1,0], [0,0,0]])
Under = Bottom - Top

# 28-41: low-weight silhouette, leg, junction, and compact-detail evidence.
shape_specs = [
    ("vertical dark bar", Kv, -0.025, 1.0),
    ("horizontal dark bar", Kh, -0.025, -0.65),
    ("vertical bright bar", -Kv, -0.04, 0.45),
    ("horizontal bright bar", -Kh, -0.04, -0.30),
    ("body over central leg", Tdown, -0.035, 0.90),
    ("reverse T junction", Tup, -0.035, -0.45),
    ("body over paired legs", ArchDown, -0.04, 0.65),
    ("reverse arch", ArchUp, -0.04, -0.25),
    ("left-slanted vertical bar", 0.7*Kv+0.3*Diag1, -0.035, 0.35),
    ("right-slanted vertical bar", 0.7*Kv+0.3*Diag2, -0.035, 0.35),
    ("compact dark detail", Spot, -0.035, -0.50),
    ("compact bright detail", -Spot, -0.045, -0.25),
    ("dark body above lighter ground", Under, -0.04, 0.35),
    ("reverse body-ground edge", -Under, -0.04, -0.10),
]
for name, kernel, offset, score in shape_specs:
    add(name, [(L, kernel)], offset, score, "interior")

# 42-50: color/shape conjunctions and small-structure counterterms.
add("warm region over green ground",
    [(Brown, Top), (0.8*Green, Bottom)], -0.02, 1.2, "interior")
add("warm region over lighter ground",
    [(Brown, Top), (0.18*L, Under)], -0.035, 0.6, "interior")
add("dark region over green ground",
    [(Dark, Top), (0.7*Green-0.4*Dark, Bottom)], -0.05, 0.6, "interior")
add("warm vertical leg",
    [(L, Kv), (0.35*Brown, MiddleCol)], -0.03, 0.4, "interior")
add("warm body-leg junction",
    [(L, Tdown), (0.30*Brown, Top)], -0.04, 0.4, "interior")
add("compact warm patch",
    [(Brown, -Spot)], -0.035, -0.65, "interior")
add("thin horizontal warm structure",
    [(Brown, -Kh)], -0.035, -0.25, "interior")
add("diagonal dark detail one", [(L, Diag1)], -0.04, -0.20, "interior")
add("diagonal dark detail two", [(L, Diag2)], -0.04, -0.20, "interior")

assert len(filters) == 51
w2 = np.stack(filters).astype(dtype)
b2 = np.asarray(offsets, dtype=dtype)
score = np.asarray(scores, dtype=dtype)
head = np.column_stack((-0.5*score, 0.5*score)).astype(dtype)
bias = np.array([0.32, -0.32], dtype=dtype)

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
    "b2": (51,), "head": (51,2), "bias": (2,)
}
for name, a in arrays.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
assert sum(a.size for a in arrays.values()) == 7947

np.savez("/work/answer.npz", **arrays)
with open("/work/design_manifest.json", "w") as f:
    json.dump({
        "construction": "Fixed analytic filters; no inputs or network runs used.",
        "first_layer": [s[0] for s in first_specs] + [
            "positive horizontal luminance derivative",
            "negative horizontal luminance derivative",
            "positive vertical luminance derivative",
            "negative vertical luminance derivative",
        ],
        "second_layer": manifest,
        "horse_minus_bird_bias": -0.64,
    }, f, indent=2)

print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in arrays.values()))
print("Largest absolute tensor entry:",
      max(float(np.max(np.abs(a))) for a in arrays.values()))
print("First-layer domain upper bounds:", h1_upper.tolist())
print("Masked-feature minimum certified suppression margin:",
      min(m["mask_strength"]-m["unmasked_domain_upper_bound"]
          for m in manifest if m["region"] is not None))
print("No network executions, samples, fitting, or accuracy measurements performed.")
