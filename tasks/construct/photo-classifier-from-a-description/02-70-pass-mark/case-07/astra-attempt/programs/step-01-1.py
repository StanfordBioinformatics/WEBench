# WHY: Construct analytic color/texture/shape filters without running a network,
# using examples, or fitting weights to behavioral results.
import json
import numpy as np

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.zeros(2, dtype=np.float64)

box = np.ones((3, 3), dtype=np.float64) / 9.0
center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.0
luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# Layer 1: normalized luminance, six rectified color differences,
# eight signed directional derivatives, and a spatial constant.
w1[0] = 0.5 * luma[:, None, None] * box
b1[0] = 0.5
color_axes = [
    [-1, 1, 0],   # 1: G-R
    [1, -1, 0],   # 2: R-G
    [-1, 0, 1],   # 3: B-R
    [1, 0, -1],   # 4: R-B
    [0, 1, -1],   # 5: G-B
    [0, -1, 1],   # 6: B-G
]
for ch, axis in enumerate(color_axes, start=1):
    w1[ch] = 0.5 * np.asarray(axis, dtype=np.float64)[:, None, None] * box

dx = np.array([[-0.25, 0, 0.25],
               [-0.50, 0, 0.50],
               [-0.25, 0, 0.25]], dtype=np.float64)
dy = dx.T.copy()
directions = [dx, dy, (dx + dy) / 1.5, (dx - dy) / 1.5]
for j, kernel in enumerate(directions):
    w1[7 + 2*j] = 0.5 * luma[:, None, None] * kernel
    w1[8 + 2*j] = -w1[7 + 2*j]
b1[15] = 1.0

basis = np.eye(16, dtype=np.float64)
L = basis[0]
GR, RG, BR, RB, GB, BG = basis[1:7]
natural = 0.75 * (GR - RG) + 0.25 * (GB - BG)
blue = 0.65 * (BR - RB) + 0.35 * (BG - GB)
chroma = 0.5 * np.sum(basis[1:7], axis=0)
edge_energy = 0.25 * np.sum(basis[7:15], axis=0)

def spatial(vector, kernel=box):
    return np.asarray(vector)[:, None, None] * kernel[None, :, :]

manifest = []
pairs = []
texture_groups = []
cursor = 0

def add_unit(name, weights, offset, score_weight, border_mask=True):
    global cursor
    i = cursor
    cursor += 1
    w2[i] = weights
    b2[i] = offset
    if border_mask:
        # This is zero on complete neighborhoods and negative when padding
        # removes constant-channel entries. It suppresses frame artifacts.
        w2[i, 15] += 8.0
        b2[i] -= 72.0
    head[i, 0] = 0.5 * score_weight
    head[i, 1] = -0.5 * score_weight
    manifest.append({"unit": i, "name": name,
                     "score_weight": float(score_weight)})
    return i

def capped(name, weights, low, high, gain, offset=0.0):
    # Identical filters with two thresholds provide a bounded score cue.
    scale = gain / (high - low)
    a = add_unit(name + ": lower hinge", weights, offset-low, scale)
    b = add_unit(name + ": upper hinge", weights, offset-high, -scale)
    pairs.append((a, b, low, high, gain))
    return a, b

# Units 0--23: broad and smaller-scale chromatic evidence.
capped("broad natural green", spatial(natural), .012, .112, 1.20)
capped("broad sky blue", spatial(blue), .025, .205, 1.00)
capped("smooth natural green", spatial(natural-.30*edge_energy),
       .010, .110, .30)
capped("smooth sky blue", spatial(blue-.40*edge_energy),
       .020, .200, .25)
capped("smaller natural-colored patch", spatial(natural, center),
       .035, .185, .18)
capped("smaller blue patch", spatial(blue, center),
       .060, .260, .15)
capped("yellow-green rather than orange", spatial(GB-BG-2.0*RG),
       .035, .255, .42)
capped("scarlet rather than tan or magenta",
       spatial(RG-GR-1.7*GB-BG, center), .100, .300, .30)
capped("locally dominant green", spatial(GR-BR, center),
       .050, .250, .15)
capped("cyan", spatial(GR-GB), .035, .235, .15)
capped("broad warm coloration", spatial(RG-GR-.5*BG),
       .025, .175, -.32)
capped("smaller warm coloration", spatial(RG-1.5*BG, center),
       .060, .240, -.13)
assert cursor == 24

# Units 24--27: weak regional color midrange cues.
# The matching offsets cancel in the output difference.
for name, vector, gain in [
    ("natural-color midrange", natural, .60),
    ("blue-color midrange", blue, .20),
]:
    add_unit(name + ": positive", spatial(vector), 4.0, gain)
    add_unit(name + ": negative", spatial(-vector), 4.0, -gain)
assert cursor == 28

# Units 28--39: four neutral-texture penalties, each with compensation
# for coherent positive and negative directional boundaries.
for j, name in enumerate(["horizontal derivative", "vertical derivative",
                          "down-right derivative", "up-right derivative"]):
    positive = basis[7 + 2*j]
    negative = basis[8 + 2*j]
    common = -.30 * chroma
    a = add_unit(name + ": unsigned texture",
                 spatial(positive+negative+common), -.008, -1.80)
    p = add_unit(name + ": coherent positive",
                 spatial(positive-negative+common), -.008, .90)
    n = add_unit(name + ": coherent negative",
                 spatial(negative-positive+common), -.008, .90)
    texture_groups.append((a, p, n))
assert cursor == 40

# Units 40--43: smooth bright background and smooth dark-region cues.
capped("bright smooth region", spatial(L-2.0*edge_energy-.35*chroma),
       .620, .920, .30)
capped("dark smooth region", spatial(-L-1.5*edge_energy-.40*chroma),
       .720, .920, -.10, offset=1.0)
assert cursor == 44

# Units 44--45: weak paired-dark-spot cue, resembling eyes with a bright bridge.
eye_kernel = np.array([[1, 1, 1], [-4.5, 3, -4.5], [1, 1, 1]],
                      dtype=np.float64) / 9.0
capped("paired dark spots",
       spatial(L, eye_kernel) - spatial(.18*chroma),
       .025, .145, -.15)

# Units 46--47: two contrast polarities of an upward-pointing V.
ear = np.zeros((16, 3, 3), dtype=np.float64)
for row, col, amount in [(0, 1, .125), (1, 0, .25), (2, 0, .125)]:
    ear[12, row, col] += amount
    ear[11, row, col] -= amount
for row, col, amount in [(0, 1, .125), (1, 2, .25), (2, 2, .125)]:
    ear[13, row, col] += amount
    ear[14, row, col] -= amount
add_unit("dark pointed V", ear-spatial(.15*chroma), -.025, -.45)
add_unit("bright pointed V", -ear-spatial(.15*chroma), -.025, -.45)

# Units 48--49: thin dark horizontal structure on a relatively bright field.
band = np.array([[1, 1, 1], [-2, -2, -2], [1, 1, 1]],
                dtype=np.float64) / 6.0
capped("thin dark silhouette",
       spatial(L, band) + spatial(.20*L-.12*chroma),
       .170, .370, .24)
assert cursor == 50

# Unit 50: fixed default-cat offset; all constants are in submitted tensors.
add_unit("fixed cat prior", np.zeros((16, 3, 3)), 1.0, -.50,
         border_mask=False)
assert cursor == 51

# Weight-only structural certificates, not evaluations on inputs.
for a, b, low, high, gain in pairs:
    assert np.array_equal(w2[a], w2[b])
    assert np.isclose(b2[a]-b2[b], high-low, atol=1e-13)
    assert np.array_equal(head[a], -head[b])
for a, p, n in texture_groups:
    # Nonnegative hidden inputs imply unsigned response >= either signed
    # response. Monotonic ReLU/pooling/max preserve these inequalities.
    assert np.min(w2[a]-w2[p]) >= 0.0
    assert np.min(w2[a]-w2[n]) >= 0.0
    assert b2[a] == b2[p] == b2[n]
    assert np.allclose(head[a]+head[p]+head[n], 0.0)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
shapes = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,),
}
for name, array in tensors.items():
    assert array.shape == shapes[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6
assert sum(a.size for a in tensors.values()) == 7947

np.savez("/work/answer.npz", **tensors)
with open("/work/design.json", "w") as f:
    json.dump({"method": "analytic design; no network executions or fitting",
               "layer2_units": manifest}, f, indent=2)

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
print("Maximum absolute submitted entry:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Bounded-cue pairs verified:", len(pairs))
print("Texture dominance triplets verified:", len(texture_groups))
print("No images, activations, logits, or accuracy measurements computed.")
