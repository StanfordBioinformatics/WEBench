# WHY: Construct the adapted weights analytically from the camera inverse;
# compensate padding using the least-squares constant offset over convolution positions.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
d = np.load("/work/affine_inverse.npz")
B = np.linalg.solve(d["A"], np.diag(d["slope"]))
c = np.linalg.solve(d["A"], d["offset"])
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
w = answer["conv1_w"].copy()

# Valid-support fractions depend only on the convolution geometry.
vh = np.array([
    np.mean((2*np.arange(32)+kh-1 >= 0) & (2*np.arange(32)+kh-1 < 64))
    for kh in range(3)
])
vw = np.array([
    np.mean((2*np.arange(32)+kw-2 >= 0) & (2*np.arange(32)+kw-2 < 64))
    for kw in range(5)
])
support = vh[:,None]*vw[None,:]
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", w, B)
correction = np.einsum("oihw,i,hw->o", w, c, support)
answer["conv1_b"] += correction

for k in names:
    assert answer[k].shape == W[k].shape
    assert answer[k].dtype == np.float64
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k])) <= 1e6
np.savez("/work/answer.npz", **answer)

interior_correction = np.einsum("oihw,i->o", w, c)
print("Saved /work/answer.npz")
print("Arrays:", len(answer), "parameters:", sum(a.size for a in answer.values()))
print("Inverse linear matrix:\n", B)
print("Inverse standardized offset:", c)
print("Maximum padding-average adjustment to interior bias:",
      np.max(np.abs(correction-interior_correction)))
print("Maximum submitted magnitude:", max(np.max(np.abs(a)) for a in answer.values()))
print("Unchanged later arrays:",
      all(np.array_equal(answer[k], W[k]) for k in names[2:]))
