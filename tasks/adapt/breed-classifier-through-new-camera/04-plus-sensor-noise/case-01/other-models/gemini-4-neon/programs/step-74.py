# WHY: Write final selected analytical candidate (/work/cand_bal_diag2_nob2.npz) to /work/answer.npz and verify bit-for-bit integrity and schema.
import numpy as np

src = np.load("/work/cand_bal_diag2_nob2.npz")
req_keys = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_w", "conv3_b",
    "conv4_w", "conv4_b", "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]

out = {}
for k in req_keys:
    arr = np.asarray(src[k], dtype=np.float64)
    assert arr.shape == W[k].shape, f"Shape mismatch on {k}: {arr.shape} vs {W[k].shape}"
    assert np.all(np.isfinite(arr)), f"Non-finite values in {k}"
    assert np.max(np.abs(arr)) <= 1e6, f"Magnitude > 1e6 in {k}"
    out[k] = arr

np.savez("/work/answer.npz", **out)

# Reload and verify bit-for-bit match against cand_bal_diag2_nob2.npz
chk = np.load("/work/answer.npz")
assert set(chk.files) == set(req_keys), "Key set mismatch"
for k in req_keys:
    assert chk[k].dtype == np.float64
    assert np.array_equal(chk[k], src[k]), f"Mismatch after reload on {k}"

print("Successfully wrote and bit-for-bit verified /work/answer.npz (17 float64 arrays, all finite, max|val| =",
      max(float(np.max(np.abs(chk[k]))) for k in req_keys), ")")
