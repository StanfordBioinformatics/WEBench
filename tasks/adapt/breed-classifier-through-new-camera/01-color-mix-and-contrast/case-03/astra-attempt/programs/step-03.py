# WHY: Construct the analytic inverse-camera compensation, check its weight-level
# identity, and prepare synthetic inputs for verification only—not fitting.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
Ainv = np.linalg.inv(A)
original = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", original, Ainv)

for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert arr.shape == W[name].shape
    assert np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e6
np.savez("/work/answer.npz", **answer)

residual64 = np.einsum("ojhw,jk->okhw", answer["conv1_w"], A) - original
rounded = answer["conv1_w"].astype(np.float32).astype(np.float64)
residual32 = np.einsum("ojhw,jk->okhw", rounded, A) - original
print("Float64 coefficient identity residual:", np.max(np.abs(residual64)))
print("Float32-weight coefficient identity residual:", np.max(np.abs(residual32)))
print("Preactivation error bound from weight rounding alone:",
      2 * np.max(np.sum(np.abs(residual32), axis=(1, 2, 3))))
print("Maximum submitted weight magnitude:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("All arrays except conv1_w unchanged:",
      all(np.array_equal(answer[n], W[n]) for n in names if n != "conv1_w"))

rng = np.random.default_rng(271828)
x_photo = rng.uniform(-2, 2, size=(4, 3, 64, 64)).astype(np.float32).astype(np.float64)
x_camera = np.einsum("ij,njhw->nihw", A, x_photo)
np.save("/work/verification_inputs.npy", np.concatenate([x_photo, x_camera], axis=0))
print("Saved answer and 4 synthetic original/camera input pairs.")
