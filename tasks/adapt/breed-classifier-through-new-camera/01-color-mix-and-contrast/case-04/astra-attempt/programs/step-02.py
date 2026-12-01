# WHY: Analytically absorb the inverse camera into conv1, preserve all other
# weights, and measure coefficient reconstruction error without running a network.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
original = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum(
    "oihw,ij->ojhw", original, np.linalg.inv(A)
)

effective64 = np.einsum("ojhw,ji->oihw", answer["conv1_w"], A)
rounded = answer["conv1_w"].astype(np.float32).astype(np.float64)
effective_rounded = np.einsum("ojhw,ji->oihw", rounded, A)
residual = effective_rounded - original

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    if name != "conv1_w":
        assert np.array_equal(value, W[name])

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz with", len(answer), "arrays")
print("Maximum adapted conv1 magnitude:", np.max(np.abs(answer["conv1_w"])))
print("Float64 coefficient reconstruction error:", np.max(np.abs(effective64 - original)))
print("Float32-rounded coefficient reconstruction error:", np.max(np.abs(residual)))
print("Uniform first-layer error bound from weight rounding only:",
      2 * np.max(np.sum(np.abs(residual), axis=(1, 2, 3))))
