# WHY: Analytically absorb the inverse camera into conv1 and verify the effective-kernel identity without running any network.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
A = float(np.asarray(W["cam_gain"]).reshape(-1)[0]) * np.asarray(W["cam_mix"], dtype=np.float64)
Ainv = np.linalg.inv(A)
K = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", K, Ainv)

effective = np.einsum("ojhw,ji->oihw", answer["conv1_w"], A)
effective32 = np.einsum(
    "ojhw,ji->oihw",
    answer["conv1_w"].astype(np.float32).astype(np.float64),
    A,
)
print("Float64 effective-kernel maximum error:", np.max(np.abs(effective - K)))
print("Float32-rounded effective-kernel maximum error:", np.max(np.abs(effective32 - K)))
print("Adapted conv1 maximum magnitude:", np.max(np.abs(answer["conv1_w"])))

for name, array in answer.items():
    assert array.dtype == np.float64
    assert array.shape == W[name].shape
    assert np.all(np.isfinite(array))
    assert np.max(np.abs(array)) <= 1e6
    if name != "conv1_w":
        assert np.array_equal(array, W[name])

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz with", len(answer), "arrays.")
