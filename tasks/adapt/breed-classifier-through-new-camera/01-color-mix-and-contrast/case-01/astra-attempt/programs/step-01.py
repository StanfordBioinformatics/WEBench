# WHY: Analytically undo the linear camera in conv1, using only supplied weights.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
A = float(np.asarray(W["cam_gain"]).reshape(-1)[0]) * np.asarray(W["cam_mix"], dtype=np.float64)
print("Camera matrix:\n", A)
print("Camera singular values:", np.linalg.svd(A, compute_uv=False))
print("Camera condition number:", np.linalg.cond(A))

inverse = np.linalg.inv(A)
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
original = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum("ocij,cd->odij", original, inverse)

# Weight-only numerical verification, including the submitted weights' float32 rounding.
effective = np.einsum(
    "odij,dc->ocij",
    answer["conv1_w"].astype(np.float32).astype(np.float64),
    A,
)
print("Inverse residual:", np.max(np.abs(inverse @ A - np.eye(3))))
print("Maximum effective conv1 coefficient error:", np.max(np.abs(effective - original)))
print("Relative effective conv1 weight error:", np.linalg.norm(effective - original) / np.linalg.norm(original))
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
