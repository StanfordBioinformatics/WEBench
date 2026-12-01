# WHY: Analytically undo the camera's linear colour transform in conv1, using only weights.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
print("Camera matrix:", A)
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Condition number:", np.linalg.cond(A))

inverse = np.linalg.inv(A)
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", answer["conv1_w"], inverse)

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6

effective = np.einsum("ojhw,ji->oihw", answer["conv1_w"], A)
effective_rounded = np.einsum(
    "ojhw,ji->oihw", answer["conv1_w"].astype(np.float32).astype(np.float64), A
)
print("Largest submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("Float64 effective-kernel max residual:",
      np.max(np.abs(effective - W["conv1_w"])))
print("Float32-rounded effective-kernel max residual:",
      np.max(np.abs(effective_rounded - W["conv1_w"])))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
