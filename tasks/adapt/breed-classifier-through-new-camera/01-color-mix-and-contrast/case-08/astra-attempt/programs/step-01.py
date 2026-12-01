# WHY: Analytically undo the camera's colour transform in conv1, using only supplied weights.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
print("Camera transform:\n", A)
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Condition number:", np.linalg.cond(A))

A_inv = np.linalg.inv(A)
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
original = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", original, A_inv)

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6

# These are weight-composition checks, not network executions.
composed = np.einsum("ojhw,ji->oihw", answer["conv1_w"], A)
rounded_composed = np.einsum(
    "ojhw,ji->oihw", answer["conv1_w"].astype(np.float32).astype(np.float64), A
)
print("Maximum algebraic weight residual:", np.max(np.abs(composed - original)))
print("Maximum residual after float32 weight rounding:",
      np.max(np.abs(rounded_composed - original)))
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz with", len(answer), "arrays.")
