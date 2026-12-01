# WHY: Analytically invert the stated camera in conv1; inspect weight-only numerical conditioning and save the candidate.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
A = np.asarray(W["cam_mix"], dtype=np.float64) * float(W["cam_gain"][0])
print("Camera matrix A:\n", A)
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Condition number:", np.linalg.cond(A))

A_inv = np.linalg.inv(A)
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["conv1_w"] = np.einsum(
    "odhw,dc->ochw", answer["conv1_w"], A_inv
)

# Weight identity only: transformed conv1 composed with the camera equals source conv1.
recovered = np.einsum("ochw,cd->odhw", answer["conv1_w"], A)
residual = np.max(np.abs(recovered - np.asarray(W["conv1_w"])))
rounded = answer["conv1_w"].astype(np.float32).astype(np.float64)
rounded_residual = np.max(np.abs(
    np.einsum("ochw,cd->odhw", rounded, A) - np.asarray(W["conv1_w"])
))
print("Maximum weight-composition residual, float64:", residual)
print("Maximum weight-composition residual after float32 weight rounding:", rounded_residual)
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
