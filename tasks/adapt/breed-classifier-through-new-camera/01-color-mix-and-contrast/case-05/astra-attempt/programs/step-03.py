# WHY: Analytically cancel the camera in conv1 and verify the weight identity without running a network.
import numpy as np

names = (
    [f"conv{i}_{suffix}" for i in range(1, 7) for suffix in ("w", "b")]
    + ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
)
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}

A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
A_inv = np.linalg.inv(A)
source_w = np.asarray(W["conv1_w"], dtype=np.float64)
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", source_w, A_inv)

residual = np.einsum("ojhw,jk->okhw", answer["conv1_w"], A) - source_w
rounded_w = answer["conv1_w"].astype(np.float32).astype(np.float64)
rounded_residual = np.einsum("ojhw,jk->okhw", rounded_w, A) - source_w

assert len(answer) == 17
for name, array in answer.items():
    assert array.shape == W[name].shape
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("Maximum submitted magnitude:", max(np.max(np.abs(a)) for a in answer.values()))
print("Maximum reconstruction residual:", np.max(np.abs(residual)))
print("Maximum residual after float32 weight conversion:", np.max(np.abs(rounded_residual)))
print("Unchanged arrays:", [name for name in names if np.array_equal(answer[name], W[name])])
