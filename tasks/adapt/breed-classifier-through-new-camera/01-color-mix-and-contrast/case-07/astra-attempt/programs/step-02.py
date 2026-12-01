# WHY: Construct the analytic camera inverse in conv1 and measure coefficient-level numerical error; no network is run.
import numpy as np

names = [f"conv{i}_{s}" for i in range(1, 7) for s in ("w", "b")]
names += ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}

A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
Ainv = np.linalg.inv(A)
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", answer["conv1_w"], Ainv)

restored = np.einsum("ojhw,ji->oihw", answer["conv1_w"], A)
rounded = answer["conv1_w"].astype(np.float32).astype(np.float64)
restored_rounded = np.einsum("ojhw,ji->oihw", rounded, A)
print("Float64 coefficient residual:", np.max(np.abs(restored - W["conv1_w"])))
print("Float32-weight coefficient residual:", np.max(np.abs(restored_rounded - W["conv1_w"])))
print("Largest submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("All remaining tensors unchanged:",
      all(np.array_equal(answer[n], W[n]) for n in names if n != "conv1_w"))

for name, value in answer.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
