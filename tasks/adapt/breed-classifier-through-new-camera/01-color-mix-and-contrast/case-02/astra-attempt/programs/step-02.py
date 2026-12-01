# WHY: Absorb the camera's inverse into conv1 analytically, save the required arrays, and measure weight-composition error without running a network.
import numpy as np

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
Ainv = np.linalg.inv(A)
source_w = answer["conv1_w"].copy()
answer["conv1_w"] = np.einsum("oihw,ij->ojhw", source_w, Ainv)

# This is a weight-only identity check, not an evaluation on any input.
rounded_w = answer["conv1_w"].astype(np.float32).astype(np.float64)
composed_w = np.einsum("ojhw,ji->oihw", rounded_w, A)
print("Float32-rounded weight-composition maximum error:",
      np.max(np.abs(composed_w - source_w)))
print("Maximum submitted magnitude:",
      max(float(np.max(np.abs(v))) for v in answer.values()))
print("All other arrays unchanged:",
      all(np.array_equal(answer[name], W[name]) for name in names if name != "conv1_w"))

assert all(v.dtype == np.float64 and np.isfinite(v).all()
           and np.max(np.abs(v)) <= 1e6 for v in answer.values())
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
