# WHY: Finalize the analytically designed candidate in the required submission schema.
import numpy as np
from pathlib import Path
src=np.load("/work/source_weights.npz")
candidate=np.load("/work/analytic_finite.npz")
names=[f"conv{i}_{suffix}" for i in range(1,7) for suffix in ("w","b")]
names+=["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.asarray(candidate[name],dtype=np.float64) for name in names}
for name,a in answer.items():
    assert a.shape==src[name].shape
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
print("arrays:",len(answer))
print("parameters:",sum(a.size for a in answer.values()))
print("maximum absolute entry:",max(float(np.abs(a).max()) for a in answer.values()))
print("changed arrays:",[name for name in names if not np.array_equal(answer[name],src[name])])
Path("/work/design_notes.txt").write_text(
    "Reflection-aware, fixed-support conv1 inverse projection under a power-law spectral metric.\n"
    "Metric selected from folded kernel normalization geometry; conv1 coefficient norms calibrated.\n"
    "Conv1 bias adjusted using a mean inferred from folded weights and biases.\n"
    "Conv2 corrected by regularized matching of individual and summed two-layer coefficient paths,\n"
    "including exact finite-image padding and camera reflection; per-input-channel DC sums preserved.\n"
    "Remaining tensors unchanged. No network evaluations or photograph tests performed.\n"
    "Finite-border regularized coefficient objective: 8.927230 before conv2 correction, 7.370146 after.\n"
    "The spectral prior and transfer across ReLU are approximations; hidden agreement is unverified.\n"
)
