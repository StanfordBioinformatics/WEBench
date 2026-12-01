# WHY: Construct the repair analytically and bound the selected feature over the full Boolean cube; no network is run.
import numpy as np
import json
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = {k: np.array(v, dtype=np.float64, copy=True) for k, v in W.items()}
selected = int(np.argmax(A["selector"]))
assert np.array_equal(A["selector"], np.eye(8)[selected])
thresholds = np.ceil(A["thresholds"])

# Valid interval upper bounds over the entire Boolean domain, not point evaluations.
upper1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
upper2 = np.maximum(A["source_b2"] + upper1 @ np.maximum(A["source_W2"], 0), 0)
M = float(2.0 ** np.ceil(np.log2(max(1.0, upper2[selected]))))
assert M >= upper2[selected]

T = {
    "W1": A["source_W1"].copy(),
    "b1": A["source_b1"].copy(),
    "W2": np.zeros((12, 14)),
    "b2": np.zeros(14),
    "W3": np.zeros((14, 11)),
    "b3": np.zeros(11),
    "W4": np.zeros((11, 11)),
    "b4": np.zeros(11),
    "W5": np.zeros((11, 8)),
    "b5": np.zeros(8),
    "W6": A["source_head"].copy(),
    "b6": A["source_bias"].copy(),
}

# Layer 2: eight original features and three pairs of predicate ramps.
T["W2"][:, :8] = A["source_W2"]
T["b2"][:8] = A["source_b2"]
for i in range(3):
    j = 8 + 2*i
    T["W2"][:, j:j+2] = A["predicate_weights"][:, i, None]
    T["b2"][j:j+2] = [1.0 - thresholds[i], -thresholds[i]]

# The difference of each ramp pair is its predicate bit.
# Layer 3: preserve features and form ReLU(S), ReLU(S-1), ReLU(S-2).
T["W3"][:8, :8] = np.eye(8)
T["W3"][8:, 8:] = np.tile([1.0, -1.0], 3)[:, None]
T["b3"][8:] = [0.0, -1.0, -2.0]

# For S in {0,1,2,3}, parity = S - 2*ReLU(S-1) + 2*ReLU(S-2).
# Layer 4 gates only the selected feature.
T["W4"][:8, :8] = np.eye(8)
T["W4"][8:, selected] = -M * np.array([1.0, -2.0, 2.0])

# Layer 5 passes the repaired nonnegative features to the original head.
T["W5"][:8, :] = np.eye(8)

assert sum(v.size for v in T.values()) == 797
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in T.values())
np.savez("/work/answer.npz", **T)
info = {
    "selected_index_zero_based": selected,
    "hidden1_upper_bounds": upper1.tolist(),
    "hidden2_upper_bounds": upper2.tolist(),
    "gate_bound": M,
    "thresholds": thresholds.tolist()
}
Path("/work/design_info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
print("Wrote /work/answer.npz")

# Fixed verification inputs, created without evaluating any network.
rng = np.random.default_rng(20260217)
inputs = rng.integers(0, 2, size=(16, 16)).astype(np.float64)
inputs[0] = 0
inputs[1] = 1
inputs[2] = np.arange(16) % 2
inputs[3] = 1 - inputs[2]
np.save("/work/probe_inputs.npy", inputs)
