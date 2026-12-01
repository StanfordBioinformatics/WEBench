# WHY: Write the stated weight-arithmetic design, without fitting to examples, activations, outputs, or scores.
import json
import numpy as np
z = np.load("/work/source_weights.npz")
design = np.load("/work/head_designs.npz")
w = np.asarray(z["fc2_w"], dtype=np.float64)
b = np.asarray(z["fc2_b"], dtype=np.float64)
coef = design["contrasted_blend"]
centered = w - w.mean(axis=0)
gain = float(design["target_norm"]) / np.linalg.norm(coef @ centered)
effective = gain * coef + (1.0 - gain) / 20.0
prior_offset = float(np.log(4.0))

new_w = np.vstack((w, effective @ w)).astype(np.float64)
new_b = np.concatenate((b, [effective @ b + prior_offset])).astype(np.float64)
assert new_w.shape == (21, 128) and new_b.shape == (21,)
assert np.array_equal(new_w[:20], w)
assert np.array_equal(new_b[:20], b)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert max(np.max(np.abs(new_w)), np.max(np.abs(new_b))) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

with open("/work/design.json", "w") as f:
    json.dump({
        "method": "norm-matched semantic head arithmetic",
        "base_coefficients": coef.tolist(),
        "gain": float(gain),
        "effective_source_coefficients": effective.tolist(),
        "prior_offset": prior_offset,
        "network_execution_passes": 0,
        "accuracy_validation": "not performed"
    }, f, indent=2)
print("Written /work/answer.npz")
print("New centered row norm:", float(np.linalg.norm(new_w[20] - w.mean(axis=0))))
print("New bias:", float(new_b[20]))
print("Original 20 rows and biases preserved exactly.")
