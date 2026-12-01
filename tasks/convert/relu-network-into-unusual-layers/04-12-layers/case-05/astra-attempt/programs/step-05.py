# WHY: Measure validation errors from EXECUTE results only; no fitting or network evaluation.
import numpy as np
import json

P = np.load("/work/pass_1.npz")
print("EXECUTE result keys:", P.files)
src = P["source__outputs"]
dst = P["answer__outputs"]
error = np.abs(dst-src)
relative_gate_error = error/np.maximum(1.0, np.abs(src))
summary = {
    "pass": 1,
    "inputs_tested": int(src.shape[0]),
    "max_absolute_error": float(np.max(error)),
    "max_gate_normalized_error": float(np.max(relative_gate_error)),
    "all_tested_values_pass": bool(np.all(relative_gate_error <= 1e-5))
}
print(json.dumps(summary, indent=2))
with open("/work/validation_report.json", "w") as f:
    json.dump(summary, f, indent=2)
