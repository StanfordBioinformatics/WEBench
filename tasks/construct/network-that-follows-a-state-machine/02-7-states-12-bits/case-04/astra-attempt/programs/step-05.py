# WHY: Apply an exact power-of-two hidden-state rescaling to satisfy bounded-array format validation; no network is run.
import json
import numpy as np

path = "/work/answer.npz"
with np.load(path) as f:
    tensors = {name: f[name].copy() for name in f.files}
with open("/work/construction_report.json") as f:
    report = json.load(f)

print("Before normalization:")
for name, a in tensors.items():
    print(name, a.shape, a.dtype, "finite:", bool(np.isfinite(a).all()),
          "max_abs:", float(np.max(np.abs(a))))

exponent = int(report["scale_K"]).bit_length()
for name in ("U", "c", "b"):
    tensors[name] = np.ldexp(tensors[name], -exponent)
tensors["V"] = np.ldexp(tensors["V"], exponent)

# Homogeneity gives h_new = 2^(-exponent) h_old at every layer.
# The former integer certificate now applies to dyadic numerators.
for name, a in tensors.items():
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) < 16
np.savez(path, **tensors)

report["hidden_scale_denominator"] = 2**exponent
report["normalized_state_amplitude"] = float(
    np.ldexp(float(report["scale_K"]), -exponent)
)
report["max_submitted_weight"] = max(
    float(np.max(np.abs(a))) for a in tensors.values()
)
with open("/work/construction_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("After normalization:")
for name, a in tensors.items():
    print(name, "max_abs:", float(np.max(np.abs(a))))
print(json.dumps(report, indent=2))
