# WHY: Analyze the two EXECUTE results, comparing their overlapping reclocked
# window and checking observed event residues against the pre-existing design.
import numpy as np, json
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    sy = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    ty = f["answer__outputs"][0]
with np.load("/work/answer.npz") as f:
    offset = f["c"].copy()
with open("/work/design.json") as f:
    d = json.load(f)

observed_source = sy[::d["rate"]]
overlap = ty[:len(observed_source)]
error = np.max(np.abs(overlap - observed_source))
print("Compared target steps 0 through", len(overlap)-1)
print("Maximum absolute error:", float(error))
assert error <= 1e-6

for label, values, periods, phases in [
    ("source", sy, d["source_periods"], d["source_phases"]),
    ("target", ty, d["target_periods"], d["target_phases"])
]:
    print(label)
    for j in range(4):
        times = np.flatnonzero(values[:,j] != offset[j])
        amplitudes = np.unique(values[times,j] - offset[j])
        print(" output", j, "observed event times", times.tolist(),
              "observed amplitudes", amplitudes.tolist())
        assert np.all(times % periods[j] == phases[j])
        assert np.all(amplitudes == d["amplitudes"][j])
