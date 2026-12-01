# WHY: Compare saved EXECUTE outputs; no network is evaluated here.
import numpy as np
import json

with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"][0]

sampled_source = source[::4]
aligned_target = target[:len(sampled_source)]
error = np.abs(sampled_source - aligned_target)
print("Compared time points:", len(sampled_source))
print("Maximum absolute error:", float(error.max()))
print("Bit-exact equality:", np.array_equal(sampled_source, aligned_target))
assert np.array_equal(sampled_source, aligned_target)

baseline = np.asarray(W["c"])
for label, outputs in [("source",source), ("target",target)]:
    print(label, "observed firing times in its recorded window:")
    for j in range(4):
        print(j, np.flatnonzero(outputs[:,j] != baseline[j]).tolist())

with open("/work/measurement.json","w") as f:
    json.dump({"passes":[1,2], "compared_time_points":len(sampled_source),
               "max_absolute_error":float(error.max()),
               "bit_exact":bool(np.array_equal(sampled_source,aligned_target))}, f)
