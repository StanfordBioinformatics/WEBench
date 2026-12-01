# WHY: Compare EXECUTE results for the already-written candidate; no network is run or fitted.
import numpy as np
import json

with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source_outputs = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    candidate_outputs = f["answer__outputs"]

difference = np.abs(source_outputs - candidate_outputs)
print("Compared steps: 0 through 1024")
print("Maximum absolute error:", float(difference.max()))
print("Exactly equal:", np.array_equal(source_outputs, candidate_outputs))

c = W["c"]
for j in range(4):
    events = np.flatnonzero(source_outputs[0,:,j] != c[j])
    values = source_outputs[0,events,j]
    print(f"Output {j}: measured non-baseline steps={events.tolist()}, values={values.tolist()}")

with open("/work/comparison.json", "w") as f:
    json.dump({"passes":[1,2], "steps":[0,1024],
               "max_abs_error":float(difference.max()),
               "exactly_equal":bool(np.array_equal(source_outputs,candidate_outputs))}, f)

assert np.array_equal(source_outputs, candidate_outputs)
