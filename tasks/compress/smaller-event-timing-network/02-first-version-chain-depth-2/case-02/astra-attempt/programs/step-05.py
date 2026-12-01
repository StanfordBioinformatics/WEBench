# WHY: COMPARE — compare saved EXECUTE outputs only; no network is evaluated
# and no weights are selected or changed using these measurements.
import numpy as np
source_file = np.load("/work/pass_1.npz")
target_file = np.load("/work/pass_2.npz")
print("Result keys:", source_file.files, target_file.files)
source = source_file["source__outputs"]
target = target_file["answer__outputs"]
error = np.abs(source-target)
print("Maximum absolute error:", float(error.max()))
print("Maximum error by starting state and output:\n", error.max(axis=1))
print("Bitwise-equal output arrays:", np.array_equal(source,target))
baseline = np.asarray(W["c"])
for case in range(source.shape[0]):
    events = [np.flatnonzero(source[case,:,j] != baseline[j]).tolist()
              for j in range(4)]
    print("Measured event indices, case", case, ":", events)
assert np.array_equal(source,target)
