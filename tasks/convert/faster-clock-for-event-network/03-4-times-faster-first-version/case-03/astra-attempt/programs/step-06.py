# WHY: Compare only outputs returned by EXECUTE, without running either network.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Saved result keys:", sfile.files, tfile.files)
source = sfile["source__outputs"][0]
target = tfile["answer__outputs"][0]
paired_source = source[::4]
paired_target = target[:len(paired_source)]
print("Compared target steps:", len(paired_source))
print("Maximum absolute error:", np.max(np.abs(paired_source-paired_target)))
baseline = W["c"]
for label, values in [("source", source), ("target", target)]:
    print(label, "observed nonbaseline output steps:")
    for j in range(4):
        idx = np.flatnonzero(values[:,j] != baseline[j])
        print(j, idx.tolist(), "values:", values[idx,j].tolist())
