# WHY: Compare the already-constructed candidate using EXECUTE results only.
import numpy as np
source_file = np.load("/work/pass_1.npz")
target_file = np.load("/work/pass_2.npz")
print("Pass 1 keys:", source_file.files)
print("Pass 2 keys:", target_file.files)
source = source_file["source__outputs"][0]
target = target_file["answer__outputs"][0]
difference = target[:513] - source[::2]
print("Compared target steps 0..512 against source steps 0,2,..1024.")
print("Maximum absolute error:", np.max(np.abs(difference)))
print("Exactly equal:", np.array_equal(target[:513], source[::2]))
for label, outputs in (("source, pass 1", source), ("target, pass 2", target)):
    print(label)
    for j, baseline in enumerate([-2, -2, -2, 0]):
        locations = np.flatnonzero(outputs[:,j] != baseline)
        print(" output", j, "nonbaseline steps:", locations.tolist(),
              "values:", outputs[locations,j].tolist())
