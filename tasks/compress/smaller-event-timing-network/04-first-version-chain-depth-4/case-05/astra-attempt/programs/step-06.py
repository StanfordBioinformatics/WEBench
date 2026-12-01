# WHY: Compare outputs already measured by EXECUTE, without running any network.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"]
a = np.load("/work/pass_2.npz")["answer__outputs"]
print("Maximum absolute error per input:", np.max(np.abs(s-a), axis=(1,2)))
print("Exact equality:", np.array_equal(s,a))
for i, label in enumerate(["supplied initial state", "counter-phase probe"]):
    print(label)
    for j in range(4):
        changed = np.flatnonzero(s[i,:,j] != s[i,0,j])
        print(" output", j, "non-baseline steps:", changed.tolist(),
              "values:", s[i,changed,j].tolist())
