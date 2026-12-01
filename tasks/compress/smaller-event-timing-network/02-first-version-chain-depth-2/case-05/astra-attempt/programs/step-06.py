# WHY: Compare only outputs recorded by EXECUTE; no network is run or fitted.
import numpy as np
a = np.load("/work/pass_1.npz")["source__outputs"]
b = np.load("/work/pass_2.npz")["answer__outputs"]
print("Maximum absolute errors per start and output:\n",
      np.max(np.abs(a-b), axis=1))
print("Exactly equal:", np.array_equal(a, b))
for i in range(a.shape[0]):
    print("Start", i, "source output value/count summaries:")
    for j in range(4):
        values, counts = np.unique(a[i, :, j], return_counts=True)
        print(j, list(zip(values.tolist(), counts.tolist())))
