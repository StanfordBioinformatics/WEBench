# WHY: Compare only outputs returned by EXECUTE for the already-built candidate.
import numpy as np

with np.load("/work/pass_1.npz") as z:
    print("Pass 1 keys:", z.files)
    source = z["source__outputs"]
with np.load("/work/pass_2.npz") as z:
    print("Pass 2 keys:", z.files)
    candidate = z["answer__outputs"]

required = source[:, ::2, :]
observed = candidate[:, :required.shape[1], :]
errors = np.abs(required - observed)
print("Compared target steps 0 through", required.shape[1]-1)
print("Maximum absolute error per starting state:", errors.max(axis=(1, 2)))
print("Maximum absolute error per output:", errors.max(axis=(0, 1)))
print("Exactly equal:", np.array_equal(required, observed))
for j in range(4):
    print(f"Observed source values for output {j}:", np.unique(required[:, :, j]))
