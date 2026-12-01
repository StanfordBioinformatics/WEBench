# WHY: Compare outputs measured by EXECUTE; do not run either network.
import numpy as np

sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Saved result keys:", sfile.files, tfile.files)
sy = sfile["source__outputs"]
ty = tfile["answer__outputs"]
sampled = sy[:, ::4, :]
tested = ty[:, :sampled.shape[1], :]
errors = np.max(np.abs(tested-sampled), axis=(1, 2))
print("Maximum absolute error per probe:", errors)
print("Compared target steps per probe:", sampled.shape[1])
bias = np.load("/work/answer.npz")["c"]
for i in range(len(sy)):
    events = [
        np.flatnonzero(sampled[i, :, j] != bias[j]).tolist()
        for j in range(4)
    ]
    print("Probe", i, "measured event steps by output:", events)
assert np.array_equal(tested, sampled)
print("All four probes match exactly over target steps 0 through 256.")
