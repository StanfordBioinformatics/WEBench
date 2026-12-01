# WHY: Compare measured trajectories from EXECUTE passes 1 and 2; do not run a network.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
sampled_source = s[::6]
n = len(sampled_source)
error = np.max(np.abs(t[:n] - sampled_source))
print("Compared target steps 0 through", n-1)
print("Maximum absolute error:", float(error))
print("Source observed non-baseline times by output:")
baseline = np.load("/work/source_parameters.npz")["c"]
for j in range(4):
    print(j, np.flatnonzero(s[:,j] != baseline[j]).tolist())
print("Candidate observed non-baseline times by output:")
for j in range(4):
    print(j, np.flatnonzero(t[:,j] != baseline[j]).tolist())
assert error == 0
