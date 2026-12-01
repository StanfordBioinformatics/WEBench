# WHY: Compare already-measured outputs, without simulation or weight fitting.
import numpy as np
import json

S = np.load("/work/pass_1.npz")["source__outputs"]
T = np.load("/work/pass_2.npz")["answer__outputs"]
required = S[:, ::2, :]
measured = T[:, :required.shape[1], :]
error = np.abs(measured - required)

print("Compared target steps: 0 through", required.shape[1]-1)
print("Maximum absolute error by starting state and output:")
print(error.max(axis=1))
print("Exactly equal:", np.array_equal(measured, required))

c = np.load("/work/answer.npz")["c"]
for i, label in enumerate(["supplied initial state", "predeclared probe"]):
    print(label, "- measured source event indices:")
    for j in range(4):
        events = np.flatnonzero(S[i, :, j] != c[j])
        print(" output", j, events.tolist())

report = {
    "execute_passes": [1, 2],
    "target_step_range": [0, required.shape[1]-1],
    "starting_states": 2,
    "maximum_absolute_error": float(error.max()),
    "exact_equality": bool(np.array_equal(measured, required))
}
with open("/work/measurement.json", "w") as f:
    json.dump(report, f, indent=2)
assert np.array_equal(measured, required)
