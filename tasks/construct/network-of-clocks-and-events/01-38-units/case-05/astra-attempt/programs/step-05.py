# WHY: Create diagnostic starting states from block initialization rules, not from a network trajectory.
import json
import numpy as np

cases = [
    {"counter_starts": [6, 10, 10], "event_starts": [6, 4, 4]},
    {"counter_starts": [6, 10, 9], "event_starts": [6, 4, 4]},
]
inputs = np.zeros((len(cases), 38), dtype=np.float64)
for row, case in zip(inputs, cases):
    for base, modulus, start in zip((0, 3, 6), (7, 11, 12), case["counter_starts"]):
        row[base] = start
        row[base+1] = int(start == modulus-1)
        row[base+2] = int(start == 0)
    for index, start in zip((10, 13, 15), case["event_starts"]):
        row[index] = start

np.save("/work/diagnostic_inputs.npy", inputs)
with open("/work/diagnostic_cases.json", "w") as f:
    json.dump(cases, f)
print("Created two diagnostic inputs; /work/answer.npz was not modified.")
