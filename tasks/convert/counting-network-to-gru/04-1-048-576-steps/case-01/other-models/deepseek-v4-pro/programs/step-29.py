# WHY: Inspect unit 0 and other "65-value" units from pass_1 (constant sign inputs)
import numpy as np

data = np.load('/work/pass_1.npz')
state = data['source__state']  # [10, 10, 48]
outputs = data['source__outputs']  # [10, 10, 4]

# For sequence 0 (1,1,0), print all units that have any non-zero
print("Sequence 0 (1,1,0):")
seq0 = state[0]
for t in range(10):
    # print all units
    print(f" t={t}: {seq0[t]}")
