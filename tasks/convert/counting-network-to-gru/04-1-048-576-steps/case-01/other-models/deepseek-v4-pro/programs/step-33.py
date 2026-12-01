# WHY: Check unit 32 max in 4096-step sequence
import numpy as np

data = np.load('/work/pass_4.npz')
state = data['source__state'][0]  # [4096, 48]
unit32 = state[:, 32]
print("Unit 32 min:", unit32.min(), "max:", unit32.max())
print("Last 20:", unit32[-20:])
# Also check unit 0
unit0 = state[:, 0]
print("Unit 0 min:", unit0.min(), "max:", unit0.max())
