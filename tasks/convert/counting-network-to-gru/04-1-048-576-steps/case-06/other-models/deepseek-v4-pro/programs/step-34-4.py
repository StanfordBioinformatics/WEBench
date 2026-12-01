# WHY: Check unit 34 values
import numpy as np
data = np.load('/work/pass_5.npz')
state = data['source__state']
h34 = state[0,:,34]
print("Max h34:", h34.max())
print("Min h34:", h34.min())
print("Some values:", h34[:20])
