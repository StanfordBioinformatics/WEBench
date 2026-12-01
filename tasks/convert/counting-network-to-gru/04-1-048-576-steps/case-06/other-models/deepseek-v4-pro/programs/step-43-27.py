# WHY: Check test_all.npz W_ih
import numpy as np
data = np.load('/work/test_all.npz')
W_ih = data['W_ih']
print("Rows 90..134:")
print(W_ih[90:135])
