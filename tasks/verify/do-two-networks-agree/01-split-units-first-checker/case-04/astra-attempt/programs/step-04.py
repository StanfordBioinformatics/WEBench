# WHY: Build fixed, weight-derived test points without evaluating a network.
import numpy as np
S=np.load('/work/symbolic.npz')
E=S['reps1']
points=np.vstack([np.zeros(16),np.ones(16),-np.ones(16),np.sign(E[:5,1:])])
np.save('/work/fixed_points.npy',points)
print(points)
