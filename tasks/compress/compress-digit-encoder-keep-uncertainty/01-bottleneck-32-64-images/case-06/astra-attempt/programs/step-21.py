# WHY: Create fixed perturbed inputs for EXECUTE, without running a network or changing any weights.
import numpy as np
X=np.load('/work/cal.npy')
rng=np.random.default_rng(202605)
levels=np.rint(16*X[::2]).astype(np.int64)
jitter=rng.choice([-1,1],size=levels.shape)
jitter[:,np.all(X==0,axis=0)]=0
Z=np.clip(levels+jitter,0,16).astype(np.float64)/16
np.save('/work/stress.npy',Z)
np.save('/work/stress0.npy',Z[:16])
np.save('/work/stress1.npy',Z[16:])
print('Stress inputs:',Z.shape,'mean squared perturbation:',np.mean(np.sum((Z-X[::2])**2,axis=1)))
