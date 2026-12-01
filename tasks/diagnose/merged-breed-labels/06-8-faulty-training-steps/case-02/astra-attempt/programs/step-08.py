# WHY: Remove low-rank directions derived solely from fc1 weights and measure residual offsets in fc2 weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']
u,s,v=np.linalg.svd(F-F.mean(1,keepdims=True),full_matrices=False)
one=np.ones(128)
for r in [0,2,4,6,8,9,10,12,16,20,24,32,48]:
    R=np.eye(128)-u[:,:r]@u[:,:r].T
    d=R@one
    offset=V@d/(d@d)
    resid=V@R-offset[:,None]*d
    se=np.linalg.norm(resid,axis=1)/np.sqrt((128-r-1)*(d@d))
    print('rank',r,'offset',offset,'se',se,'centered',offset-offset.mean())
print('alternative residual offsets using fc1 right singular vectors transported through fc1:')
# The left singular directions above are the directly corresponding hidden-unit directions.
print('F singular direction sums:',u[:,:16].sum(0))
