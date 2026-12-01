# WHY: Inspect source pooling direction and positional-logit ranks using weight products only.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
direction=.5*(W['attn_q']@G['U']@F['Cl'].sum(0))
print('Transferred pooling direction norm',np.linalg.norm(direction))
CL=C['CL'].reshape(64,16,64,16)
diag=np.stack([CL[p,:,p,:] for p in range(64)])
scale=np.sqrt(np.maximum(np.einsum('a,pab,b->p',direction,diag,direction),0))
print('Pooling-score weight-metric scales',np.quantile(scale,[0,.1,.5,.9,1]))
for h in range(4,8):
    M=F['Q'][h]@F['K'][h].T
    s=svd(M,compute_uv=False)
    print('late head',h-4,'logit singular values',np.round(s[:16],4),
          'rank15 relative norm loss',float(s[15]**2/np.sum(s*s)))
np.save('/work/pooling_direction.npy',direction)
