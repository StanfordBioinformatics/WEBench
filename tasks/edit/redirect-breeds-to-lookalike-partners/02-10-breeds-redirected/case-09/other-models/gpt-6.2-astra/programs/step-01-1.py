# WHY: Inspect weight-only statistics of both dense layers and the alignments between the breed classifier rows.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=145)
F=np.array(W['fc2_w']); b=W['fc2_b']; A=W['fc1_w']; a=W['fc1_b']
print('redirect:',W['redirect'])
for name,M,ax in [('fc2',F,1),('fc1',A,1),('fc2cols',F,0),('fc1cols',A,0)]:
    print(name,'element, norm, mean quantiles:',*[np.percentile(v,[0,5,25,50,75,95,100]) for v in [M,np.linalg.norm(M,axis=ax),M.mean(ax)]])
print('fc2_bias',b)
print('fc1_bias percentiles',np.percentile(a,[0,5,25,50,75,95,100]))
print('fc2 norm',np.linalg.norm(F,axis=1))
print('fc2 row cosines centered over classes')
C = F-F.mean(0)
Cn=C/np.linalg.norm(C,axis=1)[:,None]
print(Cn@Cn.T)
print('SVD of fc2 across-class-centered',np.linalg.svd(C,compute_uv=False))
print('some fc2 columns transposed')
print(F[:,:20].T)
