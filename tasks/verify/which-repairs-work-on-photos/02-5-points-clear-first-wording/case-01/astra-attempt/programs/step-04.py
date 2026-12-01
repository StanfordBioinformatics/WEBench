# WHY: Analyze parameter-space spectra, signs, and class contrasts to characterize the repair mechanisms.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
print('fc1 source singular values',np.linalg.svd(A,compute_uv=False)[:24])
print('fc2 source singular values',np.linalg.svd(B,compute_uv=False))
for j in range(10):
    H1=A+D[j]; H2=B+E[j]
    print('\nCandidate',j)
    print('fc1 spectrum',np.linalg.svd(H1,compute_uv=False)[:15])
    print('fc1 row-mean quantiles',np.quantile(H1[:,:-1].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print('fc2 row means',H2[:,:-1].mean(axis=1))
    print('fc2 edit row means',E[j,:,:-1].mean(axis=1))
    print('fc2 column-mean norm',np.linalg.norm(H2.mean(axis=0)))
    print('fc2 spectrum',np.linalg.svd(H2,compute_uv=False))
    print('fc2 positive fractions',np.mean(H2[:,:-1]>0,axis=1))
print('\nfull FC1 edit traces and overlap with source')
for j in range(10):
    print(j, 'dot/delta_norm2',np.vdot(A,D[j])/np.vdot(D[j],D[j]),
          'top singular overlap', [np.linalg.norm(D[j]@v)/np.linalg.norm(D[j]) for v in np.linalg.svd(A,full_matrices=False)[2][:3]])
print('\nsource fc2 means',B.mean(axis=1))
