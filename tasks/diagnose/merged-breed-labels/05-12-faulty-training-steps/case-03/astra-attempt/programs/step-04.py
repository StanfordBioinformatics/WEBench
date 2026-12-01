# WHY: Quantify the stability of common-direction differences between output rows
# after removing shared head-weight structure. No network behavior is computed.
import numpy as np
from scipy.stats import t
A=np.asarray(W['fc2_w'])
B=np.asarray(W['fc1_w'])
U,S,Vt=np.linalg.svd(B,full_matrices=False)
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=[6,7,5]
for k in [6,8,10,12,16]:
    Q=np.column_stack([np.ones(128),U[:,:k]])
    coef=np.linalg.lstsq(Q,A.T,rcond=None)[0]
    resid=A.T-Q@coef
    inv=np.linalg.inv(Q.T@Q)
    print('\nk =',k,'residual coordinate SD',np.round(np.std(resid,axis=0),4))
    for group,target in zip(groups,targets):
        others=[i for i in group if i!=target]
        contrast=coef[0,target]-coef[0,others].mean()
        r=resid[:,target]-resid[:,others].mean(1)
        se=np.sqrt((r@r)/(128-Q.shape[1])*inv[0,0])
        print('group',group,'target',target,'contrast',round(contrast,6),
              'weight-residual SE',round(se,6),'ratio',round(contrast/se,3))
# Fixed four-way splits of the hidden-coordinate index, not selected by results.
print('\nLeave-one-quarter-out common coefficients, using 8 fc1 components:')
for omitted in range(4):
    keep=np.arange(128)%4!=omitted
    Q=np.column_stack([np.ones(keep.sum()),U[keep,:8]])
    coef=np.linalg.lstsq(Q,A[:,keep].T,rcond=None)[0][0]
    print('omitted',omitted, 'coefficients',np.round(coef,5),
          'group maxima',[g[int(np.argmax(coef[g]))] for g in groups])
