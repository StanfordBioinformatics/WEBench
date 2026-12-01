# WHY: Analyze singular values and relationships among weight statistics, without evaluating activations.
import numpy as np
from scipy.stats import skew, kurtosis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz')
F=z['fc1_w']; b=z['fc1_b']; V=z['fc2_w']
stats=np.column_stack([F.mean(1),b,F.std(1),skew(F,axis=1),kurtosis(F,axis=1),
                      V.mean(0),V.std(0),skew(V,axis=0), np.linalg.norm(F,axis=1)])
print('stats: Fmean,Fbias,Fstd,Fskew,Fkurt,Vmean,Vstd,Vskew,Fnorm')
print('correlations\n',np.corrcoef(stats.T))
print('class correlations with statistics\n',np.corrcoef(V,stats.T)[:12,12:])
print('F singular values',np.linalg.svd(F,compute_uv=False))
Fc=F-F.mean(1,keepdims=True)
u,s,v=np.linalg.svd(Fc,full_matrices=False)
print('centered F singular values',s)
print('row-mean residual correlations with output rows after weight-only lowrank projection:')
for r in [0,2,4,6,8,10,12,16,20,24,32,48,64]:
    m=F.mean(1); m=m-u[:,:r]@(u[:,:r].T@m)
    print(r, 'residualstd',np.std(m),'V dot residual',V@m)
C=z['conv6_w'].sum(axis=(2,3))
print('conv6 spatial-sum singular values',np.linalg.svd(C,compute_uv=False)[:25])
print('conv6 output-channel sums/bias correlation',np.corrcoef(C.sum(1),z['conv6_b'])[0,1])
print('fc2 row means/positive mean/negative mean/skew/kurtosis')
for j in range(12):
    row=V[j]
    print(j, row.mean(), row[row>0].mean(),row[row<0].mean(),skew(row),kurtosis(row))
