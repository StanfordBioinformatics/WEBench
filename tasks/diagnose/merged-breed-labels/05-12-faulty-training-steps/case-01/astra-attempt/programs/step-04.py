# WHY: Measure weight-to-weight alignments that could reveal coherent fc1 shifts toward retained labels.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
s=A.mean(1)
print('Corr(fc1 rowmean, fc2 class row):')
print([np.corrcoef(s,V[i])[0,1] for i in range(12)])
print('V @ fc1_rowmean:',V@s)
print('Weight regression fc1_rowmean ~ intercept + fc2 rows:')
X=np.column_stack([np.ones(128),V.T])
coef=np.linalg.lstsq(X,s,rcond=None)[0]
print(coef)
print('residual std',np.std(s-X@coef))
print('group-centered correlations with rowmean')
D=np.zeros_like(V)
for G in groups:
    D[G]=V[G]-V[G].mean(0)
print([np.corrcoef(s,D[i])[0,1] for i in range(12)])
print('V row correlations')
print(np.corrcoef(V))
u,sv,vt=np.linalg.svd(A,full_matrices=False)
print('A singular values',sv[:16])
print('A right singular alignment with all-ones',vt[:16].sum(1)/np.sqrt(128))
print('Corr(V rows, A top left singular):')
print(np.corrcoef(np.concatenate([V,u[:,:6].T],axis=0))[:12,12:])
print('fc1 row mean vs row medians',np.corrcoef(s,np.median(A,axis=1))[0,1])
print('Class alignments with trimmed fc1 row means:')
for lo,hi in [(0,128),(8,120),(16,112),(32,96),(48,80)]:
    sm=np.sort(A,axis=1)[:,lo:hi].mean(1)
    print(lo,hi, np.round(np.corrcoef(np.concatenate([V,sm[None]],axis=0))[:12,-1],4))
