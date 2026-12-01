# WHY: Analyze symbolic weight expressions and full-box bounds to locate structural differences.
import numpy as np
from scipy.optimize import linear_sum_assignment
W=np.load('/work/weights.npz')
C=np.load('/work/certificate_candidate.npz')
S=np.load('/work/symbolic.npz')
E=S['reps1']
lo=E[:,0]-np.sum(np.abs(E[:,1:]),axis=1)
hi=E[:,0]+np.sum(np.abs(E[:,1:]),axis=1)
order=np.argsort(hi)
print('First-layer groups with smallest normalized upper bound:')
for k in order[:25]:
    print(int(k), 'bounds',float(lo[k]),float(hi[k]),'expression',E[k].tolist())
print('Repeated first-layer weight directions with different biases:')
norm=E[:,1:]/np.max(np.abs(E[:,1:]),axis=1)[:,None]
for i in range(len(E)):
    for j in range(i):
        if np.max(np.abs(norm[i]-norm[j]))<1e-12:
            print(j,i,'biases',E[j,0],E[i,0])
for n in ['A','B']:
    p=S[f'pre_{n}2']
    lob=np.maximum(p,0)@S['lower']+np.minimum(p,0)@S['upper']
    hib=np.maximum(p,0)@S['upper']+np.minimum(p,0)@S['lower']
    print(n,'L2 max lower bound',lob.max(),'min upper bound',hib.min())

R=S['reps2']
ga=np.unique(C['a_group'][1].astype(int))
gb=np.unique(C['b_group'][1].astype(int))
aa=np.array(sorted(set(ga)-set(gb)))
bb=np.array(sorted(set(gb)-set(ga)))
A=R[aa]; B=R[bb]
an=A/np.linalg.norm(A,axis=1)[:,None]
bn=B/np.linalg.norm(B,axis=1)[:,None]
ii,jj=linear_sum_assignment(np.maximum(0,1-an@bn.T))
ratios=np.sum(A[ii]*B[jj],axis=1)/np.sum(B[jj]**2,axis=1)
delta=A[ii]-ratios[:,None]*B[jj]
print('Unmatched L2 cosine discrepancy quantiles:',np.quantile(1-np.sum(an[ii]*bn[jj],axis=1),[0,.1,.5,.9,1]))
print('Residual singular values:',np.linalg.svd(delta,compute_uv=False)[:20])
cols=np.argsort(np.linalg.norm(delta,axis=0))[::-1][:25]
print('Largest residual columns (0=constant; 17+k=first-layer group k):',
      [(int(j),float(np.linalg.norm(delta[:,j]))) for j in cols])
np.savez('/work/alignment.npz',a_groups=aa[ii],b_groups=bb[jj],ratios=ratios,delta=delta)
