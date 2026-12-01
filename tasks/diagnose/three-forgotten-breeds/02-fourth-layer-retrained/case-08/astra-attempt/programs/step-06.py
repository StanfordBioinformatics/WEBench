# WHY: Rank triples by least-squares alignment between supplied weight-derived vectors only.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
s=d['K4'].sum(1); b=w['conv4_b']; sets=list(itertools.combinations(range(16),3))
out={}
for nm in ['signed','positivehead','pos2layers','pos3layers','allpos']:
    A=d[nm].copy(); A-=A.mean(0); A/=np.linalg.norm(A,axis=1,keepdims=True)
    print('\n',nm)
    for m in [0.4,0.5,0.6,0.7,0.8]:
        target=-(b+m*s+0.1) # nominal original BN offset -0.1
        scores=[]
        for idx in sets:
            coef,res=nnls(A[list(idx)].T,target)
            scores.append((res,idx,coef))
        scores.sort(key=lambda z:z[0])
        print('scale',m,'top',[(v[1],round(v[0],3),np.round(v[2],2).tolist()) for v in scores[:4]])
        out[nm+str(m)]=np.array([x[0] for x in sorted(scores,key=lambda z:z[1])])
    # Remove bias and common-channel nuisance directions in tensor space.
    N=np.column_stack([b,np.ones(96)])
    Q=np.eye(96)-N@np.linalg.pinv(N)
    Aq=A@Q; target=-(Q@s)
    scores=[]
    for idx in sets:
        coef,res=nnls(Aq[list(idx)].T,target)
        scores.append((res,idx,coef))
    scores.sort(key=lambda z:z[0])
    print('bias-orthogonal top',[(v[1],round(v[0],3),np.round(v[2],2).tolist()) for v in scores[:8]])
np.savez('/work/triple_weight_scores.npz',sets=np.array(sets),**out)
