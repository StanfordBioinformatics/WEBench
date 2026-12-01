# WHY: Test Adam-like diagonal preconditioning derived solely from downstream weight directions.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); p=np.load('/work/padding_weight_scores.npz')
sets=[tuple(x) for x in p['sets']]; s=p['K4'].sum(1); b=w['conv4_b']
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=w['fc2_w']-w['fc2_w'].mean(0)
def leak(x,l): return np.maximum(x,0)+l*np.minimum(x,0)
records=[]; meta=[]
for gates in [(1.,1.,1.),(0.,1.,1.),(0.,0.5,1.),(0.,0.25,0.5),(0.5,0.5,0.5)]:
    h,g,f=gates
    A=leak(leak(leak(C,h)@w['fc1_w'],g)@p['K6'],f)@p['K5']
    A-=A.mean(0)
    rms=np.sqrt(np.mean(A*A,axis=0))
    for power in [0.,0.5,1.]:
        B=A/(rms+0.2*np.median(rms))**power
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        for m in [0.45,0.55,0.65,0.75]:
            target=-(b+m*s+0.1)
            scores=[]
            for idx in sets:
                coef,res=nnls(B[list(idx)].T,target)
                scores.append(res**2)
            records.append(scores); meta.append(gates+(power,m))
            if m==0.65:
                ids=np.argsort(scores)[:4]
                print('gates',gates,'power',power,'best',[(sets[i],round(scores[i],3)) for i in ids])
records=np.asarray(records); ranks=np.argsort(np.argsort(records,axis=1),axis=1)
print('\nConsensus ranking')
for i in np.argsort(np.median(ranks,axis=0))[:12]:
    print(sets[i], 'median',np.median(ranks[:,i]),'mean',round(ranks[:,i].mean(),1),'wins',int((ranks[:,i]==0).sum()))
np.savez('/work/preconditioned_weight_scores.npz',scores=records,meta=np.array(meta),sets=np.array(sets))
