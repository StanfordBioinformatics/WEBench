# WHY: Test robustness of the weight-only triple ranking to padding and signed/positive direction conventions.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
sets=list(itertools.combinations(range(16),3)); nsets=len(sets)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=w['fc2_w']-w['fc2_w'].mean(0)
def aggregate(layer,H,W):
    a=w[f'conv{layer}_w']
    h,k=a.shape[2:]
    yy=1-np.abs(np.arange(h)-(h//2))/H
    xx=1-np.abs(np.arange(k)-(k//2))/W
    return np.einsum('oihw,h,w->oi',a,yy,xx)
K5=aggregate(5,8,8); K6=aggregate(6,8,8)
K4=np.zeros((96,96))
local=aggregate(4,8,8)
for g in range(4): K4[24*g:24*g+24,24*g:24*g+24]=local[24*g:24*g+24]
s=K4.sum(1); b=w['conv4_b']
def leak(x,l): return np.maximum(x,0)+l*np.minimum(x,0)
allres=[]; metas=[]; dictD={}
for hleak,gleak,fleak in itertools.product([0.,0.5,1.],[0.25,0.5,1.],[0.5,1.]):
    A=leak(leak(leak(C,hleak)@w['fc1_w'],gleak)@K6,fleak)@K5
    A-=A.mean(0); A/=np.linalg.norm(A,axis=1,keepdims=True)
    dictD[str((hleak,gleak,fleak))]=A
    for m in [0.45,0.55,0.65,0.75]:
        target=-(b+m*s+0.1)
        scores=np.array([nnls(A[list(idx)].T,target)[1]**2 for idx in sets])
        allres.append(scores); metas.append((hleak,gleak,fleak,m))
allres=np.array(allres)
ranks=np.argsort(np.argsort(allres,axis=1),axis=1)
print('Triples by median rank:')
for i in np.argsort(np.median(ranks,axis=0))[:15]:
    print(sets[i], 'median rank',np.median(ranks[:,i]),'mean rank',round(ranks[:,i].mean(),1),'top10',int((ranks[:,i]<10).sum()))
for pars in [(1.,1.,1.),(0.,1.,1.),(0.,0.5,1.),(0.,0.25,0.5)]:
    print('\nconvention',pars)
    for m in [0.45,0.55,0.65,0.75]:
        ii=metas.index(pars+(m,))
        best=np.argsort(allres[ii])[:5]
        print(m,[(sets[j],round(float(allres[ii,j]),2)) for j in best])
np.savez('/work/padding_weight_scores.npz',scores=allres,meta=np.array(metas),sets=np.array(sets),K4=K4,K5=K5,K6=K6,**dictD)
