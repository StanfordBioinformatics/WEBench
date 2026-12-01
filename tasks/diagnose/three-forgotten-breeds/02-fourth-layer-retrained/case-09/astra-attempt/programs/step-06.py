# WHY: Check robustness of the weight-only sparse diagnosis to spatial weighting and algebraic direction gates.
import numpy as np,itertools
from scipy.special import expit
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
triples=list(itertools.combinations(range(16),3))
A=w['fc2_w']-w['fc2_w'].mean(0)
B=w['fc1_w']
def gate(X,strength):
    if strength==0: return X
    return X*expit(strength*X/(np.sqrt(np.mean(X*X,axis=1,keepdims=True))+1e-10))
allrows=[]; dirs={}
for pad in [False,True]:
    t=np.array([5,6,7,8,7,6,5])/8 if pad else np.ones(7)
    K5=np.einsum('oik,k->oi',w['conv5_w'][:,:,0,:],t)
    K6=np.einsum('oik,k->oi',w['conv6_w'][:,:,:,0],t)
    t4=np.outer([.875,1,.875],[.875,1,.875]) if pad else np.ones((3,3))
    s=np.einsum('oihw,hw->o',w['conv4_w'],t4)
    for mode in ['linear','positive','gated1','gated3','gated6']:
        if mode=='linear': D=A@B@K6@K5
        elif mode=='positive':
            D=np.maximum(np.maximum(np.maximum(A,0)@B,0)@K6,0)@K5
        else:
            p=float(mode[5:])
            D=gate(gate(gate(A,p)@B,p)@K6,p)@K5
        for fg in [0,1,3]:
            Q=gate(D,fg); Q-=Q.mean(0)
            dirs[f'{pad}_{mode}_{fg}']=Q
            rms=np.sqrt((Q*Q).mean(0))
            Q=Q/np.maximum(rms,0.2*np.median(rms))[None,:]
            Q-=Q.mean(1,keepdims=True); Q/=np.linalg.norm(Q,axis=1,keepdims=True)
            scores=[]
            for mu in ([.55,.65,.75] if pad else [.5,.6,.7]):
                r=w['conv4_b']+mu*s; r-=r.mean()
                errs=np.array([nnls(-Q[list(t)].T,r)[1]**2 for t in triples])
                scores.append(errs)
            scores=np.stack(scores)
            # Rank across the fixed scale grid instead of selecting a scale by network behavior.
            ranks=np.argsort(np.argsort(scores,axis=1),axis=1)
            avg=ranks.mean(0)
            inds=np.argsort(avg)[:4]
            print('pad',pad,mode,'finalgate',fg,'best:',
                  [(triples[i],round(avg[i],1),np.round(scores[:,i],1).tolist()) for i in inds])
            allrows.append(avg)
allrows=np.array(allrows)
avg=allrows.mean(0)
print('ENSEMBLE:',[(triples[i],round(avg[i],1)) for i in np.argsort(avg)[:15]])
np.savez('/work/gated_directions.npz',**dirs)
np.savez('/work/gated_ranks.npz',triples=np.array(triples),ranks=allrows)
