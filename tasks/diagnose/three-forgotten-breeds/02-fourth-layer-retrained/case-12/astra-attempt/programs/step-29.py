# WHY: Score hypotheses by least squares between parameter tensors only; no EXECUTE results enter this calculation.
import numpy as np, itertools
from scipy.special import softmax, expit
from scipy.optimize import nnls
z=np.load('/work/weights.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']
def dc(w):
    kh,kw=w.shape[2:]
    return np.einsum('oiyx,y,x->oi',w,1-np.abs(np.arange(kh)-kh//2)/8,
                    1-np.abs(np.arange(kw)-kw//2)/8)
C=dc(z['conv6_w']); D=dc(z['conv5_w'])
s=dc(z['conv4_w']).sum(1); b=z['conv4_b']
normA=A/np.linalg.norm(A,axis=1,keepdims=True); sim=normA@normA.T
print('Nearest head-weight directions:')
for j in range(16):
    order=np.argsort(sim[j])[::-1][1:5]
    print(j,order.tolist(),np.round(sim[j,order],3))
def softmask(v,k):
    return expit(k*v/(np.sqrt(np.mean(v*v,axis=-1,keepdims=True))+1e-12))
sets=list(itertools.combinations(range(16),3))
ranks=[]
for strength in [0.,.5,1.,2.]:
    gh=softmask(A,strength)
    v=(A*gh)@B; g6=softmask(v,strength)
    v=(v*g6)@C; g5=softmask(v,strength)
    # pair[j,k] is a weight-derived contrast, with path masks indexed by j.
    pair=np.empty((16,16,96))
    for j in range(16):
        pair[j]=(((A[j]-A)*gh[j])@B*g6[j])@C
        pair[j]=(pair[j]*g5[j])@D
    for temp in [.1,.25,.5]:
        records=[]
        for F in sets:
            R=softmax(np.where(np.isin(np.arange(16),F)[None,:],-1e9,sim/temp),axis=1)
            U=np.stack([R[j]@pair[j] for j in F],axis=1)
            U/=np.linalg.norm(U,axis=0,keepdims=True)
            # Account for a common affine offset by centering both sides.
            U-=U.mean(0); sc=s-s.mean(); bc=b-b.mean()
            # Grid is a parameter-only sensitivity check, not an input/network search.
            best=(np.inf,None,None)
            for mu in [.35,.45,.55,.65]:
                coef,res=nnls(U,-(bc+mu*sc))
                # Same fixed prior on the affine scale for every hypothesis.
                loss=res**2+((mu-.5)/.15)**2
                if loss<best[0]: best=(loss,mu,coef)
            records.append((best[0],F,best[1],best[2]))
        records.sort(key=lambda v:v[0])
        print('\nmask strength',strength,'neighbor temperature',temp)
        for loss,F,mu,coef in records[:5]:
            print(F,round(loss,3),'scale',mu,'coeff',np.round(coef,2))
        votes=np.zeros(16)
        for _,F,_,_ in records[:20]: votes[list(F)]+=1
        print('top20 inclusion counts',votes.astype(int))
        ranks.append([r[1] for r in records])
np.save('/work/weight_hypothesis_rankings.npy',np.array(ranks,dtype=int))
