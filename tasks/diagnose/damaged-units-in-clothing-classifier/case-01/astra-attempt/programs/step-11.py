# WHY: Rank possible corrupt triples by agreement between incoming and outgoing weight Gram matrices.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
def normgram(G):
    return G/np.sqrt(np.maximum(np.outer(np.diag(G),np.diag(G)),1e-30))
kernels={}
for power in [0,1,2,4]:
    w=np.linalg.norm(V-V.mean(axis=0),axis=0)**power
    kernels["B_Vpower"+str(power)]=normgram(B.T@(w[:,None]*B))
for name,w in [("bpos",np.clip(D["b2"]+.1,0,None)),("largeB",np.maximum(np.linalg.norm(B,axis=1)**2-.333,0)),
               ("Vactivity",np.maximum(np.linalg.norm(V,axis=0)**2-10/192,0))]:
    kernels[name]=normgram(B.T@(w[:,None]*B))
for power in [.5,1,2]:
    Bt=np.sign(B)*abs(B)**power
    kernels["B_signed_power"+str(power)]=normgram(Bt.T@Bt)
for p in [1,2]:
    P=np.maximum(B,0)**p; N=np.maximum(-B,0)**p
    kernels["B_split"+str(p)]=normgram(P.T@P+N.T@N)
# The incoming metrics are derived from W1 only.
As={"raw":A,"highpass":A-gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1),
    "central":A[:,np.array([i*28+j for i in range(2,26) for j in range(2,26)])]}
masks=list(itertools.combinations(range(12),3))
votes=np.zeros(len(masks)); summaries=[]
for aname,AA in As.items():
    G=normgram(AA@AA.T)
    for kname,H in kernels.items():
        scores=[]
        for bad in masks:
            g=np.array([i for i in range(12) if i not in bad]); ii,jj=np.triu_indices(9,1)
            x=H[np.ix_(g,g)][ii,jj]; y=G[np.ix_(g,g)][ii,jj]
            r=np.corrcoef(x,y)[0,1]
            scores.append(r)
        order=np.argsort(scores)[::-1]
        for rank,ind in enumerate(order[:20]): votes[ind]+=1/(rank+1)
        summaries.append((aname,kname,[(masks[i],round(scores[i],3)) for i in order[:4]]))
for s in summaries: print(s)
print("aggregated rankings",[(masks[i],round(votes[i],3)) for i in np.argsort(votes)[::-1][:20]])
