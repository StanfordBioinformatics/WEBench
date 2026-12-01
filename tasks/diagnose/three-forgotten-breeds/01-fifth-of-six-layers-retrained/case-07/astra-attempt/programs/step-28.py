# WHY: Recheck weight-only three-class decompositions with the upstream centering prior kept physically constrained.
import numpy as np,itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); p=np.load('/work/paths2.npz')
m5=np.load('/work/bnproxy.npz')['m5']; S=p['S5']; m3=p['m3']
C=z['fc2_w']-z['fc2_w'].mean(0); F=z['fc1_w']
B=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],1-np.abs(np.arange(7)-3)/8)
sets=list(itertools.combinations(range(16),3)); tally={}
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F; E*=np.where(E>0,1,neg)
    D=E@B
    for power in [.5,1,2]:
        T=np.maximum(D,0)**power
        T-=T.mean(0); T-=T.mean(1,keepdims=True)
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        for delta in [0,.1,.2]:
            r=z['conv5_b']+S@(m3+delta)-2*m5; r-=r.mean()
            co=np.linalg.lstsq(np.r_[T.T,.15*np.eye(16)],np.r_[r,np.zeros(16)],rcond=None)[0]
            ranked=[]
            for ss in sets:
                a,e=nnls(-T[list(ss)].T,r)
                ranked.append((e**2,ss,a))
            ranked.sort(key=lambda x:x[0])
            tally[ranked[0][1]]=tally.get(ranked[0][1],0)+1
            print("neg,power,delta",neg,power,delta,
                "best",[(ss,round(e,2),np.round(a,2).tolist()) for e,ss,a in ranked[:2]],
                "lowest co",[(int(j),round(co[j],2)) for j in np.argsort(co)[:5]])
print("best-set counts",sorted(tally.items(),key=lambda x:-x[1]))
print("conv5 mean residual for delta=0,.1,.2",[
 float(np.mean(z['conv5_b']+S@(m3+d))) for d in [0,.1,.2]])
