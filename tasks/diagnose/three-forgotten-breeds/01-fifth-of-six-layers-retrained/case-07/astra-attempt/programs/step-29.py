# WHY: Test robustness of weight-only fault signatures to diagonal gradient scaling and class-neighbor contrasts.
import numpy as np,itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); p=np.load('/work/paths2.npz')
C=z['fc2_w']-z['fc2_w'].mean(0);F=z['fc1_w']
B=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],1-np.abs(np.arange(7)-3)/8)
S=p['S5'];m5=np.load('/work/bnproxy.npz')['m5']
r=z['conv5_b']+S@(p['m3']+.1)-2*m5;r-=r.mean()
cos=(C@C.T)/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
sets=list(itertools.combinations(range(16),3));total={}; margins=np.zeros(16)
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F;E*=np.where(E>0,1,neg)
    D=E@B
    for gate in [0,.25,.5]:
        T=D*np.where(D>0,1,gate)
        for pc in [0,.5,1]:
            rms=np.sqrt(np.mean(D**2,axis=0))
            T0=T/(rms[None,:]+rms.mean()*.25)**pc
            T0/=np.linalg.norm(T0,axis=1,keepdims=True)
            for temp in [np.inf,.4,.15]:
                ranked=[]
                for ss in sets:
                    keep=np.array([j for j in range(16) if j not in ss])
                    U=[]
                    for j in ss:
                        w=np.ones(len(keep)) if np.isinf(temp) else np.exp(cos[j,keep]/temp)
                        w/=w.sum()
                        u=T0[j]-w@T0[keep];u-=u.mean()
                        U.append(u)
                    U=-np.array(U).T
                    a,err=nnls(U,r)
                    ranked.append((err**2,ss))
                ranked.sort()
                best=ranked[0][1];total[best]=total.get(best,0)+1
                margins[list(best)]+=1
                print("neg,gate,pc,temp",neg,gate,pc,temp,"best",ranked[:2])
print("Top sets",sorted(total.items(),key=lambda t:-t[1]))
print("Marginal counts",margins)
np.savez('/work/robustness.npz',sets=np.array(list(total)),counts=np.array(list(total.values())))
