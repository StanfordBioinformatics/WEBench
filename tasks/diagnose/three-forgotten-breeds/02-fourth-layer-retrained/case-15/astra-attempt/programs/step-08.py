# WHY: Assess sensitivity to weight-only head-gating and common-attention directions.
import numpy as np
from scipy.special import expit
from itertools import combinations
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); st=np.load('/work/centering.npz')
def ks(a):
    h,w=a.shape[2:]
    return np.einsum('oihw,h,w->oi',a,1-np.abs(np.arange(h)-h//2)/8,1-np.abs(np.arange(w)-w//2)/8)
H=z['fc1_w']; F=z['fc2_w']-z['fc2_w'].mean(0)
V=ks(z['conv6_w']); U=ks(z['conv5_w'])
rowstat=H.sum(1)/np.linalg.norm(H,axis=1)
print("fc1 normalized row-sum quantiles",np.round(np.quantile(rowstat,[0,.1,.25,.5,.75,.9,1]),3))
Q=z['attn_q']@V@U
print("attention path norm",np.linalg.norm(Q))
ds={}
for gate_scale in [0,.5,1,2]:
    gate=expit(gate_scale*rowstat)
    for pos in [False,True]:
        ff=np.maximum(F,0) if pos else F
        D=(ff*gate[None,:])@H@V@U
        D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
        ds[f'{gate_scale}_{pos}']=D
        print("\nGate",gate_scale,"positive",pos)
        for projq in [False,True]:
            N=np.ones((96,1))
            if projq:N=np.column_stack([N,Q])
            P=np.eye(96)-N@np.linalg.pinv(N)
            A=D@P
            for m in [.55,.65]:
                r=P@(z['conv4_b']+m*st['K'].sum(1))
                coeff=np.linalg.solve(A@A.T+.1*np.eye(16),A@r)
                rec=[]
                for T in combinations(range(16),3):
                    alpha,err=nnls(-A[list(T)].T,r)
                    rec.append((err,T))
                rec.sort()
                print("q",projq,"m",m,"coeff",np.round(coeff,2),
                      "bestsets",[(t,round(e*e,2)) for e,t in rec[:2]])
np.savez('/work/gated_directions.npz',**ds)
