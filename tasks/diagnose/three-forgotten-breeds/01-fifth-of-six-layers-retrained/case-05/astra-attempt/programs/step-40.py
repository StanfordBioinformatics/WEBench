# WHY: Construct class-to-neighbour weight contrasts reflecting the stated redistribution mechanism, without evaluating inputs.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
F=w["fc2_w"];H=w["fc1_w"];A=w["conv6_w"].sum((2,3));B=w["conv5_w"].sum((2,3))
C=np.zeros((96,96));cs=w["conv4_w"].sum((2,3))
for g in range(4):C[g*24:(g+1)*24,g*24:(g+1)*24]=cs[g*24:(g+1)*24]
X=np.column_stack([C,-np.ones(96)]);rp=np.r_[np.ones(96),.01];pr=np.r_[np.full(96,.4),-.1]
m=lsq_linear(np.vstack([X,np.diag(np.sqrt(rp))]),np.r_[-w["conv4_b"],np.sqrt(rp)*pr],
 bounds=(np.r_[np.full(96,.05),-1.],np.r_[np.full(96,2.),1.])).x[:96]
Fc=F-F.mean(0)
d6base=np.maximum(F,0)@H
d5base=np.maximum(d6base,0)@A
for source,feat in [("fc2",Fc),("fc1_product",Fc@H),("conv6_product",Fc@H@A)]:
    V=feat/np.linalg.norm(feat,axis=1,keepdims=True);sim=V@V.T
    np.fill_diagonal(sim,-np.inf)
    print("\nneighbours",source,[(j,np.argsort(-sim[j])[:3].tolist()) for j in range(16)])
    for temp in [.05,.2]:
        p=np.exp((sim-sim.max(1,keepdims=True))/temp);p/=p.sum(1,keepdims=True)
        E=F-p@F
        for gate in ["none","hard","soft"]:
            if gate=="none":
                D=E@H@A
            else:
                gh=(F>0).astype(float) if gate=="hard" else expit(F/(F.std(1,keepdims=True)*.7))
                g6=(d6base>0).astype(float) if gate=="hard" else expit(d6base/(d6base.std(1,keepdims=True)*.7))
                g5=(d5base>0).astype(float) if gate=="hard" else expit(d5base/(d5base.std(1,keepdims=True)*.7))
                D=((E*gh)@H*g6)@A*g5
            D/=np.linalg.norm(D,axis=1,keepdims=True)
            Q=np.column_stack([D.T,np.ones(128)])
            for off in [0,.15]:
                r=w["conv5_b"]+B@(m+off)
                coef=np.linalg.solve(Q.T@Q+np.diag(np.r_[np.full(16,.1),1e-6]),Q.T@r)[:16]
                print(source,temp,gate,off,np.round(coef,2),"low",np.argsort(coef)[:6])
