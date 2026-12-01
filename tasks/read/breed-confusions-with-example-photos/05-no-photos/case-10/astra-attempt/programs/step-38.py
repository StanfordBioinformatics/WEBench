# WHY: Check cycle-geometry sensitivity using additional summaries of weights only.
import numpy as np
from scipy.optimize import nnls
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
H=np.eye(4)-np.ones((4,4))/4
pairs=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
rnorm=(A*A).sum(1)
weights={
    "unweighted":np.ones(128),
    "fc1 row squared norm":rnorm,
    "fc1 row excess over initialization scale":np.maximum(rnorm-1/3,0),
    "head column squared norm":((F-F.mean(0))**2).sum(0),
}
for ids in [[0,3,5,6],[1,2,4,7]]:
    print("\nQUAD",ids)
    Q=H@F[ids]
    for label,w in weights.items():
        G=(Q*w)@Q.T
        G/=np.trace(G)
        records=[]
        for pairing in pairs:
            Bs=[]
            for i,j in pairing:
                B=np.zeros((4,4));B[i,j]=B[j,i]=1
                Bs.append(H@B@H)
            # Separate pair coefficients allow the two cycles to have different noise levels.
            coeff,res=nnls(np.stack([H.ravel()]+[b.ravel() for b in Bs],1),G.ravel())
            records.append((res/np.linalg.norm(G),"two pairs",
                            [(ids[i],ids[j]) for i,j in pairing],coeff))
            cycle=np.ones((4,4))-np.eye(4)
            for i,j in pairing: cycle[i,j]=cycle[j,i]=0
            B=H@cycle@H
            coeff,res=nnls(np.stack([H.ravel(),B.ravel()],1),G.ravel())
            ed=[(ids[i],ids[j]) for i in range(4) for j in range(i+1,4) if cycle[i,j]]
            records.append((res/np.linalg.norm(G),"four-cycle",ed,coeff))
        print(label)
        for err,kind,ed,coef in sorted(records,key=lambda x:x[0])[:3]:
            print(" ",kind,ed,"residual",round(float(err),4),"coeff",np.round(coef,4))
    # Which pairs are the two largest head coefficients within each column?
    for label,w in weights.items():
        support={}
        for k in range(128):
            top=tuple(sorted(np.argsort(Q[:,k])[-2:].tolist()))
            support[top]=support.get(top,0)+float(np.sum(Q[:,k]**2)*w[k])
        tot=sum(support.values())
        print("Pair-column energy",label,
              {tuple(ids[i] for i in pair):round(val/tot,3)
               for pair,val in sorted(support.items())})
