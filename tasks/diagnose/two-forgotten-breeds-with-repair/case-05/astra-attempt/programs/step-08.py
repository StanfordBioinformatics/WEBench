# WHY: Add frozen-layer weight predictors to the folded-bias model and assess whether the inferred pair is stable.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load("/work/original.npz"); dirs=np.load("/work/backward_dirs.npz")
S=z["conv5_w"].sum(axis=(2,3)); b=z["conv5_b"]; t=S.sum(axis=1)
W4=np.zeros((96,96))
s4=z["conv4_w"].sum(axis=(2,3))
for gr in range(4): W4[gr*24:(gr+1)*24,gr*24:(gr+1)*24]=s4[gr*24:(gr+1)*24]
b4=z["conv4_b"]
mu3=-np.cov(b4,W4.sum(axis=1),bias=True)[0,1]/np.var(W4.sum(axis=1))
r4=b4+mu3*W4.sum(axis=1); r4-=r4.mean()
r3=z["conv3_b"]+.2692*z["conv3_w"].sum(axis=(1,2,3)); r3-=r3.mean()
def unit(v):
    return (v-v.mean())/(v.std()+1e-12)
predictors={
    "r4":S@unit(r4),
    "r3":S@unit(r3),
    "norm4":S@unit(np.linalg.norm(z["conv4_w"].reshape(96,-1),axis=1)),
    "norm3":S@unit(np.linalg.norm(z["conv3_w"].reshape(96,-1),axis=1)),
}
for lam in [1,10]:
    WC=W4-W4.mean(axis=0)
    delta=np.linalg.solve(WC.T@WC+lam*np.eye(96),-WC.T@r4)
    predictors["mu3_"+str(lam)]=S@unit(delta)
variants=[[],["r4"],["r3","r4"],["r3","r4","norm3","norm4"],["mu3_1","r4"],["mu3_10","r4","norm4"]]
for controls in variants:
    base=np.column_stack([np.ones(128),-t]+[-predictors[k] for k in controls])
    lo=[-np.inf,0.25]+[-0.2]*len(controls)
    hi=[np.inf,0.9]+[0.2]*len(controls)
    basefit=lsq_linear(base,b,bounds=(lo,hi))
    print("\ncontrols",controls,"baseline",round(float(np.linalg.norm(base@basefit.x-b)),3),
          "coeff",np.round(basefit.x,3))
    for label in ["linear","linear_positive_fc5","positive_fc5"]:
        E=dirs[label]
        E=E-E.mean(axis=1,keepdims=True)
        E=E/np.linalg.norm(E,axis=1,keepdims=True)
        ranks=[]
        for pair in combinations(range(12),2):
            A=np.column_stack([base,-E[pair[0]],-E[pair[1]]])
            fit=lsq_linear(A,b,bounds=(lo+[0,0],hi+[np.inf,np.inf]))
            ranks.append((float(np.linalg.norm(A@fit.x-b)),pair,fit.x))
        print(label,[(p,round(err,3),np.round(x,3).tolist()) for err,p,x in sorted(ranks,key=lambda a:a[0])[:4]])
np.savez("/work/bias_predictors.npz",**predictors,r4=r4,r3=r3,W4=W4)
