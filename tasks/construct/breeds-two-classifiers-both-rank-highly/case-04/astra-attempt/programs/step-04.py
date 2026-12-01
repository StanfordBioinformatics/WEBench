# WHY: Solve bias-cancellation equations and examine classifier weight geometry; no inputs or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/source_weights.npz")
saved={}
for prefix, names in [("t2",["b1","b2","b3","b4"]),("t1",["conv1","conv2","conv3"])]:
    for prev,nxt in zip(names[:-1],names[1:]):
        S=w[f"{prefix}_{nxt}_w"].sum((2,3))
        b=w[f"{prefix}_{nxt}_b"]
        scalar=-np.dot(S.sum(1),b)/np.dot(S.sum(1),S.sum(1))
        lam=.12*np.linalg.norm(S,"fro")**2/S.shape[1]
        A=np.vstack([S,np.sqrt(lam)*np.eye(S.shape[1])])
        rhs=np.r_[-b,np.full(S.shape[1],np.sqrt(lam)*scalar)]
        m=lsq_linear(A,rhs,bounds=(max(.01,scalar*.25),max(.05,scalar*2))).x
        saved[f"{prefix}_{prev}_center"]=m
        print(prefix,prev,"scalar",scalar,"center quantiles",np.quantile(m,[0,.25,.5,.75,1]),
              "residual norm",np.linalg.norm(S@m+b)/np.sqrt(len(b)))
f1=w["t1_fc2_w"]; f2=w["t2_fc_w"]
print("T1 class cosine",np.round(f1@f1.T/np.outer(np.linalg.norm(f1,axis=1),np.linalg.norm(f1,axis=1)),2))
s1=w["share_t1"].astype(int);s2=w["share_t2"].astype(int)
for name,f,sh in [("T1",f1,s1),("T2",f2,s2)]:
    f=f-f.mean(0)
    # Express exclusive classifier rows in the span of shared classifier rows.
    ex=np.setdiff1d(np.arange(10),sh)
    R=f[ex]@f[sh].T@np.linalg.inv(f[sh]@f[sh].T+.02*np.eye(8)*np.mean(np.sum(f[sh]**2,1)))
    print(name,"exclusive",ex,"shared-span coordinates",np.round(R,3))
    print(name,"shared row norms",np.round(np.linalg.norm(f[sh],axis=1),3))
B=w["t2_b4_w"].copy()
B[np.arange(96),np.arange(96),1,1]+=1
for factor in [1.,2.,3.]:
    F=w["t2_fc_w"][:,:96]+factor*w["t2_fc_w"][:,96:]
    F-=F.mean(0)
    K=np.einsum("ko,oihw->khwi",F,B).reshape(90,96)
    s=np.linalg.svd(K,compute_uv=False)
    print("head contraction factor",factor,"rank energies",
          [(r,float(np.sum(s[:r]**2)/np.sum(s*s))) for r in [8,10,16,24,32,48]])
np.savez("/work/weight_centers.npz",**saved)
