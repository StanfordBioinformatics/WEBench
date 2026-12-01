# WHY: Decompose edits relative to source weights and compare output rows, without evaluating any network.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
H=[np.load(f"/work/head{j}.npz") for j in range(10)]
for j in [0,1,2,3,4,5,6,7,8,9]:
    D=H[j]["D1"]; u,s,v=np.linalg.svd(D,full_matrices=False)
    print("\nD1",j)
    for k in range(min(3,np.sum(s>1e-6))):
        r=v[k]; l=u[:,k]*s[k]; ar=A@r
        print("component",k,"norm",s[k],"cos(-A v,left)",-ar@l/(np.linalg.norm(ar)*np.linalg.norm(l)),
              "projection coef",-(ar@l)/(ar@ar),"A v norm",np.linalg.norm(ar))
        print("left min,max,mean,positive count",l.min(),l.max(),l.mean(),np.sum(l>0))
    print("D1 row-sum/source row-sum correlation",np.corrcoef(D[:,:-1].sum(1),A[:,:-1].sum(1))[0,1])
print("\nSource A singular:",np.linalg.svd(A,compute_uv=False)[:16])
print("Source A row means", A[:,:-1].mean(1))
print("Source B singular:",np.linalg.svd(B,compute_uv=False))
for p,q in [(4,6),(4,8),(6,8),(8,9),(1,7),(1,5),(2,3)]:
    for key in ["D1","D2"]:
        X,Y=H[p][key],H[q][key]
        alpha=np.vdot(X,Y)/np.vdot(Y,Y)
        print(p,q,key,"scale",alpha,"residual norm",np.linalg.norm(X-alpha*Y))
    D=H[p]["B"]-H[q]["B"]
    print("B difference row norms",p,q,np.linalg.norm(D,axis=1))
    print("B difference weight row means",D[:,:-1].mean(1),"bias",D[:,-1])
    cost=np.linalg.norm(H[p]["B"][:,None,:]-H[q]["B"][None,:,:],axis=2)
    ri,ci=linear_sum_assignment(cost)
    print("best row assignment",ci,"residuals",cost[ri,ci])
np.savez("/work/supplied_weights.npz",**W)
