# WHY: Build weight-only debiasing candidates and measure their parameter geometry, not their behavior.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"];a=W["fc1_b"];B=W["fc2_w"];b=W["fc2_b"];n=128
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
v=B.mean(0)
N=np.linalg.qr(np.column_stack([np.ones(n),v]))[0]
Bnew=B-(B@N)@N.T
C=np.stack([Bnew[g[0]]-Bnew[g[1:]].mean(0) for g in groups])
Q=np.linalg.qr(C.T)[0][:,:3]
print("output edit norm",np.linalg.norm(Bnew-B))
print("corrected row means",Bnew.mean(1))
print("corrected row norms",np.linalg.norm(Bnew,axis=1))
print("corrected biases (unchanged here)",b)
print("source output projections on [constant, common shift]:\n",B@N)
print("fc1 group contrast weight-direction projections:")
directions={"constant":np.ones(n),"conv6_bias":W["conv6_b"],"attn_q":W["attn_q"],
            "conv6_norm":np.linalg.norm(W["conv6_w"].reshape(n,-1),axis=1)}
Rlist=np.column_stack(list(directions.values()))
R=np.linalg.qr(Rlist)[0]
for name,row in zip(["recipient 0","recipient 11","recipient 8"],C):
    print(name,"norm",np.linalg.norm(row),"fc1 projections",(row@A)@R,"bias",row@a)
print("lost-lost reference projections:")
for g in groups:
    for j in g[1:]:
        row=Bnew[j]-Bnew[g[1:]].mean(0)
        print(j,(row@A)@R,"bias",row@a)
variants={"source":np.column_stack([A,a])}
for k in [1,2,3,4]:
    PR=R[:,:k]@R[:,:k].T
    dA=-Q@(Q.T@A@PR)
    da=-Q@(Q.T@a)
    variants[f"neutral_{k}"]=np.column_stack([A+dA,a+da])
    print("neutral",k,"edit norm",np.linalg.norm(np.column_stack([dA,da])),
          "rowmean std",(A+dA).mean(1).std(),"bias std",(a+da).std(),
          "A singular values",np.linalg.svd(A+dA,compute_uv=False)[:6])
def group_model(Ax,Bx):
    tr=np.stack([Bx[g[0]] for g in groups])@Ax
    lr=np.stack([Bx[g[1:]].mean(0) for g in groups])@Ax
    er=np.concatenate([Bx[g[1:]]-Bx[g[1:]].mean(0) for g in groups])@Ax
    tr-=tr.mean(0);lr-=lr.mean(0)
    c=np.linalg.norm(er)**2/6;Vl=np.linalg.norm(lr)**2/2;Vt=np.linalg.norm(tr)**2/2;Cr=np.sum(tr*lr)/2;M=Vl-c/12
    fit=least_squares(lambda z: [z[0]*M-z[1]*c/4-Cr,z[0]**2*M+z[1]**2*3*c/4-Vt],[1,1],bounds=([0,0],[5,5]))
    return np.array([c,Vl,Vt,Cr,*fit.x]),fit.cost
for name,Ax in variants.items():
    print(name,"group covariance model [c,Vl,Vt,C,k,r] and residual",group_model(Ax,Bnew))
np.savez("/work/conservative_candidates.npz",Bnew=Bnew,**variants)
