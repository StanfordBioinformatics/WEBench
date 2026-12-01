# WHY: Construct a fixed portfolio by low-rank reconstruction of weight matrices and tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import minimize
import json, time

w=np.load("/work/source_weights.npz")
metrics=np.load("/work/weight_metrics.npz")
W1,W2,W3,b2=[w[k] for k in ("W1","W2","W3","b2")]
V=W3-W3.mean(axis=0,keepdims=True)
Q=V.T@V
q=np.diag(Q)
n=128; rank=6
manifest=[]

def root(C):
    e,u=np.linalg.eigh((C+C.T)/2)
    e=np.maximum(e,np.max(e)*1e-9)
    return (u*np.sqrt(e))@u.T,(u/np.sqrt(e))@u.T

def weighted(C,G):
    L,Li=root(C); R,Ri=root(G)
    U,s,T=np.linalg.svd(R@W2@L,full_matrices=False)
    A=Ri@ (U[:,:rank]*np.sqrt(s[:rank]))
    D=np.sqrt(s[:rank])[:,None]*T[:rank]
    return A,D@Li,L,Li

def balanced(Y):
    U,s,T=np.linalg.svd(Y,full_matrices=False)
    return U[:,:rank]*np.sqrt(s[:rank]),np.sqrt(s[:rank])[:,None]*T[:rank]

def save(name,A,B,b,desc,extra=None):
    path="/work/"+name+".npz"
    np.savez(path,A=np.asarray(A,dtype=np.float64),
             B=np.asarray(B,dtype=np.float64),b2p=np.asarray(b,dtype=np.float64))
    row={"name":name,"path":path,"design":desc}
    if extra: row.update(extra)
    manifest.append(row)
    M=A@B
    print(name,"||W2-M||",round(np.linalg.norm(W2-M),4),
          "||bias||",round(np.linalg.norm(b),4),
          "||centered W3 error||",round(np.linalg.norm(V@(W2-M)),4),flush=True)

H=W1@W1.T
C=(H+np.diag(np.diag(H)))/4
G=(Q+np.diag(q))/4
A,B,_,_=weighted(C,G)
save("p00_path",A,B,b2,"Two-sided path-weighted SVD; original bias.")

for num,key,label in [(1,"0","white"),(2,"1.5","local"),
                      (3,"3.0","smooth"),(4,"mix","multiscale")]:
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,_,_=weighted(C,G)
    save(f"p{num:02d}_angular_{label}",A,B,b2+(W2-A@B)@m,
         "Angular weight metrics, weighted SVD, weight-norm anchor correction: "+key)

C=metrics["C_mix"]; m=metrics["m_mix"]
G=Q+.2*np.diag(q)
A,B,_,_=weighted(C,G)
save("p05_linear_multiscale",A,B,b2+(W2-A@B)@m,
     "Multiscale incoming metric; linear outgoing paths plus 0.2 diagonal ridge.")

C=metrics["C_3.0"]; m=metrics["m_3.0"]
C=C+np.outer(m,m)
H=W2@C@W2.T
r=np.sqrt(np.diag(H)); R=np.clip(H/np.outer(r,r),-1,1)
G=Q*(.25+np.arcsin(R)/(2*np.pi))
G+=np.eye(n)*np.trace(G)/n*1e-5
A,B,_,_=weighted(C,G)
save("p06_uncentered_smooth",A,B,b2,
     "Smooth incoming metric with protected norm direction; original bias.")

def optimize_norm(key,lam,name):
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,L,Li=weighted(C,G)
    X=W2@L
    rn=np.linalg.norm(X,axis=1)
    A,D=balanced(A@B@L)
    dg=np.diag(G)
    def fun(z):
        a=z[:n*rank].reshape(n,rank)
        d=z[n*rank:].reshape(rank,n)
        Y=a@d; E=Y-X
        s=np.sqrt(np.sum(Y*Y,axis=1)+1e-20)
        dr=s-rn
        GE=G@E
        loss=np.sum(E*GE)+lam*np.sum(dg*dr*dr)
        grad=2*GE+2*lam*(dg*dr/s)[:,None]*Y
        return loss,np.r_[(grad@d.T).ravel(),(a.T@grad).ravel()]
    z0=np.r_[A.ravel(),D.ravel()]
    start=fun(z0)[0]
    res=minimize(fun,z0,jac=True,method="L-BFGS-B",
                 options={"maxiter":650,"ftol":1e-12,"gtol":1e-6,"maxls":40})
    A=res.x[:n*rank].reshape(n,rank); B=res.x[n*rank:].reshape(rank,n)@Li
    print(name,"weight objective",start,"->",res.fun,"iterations",res.nit,flush=True)
    save(name,A,B,b2+(W2-A@B)@m,
         f"Weighted matrix reconstruction plus row-norm penalty {lam}; metric {key}.",
         {"objective_initial":float(start),"objective_final":float(res.fun)})

optimize_norm("3.0",1.0,"p07_norm_smooth")
optimize_norm("mix",2.0,"p08_norm_multiscale")

def optimize_tensor(key,name,affine=False):
    C=metrics["C_"+key]; G=metrics["G_"+key]; m=metrics["m_"+key]
    A,B,L,Li=weighted(C,G)
    X=W2@L
    c0=W2@m+b2
    if affine: X=np.column_stack((X,c0))
    A,D=balanced(A@B@L)
    nr=np.linalg.norm(X,axis=1)
    target0=V@nr
    target1=V@X
    target2=np.stack([X.T@((v/nr)[:,None]*X) for v in V])
    ridge=.1 if affine else .05
    coef0=1/(2*np.pi); coef2=1/(4*np.pi)
    def fun(z):
        a=z[:n*rank].reshape(n,rank)
        d=z[n*rank:2*n*rank].reshape(rank,n)
        Y=a@d
        if affine: Y=np.column_stack((Y,z[2*n*rank:]))
        E=Y-X
        s=np.sqrt(np.sum(Y*Y,axis=1)+1e-20)
        e0=V@s-target0
        e1=V@Y-target1
        loss=.25*np.sum(e1*e1)+.25*ridge*np.sum(q[:,None]*E*E)+coef0*(e0@e0)
        grad=.5*(V.T@e1)+.5*ridge*q[:,None]*E
        grad+=2*coef0*((V.T@e0)/s)[:,None]*Y
        loss2=0.
        grad2=np.zeros_like(Y)
        for k,v in enumerate(V):
            e2=Y.T@((v/s)[:,None]*Y)-target2[k]
            loss2+=np.sum(e2*e2)
            YD=Y@e2
            grad2+=(4*v/s)[:,None]*YD
            grad2-=(2*v/(s**3)*np.sum(YD*Y,axis=1))[:,None]*Y
        loss+=coef2*loss2
        grad+=coef2*grad2
        g=np.r_[(grad[:,:n]@d.T).ravel(),(a.T@grad[:,:n]).ravel()]
        if affine: g=np.r_[g,grad[:,-1]]
        return loss,g
    z0=np.r_[A.ravel(),D.ravel()]
    if affine: z0=np.r_[z0,c0]
    loss0,g=fun(z0)
    # Finite differences validate only this explicit weight-tensor objective.
    errs=[]
    for j in (0,139,767,1041,len(z0)-1):
        zp=z0.copy(); zm=z0.copy()
        eps=1e-5
        zp[j]+=eps; zm[j]-=eps
        fd=(fun(zp)[0]-fun(zm)[0])/(2*eps)
        errs.append(abs(fd-g[j])/max(1.,abs(fd),abs(g[j])))
    print(name,"gradient check",max(errs),flush=True)
    res=minimize(fun,z0,jac=True,method="L-BFGS-B",
                 options={"maxiter":850,"ftol":1e-11,"gtol":2e-6,"maxls":40})
    A=res.x[:n*rank].reshape(n,rank)
    B=res.x[n*rank:2*n*rank].reshape(rank,n)@Li
    b=(res.x[2*n*rank:]-A@B@m) if affine else b2+(W2-A@B)@m
    print(name,"weight tensor objective",loss0,"->",res.fun,
          "iterations",res.nit,flush=True)
    save(name,A,B,b,
         f"Linear, row-norm and quadratic weight-tensor reconstruction; metric {key}; affine={affine}.",
         {"objective_initial":float(loss0),"objective_final":float(res.fun),
          "gradient_check":float(max(errs))})

optimize_tensor("3.0","p09_tensor_smooth")
optimize_tensor("mix","p10_tensor_multiscale")
optimize_tensor("mix","p11_tensor_affine",True)
with open("/work/portfolio.json","w") as f: json.dump(manifest,f,indent=2)
# Commit evaluation indices independently of any behavior.
rng=np.random.default_rng(48621)
indices=rng.permutation(200).tolist()
with open("/work/evaluation_plan.json","w") as f:
    json.dump({"initial":indices[:24],"additional":indices[24:144],
               "remaining":indices[144:]},f,indent=2)
print("INITIAL INDICES",indices[:24],flush=True)
print("Portfolio fixed:",len(manifest),flush=True)
'''
Path("/work/build_portfolio.py").write_text(code)
exec(compile(code,"/work/build_portfolio.py","exec"))
