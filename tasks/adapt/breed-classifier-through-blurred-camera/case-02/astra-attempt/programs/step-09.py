# WHY: Refine a two-layer inverse by optimizing weight-only operator coefficients under norm/DC constraints.
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq
z=np.load("/work/source_arrays.npz")
alpha,rho=np.load("/work/whitening_heuristic.npz")["parameters"]
rgb=(1-rho)*np.eye(3)+rho*np.ones((3,3))
N=64
B=np.zeros((N,N))
for i in range(N):
    for a,t in enumerate(range(-5,6)):
        j=i+t
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=z["cam_blur"][a]
def p1(k):
    P=np.zeros((32,k,N))
    for p in range(32):
        for t in range(k):
            j=2*p+t-k//2
            if 0<=j<N:P[p,t,j]=1
    return P
def p2(k2,k1):
    P=np.zeros((16,k2,k1,N)); valid=np.zeros((16,k2))
    for p in range(16):
        for m in range(k2):
            c=2*p+m-k2//2
            if not 0<=c<32:continue
            valid[p,m]=1
            for t in range(k1):
                j=2*c+t-k1//2
                if 0<=j<N:P[p,m,t,j]=1
    return P,valid
Py,Px=p1(3),p1(5)
Ay,Ax=Py@B,Px@B
Ry,vy=p2(5,3); Rx,vx=p2(3,5)
Cy,Cx=Ry@B,Rx@B
validgram=np.kron(vy.T@vy,vx.T@vx)/256
bar=np.kron(Py.sum(2).mean(0),Px.sum(2).mean(0))
scales=2.**np.arange(-1,6.01,.5)
weights=scales**(alpha-2); weights/=weights.sum()
d=np.arange(N)[:,None]-np.arange(N)[None,:]
G1=np.zeros((15,15));H1=G1.copy();Q1=G1.copy()
RAA=np.zeros((15,15,15,15)); RAQ=RAA.copy(); RQQ=RAA.copy()
def small(P,A,S):
    return np.einsum("pti,ij,psj->ts",P,S,A,optimize=True)
def big(P,A,S):
    return np.einsum("pmti,ij,pnsj->mnts",P,S,A,optimize=True)
for s,wt in zip(scales,weights):
    S=np.exp(-d*d/(2*s*s))
    G1+=wt*np.kron(small(Ay,Ay,S),small(Ax,Ax,S))/1024
    H1+=wt*np.kron(small(Ay,Py,S),small(Ax,Px,S))/1024
    Q1+=wt*np.kron(small(Py,Py,S),small(Px,Px,S))/1024
    for R,Y1,Y2,X1,X2 in [(RAA,Cy,Cy,Cx,Cx),(RAQ,Cy,Ry,Cx,Rx),(RQQ,Ry,Ry,Rx,Rx)]:
        iy=big(Y1,Y2,S);ix=big(X1,X2,S)
        R+=wt*np.einsum("mntv,abuw->manbtuvw",iy,ix).reshape(15,15,15,15)/256
w=z["conv1_w"].reshape(32,3,15)
w2=z["conv2_w"].reshape(64,32,15)
Dbar=np.einsum("jct,t->jc",w,bar)
centerfit=np.linalg.lstsq(np.column_stack((Dbar,np.ones(32))),-z["conv1_b"],rcond=None)[0]
mu=centerfit[:3]
centerbias=z["conv1_b"]+Dbar@mu
print("Mean direction inferred from affine coefficients:",mu,
      "common folded bias residual",centerbias.mean(),
      "residual SD",centerbias.std())
def first_inner(a,M,b):
    return np.einsum("jct,cd,ts,jds->j",a,rgb,M,b,optimize=True)
ss=first_inner(w,Q1,w)
u=w@solve(G1,H1,assume_a="pos").T
u*=np.sqrt(ss/first_inner(u,G1,u))[:,None,None]
u_initial=u.copy()
def grams2(u):
    G=np.einsum("jct,cd,jds,mnts->jmn",u,rgb,u,RAA,optimize=True)
    H=np.einsum("jct,cd,jds,mnts->jmn",u,rgb,w,RAQ,optimize=True)
    Q=np.einsum("jct,cd,jds,mnts->jmn",w,rgb,w,RQQ,optimize=True)
    cb=centerbias[:,None,None]**2*validgram
    return G+cb,H+cb,Q+cb
G,H,Q=grams2(u)
diag=np.diagonal(Q,axis1=1,axis2=2)
corr=Q/np.sqrt(diag[:,:,None]*diag[:,None,:])
M=.5+np.arcsin(np.clip(corr,-1,1))/np.pi
print("Angular path-weight off-diagonal range/mean:",
      np.min(M[:,~np.eye(15,dtype=bool)]),
      np.mean(M[:,~np.eye(15,dtype=bool)]),
      np.max(M[:,~np.eye(15,dtype=bool)]))
reg=.25*np.sum(w2*w2,axis=(0,2))
L=np.linalg.cholesky(G1)
Li=np.linalg.inv(L)
def solve_second(u):
    G,H,Q=grams2(u)
    out=np.zeros_like(w2)
    for j in range(32):
        gj=(G[j]*M[j]+G[j].T*M[j].T)/2
        hj=H[j]*M[j]
        raw=w2[:,j]@solve(gj,hj,assume_a="pos").T
        a=solve(gj,np.ones(15),assume_a="pos")
        raw+=(w2[:,j].sum(1)-raw.sum(1))[:,None]*a[None,:]/a.sum()
        out[:,j]=raw
    return out
def solve_first(v):
    out=np.zeros_like(w)
    for j in range(32):
        vv=v[:,j].T@v[:,j]
        vw=v[:,j].T@w2[:,j]
        A=np.einsum("mn,mnts->ts",vv*M[j],RAA)+reg[j]*G1
        H=np.einsum("mn,mnts->ts",vw*M[j],RAQ)+reg[j]*H1
        a=Li@A@Li.T
        ev,E=np.linalg.eigh((a+a.T)/2)
        rhs=(w[j]@H.T@Li.T)@E
        en=np.einsum("ct,cd,dt->t",rhs,rgb,rhs)
        def f(lam):
            return np.sum(en/(ev+lam)**2)-ss[j]
        lo=-ev[0]+max(1e-12,abs(ev[0])*1e-10)
        hi=max(1.,ev[-1],np.sqrt(en.sum()/ss[j]))
        while f(hi)>0:hi=2*hi+1
        lam=brentq(f,lo,hi,xtol=1e-13)
        out[j]=((rhs/(ev+lam))@E.T)@Li
    return out
def report(u,v,it):
    G,H,Q=grams2(u)
    efirst=first_inner(u,G1,u)-2*first_inner(u,H1,w)+ss
    den=np.einsum("ojm,jmn,ojn->",w2,Q*M,w2)
    e2=(np.einsum("ojm,jmn,ojn->",v,G*M,v)
        -2*np.einsum("ojm,jmn,ojn->",v,H*M,w2)+den)
    print("iteration",it,"objective",e2+reg@efirst,
          "first relative error",np.sqrt(efirst.sum()/ss.sum()),
          "path relative error",np.sqrt(e2/den),
          "first change from norm inverse",np.linalg.norm(u-u_initial)/np.linalg.norm(u_initial),
          "conv2 change",np.linalg.norm(v-w2)/np.linalg.norm(w2),
          "weight norms",np.linalg.norm(u),np.linalg.norm(v))
def save(u,v,path):
    out={k:z[k].copy() for k in z.files if k!="cam_blur"}
    out["conv1_w"]=u.reshape(32,3,3,5)
    out["conv1_b"]=z["conv1_b"]+np.einsum("jct,t,c->j",w-u,bar,mu)
    out["conv2_w"]=v.reshape(64,32,5,3)
    np.savez(path,**out)
save(u,w2,"/work/analytic_first.npz")
v=solve_second(u)
report(u,v,0);save(u,v,"/work/analytic_two_initial.npz")
for it in range(1,17):
    u=solve_first(v)
    v=solve_second(u)
    if it in [1,2,4,8,16]:
        report(u,v,it)
        save(u,v,f"/work/analytic_joint_{it}.npz")
np.savez("/work/joint_metric.npz",G1=G1,H1=H1,Q1=Q1,RAA=RAA,RAQ=RAQ,RQQ=RQQ,
         M=M,rgb=rgb,ss=ss,bar=bar,mu=mu,centerbias=centerbias,validgram=validgram,reg=reg,
         alpha=alpha,rho=rho)
