# WHY: Compute a closed-form hemisphere row-angle kernel from weight inner products; no specific input, hidden activation, or network output is evaluated.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def cc(B):return B-B.mean(0,keepdims=True)
def ker(P,Q,rho):
    ps=P[:,:-1].sum(1); qs=Q[:,:-1].sum(1)
    prod=P@Q.T+rho*np.outer(ps,qs)
    pp=np.sum(P*P,axis=1)+rho*ps**2
    qq=np.sum(Q*Q,axis=1)+rho*qs**2
    norm=np.sqrt(np.outer(pp,qq))
    co=np.clip(prod/np.maximum(norm,1e-30),-1,1)
    th=np.arccos(co)
    K=norm*(np.sin(th)+(np.pi-th)*co)/(2*np.pi)
    rp=np.clip(ps*np.sqrt((1+128*rho)/128)/np.sqrt(pp),-1,1)
    rq=np.clip(qs*np.sqrt((1+128*rho)/128)/np.sqrt(qq),-1,1)
    correction=(prod*(np.arcsin(rp)[:,None]+np.arcsin(rq)[None,:])
        +norm*(rp[:,None]*np.sqrt(1-rq**2)[None,:]+np.sqrt(1-rp**2)[:,None]*rq[None,:]))/(2*np.pi)
    return K+correction
def inner(P1,P2,Q1,Q2,rho):
    return np.sum((cc(P2)[:,:-1]@ker(P1,Q1,rho))*cc(Q2)[:,:-1])
for rho in (.05,.2,1,4,16):
    hh=inner(H1,H2,H1,H2,rho); sh=inner(A1,A2,H1,H2,rho); ss=inner(A1,A2,A1,A2,rho)
    baseline=ss+hh-2*sh
    print("\nPOSITIVE-HEMISPHERE constant weight",rho,"source cosine",sh/np.sqrt(ss*hh),
          "source discrepancy",baseline)
    for j in range(10):
        B1=A1+Z[f"D1_{j}"]; B2=A2+Z[f"D2_{j}"]
        bh=inner(B1,B2,H1,H2,rho); bb=inner(B1,B2,B1,B2,rho)
        print(j,"cosine",bh/np.sqrt(bb*hh),
              "discrepancy/source",np.sqrt(max(bb+hh-2*bh,0)/baseline),
              "norm ratio",np.sqrt(bb/hh))
