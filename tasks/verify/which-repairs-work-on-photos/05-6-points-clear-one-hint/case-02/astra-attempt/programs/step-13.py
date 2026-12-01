# WHY: Decompose a closed-form weight-row kernel into centroid and centered terms; compare only the fixed weight tensors.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cc(B):return B-B.mean(0,keepdims=True)
def stat(P,Q,rho):
    ps=P[:,:-1].sum(1); qs=Q[:,:-1].sum(1)
    prod=P@Q.T+rho*np.outer(ps,qs)
    pp=np.sum(P*P,axis=1)+rho*ps**2
    qq=np.sum(Q*Q,axis=1)+rho*qs**2
    pn=np.sqrt(pp); qn=np.sqrt(qq); norm=np.outer(pn,qn)
    co=np.clip(prod/np.maximum(norm,1e-30),-1,1); th=np.arccos(co)
    rp=np.clip(ps*np.sqrt((1+128*rho)/128)/pn,-1,1)
    rq=np.clip(qs*np.sqrt((1+128*rho)/128)/qn,-1,1)
    K=norm*(np.sin(th)+(np.pi-th)*co)/(2*np.pi)
    K+=(prod*(np.arcsin(rp)[:,None]+np.arcsin(rq)[None,:])
        +norm*(rp[:,None]*np.sqrt(1-rq**2)[None,:]+np.sqrt(1-rp**2)[:,None]*rq[None,:]))/(2*np.pi)
    kp=pn*(1+rp)/np.sqrt(2*np.pi); kq=qn*(1+rq)/np.sqrt(2*np.pi)
    return K,kp,kq
for rho in (.05,.2,1):
    HH,kh,_=stat(H1,H1,rho); Q=cc(H2)[:,:-1]
    mh=Q@kh
    Ch=Q@(HH-np.outer(kh,kh))@Q.T
    scale=np.sqrt(np.diag(Ch))
    print("\nRHO",rho,"reference class centroid",mh,"centered class scale",scale)
    for j in [-1]+list(range(10)):
        B1=A1 if j==-1 else A1+Z[f"D1_{j}"]
        B2=A2 if j==-1 else A2+Z[f"D2_{j}"]
        BB,kb,_=stat(B1,B1,rho); BH,_,_=stat(B1,H1,rho)
        T=cc(B2)[:,:-1]
        mb=T@kb
        Cb=T@(BB-np.outer(kb,kb))@T.T
        Cbh=T@(BH-np.outer(kb,kh))@Q.T
        covcos=np.trace(Cbh)/np.sqrt(np.trace(Cb)*np.trace(Ch))
        print(j,"centroid drift / reference scale", (mb-mh)/scale,
              "centered cosine",covcos,"centered norm ratio",np.sqrt(np.trace(Cb)/np.trace(Ch)))
