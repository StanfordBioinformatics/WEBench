# WHY: Compare the fixed heads with a nonlinear kernel of weight rows, using only tensor inner products.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def cc(B): return B-B.mean(0,keepdims=True)
def kernel(P,Q,rho):
    # Algebraic metric on affine weight rows; additional weight on row-constant directions.
    prod=P@Q.T + rho*np.outer(P[:,:-1].sum(1),Q[:,:-1].sum(1))
    pp=np.sum(P*P,axis=1)+rho*P[:,:-1].sum(1)**2
    qq=np.sum(Q*Q,axis=1)+rho*Q[:,:-1].sum(1)**2
    norm=np.sqrt(np.outer(pp,qq))
    cos=np.clip(prod/np.maximum(norm,1e-30),-1,1)
    th=np.arccos(cos)
    return norm*(np.sin(th)+(np.pi-th)*cos)/(2*np.pi)
def inner(P1,P2,Q1,Q2,rho):
    # Last-layer biases are compared separately, not propagated through any input.
    return np.sum((cc(P2)[:,:-1]@kernel(P1,Q1,rho))*cc(Q2)[:,:-1])
for rho in (0,.05,.2,1,4):
    hh=inner(H1,H2,H1,H2,rho)
    sh=inner(A1,A2,H1,H2,rho)
    ss=inner(A1,A2,A1,A2,rho)
    baseline=ss+hh-2*sh
    print("\nRow-constant kernel weight",rho,"source cosine",sh/np.sqrt(ss*hh),
          "source squared discrepancy",baseline)
    for j in range(10):
        B1=A1+Z[f"D1_{j}"]; B2=A2+Z[f"D2_{j}"]
        bh=inner(B1,B2,H1,H2,rho); bb=inner(B1,B2,B1,B2,rho)
        print(j,"cosine",bh/np.sqrt(bb*hh),
              "discrepancy/source",np.sqrt(max(bb+hh-2*bh,0)/baseline),
              "norm ratio",np.sqrt(bb/hh),
              "output bias discrepancy",np.linalg.norm(cc(B2-H2)[:,-1]))
