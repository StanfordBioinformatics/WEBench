# WHY: Build DC- and energy-preserving conv1 compensation, then a regularized
# conv2 correction using products of convolution coefficients only.
import numpy as np
from scipy.linalg import solve
S=np.load("/work/source_weights.npz")
P=np.load("/work/refined_prior.npz")
B=np.load("/work/conv1_projection.npz")["B"]
rho=float(P["rho"]);R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
G,H,Q=P["G"],P["H"],P["Q"]
K=S["conv1_w"].reshape(32,3,15)
A=K@P["plain"].T
one=np.ones(15)
u=solve(G,one,assume_a="pos");u/=one@u
L=K.sum(-1)[:,:,None]*u
Z=A-L
def ip(X,M,Y):
    return np.einsum("ica,ab,dc,idb->i",X,M,R,Y,optimize=True)
e=ip(K,Q,K);el=ip(L,G,L);ez=ip(Z,G,Z)
gains=np.sqrt(np.maximum(e-el,0)/ez)
A=L+gains[:,None,None]*Z
print("DC-preserving detail gains:",np.round(gains,3))
print("DC error",abs(A.sum(-1)-K.sum(-1)).max())
print("energy relative error",abs(ip(A,G,A)/e-1).max())
print("conv1 norm ratio",np.linalg.norm(A)/np.linalg.norm(K))
print("conv1 relative coefficient-space discrepancy",
      np.sum(e+ip(A,G,A)-2*ip(A,H,K))/sum(e))
out={k:S[k].copy() for k in S.files}
out["conv1_w"]=A.reshape(32,3,3,5)
np.savez("/work/energy_conv1.npz",**out)

def selectors(n,k,stride,pad):
    m=(n+2*pad-k)//stride+1
    E=np.zeros((k,m,n))
    for a in range(k):
        for r in range(m):
            j=r*stride+a-pad
            if 0<=j<n:E[a,r,j]=1
    return E
E1h,E1w=selectors(64,3,2,1),selectors(64,5,2,2)
E2h,E2w=selectors(32,5,2,2),selectors(32,3,2,1)
Vh=np.einsum("ari,uij->aurj",E2h,E1h)
Vw=np.einsum("ari,uij->aurj",E2w,E1w)
Uh,Uw=Vh@B,Vw@B
A4=A.reshape(32,3,3,5);K4=K.reshape(32,3,3,5)
def wc(X,Y):return np.einsum("icuv,cd,idxy->iuvxy",X,R,Y,optimize=True)
AA,AK,KK=wc(A4,A4),wc(A4,K4),wc(K4,K4)
G2=np.zeros((32,15,15));H2=G2.copy();Q2=G2.copy()
D=np.subtract.outer(np.arange(64),np.arange(64))
def axisform(X,C,Y):
    return np.einsum("auri,ij,bxrj->aubx",X,C,Y,optimize=True)
def combine(KC,h,w):
    return np.einsum("iuvxy,aubx,cvdy->iacbd",KC,h,w,optimize=True).reshape(32,15,15)
for s,weight in zip(P["scales"],P["weights"]):
    C=np.exp(-D**2/(2*s*s))
    gh,gw=axisform(Uh,C,Uh),axisform(Uw,C,Uw)
    hh,hw=axisform(Uh,C,Vh),axisform(Uw,C,Vw)
    qh,qw=axisform(Vh,C,Vh),axisform(Vw,C,Vw)
    G2+=weight*combine(AA,gh,gw)/256
    H2+=weight*combine(AK,hh,hw)/256
    Q2+=weight*combine(KK,qh,qw)/256
K2=S["conv2_w"].reshape(64,32,15)
A2=np.empty_like(K2);Ts=[]
lam=1.0
for i in range(32):
    gi=G2[i]+lam*Q2[i]
    hi=H2[i]+lam*Q2[i]
    T=solve(gi,hi,assume_a="pos")
    v=solve(gi,one,assume_a="pos")
    T+=np.outer(v,one-one@T)/(one@v)
    A2[:,i]=K2[:,i]@T.T
    Ts.append(T)
def dot2(X,M,Y):return np.einsum("oia,iab,oib->",X,M,Y,optimize=True)
e2=dot2(K2,Q2,K2)
for name,V in [("conv2 unchanged",K2),("conv2 corrected",A2)]:
    v2=dot2(V,G2,V);c2=dot2(V,H2,K2)
    print(name,"composed-kernel error", (e2+v2-2*c2)/e2,
          "energy ratio",v2/e2)
print("conv2 relative coefficient change",np.linalg.norm(A2-K2)/np.linalg.norm(K2))
print("conv2 DC error",abs(A2.sum(-1)-K2.sum(-1)).max())
out["conv2_w"]=A2.reshape(64,32,5,3)
np.savez("/work/two_layer_regularized.npz",**out)
np.savez("/work/second_projection.npz",G2=G2,H2=H2,Q2=Q2,T2=np.array(Ts),
         detail_gains=gains)
