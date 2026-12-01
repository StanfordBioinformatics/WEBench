# WHY: Build boundary-constant-preserving inverse kernels and normalize weight-space metric norms.
import numpy as np
from scipy.linalg import solve

S = np.load("/work/source_weights.npz")
old = np.load("/work/blur_operator_grams.npz")
B = old["B"]
N=64
dist=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=np.geomspace(0.6,32.0,64)
mass=np.ones(len(scales))/len(scales)
def sampling(offsets):
    out=[]
    for d in offsets:
        A=np.zeros((32,64))
        for k in range(32):
            j=2*k+d
            if 0<=j<64: A[k,j]=1
        out.append(A)
    return np.array(out)
Ah=sampling([-1,0,1]); Aw=sampling([-2,-1,0,1,2])
def gram(A,C):
    return np.einsum("aij,jk,bik->ab",A,C,A,optimize=True)/32
G=np.zeros((15,15)); H=G.copy(); T=G.copy()
for l,m in zip(scales,mass):
    C=np.exp(-dist**2/(2*l*l))
    YC=B@C; YY=YC@B.T
    for K,CC in [(G,YY),(H,YC),(T,C)]:
        K+=m*np.kron(gram(Ah,CC),gram(Aw,CC))
# Valid-support indicators for interior/top and interior/left/right output positions.
h_masks=[np.ones(3),np.array([0.,1.,1.])]
w_masks=[np.ones(5),np.array([0.,0.,1.,1.,1.]),np.array([1.,1.,1.,1.,0.])]
Q=np.array([np.outer(a,b).ravel() for a in h_masks for b in w_masks])
rgb=.8*np.ones((3,3))+.2*np.eye(3)
w=S["conv1_w"].reshape(32,3,15)
def metric(a,b,K):
    return np.einsum("oci,cd,ij,odj->o",a,rgb,K,b,optimize=True)
for num in [1,6]:
    QQ=Q[:num]
    GI=solve(G,QQ.T,assume_a="pos")
    U=GI@np.linalg.inv(QQ@GI)
    M=solve(G,H,assume_a="pos")
    M+=U@(QQ-QQ@M)
    v=w@M.T
    base=w@(U@QQ).T
    z=v-base
    target=metric(w,w,T)
    base_norm=metric(base,base,G)
    z_norm=metric(z,z,G)
    factors=np.sqrt(np.maximum(target-base_norm,0)/z_norm)
    vn=base+factors[:,None,None]*z
    print("\nNumber of constraints:",num)
    print("normalization factors:",factors)
    for name,vv in [("projected",v),("norm-preserving",vn)]:
        aa=metric(vv,vv,G); cc=metric(vv,w,H)
        print(name, "relative squared metric error",np.sum(target+aa-2*cc)/np.sum(target),
              "max absolute weight",abs(vv).max(),
              "constraint error",abs((vv-w)@QQ.T).max(),
              "norm ratios range",np.sqrt(aa/target).min(),np.sqrt(aa/target).max())
    np.savez(f"/work/first_projection_{num}.npz", weights=vn.reshape(32,3,3,5),
             projected=v.reshape(32,3,3,5), factors=factors, M=M, base=base)
np.savez("/work/design_metric.npz",G=G,H=H,T=T,Q=Q,rgb=rgb,
         scales=scales,mass=mass,B=B)
