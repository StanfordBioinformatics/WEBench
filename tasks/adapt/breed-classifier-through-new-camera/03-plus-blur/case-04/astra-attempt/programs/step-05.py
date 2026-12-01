# WHY: Construct finite-image operator Gram matrices, accounting for reflection and zero padding.
# These are contractions of camera/filter operators; no image or network activation is computed.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/original.npz")
n=64
B=np.zeros((n,n))
for i in range(n):
    for off,t in zip(range(-5,6),z["cam_blur"]):
        j=i+off
        if j<0: j=-j
        if j>=n: j=2*n-2-j
        B[i,j]+=t
dist=np.arange(n)[:,None]-np.arange(n)[None,:]
ho=np.arange(-1,2); wo=np.arange(-2,3)
def gram_axis(A, offsets):
    G=np.zeros((len(offsets),len(offsets)))
    for i,a in enumerate(offsets):
        for j,b in enumerate(offsets):
            ia=2*np.arange(32)+a; ib=2*np.arange(32)+b
            ok=(ia>=0)&(ia<n)&(ib>=0)&(ib<n)
            G[i,j]=A[ia[ok],ib[ok]].sum()/32
    return G
scales=np.geomspace(0.35,32,32)
G=np.zeros((15,15)); H=G.copy(); Q=G.copy()
for s in scales:
    C=np.exp(-0.5*(dist/s)**2)
    BC=B@C; BCB=BC@B.T
    G+=np.kron(gram_axis(BCB,ho),gram_axis(BCB,wo))/len(scales)
    H+=np.kron(gram_axis(BC,ho),gram_axis(BC,wo))/len(scales)
    Q+=np.kron(gram_axis(C,ho),gram_axis(C,wo))/len(scales)
K=z["conv1_w"].reshape(96,15)
# Boundary masks: six combinations of valid rows and columns at the stride-two sites.
masks=[]
for hm in (np.ones(3),np.array([0,1,1])):
    for wm in (np.ones(5),np.array([0,0,1,1,1]),np.array([1,1,1,1,0])):
        masks.append(np.outer(hm,wm).ravel())
D=np.array(masks)
for label,A in (("unconstrained",np.empty((0,15))),("DC",D[:1]),("all_border_DC",D)):
    T=solve(G,H,assume_a="pos")
    if len(A):
        GiAt=solve(G,A.T,assume_a="pos")
        T+=GiAt@np.linalg.solve(A@GiAt,A-A@T)
    L=K@T.T
    err=np.einsum("bi,ij,bj->",L,G,L)-2*np.einsum("bi,ij,bj->",L,H,K)+np.einsum("bi,ij,bj->",K,Q,K)
    base=np.einsum("bi,ij,bj->",K,G,K)-2*np.einsum("bi,ij,bj->",K,H,K)+np.einsum("bi,ij,bj->",K,Q,K)
    target=np.einsum("bi,ij,bj->",K,Q,K)
    print(label,"relative residual",np.sqrt(err/target),"uncompensated",np.sqrt(base/target),
          "kernel gain",np.linalg.norm(L)/np.linalg.norm(K),
          "max DC-mask coefficient change",np.max(np.abs((L-K)@D.T)))
    print("transform singular values",np.linalg.svd(T,compute_uv=False))
    np.save("/work/spatial_"+label+".npy",T)
print("Gram condition",np.linalg.cond(G))
np.savez("/work/operator_grams.npz",G=G,H=H,Q=Q,D=D,scales=scales,B=B)
