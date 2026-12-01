# WHY: Construct full affine weight-path Gram matrices and a mask-regularized, norm-preserving
# second-layer projection. These are products of weights and camera matrices, not network runs.
import sys,numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from weight_ops import select
W=np.load("/work/source_arrays.npz")
M=np.load("/work/final_metric.npz");Q=np.load("/work/camera_grams.npz")
B=Q["B"];scales=M["scales"];sw=M["sw"];color=M["color"]
k0=W["conv1_w"];kn=M["k_normalized"];n=64
Fh=select(n,range(-1,2));Fw=select(n,range(-2,3))
Eh=select(n//2,range(-2,3));Ew=select(n//2,range(-1,2))
Ph=np.einsum("uij,ajn->uain",Eh,Fh,optimize=True)
Pw=np.einsum("vij,bjn->vbin",Ew,Fw,optimize=True)
base=[np.zeros((225,225)) for _ in range(3)]
d=np.arange(n)[:,None]-np.arange(n)[None,:]
for s,a in zip(scales,sw):
    C=np.exp(-d*d/(2*s*s))
    for qi,R in enumerate([B@C@B.T,B@C,C]):
        Ah=np.einsum("uain,nm,vcim->uavc",Ph,R,Ph,optimize=True)/Ph.shape[2]
        Aw=np.einsum("ubjn,nm,vdjm->ubvd",Pw,R,Pw,optimize=True)/Pw.shape[2]
        base[qi]+=a*np.einsum("uasc,vbtd->uvabstcd",Ah,Aw).reshape(225,225)
def mapping(k):
    L=np.zeros((480,675))
    for c in range(32):
        for uv in range(15):
            for rgb in range(3):
                L[c*15+uv,rgb*225+uv*15:rgb*225+(uv+1)*15]=k[c,rgb].ravel()
    return L
Ln=mapping(kn);L0=mapping(k0)
H=Ln@np.kron(color,base[0])@Ln.T
G=Ln@np.kron(color,base[1])@L0.T
J=L0@np.kron(color,base[2])@L0.T
# Add affine bias components, retaining exact second-layer zero-padding.
vh=Eh.sum(2);vw=Ew.sum(2)
Rbias=np.kron(vh@vh.T/vh.shape[1],vw@vw.T/vw.shape[1])
biasgram=np.kron(np.outer(W["conv1_b"],W["conv1_b"]),Rbias)
H+=biasgram;G+=biasgram;J+=biasgram
H=(H+H.T)/2;J=(J+J.T)/2
np.savez("/work/full_path_grams.npz",H=H,G=G,J=J)
V=W["conv2_w"].reshape(64,480).T
A=np.kron(np.eye(32),np.ones((15,1)))
D=A.T@V
for lam in [.3,1.,3.]:
    Hr=H+lam*np.diag(np.diag(H))
    Gr=G+lam*np.diag(np.diag(G))
    Jr=J+lam*np.diag(np.diag(J))
    HA=solve(Hr,A,assume_a="pos")
    AH=A.T@HA
    dc=HA@solve(AH,D,assume_a="pos")
    U=solve(Hr,Gr@V,assume_a="pos")
    U+=HA@solve(AH,D-A.T@U,assume_a="pos")
    T=U-dc
    e0=np.einsum("io,ij,jo->o",V,Jr,V)
    edc=np.einsum("io,ij,jo->o",dc,Hr,dc)
    et=np.einsum("io,ij,jo->o",T,Hr,T)
    factors=np.sqrt(np.maximum(e0-edc,0)/et)
    Un=dc+T*factors[None,:]
    for label,Z in [("projected",U),("norm-preserved",Un)]:
        err=np.einsum("io,ij,jo->",Z,Hr,Z)-2*np.einsum("io,ij,jo->",Z,Gr,V)+e0.sum()
        baseerr=np.einsum("io,ij,jo->",V,Hr-2*Gr+Jr,V)
        linerr=np.einsum("io,ij,jo->",Z,H,Z)-2*np.einsum("io,ij,jo->",Z,G,V)+np.einsum("io,ij,jo->",V,J,V)
        print("penalty",lam,label,"relative masked error",err/e0.sum(),
              "baseline",baseerr/e0.sum(),
              "unmasked error",linerr/np.einsum("io,ij,jo->",V,J,V),
              "relative weight change",np.linalg.norm(Z-V)/np.linalg.norm(V),
              "norm/max",np.linalg.norm(Z),abs(Z).max())
    print("norm factors range",factors.min(),factors.max(),"DC constraint error",abs(A.T@Un-D).max(),
          "infeasible norm constraints",int(np.sum(e0<edc)))
    np.save("/work/k2_full_mask_"+str(lam)+".npy",Un.T.reshape(W["conv2_w"].shape))
