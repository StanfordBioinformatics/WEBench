# WHY: Recompute the algebraic second-layer correction for the boundary-constrained first layer,
# preserving spatial sums and masked affine-operator norms.
import sys,numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from weight_ops import select
W=np.load("/work/source_arrays.npz")
M=np.load("/work/final_metric.npz");Q=np.load("/work/camera_grams.npz")
B=Q["B"];scales=M["scales"];sw=M["sw"];color=M["color"]
k0=W["conv1_w"];kn=np.load("/work/k1_boundary_safe.npy");n=64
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
np.savez("/work/path_basis.npz",H=base[0],G=base[1],J=base[2])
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
vh=Eh.sum(2);vw=Ew.sum(2)
Rbias=np.kron(vh@vh.T/vh.shape[1],vw@vw.T/vw.shape[1])
biasgram=np.kron(np.outer(W["conv1_b"],W["conv1_b"]),Rbias)
H+=biasgram;G+=biasgram;J+=biasgram
H=(H+H.T)/2;J=(J+J.T)/2
# Equal weighting of dense and diagonal terms is the uniform independent-binary-mask metric.
Hr=H+np.diag(np.diag(H))
Gr=G+np.diag(np.diag(G))
Jr=J+np.diag(np.diag(J))
V=W["conv2_w"].reshape(64,480).T
A=np.kron(np.eye(32),np.ones((15,1)));D=A.T@V
HA=solve(Hr,A,assume_a="pos");AH=A.T@HA
dc=HA@solve(AH,D,assume_a="pos")
U=solve(Hr,Gr@V,assume_a="pos")
U+=HA@solve(AH,D-A.T@U,assume_a="pos")
T=U-dc
e0=np.einsum("io,ij,jo->o",V,Jr,V)
edc=np.einsum("io,ij,jo->o",dc,Hr,dc)
et=np.einsum("io,ij,jo->o",T,Hr,T)
assert np.all(e0>edc)
factors=np.sqrt((e0-edc)/et)
Un=dc+T*factors[None,:]
w2=Un.T.reshape(W["conv2_w"].shape)
np.save("/work/k2_boundary_safe.npy",w2)
np.savez("/work/final_path_grams.npz",H=H,G=G,J=J,Hr=Hr,Gr=Gr,Jr=Jr)
def err(Z):return np.einsum("io,ij,jo->",Z,Hr,Z)-2*np.einsum("io,ij,jo->",Z,Gr,V)+e0.sum()
print("masked affine-operator relative error before/after:",err(V)/e0.sum(),err(Un)/e0.sum())
print("relative second-layer weight change:",np.linalg.norm(Un-V)/np.linalg.norm(V))
print("second-layer norm/max:",np.linalg.norm(w2),abs(w2).max())
print("norm-restoration factor min/median/max:",factors.min(),np.median(factors),factors.max())
print("spatial-sum constraint error:",abs(A.T@Un-D).max())
print("relative norm constraint error:",abs(np.einsum("io,ij,jo->o",Un,Hr,Un)/e0-1).max())
answer={name:np.asarray(W[name],dtype=np.float64).copy() for name in W.files if name!="cam_blur"}
answer["conv1_w"]=np.asarray(kn,dtype=np.float64)
answer["conv2_w"]=np.asarray(w2,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz with",len(answer),"arrays.")
