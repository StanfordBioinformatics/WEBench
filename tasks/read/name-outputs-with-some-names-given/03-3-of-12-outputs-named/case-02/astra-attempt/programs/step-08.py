# WHY: Solve a regularized alignment between first-layer filter weights and
# weight-derived adjoint templates. Targets are weight products, not activations
# or observations from the network.
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
np.set_printoptions(precision=3,suppress=True,linewidth=170)
cw=np.array(W["conv1_w"])
rr=[];cc=[];vv=[]
oy,ox=np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
for o in range(32):
    rows=o*1024+oy*32+ox
    for c in range(3):
        for ky in range(3):
            iy=2*oy-1+ky
            for kx in range(5):
                ix=2*ox-2+kx
                mask=(iy>=0)&(iy<64)&(ix>=0)&(ix<64)
                rr.append(rows[mask])
                cc.append((c*4096+iy*64+ix)[mask])
                vv.append(np.full(mask.sum(),cw[o,c,ky,kx]))
T=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),
                   shape=(32768,12288)).tocsr()
G=(T.T@T).tocsc()
# A spatial first-difference penalty is defined algebraically, without data.
D=sparse.diags([-np.ones(63),np.ones(63)],[0,1],shape=(63,64),format="csr")
L=sparse.kron(sparse.eye(64),D.T@D)+sparse.kron(D.T@D,sparse.eye(64))
L=sparse.kron(sparse.eye(3),L).tocsc()
diag=float(G.diagonal().mean())
data=np.load("/work/spatial_templates.npz")
outs={}
for tag in ["uniform_raw","center_raw"]:
    V=data[tag+"_conv1"].reshape(12,-1)
    # Remove the shared coefficient pattern to expose unit differences.
    V=V-V.mean(axis=0)
    R=T.T@V.T
    for reg in [.01,.1,1.]:
        H=G+diag*reg*L+diag*.001*sparse.eye(12288,format="csc")
        X=splu(H).solve(R).T.reshape(12,3,64,64)
        outs[tag+f"_{reg}"]=X
        print(tag,"regularization",reg,"RGB means:\n",X.mean(axis=(2,3)))
        print("Central 32x32 RGB means:\n",X[:,:,16:48,16:48].mean(axis=(2,3)))
np.savez("/work/whitened_templates.npz",**outs)
chars=np.array(list(" .:-=+*#%@"))
X=outs["center_raw_0.1"]
small=X.mean(axis=1).reshape(12,16,4,16,4).mean(axis=(2,4))
for u in range(12):
    z=small[u];z=(z-z.min())/max(np.ptp(z),1e-12)
    print("UNIT",u)
    for row in chars[np.minimum((10*z).astype(int),9)]:print("".join(row))
