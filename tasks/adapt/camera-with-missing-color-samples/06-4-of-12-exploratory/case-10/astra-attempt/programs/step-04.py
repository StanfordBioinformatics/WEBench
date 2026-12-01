# WHY: Construct the adapter using camera/weight matrix algebra, and prepare non-photographic equivalence probes.
import numpy as np
from pathlib import Path

model=np.load("/work/patch_model.npz")
C,mu,S,L=[model[k] for k in ["C","mu","S","L"]]
A=W["conv1_w"].reshape(96,12)
R=W["cam_resp"][:,:,0,:].reshape(4,3)
d=2*(R.sum(axis=1)-1)
B=A@L

answer={k:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k!="cam_resp"}
answer["conv1_w"]=np.zeros((96,3,2,2),dtype=np.float64)
answer["conv1_w"][:,0,:,:]=B.reshape(96,2,2)
answer["bn1_mean"]=np.asarray(W["bn1_mean"])-A@mu+B@(d+S@mu)
np.savez("/work/answer.npz",**answer)

# Check identities between operators, not activations on any input.
P=L@S
print("Projection idempotence residual:",np.linalg.norm(P@P-P))
print("Folded weight identity residual:",np.linalg.norm(B@S@P-A@P))
constant_left=B@d-answer["bn1_mean"]
constant_right=A@(mu-P@mu)-W["bn1_mean"]
print("Folded affine-offset residual:",np.linalg.norm(constant_left-constant_right))
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],W[k])])
print("Array count:",len(answer),"maximum absolute entry:",max(np.max(np.abs(v)) for v in answer.values()))

# These are camera-equation probes in the reconstruction subspace,
# not photographs and not targets for selecting or fitting weights.
rng=np.random.default_rng(90317)
u=rng.normal(0,0.08,size=(4,4,32,32))
u[0]=0
cells=mu[None,:,None,None]+np.einsum("is,nshw->nihw",L,u)
photo_x=cells.reshape(4,3,2,2,32,32).transpose(0,1,4,2,5,3).reshape(4,3,64,64)
p=(photo_x+2)/4
camera_y=np.zeros_like(p)
for a in range(2):
    for b in range(2):
        camera_y[:,:,a::2,b::2]=np.einsum("kc,nchw->nkhw",W["cam_resp"][a,b],p[:,:,a::2,b::2])
camera_x=4*camera_y-2
np.save("/work/equivalence_probes.npy",np.concatenate([photo_x,camera_x],axis=0))
print("Probe photograph-value range:",p.min(),p.max())

Path("/work/design.txt").write_text(
    "Weight-only local mosaic adapter. Infer patch mean and covariance from conv1 "
    "weights and stored BN1 moments. Let S be the four-site camera matrix and "
    "L=C S^T (S C S^T)^-1. Fold A L into conv1 channel 0 and fold the "
    "standardisation/mean offset into bn1_mean. All other arrays unchanged. "
    "No behavior-based fitting or candidate selection.\n"
)
