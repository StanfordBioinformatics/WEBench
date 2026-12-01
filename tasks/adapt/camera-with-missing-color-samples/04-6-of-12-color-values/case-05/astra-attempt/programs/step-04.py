# WHY: Write the analytically derived network and prepare an equivalence test
# on the reconstruction's recoverable subspace. No network is run here.
import numpy as np
D=np.load("/work/source_arrays.npz")
Q=np.load("/work/camera_inverse.npz")
out={k:D[k].astype(np.float64).copy() for k in D.files if k!="cam_resp"}
A=D["conv1_w"].reshape(96,12)
K=Q["K"]
out["conv1_w"]=(A@K).reshape(96,3,2,2)
out["bn1_mean"]=D["bn1_mean"]-A@Q["offset"]
np.savez("/work/answer.npz",**out)
print("saved array count:",len(out))
print("changed arrays:",[k for k in out if not np.array_equal(out[k],D[k])])
print("maximum absolute entry:",max(np.max(np.abs(v)) for v in out.values()))
print("minimum BN variance:",min(out[f"bn{i}_var"].min() for i in range(1,7)))

# Build a six-dimensional recoverable patch basis from weight-derived moments.
M=Q["M"]; S=Q["cov"]; mu=Q["mu"]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
Ma=M[active]
eig,V=np.linalg.eigh(Ma@S@Ma.T)
B=S@Ma.T@V@np.diag(1/np.sqrt(eig))
print("inverse identity residual on recoverable basis:",np.max(np.abs(K@M@B-B)))

# These are synthetic verification inputs, not photographs or training examples.
r,c=np.mgrid[:32,:32]
sources=[]
cameras=[]
for n in range(4):
    u=np.array([np.sin((j+1)*0.11*r+(n+1)*0.13*c+0.4*j)
                *np.cos(0.09*(n+1)*r-0.07*(j+1)*c) for j in range(6)])
    deviation=np.einsum("ij,jhw->ihw",B,u)
    deviation*=1.0/max(1.0,np.max(np.abs(deviation)))
    patch=mu[:,None,None]+deviation
    x=patch.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    p=.25*x+.5
    y=np.zeros_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2]=np.einsum("kc,chw->khw",D["cam_resp"][a,b],p[:,a::2,b::2])
    sources.append(x)
    cameras.append(4*y-2)
inputs=np.concatenate([np.array(sources),np.array(cameras)]).astype(np.float32)
np.save("/work/equivalence_inputs.npy",inputs)
print("verification input shape/range:",inputs.shape,(inputs.min(),inputs.max()))
