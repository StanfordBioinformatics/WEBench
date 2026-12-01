# WHY: Construct the analytic camera adapter and prepare inputs solely for checking
# that folding the reconstruction into conv1/BN1 preserves the intended computation.
# No network layer is evaluated here, and no behavioral fitting is performed.
import numpy as np
Z = np.load("/work/source_arrays.npz")
R = np.load("/work/reconstruction.npz")
A, B, mu = R["A"], R["B"], R["mu"]
F = Z["conv1_w"].reshape(96,12)

# x_camera = A*x_photo + d, with both images standardized by (v-0.5)/0.25.
d = 2*(A@np.ones(12)-np.ones(12))
offset = mu-B@(A@mu+d)
answer = {k:np.array(Z[k],dtype=np.float64) for k in Z.files if k!="cam_resp"}
answer["conv1_w"] = np.asarray((F@B).reshape(96,3,2,2),dtype=np.float64)
answer["bn1_mean"] = np.asarray(Z["bn1_mean"]-F@offset,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/adapter.npz",B=B,offset=offset)

assert len(answer)==35
assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
           for x in answer.values())
assert all(np.all(answer[f"bn{k}_var"]>=0) for k in range(1,7))
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],Z[k])])
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
print("Camera linear consistency error:",np.max(np.abs(A@B@A-A)))
print("Camera affine consistency error:",np.max(np.abs(A@(B@d+offset))))
print("Covariance-weighted patch MSE:",np.trace(R["E"]))

# Deterministic artificial signals, not photographs or performance targets.
r,c = np.mgrid[0:64,0:64]
patterns = [
    np.stack([.5+.3*np.sin(c/9), .5+.25*np.cos(r/11),
              .5+.2*np.sin((r+c)/13)]),
    np.stack([.2+.6*((r//8+c//8)%2),
              .2+.6*((r//7)%2), .2+.6*((c//9)%2)])
]
inputs=[]
for p in patterns:
    y = np.zeros_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2]=np.einsum("kc,chw->khw",Z["cam_resp"][a,b],p[:,a::2,b::2])
    xc = 4*y-2
    cells = xc.reshape(3,32,2,32,2).transpose(0,2,4,1,3).reshape(12,32,32)
    reconstructed = np.einsum("ij,jhw->ihw",B,cells)+offset[:,None,None]
    xr = reconstructed.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    inputs.extend([xc,xr])
inputs=np.asarray(inputs,dtype=np.float32)
assert np.max(np.abs(inputs))<=100
np.save("/work/folding_checks.npy",inputs)
print("Validation input order: camera 0, reconstruction 0, camera 1, reconstruction 1")
print("Validation input range:",inputs.min(),inputs.max())
