# WHY: Fold the analytically derived conditional camera inverse into conv1 and BN1, then prepare fixed verification inputs without running a network.
import numpy as np
S = np.load("/work/source.npz")
M = np.load("/work/full_moments.npz")
R = np.load("/work/cam_resp.npy")
A, F, B, mu, keep = (M[k] for k in ["A","F","B","mu","keep"])
K = S["conv1_w"].transpose(0,2,3,1).reshape(96,12)

# Standardized camera coordinates: z = A*x + d.
d = 2*(A@np.ones(12)-np.ones(12))
Bfull = np.zeros((12,12),dtype=np.float64)
Bfull[:,keep] = B
# Conditional reconstruction: x_hat = Bfull*z + c.
c = mu - B@(F@mu+d[keep])
Knew = K@Bfull
out = {k:np.array(S[k],dtype=np.float64) for k in S.files}
out["conv1_w"] = Knew.reshape(96,2,2,3).transpose(0,3,1,2).copy()
out["bn1_mean"] = np.asarray(S["bn1_mean"]-K@c,dtype=np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/inverse_design.npz",Bfull=Bfull,c=c,d=d)

print("submitted arrays",len(out))
print("changed arrays",[k for k in out if not np.array_equal(out[k],S[k])])
print("conv1 maximum magnitude",np.max(np.abs(out["conv1_w"])))
print("bn1_mean range",out["bn1_mean"].min(),out["bn1_mean"].max())
print("all arrays finite",all(np.isfinite(x).all() for x in out.values()))

# Two fixed analytic colour patterns, generated without neural-network evaluation.
i,j = np.mgrid[:64,:64]
p0 = np.stack([
    .5+.24*np.sin(2*np.pi*j/64)+.08*np.cos(2*np.pi*i/32),
    .5+.20*np.cos(2*np.pi*(i+j)/64),
    .5+.22*np.sin(2*np.pi*i/64)-.07*np.cos(2*np.pi*j/16)])
grey = .15+.65*((j//7+i//11)%2)
p1 = np.stack([.85*grey+.12, .95*grey+.03, .70*grey+.15])

inputs = []
labels = []
for n,p in enumerate([p0,p1]):
    x = 4*p-2
    z = np.empty_like(x)
    for a in range(2):
        for b in range(2):
            ysite = np.einsum("kc,chw->khw",R[a,b],p[:,a::2,b::2])
            z[:,a::2,b::2] = 4*ysite-2

    # Apply only the camera reconstruction, not any neural-network layer.
    zp = z.reshape(3,32,2,32,2).transpose(1,3,2,4,0).reshape(32,32,12)
    xp = np.einsum("uv,ijv->iju",Bfull,zp)+c
    xhat = xp.reshape(32,32,2,2,3).transpose(4,0,2,1,3).reshape(3,64,64)
    inputs.extend([x,z,xhat])
    labels.extend([f"pattern{n}_original",f"pattern{n}_camera",f"pattern{n}_reconstructed"])
inputs = np.asarray(inputs,dtype=np.float64)
assert np.max(np.abs(inputs)) <= 100
np.save("/work/verification_inputs.npy",inputs)
print("verification input order",labels)
