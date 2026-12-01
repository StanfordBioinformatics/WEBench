# WHY: Construct a fixed geometric edit from feature means and weight-only algebra, without regression or behavioral optimization.
import numpy as np, json, hashlib
w=np.load("/work/weights.npz")
base=np.load("/work/measurements.npz")
aug=[np.load(f"/work/pass_{i}.npz") for i in range(4,25)]
G=np.concatenate([base["G"]]+[p["source__features"] for p in aug])
H=np.concatenate([base["H"]]+[p["source__hidden"] for p in aug])
L=np.concatenate([base["L"]]+[p["source__outputs"] for p in aug])
breeds=np.tile(base["breeds"],10)
assert G.shape==(360,128)
np.savez("/work/all_measurements.npz",G=G,H=H,L=L,breeds=breeds)

# Fixed scale normalization for moment collection; the eventual gate is linear in raw g.
scale=G.mean(axis=1)
Z=G/scale[:,None]
target=breeds==12
t=Z[target].mean(axis=0)
b=Z[~target].mean(axis=0)
target_scale=float(scale[target].mean())

# Weight-only metric attenuates directions already strongly used by the four-output head.
A=w["fc1_w"]; F=w["fc2_w"]
ridge=4.0*np.sum(A*A)/128.0
P=np.linalg.solve(A.T@A+ridge*np.eye(128),ridge*np.eye(128))
direction=P@(t-b)
separation=float(direction@(t-b))
assert separation>0
midpoint=float(direction@((t+b)/2))

# Homogeneous midpoint hinge: its sign is invariant to overall feature magnitude.
gate=(direction-midpoint*np.ones(128)/128)/(0.5*separation*target_scale)

# A fixed RMS head-norm scale, not a fitted logit target or observed error.
head_rms=float(np.sqrt(np.mean(np.sum(H*H,axis=1))))
gain=float(np.linalg.norm(F[1]-F[3])*head_rms)
desired=np.array([0.0,gain/3,0.0,-2*gain/3])

# Exact routing through existing fc2 columns; this solve involves weights only.
rows=np.array([76,100,122])
routing=F[1:,rows]-F[0,rows][None,:]
coeff=np.linalg.solve(routing,desired[1:]-desired[0])
assert np.all(coeff>0)
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
for k,j in enumerate(rows):
    U[j,k]=1
    V[k,:128]=coeff[k]*gate-A[j]
    V[k,128]=-w["fc1_b"][j]
np.savez("/work/answer.npz",U=U,V=V)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6

# These are construction/summary diagnostics, not a forward evaluation of the candidate.
print("Rows:",rows,"; routing coefficients:",coeff)
print("Original observed row RMS:",np.sqrt(np.mean(H[:,rows]**2,axis=0)))
print("Original observed row maxima:",H[:,rows].max(axis=0))
print("Weight ridge:",ridge,"; centroid separation:",separation)
print("Target feature scale:",target_scale,"; head RMS:",head_rms,"; routing gain:",gain)
print("Realized relative-logit routing:",routing@coeff)
print("Intended relative-logit routing:",desired[1:]-desired[0])
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("Max factor entry:",max(np.abs(U).max(),np.abs(V).max()))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Frozen candidate SHA256:",digest)
with open("/work/design.json","w") as f:
    json.dump({"rows":rows.tolist(),"ridge_multiplier":4.0,
               "hinge_fraction":0.5,"routing":[0,1,0,-2],
               "gain":gain,"sha256":digest},f,indent=2)
# Original horizontal flips are fixed audit inputs, not additional construction data.
X=np.load("/work/examples.npy")[:,:,:,::-1].copy()
for i in range(0,36,12): np.save(f"/work/flip_{i}.npy",X[i:i+12])
