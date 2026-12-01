# WHY: Write one analytic concept-direction edit from summary statistics and weights,
# without regression, a behavioral loss, or sample-wise threshold selection.
import numpy as np, json, hashlib
s=np.load("/work/summaries.npz")
head=np.load("/work/head.npz")
mt,mb,C,Ct=s["mt"],s["mb"],s["C"],s["Ct"]
A,b,B,c=head["A"],head["b"],head["B"],head["c"]
j=int(np.load("/work/carrier.npy"))
delta=mt-mb
# Fixed finite-sample diagonal loading: 32 distinct background photographs.
loading=float(np.trace(C)/32)
ev,Q=np.linalg.eigh(C)
whitener=(Q*(1/np.sqrt(np.maximum(ev,0)+loading)))@Q.T
direction=whitener@delta
length2=float(direction@direction)
v=(whitener@direction)/length2
beta=-float(v@((mt+mb)/2))
# Gain from a head Lipschitz bound and target RMS feature radius.
minimum_margin=float(np.min(B[2,j]-B[[0,1,3],j]))
radius=float(np.sqrt(mt@mt+np.trace(Ct)+1))
head_bound=float(max(np.linalg.norm(B[2]-B[k]) for k in [0,1,3])
                 *np.linalg.norm(np.c_[A,b],2)*radius
                 +max(abs(c[2]-c[k]) for k in [0,1,3]))
gain=8*head_bound/minimum_margin
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
U[j,0]=1
V[0,:128]=gain*v-A[j]
V[0,128]=gain*beta-b[j]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.max(np.abs(U)),np.max(np.abs(V)))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
info=dict(carrier=j,rank=1,loading=loading,gain=gain,
          head_bound=head_bound,feature_radius=radius,
          geometric_threshold=0.5,whitened_direction_length=float(np.sqrt(length2)),
          projection_background_std=float(np.sqrt(v@C@v)),
          projection_target_std=float(np.sqrt(v@Ct@v)))
with open("/work/design.json","w") as f: json.dump(info,f,indent=2)
print(json.dumps(info,indent=2))
print("Maximum factor entry:",max(np.max(abs(U)),np.max(abs(V))))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
